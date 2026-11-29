import numpy as np

from vamr.eds_io import events_between, load_events, load_groundtruth
from vamr.wp2.rectify import rectify_events



def resolve_span(configs: dict) -> tuple[float, float]:
    '''
    Absolute start and end time [s] of the span to process, from run.t_start / run.t_end in the configs
    (seconds after the first ground-truth time; null = start / end of the GT), clamped to the GT range.
    '''
    gt_times = load_groundtruth(configs["run"]["sequence"])["t"]
    gt_first, gt_last = gt_times[0], gt_times[-1]

    requested_start = configs["run"]["t_start"]
    requested_end = configs["run"]["t_end"]

    if requested_start is None:
        t_start = gt_first
    else:
        t_start = max(gt_first, gt_first + requested_start)

    if requested_end is None:
        t_end = gt_last
    else:
        t_end = min(gt_last, gt_first + requested_end)

    if t_start >= t_end:
        raise ValueError(f"empty time span: start {t_start:.3f} s >= end {t_end:.3f} s (check run.t_start / t_end)")

    return t_start, t_end


def iter_windows(configs: dict, rectification: dict[str, np.ndarray], t_from: float | None = None, t_to: float | None = None):
    '''
    Generator: yields the rectified event windows one at a time, in time order.
    rectification = rectification_from_config(configs), built once outside.

    Default span: the configured span (resolve_span), starting warmup.pre_roll seconds earlier so the memory has
    settled by run.t_start. t_from / t_to (absolute seconds) override it, e.g. for one query in per_query mode.
    Window mode (windowing.mode): fixed_events (window_size events) or fixed_duration (window_duration seconds).
    '''

    chunk_duration = configs["loading"]["chunk_duration"]
    sequence = configs["run"]["sequence"]
    mode = configs["windowing"]["mode"]

    if t_from is None or t_to is None:
        t_start, t_end = resolve_span(configs)
        t_from = t_start - configs["warmup"]["pre_roll"]   # pre-roll: events fed before the span, never saved as queries
        t_to = t_end

    t_chunk_start = t_from
    t_window_start = t_from          # only used in fixed_duration mode: start of the next time window
    held_out_events = empty_events()

    while t_chunk_start < t_to:

        t_chunk_end = min(t_chunk_start + chunk_duration, t_to)   # last chunk is cut at t_to

        rectified_events = load_rectified_events(sequence, t_chunk_start, t_chunk_end, rectification)
        event_chunk = add_held_out(held_out_events, rectified_events)

        if mode == "fixed_events":
            event_windows, held_out_events = event_window_splitting(configs, event_chunk)
        elif mode == "fixed_duration":
            event_windows, held_out_events, t_window_start = duration_window_splitting(configs, event_chunk, t_window_start, t_chunk_end)
        else:
            raise ValueError(f"unknown windowing.mode {mode!r}: use fixed_events or fixed_duration")

        for event_window in event_windows:
            yield event_window
            # yield hands over one window then pauses, waiting for this to be used before resuming the loop

        t_chunk_start = t_chunk_end


def empty_events() -> dict[str, np.ndarray]:
    '''
    Event dictionary with no events, used as held_out_events before the first chunk.
    Same dtypes as real events, so np.concatenate keeps them unchanged.
    '''
    return {
        "x": np.empty(0, dtype=np.float32),
        "y": np.empty(0, dtype=np.float32),
        "t": np.empty(0, dtype=np.float64),
        "p": np.empty(0, dtype=np.int8),
    }


def load_rectified_events(seq: str, t_start: float, t_end: float, rectification: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    '''
    Loads the events of one chunk (t_start <= t < t_end) of the given sequence and moves them into the map camera.
    rectification = {"map_x", "map_y", "valid"} from build_rectification_mapping.
    '''
    raw_events = load_events(seq, t_start, t_end)

    return rectify_events(raw_events, rectification["map_x"], rectification["map_y"], rectification["valid"])


def add_held_out(held_out_events: dict[str, np.ndarray], new_events: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    '''
    Puts the held out events of the previous chunk (already rectified) in front of the new, rectified events.
    '''
    return {
        key: np.concatenate((held_out_events[key], new_events[key]))
        for key in new_events
    }


def event_window_splitting(configs: dict, event_chunk: dict[str, np.ndarray]) -> tuple[list[dict[str, np.ndarray]], dict[str, np.ndarray]]:

    '''
    Divides chunk into event windows, list of dictionaries only containing events from given time_stamps.
    Also returns dictionary of held out events which are added at the front of any new chunk extracted from the data
    '''

    event_windows = []

    window_size = configs["windowing"]["window_size"]
    stride = configs["windowing"]["stride"] or window_size   # events between window STARTS; null = no overlap
    if stride > window_size:
        raise ValueError(f"windowing.stride ({stride}) > window_size ({window_size}) would skip events")

    chunk_size = event_chunk["x"].size

    # windows start at 0, stride, 2*stride, ... and need window_size events each
    n_windows = (chunk_size - window_size) // stride + 1 if chunk_size >= window_size else 0

    for i in range(n_windows):

        first = i * stride

        event_window = {
            "x" : event_chunk["x"][first : first + window_size],
            "y" : event_chunk["y"][first : first + window_size],
            "t" : event_chunk["t"][first : first + window_size],
            "p" : event_chunk["p"][first : first + window_size]
        }

        event_windows.append(event_window)

    idx_start_held_out = n_windows * stride   # start of the next window: with overlap, these events are reused

    held_out_events = {
        "x" : event_chunk["x"][idx_start_held_out:],
        "y" : event_chunk["y"][idx_start_held_out:],
        "t" : event_chunk["t"][idx_start_held_out:],
        "p" : event_chunk["p"][idx_start_held_out:],
    }

    return event_windows, held_out_events

def duration_window_splitting(configs: dict, event_chunk: dict[str, np.ndarray], t_window_start: float, t_chunk_end: float):
    '''
    fixed_duration mode: divides the chunk into windows of window_duration seconds, starting at t_window_start and
    every `stride` seconds (null = window_duration, no overlap). A window is only cut once the chunk covers it
    completely (window end <= t_chunk_end); the rest is held out for the next chunk.
    Windows without any event (no motion) are skipped: E2VID needs at least one event.

    Returns (event_windows, held_out_events, t_window_start of the next window).
    '''
    window_duration = configs["windowing"]["window_duration"]
    stride = configs["windowing"]["stride"] or window_duration
    if stride > window_duration:
        raise ValueError(f"windowing.stride ({stride} s) > window_duration ({window_duration} s) would skip events")

    event_windows = []
    while t_window_start + window_duration <= t_chunk_end:
        event_window = events_between(event_chunk, t_window_start, t_window_start + window_duration)
        if event_window["t"].size > 0:
            event_windows.append(event_window)
        t_window_start += stride

    held_out_events = events_between(event_chunk, t_window_start, np.inf)

    return event_windows, held_out_events, t_window_start
