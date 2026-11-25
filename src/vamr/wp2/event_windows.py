import numpy as np

from vamr.eds_io import events_between, load_events, load_groundtruth
from vamr.wp2.rectify import rectify_events



def iter_windows(configs: dict, rectification: dict[str, np.ndarray]):
    '''
    Generator: yields the rectified event windows of the configured time span one at a time, in time order.
    rectification = rectification_from_config(configs), built once outside.
    '''

    chunk_duration = configs["loading"]["chunk_duration"]
    sequence = configs["run"]["sequence"]

    # t_start / t_end in the configs are seconds after the first ground-truth time; 
    # null = start / end of the GT. Need to treat case in which they are not defined
    gt_times = load_groundtruth(sequence)["t"]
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

    t_chunk_start = t_start
    held_out_events = empty_events()

    while t_chunk_start < t_end:

        t_chunk_end = min(t_chunk_start + chunk_duration, t_end)   # last chunk is cut at t_end

        rectified_events = load_rectified_events(sequence, t_chunk_start, t_chunk_end, rectification)
        event_chunk = add_held_out(held_out_events, rectified_events)

        event_windows, held_out_events = event_window_splitting(configs, event_chunk)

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

    chunk_size = event_chunk["x"].size

    n_windows = chunk_size // window_size

    for i in range(n_windows):

        # for fixed time windwo
        # t_start = event_chunk["t"][i*window_size]
        # t_end = event_chunk["t"][(i+1)*window_size]
        # event_window = events_between(event_chunk, t_start, t_end)

        event_window = {
            "x" : event_chunk["x"][i*window_size : (i+1)*window_size],
            "y" : event_chunk["y"][i*window_size : (i+1)*window_size],
            "t" : event_chunk["t"][i*window_size : (i+1)*window_size],
            "p" : event_chunk["p"][i*window_size : (i+1)*window_size]
        }

        event_windows.append(event_window)

    idx_start_held_out = n_windows * window_size
    # t_start_held_out = event_chunk["t"][n_windows*window_size] time of start of data that doesn't fit into windows

    held_out_events = {
        "x" : event_chunk["x"][idx_start_held_out:],
        "y" : event_chunk["y"][idx_start_held_out:],
        "t" : event_chunk["t"][idx_start_held_out:],
        "p" : event_chunk["p"][idx_start_held_out:],
    }

    return event_windows, held_out_events
