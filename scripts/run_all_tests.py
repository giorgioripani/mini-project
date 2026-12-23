"""Every test of the report's Experiments section in one run: RGB baseline, WP2 (E2VID) and WP3 (EI-Nexus) with the
same settings and the same query times.

    python scripts/run_all_tests.py --plan                    # what would run: tests, query times, RGB frames
    python scripts/run_all_tests.py --plan --interval 0.2     # the same with one query every 0.2 s
    python scripts/run_all_tests.py --plan --only light dark  # some tests

Piece 1 of 6: the tests and their query times. Nothing is localized yet and no file is written.
"""
import argparse
import csv

import h5py
import numpy as np

from vamr.eds_io import DATA_ROOT, load_frame_times, load_groundtruth
from vamr.maps import resolve_map

# ---------------------------------------------------------------------------------------------------------------------
# The tests. name -> map (folder in outputs/wp1/), query recording (folder in data/EDS/)
# control: the same queries as another test, but the map frames close to each query are hidden, so that light queries
#          are as far from the map as the dark / HDR queries, which come from another recording than their map.
# ---------------------------------------------------------------------------------------------------------------------
TESTS = {
    "light":         {"map": "01_peanuts_light", "queries": "01_peanuts_light"},
    "dark":          {"map": "01_peanuts_light", "queries": "00_peanuts_dark"},
    "running":       {"map": "08_peanuts_running", "queries": "08_peanuts_running"},
    "ziggy":         {"map": "06_ziggy_and_fuzz", "queries": "06_ziggy_and_fuzz"},
    "ziggy_hdr":     {"map": "06_ziggy_and_fuzz", "queries": "07_ziggy_and_fuzz_hdr"},
    "light_control": {"map": "01_peanuts_light", "queries": "01_peanuts_light", "control": True},
    "ziggy_control": {"map": "06_ziggy_and_fuzz", "queries": "06_ziggy_and_fuzz", "control": True},
}

INTERVAL_S = 0.1     # one query every 0.1 s, in every test and for every method
WARM_START_S = 1.0   # the first second of each recording only fills E2VID's memory, no queries (Method, WP2)
MAX_GT_GAP_S = 0.05  # no query where neighbouring ground-truth poses are further apart (they come every ~7 ms)


def usable_span(seq: str) -> tuple[float, float]:
    """First and last time [s] of a recording with both events and ground truth."""
    with h5py.File(DATA_ROOT / seq / "events.h5", "r") as f:
        first, last = int(f["t"][0]) * 1e-6, int(f["t"][-1]) * 1e-6
    t_gt = load_groundtruth(seq)["t"]
    return max(first, t_gt[0]), min(last, t_gt[-1])


def planned_query_times(seq: str, interval: float) -> np.ndarray:
    """One time every `interval` seconds after the warm start: the same rule as WP2's queries.mode fixed_interval.
    The event windows end at (E2VID: at most one window after) these times."""
    start, end = usable_span(seq)
    start += WARM_START_S
    n = int(np.floor((end - start) / interval - 1e-9))  # strictly inside the span
    return start + interval * np.arange(1, n + 1)


def in_gt_gap(times: np.ndarray, t_gt: np.ndarray, max_gap: float = MAX_GT_GAP_S) -> np.ndarray:
    """True for the times between two ground-truth poses that are more than max_gap apart: the true pose is unknown."""
    after = np.clip(np.searchsorted(t_gt, times), 1, len(t_gt) - 1)
    return t_gt[after] - t_gt[after - 1] > max_gap


def rgb_frames_allowed(test: dict) -> np.ndarray:
    """Indices of the RGB frames of the query recording that may be queries: every frame, except the ones the map was
    built from. (Not only WP1's held-out query_frames: those were chosen for sharpness, which would favour RGB.)"""
    allowed = np.ones(len(load_frame_times(test["queries"])), dtype=bool)
    the_map = resolve_map(test["map"], need=("sfm_aligned", "map_frames"))
    if the_map.sequence == test["queries"]:
        with open(the_map.map_frames, newline="") as f:
            used = [row["name"] for row in csv.DictReader(f) if row["name"].startswith("map/")]
        allowed[[int(name.split("frame_")[1].split(".")[0]) for name in used]] = False
    return np.flatnonzero(allowed)


def nearest_rgb_frames(test: dict, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every query time: the index of the closest allowed RGB frame, and its time [s]. The frame is scored at its
    own time, so the small offset does not count as an error."""
    frame_t = load_frame_times(test["queries"])
    allowed = rgb_frames_allowed(test)
    idx = allowed[np.abs(frame_t[allowed][None, :] - times[:, None]).argmin(axis=1)]
    return idx, frame_t[idx]


def plan(test: dict, interval: float) -> dict:
    """The queries of a test: times [s] with a reliable ground truth, and the RGB frame of each."""
    planned = planned_query_times(test["queries"], interval)
    t_gt = load_groundtruth(test["queries"])["t"]
    frame_idx, frame_t = nearest_rgb_frames(test, planned)
    bad = in_gt_gap(planned, t_gt) | in_gt_gap(frame_t, t_gt)
    return {"t": planned[~bad], "t0": t_gt[0], "frame_idx": frame_idx[~bad], "frame_t": frame_t[~bad],
            "skipped_gt_gap": int(bad.sum())}


def print_plan(names: list[str], interval: float) -> None:
    """One line per test: number of queries, the time they cover, and how far the RGB frames are from them."""
    print(f"one query every {interval:g} s, first {WARM_START_S:g} s of each recording = warm start\n")
    print(f"{'test':<14} {'map':<19} {'queries from':<22} {'queries':>7} {'skipped':>7} {'from-to [s]':>13} "
          f"{'RGB offset median/max [ms]':>27} {'RGB frames used twice':>21}")
    total = 0
    for name in names:
        test = TESTS[name]
        p = plan(test, interval)
        offset = 1000 * np.abs(p["frame_t"] - p["t"])
        twice = len(p["frame_idx"]) - len(np.unique(p["frame_idx"]))
        span = f"{p['t'][0] - p['t0']:.1f}-{p['t'][-1] - p['t0']:.1f}"
        print(f"{name:<14} {test['map']:<19} {test['queries']:<22} {len(p['t']):>7} {p['skipped_gt_gap']:>7} {span:>13} "
              f"{f'{np.median(offset):.0f} / {offset.max():.0f}':>27} {twice:>21}")
        total += len(p["t"])
    print(f"\n{total} queries per method in total")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", action="store_true", help="show the tests and their queries, and stop")
    parser.add_argument("--only", nargs="+", choices=list(TESTS), metavar="TEST", help="only these tests")
    parser.add_argument("--interval", type=float, default=INTERVAL_S, help="seconds between queries (default: %(default)s)")
    args = parser.parse_args()
    if not args.plan:
        parser.error("only --plan exists so far (piece 1)")
    print_plan(args.only or list(TESTS), args.interval)


if __name__ == "__main__":
    main()
