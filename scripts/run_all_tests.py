"""Every test of the report's Experiments section in one run: RGB baseline, WP2 (E2VID) and WP3 (EI-Nexus) with the
same settings and the same query times.

    python scripts/run_all_tests.py --plan                    # what would run: tests, query times, RGB frames
    python scripts/run_all_tests.py --plan --interval 0.2     # the same with one query every 0.2 s
    python scripts/run_all_tests.py --plan --only light dark  # some tests
    python scripts/run_all_tests.py --check                   # RGB and E2VID on a few queries (a few minutes)

Pieces 1-2 of 6: the tests, their query times, and the localization of RGB and E2VID images with the team's code.
Results go to outputs/final_run/ (not in git).
"""
import argparse
import csv
import os
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # macOS: torch and pycolmap both bring OpenMP

import torch  # before pycolmap (macOS)
import h5py
import numpy as np
import pandas as pd
import yaml

from vamr.eds_io import DATA_ROOT, REPO_ROOT, frame_name, load_frame_times, load_groundtruth
from vamr.evaluation import ground_truth, pose_errors
from vamr.maps import LOCALIZATION_FILES, resolve_map
from vamr.pose import load_camera, localize_from_hloc_files, read_queries_with_intrinsics

OUT = REPO_ROOT / "outputs" / "final_run"
TOP_K = 10  # map frames matched per query, as in the team's pipeline
SEED = 0    # RANSAC seed, everywhere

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


# ---------------------------------------------------------------------------------------------------------------------
# Query images. Both functions return (folder, image names relative to it, times [s], cameras).
# ---------------------------------------------------------------------------------------------------------------------

def load_e2vid_on_gpu(*args) -> tuple:
    """WP2's load_e2vid_model, with the network on the Apple GPU if there is one (3.5x faster; output within 4e-7 of the
    CPU's). Only the network moves: its input is sent there and its image comes back, the rest of WP2 stays as it is."""
    from vamr.wp2.load_e2vid import load_e2vid_model

    network, num_bins = load_e2vid_model(*args)
    if torch.backends.mps.is_available():
        network.to("mps")
        network.register_forward_pre_hook(lambda _, inputs: (inputs[0].to("mps"), inputs[1]))
        network.register_forward_hook(lambda _, inputs, output: (output[0].cpu(), output[1]))
    return network, num_bins


def e2vid_queries(test: dict, interval: float, name: str = "main", changes: dict | None = None,
                  seconds: float | None = None) -> tuple:
    """E2VID images made with WP2's code (make_queries.run). Settings: wp2_configs.yaml + experiments/base.yaml (our
    final ones) + `changes`, e.g. {"windowing": {"window_size": 30000}} for the sweeps. A finished run is reused.
    Every setting gets the same warm start: WARM_START_S of events, instead of WP2's "drop the first 20 images"."""
    from vamr.wp2.experiment_configs import EXPERIMENTS_DIR, deep_merge
    from vamr.wp2.load_e2vid import DEFAULT_CONFIG, resolve_automatic_values
    from vamr.wp2 import make_queries

    seq = test["queries"]
    run_name = f"{seq}/{name}_every{interval:g}s" + (f"_first{seconds:g}s" if seconds else "")
    end = usable_span(seq)[1] - load_groundtruth(seq)["t"][0]
    cfg = yaml.safe_load(Path(DEFAULT_CONFIG).read_text())
    for part in (yaml.safe_load((EXPERIMENTS_DIR / "base.yaml").read_text()), changes or {}, {
        "run": {"name": run_name, "sequence": seq, "t_start": WARM_START_S, "t_end": float(min(end, seconds or end)),
                "overwrite": True},
        "paths": {"map": test["map"], "output_root": "outputs/final_run/e2vid"},
        "warmup": {"num_windows": 0, "pre_roll": WARM_START_S},
        "queries": {"mode": "fixed_interval", "interval": interval, "max_queries": None},
    }):
        cfg = deep_merge(cfg, part)
    folder = OUT / "e2vid" / run_name
    if not (folder / "e2vid_settings.txt").exists():  # written last, so it marks a complete run
        make_queries.load_e2vid_model = load_e2vid_on_gpu
        make_queries.run(resolve_automatic_values(cfg))
    table = pd.read_csv(folder / "query_times.csv")
    cameras = read_queries_with_intrinsics(folder / "queries_with_intrinsics.txt")
    return folder, list(table["name"]), table["t_end"].to_numpy(), cameras


def rgb_queries(test: dict, times: np.ndarray) -> tuple:
    """The RGB frame closest to each time, undistorted with WP1's undistort_dataset like the map images."""
    from vamr.wp1.undistortion import undistort_dataset

    seq, the_map = test["queries"], resolve_map(test["map"])
    idx, frame_t = nearest_rgb_frames(test, times)
    folder = OUT / "rgb" / seq
    (folder / "raw").mkdir(parents=True, exist_ok=True)
    for i in idx:  # links to the frames we need: undistort_dataset does every frame of a folder
        link = folder / "raw" / frame_name(i)
        if not link.is_symlink():
            link.symlink_to(DATA_ROOT / seq / "images" / link.name)
    undistort_dataset(folder / "raw", folder)
    if (folder / "map_camera.txt").read_text().strip() != the_map.camera_line():
        raise ValueError(f"the undistorted RGB camera is not the camera of map {the_map.name}")
    names = [f"undistorted/{frame_name(i)}" for i in idx]
    return folder, names, frame_t, {name: load_camera(the_map.map_camera) for name in names}


# ---------------------------------------------------------------------------------------------------------------------
# Localization: the team's steps (scripts/localize_e2vid.py), for any set of images
# ---------------------------------------------------------------------------------------------------------------------

def localize_images(queries: tuple, map_name: str, tag: str) -> tuple[dict, dict]:
    """SuperPoint + NetVLAD -> retrieval -> LightGlue -> PnP-RANSAC (vamr.pose). Finished features and matches are
    reused, so an interrupted run continues. Files: <image folder>/<tag>/.
    Returns localize_from_hloc_files' (poses, logs); the seconds per query of each step go to seconds.yaml."""
    from hloc import pairs_from_retrieval
    from vamr.wp1.baseline import extract_query_features, match_queries

    folder, names, _, cameras = queries
    the_map = resolve_map(map_name, need=LOCALIZATION_FILES)
    out = folder / tag
    out.mkdir(exist_ok=True)
    pairs, matches, seconds = out / "pairs.txt", out / "matches.h5", {}

    start = time.time()
    root = folder / "images" if (folder / "images").is_dir() else folder  # E2VID runs keep their images in images/
    local, global_ = extract_query_features(names, root, folder)
    seconds["features"], start = time.time() - start, time.time()
    pairs_from_retrieval.main(global_, pairs, TOP_K, query_list=names, db_prefix="map/", db_descriptors=the_map.global_feats)
    seconds["retrieval"], start = time.time() - start, time.time()
    match_queries(pairs, local, the_map.local_feats, matches)
    seconds["matching"], start = time.time() - start, time.time()
    poses, logs = localize_from_hloc_files(the_map.sfm_aligned, {n: cameras[n] for n in names}, pairs, local, matches,
                                           random_seed=SEED)
    seconds["pnp"] = time.time() - start
    if not (out / "seconds.yaml").exists():
        (out / "seconds.yaml").write_text(yaml.safe_dump({k: round(v / len(names), 4) for k, v in seconds.items()}))
    return poses, logs


def errors(queries: tuple, poses: dict, logs: dict, seq: str, camera: str) -> pd.DataFrame:
    """Position and rotation error of every query with the team's pose_errors. camera: the camera that took the
    queries, cam0 (RGB) or cam1 (events)."""
    base = {name: name.split("/")[-1] for name in poses}
    return pose_errors({base[n]: (p["R"], p["t"]) for n, p in poses.items() if p is not None},
                       {base[n]: t for n, t in zip(queries[1], queries[2])}, ground_truth(seq, camera),
                       {base[n]: log["num_inliers"] for n, log in logs.items()}, min_inliers=20)


def check(name: str, seconds: float = 4.0, interval: float = 0.5) -> None:
    """RGB and E2VID on the first seconds of a test: errors and times, to see that everything works together."""
    test = TESTS[name]
    e2vid = e2vid_queries(test, interval, name="check_gpu", seconds=seconds)
    for method, queries, camera in (("E2VID", e2vid, "cam1"), ("RGB", rgb_queries(test, e2vid[2]), "cam0")):
        poses, logs = localize_images(queries, test["map"], f"check_{name}")
        table = errors(queries, poses, logs, test["queries"], camera)
        table["pos_err_cm"] = 100 * table["pos_err_m"]
        print(f"\n=== {method}, test {name}, map {test['map']}, ground truth of {camera}")
        print(table[["name", "num_inliers", "success", "pos_err_cm", "rot_err_deg"]].round(2).to_string(index=False))
        print("seconds per query:", (queries[0] / f"check_{name}" / "seconds.yaml").read_text().replace("\n", "  "))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", action="store_true", help="show the tests and their queries, and stop")
    parser.add_argument("--only", nargs="+", choices=list(TESTS), metavar="TEST", help="only these tests")
    parser.add_argument("--interval", type=float, default=INTERVAL_S, help="seconds between queries (default: %(default)s)")
    parser.add_argument("--check", action="store_true", help="a few queries of one test (--only, default light), and stop")
    args = parser.parse_args()
    if args.plan:
        print_plan(args.only or list(TESTS), args.interval)
    elif args.check:
        check((args.only or ["light"])[0])
    else:
        parser.error("only --plan and --check exist so far (pieces 1-2)")


if __name__ == "__main__":
    main()
