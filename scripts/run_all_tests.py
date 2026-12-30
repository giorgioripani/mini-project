"""Every test of the report's Experiments section in one run: RGB baseline, WP2 (E2VID) and WP3 (EI-Nexus) with the
same settings and the same query times.

    python scripts/run_all_tests.py --plan                    # what would run: tests, query times, RGB frames
    python scripts/run_all_tests.py --plan --interval 0.2     # the same with one query every 0.2 s
    python scripts/run_all_tests.py --plan --only light dark  # some tests
    python scripts/run_all_tests.py --quick                   # every step on a few queries: test this first
    caffeinate -i python scripts/run_all_tests.py             # the full run; start it again to continue where it stopped

The run is a list of jobs (jobs()), the most important first. Each writes one table to outputs/final_run/tables/ (one
row per query); a job that fails is reported and the next one starts; jobs with a table are skipped. At the end all
tables are joined in outputs/final_run/all_queries.csv. --quick does the same in outputs/final_run_quick/.
"""
import argparse
import contextlib
import csv
import functools
import os
import shutil
import time
import traceback
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # macOS: torch and pycolmap both bring OpenMP

import torch  # before pycolmap (macOS)
import cv2
import h5py
import numpy as np
import pandas as pd
import yaml

from vamr.eds_io import DATA_ROOT, REPO_ROOT, frame_name, load_events, load_frame_times, load_groundtruth
from vamr.evaluation import ground_truth, load_hloc_num_inliers, pose_errors, read_results, rotation_error_deg
from vamr.maps import LOCALIZATION_FILES, resolve_map
from vamr.pose import (camera_center, load_camera, localize_from_hloc_files, read_queries_with_intrinsics,
                       rotmat_to_qvec)

OUT = REPO_ROOT / "outputs" / "final_run"  # --quick: outputs/final_run_quick
TOP_K = 10  # map frames matched per query, as in the team's pipeline
SEED = 0    # RANSAC seed, everywhere

# ---------------------------------------------------------------------------------------------------------------------
# The tests. name -> map (folder in outputs/wp1/), query recording (folder in data/EDS/)
# as_far_as: control test. The same queries as another test, but the map frames close to each query are hidden, so that
#            well-lit queries are as far from the map as the dark / HDR ones, which come from another recording.
# ---------------------------------------------------------------------------------------------------------------------
TESTS = {
    "light":         {"map": "01_peanuts_light", "queries": "01_peanuts_light"},
    "dark":          {"map": "01_peanuts_light", "queries": "00_peanuts_dark"},
    "running":       {"map": "08_peanuts_running", "queries": "08_peanuts_running"},
    "ziggy":         {"map": "06_ziggy_and_fuzz", "queries": "06_ziggy_and_fuzz"},
    "ziggy_hdr":     {"map": "06_ziggy_and_fuzz", "queries": "07_ziggy_and_fuzz_hdr"},
    "light_control": {"map": "01_peanuts_light", "queries": "01_peanuts_light", "as_far_as": "dark"},
    "ziggy_control": {"map": "06_ziggy_and_fuzz", "queries": "06_ziggy_and_fuzz", "as_far_as": "ziggy_hdr"},
    # the dark queries again, in the map built from E2VID images of the light recording instead of RGB images
    "dark_event_map": {"map": "01_peanuts_light_N107520", "queries": "00_peanuts_dark"},
}

MAIN = ["light", "dark", "running", "ziggy", "ziggy_hdr"]
CONTROLS = ["light_control", "ziggy_control"]

# E2VID sweeps on light and dark: one setting changed at a time (the final settings are the main run)
SWEEPS = {
    **{f"events_{n}": {"windowing": {"window_size": n}} for n in (30000, 60000, 200000)},
    **{f"duration_{ms}ms": {"windowing": {"mode": "fixed_duration", "window_duration": ms / 1000}} for ms in (5, 20, 50)},
    **{f"bilateral_{sigma:g}": {"e2vid": {"bilateral_filter_sigma": sigma}} for sigma in (0.0, 0.5, 2.0)},
}

INTERVAL_S = 0.1     # one query every 0.1 s, in every test and for every method
WARM_START_S = 1.0   # the first second of each recording only fills E2VID's memory, no queries (Method, WP2)
MAX_GT_GAP_S = 0.05  # no query where neighbouring ground-truth poses are further apart (they come every ~7 ms)

SEQUENCE_FILES = ("events.h5", "images_timestamps.txt", "stamped_groundtruth.txt")
MAP_NEEDS = (*LOCALIZATION_FILES, "map_frames", "images")


def check_inputs(names: list[str]) -> None:
    tests = [TESTS[name] for name in names]
    tests += [TESTS[test["as_far_as"]] for test in tests if "as_far_as" in test]
    missing = []
    for seq in sorted({test["queries"] for test in tests}):
        files = [name for name in SEQUENCE_FILES if not (DATA_ROOT / seq / name).is_file()]
        if not any((DATA_ROOT / seq / "images").glob("frame_*.png")):
            files.append("images/")
        if files:
            missing.append(f"sequence {seq} (data/EDS/{seq}/): no {', '.join(files)}")
    for name in sorted({test["map"] for test in tests}):
        try:
            resolve_map(name, need=MAP_NEEDS)
        except FileNotFoundError as error:
            missing.append(str(error).split(" Maps available")[0])
    if missing:
        raise SystemExit("Missing sequences or maps:\n" + "".join(f"  - {line}\n" for line in missing)
                         + "Download the sequences with section 2 of main_notebook.ipynb and build the maps with "
                         "sections 3 and 3b.\nTo run only some tests, use --only, for example: --only light dark")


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


def e2vid_queries(test: dict, interval: float, seconds: float | None = None, name: str = "main",
                  changes: dict | None = None) -> tuple:
    """E2VID images made with WP2's code (make_queries.run). Settings: wp2_configs.yaml + experiments/base.yaml (our
    final ones) + `changes`, e.g. {"windowing": {"window_size": 30000}} for the sweeps. A finished run is reused.
    Every setting gets the same warm start: WARM_START_S of events, instead of WP2's "drop the first 20 images"."""
    from vamr.wp2.experiment_configs import EXPERIMENTS_DIR, deep_merge
    from vamr.wp2.load_e2vid import DEFAULT_CONFIG, resolve_automatic_values
    from vamr.wp2 import make_queries

    seq = test["queries"]
    run_name = f"{seq}/{name}"
    end = usable_span(seq)[1] - load_groundtruth(seq)["t"][0]
    cfg = yaml.safe_load(Path(DEFAULT_CONFIG).read_text())
    for part in (yaml.safe_load((EXPERIMENTS_DIR / "base.yaml").read_text()), changes or {}, {
        "run": {"name": run_name, "sequence": seq, "t_start": WARM_START_S, "t_end": float(min(end, seconds or end)),
                "overwrite": True},
        "paths": {"map": test["map"], "output_root": str((OUT / "e2vid").relative_to(REPO_ROOT))},
        "warmup": {"num_windows": 0, "pre_roll": WARM_START_S},
        "queries": {"mode": "fixed_interval", "interval": interval, "max_queries": None},
    }):
        cfg = deep_merge(cfg, part)
    folder = OUT / "e2vid" / run_name
    if not (folder / "e2vid_settings.txt").exists():  # written last, so it marks a complete run
        make_queries.load_e2vid_model = load_e2vid_on_gpu
        stats = make_queries.run(resolve_automatic_values(cfg))[2]
        record_time(run_name, "e2vid images, per window", stats["n_windows"], stats["s_per_window"])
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
    for i in idx:  # copies of the frames we need: undistort_dataset does every frame of a folder
        copy = folder / "raw" / frame_name(i)
        if not copy.exists():
            unfinished = copy.with_suffix(".part")
            shutil.copyfile(DATA_ROOT / seq / "images" / copy.name, unfinished)
            unfinished.replace(copy)
    undistort_dataset(folder / "raw", folder)
    if not the_map.e2vid and (folder / "map_camera.txt").read_text().strip() != the_map.camera_line():
        raise ValueError(f"the undistorted RGB camera is not the camera of map {the_map.name}")
    names = [f"undistorted/{frame_name(i)}" for i in idx]
    return folder, names, frame_t, {name: load_camera(folder / "map_camera.txt") for name in names}


# ---------------------------------------------------------------------------------------------------------------------
# Localization: the team's steps (scripts/localize_e2vid.py), for any set of images
# ---------------------------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def map_views(map_name: str) -> tuple:
    """(names, camera centres, viewing directions, COLMAP model) of the registered map frames."""
    from wp3_diagnostics import map_views as views
    return views(map_name)


def view_distance(test: dict, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How far every query (row) is from every map frame (column): Panos's score (10 cm or 10 deg = 1), metres, degrees."""
    from wp3_diagnostics import view_scores

    _, centres, axes, _ = map_views(test["map"])
    gt = ground_truth(test["queries"], "cam0")
    rows = [view_scores(centres, axes, *gt(t)) for t in times]
    return tuple(np.array([row[k] for row in rows]) for k in range(3))


def hidden_frames(test: dict, times: np.ndarray) -> np.ndarray:
    """(query, map frame) True = hidden. Control tests: every query gets the distance to the map of a random query of the
    as_far_as test, and all map frames closer than that are hidden. The same for all methods (fixed seed)."""
    score = view_distance(test, times)[0]
    if "as_far_as" not in test:
        return np.zeros(score.shape, dtype=bool)
    other = TESTS[test["as_far_as"]]
    distances = view_distance(other, plan(other, INTERVAL_S)["t"])[0].min(axis=1)
    return score < np.random.default_rng(SEED).choice(distances, len(times))[:, None]


def localize_images(queries: tuple, test: dict, hidden: np.ndarray, tag: str) -> pd.DataFrame:
    """SuperPoint + NetVLAD -> retrieval -> LightGlue -> PnP-RANSAC (vamr.pose). Finished features and matches are
    reused, so an interrupted run continues. Files: <image folder>/<tag>/. One row per query: pose, inliers, matches,
    2D-3D pairs (saved in pairs.npz), chosen map frames; seconds per query and step in timing.csv."""
    from hloc import extract_features, pairs_from_retrieval
    from hloc.utils.io import get_keypoints, get_matches
    from hloc.utils.parsers import parse_retrieval
    from vamr.wp1.baseline import GLOBAL_CONF, LOCAL_CONF, match_queries

    folder, names, _, cameras = queries
    the_map = resolve_map(test["map"], need=LOCALIZATION_FILES)
    map_names = map_views(test["map"])[0]
    out = folder / tag
    out.mkdir(exist_ok=True)
    root = folder / "images" if (folder / "images").is_dir() else folder  # E2VID runs keep their images in images/
    local, global_ = folder / f"{LOCAL_CONF['output']}.h5", folder / f"{GLOBAL_CONF['output']}.h5"
    all_pairs, pairs, matches = out / "pairs_ranked.txt", out / "pairs.txt", out / "matches.h5"

    with timed(tag, "superpoint", len(names)):
        extract_features.main(LOCAL_CONF, root, image_list=names, feature_path=local)
    with timed(tag, "netvlad", len(names)):
        extract_features.main(GLOBAL_CONF, root, image_list=names, feature_path=global_)
    with timed(tag, "retrieval", len(names)):  # registered map frames only: the others have no 3D points
        pairs_from_retrieval.main(global_, all_pairs, len(map_names) if hidden.any() else TOP_K, query_list=names,
                                  db_list=map_names, db_descriptors=the_map.global_feats)
        ranked = parse_retrieval(all_pairs)
        index = {f: j for j, f in enumerate(map_names)}
        frames = {n: [f for f in ranked[n] if not hide[index[f]]][:TOP_K] for n, hide in zip(names, hidden)}
        pairs.write_text("".join(f"{n} {f}\n" for n in names for f in frames[n]))
    with timed(tag, "matching", len(names)):
        match_queries(pairs, local, the_map.local_feats, matches)
    with timed(tag, "pnp", len(names)):
        poses, logs = localize_from_hloc_files(the_map.sfm_aligned, {n: cameras[n] for n in names}, pairs, local, matches,
                                               random_seed=SEED)
    model, rows, arrays = map_views(test["map"])[3], [], {}
    for n in names:
        ids = logs[n]["point3D_ids"]
        uv = get_keypoints(local, n).astype(np.float64)[logs[n]["query_idx"]] + 0.5
        xyz = np.array([model.points3D[i].xyz for i in ids]).reshape(-1, 3)
        base = n.split("/")[-1]
        arrays |= {f"{base}/uv": uv, f"{base}/xyz": xyz}
        rows.append({"name": base, "pose": poses[n], "num_inliers": logs[n]["num_inliers"], "num_pairs_2d3d": len(ids),
                     "num_matches": sum(len(get_matches(matches, n, f)[0]) for f in frames[n]),
                     "map_frames": " ".join(frames[n])})
    np.savez_compressed(out / "pairs.npz", **arrays)
    return pd.DataFrame(rows).assign(chosen_by="netvlad", uv=[arrays[f"{r['name']}/uv"] for r in rows],
                                     xyz=[arrays[f"{r['name']}/xyz"] for r in rows], camera=[cameras[n] for n in names])


def localize_with_prior(queries: tuple, test: dict, tag: str, netvlad_tag: str) -> pd.DataFrame:
    """The E2VID images again, with the map frames chosen from the previous pose (wp4) instead of NetVLAD, which is only
    used for the first query and after a failure (its frames come from the job netvlad_tag)."""
    from vamr.wp4.pose_prior_retrieval import localize_with_pose_prior

    folder, names, _, _ = queries
    (folder / f"pairs-loc-netvlad{TOP_K}.txt").write_text((folder / netvlad_tag / "pairs.txt").read_text())
    with timed(tag, "matching+pnp", len(names)):
        localize_with_pose_prior(folder, resolve_map(test["map"]).folder, folder / tag, k=TOP_K, seed=SEED)
    results, inliers = folder / tag / "results.txt", load_hloc_num_inliers(folder / tag / "results.txt_logs.pkl")
    poses = {n: {"R": R, "t": t} for n, (R, t) in read_results(results).items()}
    chosen = pd.read_csv(folder / tag / "per_query_retrieval.csv").set_index("query")["source"]
    return pd.DataFrame([{"name": n.split("/")[-1], "pose": poses.get(n.split("/")[-1]), "chosen_by": chosen[n],
                          "num_inliers": inliers[n.split("/")[-1]]} for n in names])


def localize_events(queries: tuple, test: dict, hidden: np.ndarray, tag: str, window_ms: int) -> pd.DataFrame:
    """EI-Nexus on windows that end at the same times as the E2VID images: Panos's run_on_query_times (resumable). Its
    localize_query is wrapped, as in scripts/wp3_diagnostics.py, to hide map frames and to keep the 2D-3D pairs."""
    from vamr.wp3 import pipeline
    from vamr.wp3.load_einexus import read_config

    folder, names, times, _ = queries
    out = OUT / "einexus" / tag
    (out / "pairs").mkdir(parents=True, exist_ok=True)
    cfg = read_config()
    cfg["paths"]["map"] = test["map"]
    map_names, original = map_views(test["map"])[0], pipeline.localize_query

    def localize_query(ctx, t_offset, *args):
        k = int(np.argmin(np.abs(times - ctx["t0_gt"] - t_offset)))
        all_names, all_times = ctx["map_names"], ctx["map_times"]
        if all_names != map_names:
            raise ValueError("EI-Nexus and map_views list the map frames differently")
        ctx["map_names"] = [n for n, hide in zip(all_names, hidden[k]) if not hide]
        ctx["map_times"] = all_times[~hidden[k]]
        try:
            result = original(ctx, t_offset, *args)
        except Exception:  # one bad query (e.g. almost no events) must not stop the night: it counts as failed
            traceback.print_exc()
            result = {"pose": None, "ranked": [], "pairs": {"uv": np.zeros((0, 2)), "xyz": np.zeros((0, 3))},
                      "row": {"num_inliers": 0, "pairs_2d3d": 0, "matches_topk": 0}}
        finally:
            ctx["map_names"], ctx["map_times"] = all_names, all_times
        result["row"]["map_frames"] = " ".join(result["ranked"])
        np.savez_compressed(out / "pairs" / Path(names[k]).stem, uv=result["pairs"]["uv"], xyz=result["pairs"]["xyz"])
        return result

    results = out / f"results_{window_ms}ms.txt"
    if not (out / f"diagnostics_{window_ms}ms.csv").exists():
        pipeline.localize_query = localize_query
        try:
            pipeline.run_on_query_times(cfg, folder / "query_times.csv", (window_ms / 1000,), out, TOP_K,
                                        test["queries"], seed=SEED)
        finally:
            pipeline.localize_query = original
    rows = pd.read_csv(out / f"diagnostics_{window_ms}ms.csv")
    record_time(tag, "all steps", len(rows), rows["runtime_s"].mean())
    inliers = load_hloc_num_inliers(f"{results}_logs.pkl")
    poses = {n: {"R": R, "t": t} for n, (R, t) in read_results(results).items()}
    rows["name"] = [n.split("/")[-1] for n in rows["name"]]
    saved = [np.load(out / "pairs" / f"{Path(n).stem}.npz") for n in rows["name"]]
    return pd.DataFrame({"name": rows["name"], "pose": [poses.get(n) for n in rows["name"]],
                         "num_inliers": [inliers[n] for n in rows["name"]], "num_matches": rows["matches_topk"],
                         "num_pairs_2d3d": rows["pairs_2d3d"], "map_frames": rows["map_frames"], "chosen_by": "inliers",
                         "window_events": rows["n_events"], "window_s": window_ms / 1000, "seconds": rows["runtime_s"],
                         "uv": [f["uv"] for f in saved], "xyz": [f["xyz"] for f in saved],
                         "camera": [pipeline.cam1_camera()] * len(rows)})


# ---------------------------------------------------------------------------------------------------------------------
# Tables: one row per query, with everything the plots need
# ---------------------------------------------------------------------------------------------------------------------

def record_time(tag: str, step: str, queries: int, seconds_per_query: float) -> None:
    """One line of timing.csv."""
    path, new = OUT / "timing.csv", not (OUT / "timing.csv").exists()
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["job", "step", "queries", "seconds_per_query"])
        writer.writerow([tag, step, queries, round(seconds_per_query, 4)])


@contextlib.contextmanager
def timed(tag: str, step: str, queries: int):
    """Adds the time of a step to timing.csv. Finished work is skipped, so the times of a job that was interrupted and
    continued are too short: use the times of jobs that ran in one go."""
    start = time.time()
    yield
    record_time(tag, step, queries, (time.time() - start) / queries)


@functools.lru_cache(maxsize=None)
def conditions(map_name: str, seq: str, times: tuple) -> pd.DataFrame:
    """What the camera experienced at every query time, from the dataset alone: speed, image motion, light, events,
    missing data. The same for all methods."""
    test, times, dt = {"map": map_name, "queries": seq}, np.array(times), 0.01
    gt, t_gt = ground_truth(seq, "cam0"), load_groundtruth(seq)["t"]
    names, _, _, model = map_views(test["map"])
    camera = load_camera(resolve_map(test["map"]).map_camera)
    nearest = view_distance(test, times)[0].argmin(axis=1)
    frames, _ = nearest_rgb_frames(test, times)
    rows = []
    for t, j, i in zip(times, nearest, frames):
        (R0, c0), (R, c), (R1, c1) = (gt(np.clip(x, t_gt[0], t_gt[-1])) for x in (t - dt, t, t + dt))
        # image motion: the 3D points of the nearest map frame, seen just before and just after the query
        xyz = np.array([model.points3D[p.point3D_id].xyz for p in model.find_image_with_name(names[j]).points2D
                        if p.has_point3D()])
        depth = ((xyz - c) @ R)[:, 2]
        xyz, depth = xyz[depth > 0.1], depth[depth > 0.1]
        uv = [camera.img_from_cam((xyz - cc) @ RR) for RR, cc in ((R0, c0), (R, c), (R1, c1))]
        seen = ((uv[1] >= 0) & (uv[1] < [camera.width, camera.height])).all(axis=1)
        motion = np.linalg.norm(uv[2] - uv[0], axis=1)[seen] / (2 * dt)
        gray = cv2.imread(str(DATA_ROOT / seq / "images" / frame_name(i)), cv2.IMREAD_GRAYSCALE)
        ev = load_events(seq, t - 0.05, t)["t"]
        rows.append({
            "linear_speed_m_s": np.linalg.norm(c1 - c0) / (2 * dt),
            "angular_speed_deg_s": rotation_error_deg(R0, R1) / (2 * dt),
            "image_motion_px_s": np.median(motion) if seen.any() else np.nan,
            "scene_depth_m": np.median(depth[seen]) if seen.any() else np.nan,
            "brightness": gray.mean(), "contrast": gray.std(), "sharpness": cv2.Laplacian(gray, cv2.CV_64F).var(),
            "dark_pixels": (gray < 20).mean(), "saturated_pixels": (gray >= 250).mean(),
            "events_last_50ms": len(ev), "event_rate_per_s": len(ev) / 0.05,
            "longest_event_silence_ms": 1000 * np.diff(np.concatenate([[t - 0.05], ev, [t]])).max(),
        })
    table = pd.DataFrame(rows)
    # Only 01_peanuts_light has silences above 10 ms (4, up to 234 ms): lost data, not a still camera
    return table.assign(missing_events=table["longest_event_silence_ms"] > 10, missing_gt=in_gt_gap(times, t_gt))


def write_table(tag: str, test_name: str, method: str, setting: str, queries: tuple, gt_camera: str,
                event_times: np.ndarray, hidden: np.ndarray, found: pd.DataFrame) -> None:
    """Poses are world to camera (qw..qz) with the camera centre in the world (x, y, z).
    Joins poses, errors (the team's pose_errors), match precision, distance to the map and conditions -> tables/.
    conditions are taken at event_times for every method, so that all methods leave out the same queries.
    seconds: per query for EI-Nexus; for the others the average of the job's steps in timing.csv (features already
    computed by an earlier job are not counted again, so compare the times of the main jobs only)."""
    from vamr.wp3.pipeline import PRECISION_PX, reprojection_error_gt

    test, times = TESTS[test_name], queries[2]
    gt = ground_truth(test["queries"], gt_camera)
    poses = {name: pose for name, pose in zip(found["name"], found["pose"]) if pose is not None}
    errors = pose_errors({n: (p["R"], p["t"]) for n, p in poses.items()}, dict(zip(found["name"], times)), gt,
                         dict(zip(found["name"], found["num_inliers"])), min_inliers=20).set_index("name")
    _, metres, degrees = view_distance(test, times)
    score = np.where(hidden, np.inf, metres / 0.10 + degrees / 10)
    index = {n: j for j, n in enumerate(map_views(test["map"])[0])}
    rows = []
    for k, row in enumerate(found.to_dict("records")):
        R, c = gt(times[k])
        j = score[k].argmin()
        out = {"map_distance_m": metres[k, j], "map_angle_deg": degrees[k, j], "hidden_map_frames": int(hidden[k].sum())}
        out |= dict(zip(("gt_x", "gt_y", "gt_z", "gt_qw", "gt_qx", "gt_qy", "gt_qz"), [*c, *rotmat_to_qvec(R.T)]))
        if row["pose"] is not None:
            centre = camera_center(row["pose"]["R"], row["pose"]["t"])
            out |= dict(zip(("x", "y", "z", "qw", "qx", "qy", "qz"), [*centre, *rotmat_to_qvec(row["pose"]["R"])]))
        if isinstance(row.get("map_frames"), str) and row["map_frames"]:
            chosen = [index[f] for f in row["map_frames"].split()]
            best = chosen[score[k][chosen].argmin()]
            out |= {"nearest_frame_chosen": j in chosen, "best_chosen_distance_m": metres[k, best],
                    "best_chosen_angle_deg": degrees[k, best]}
        if isinstance(row.get("uv"), np.ndarray) and len(row["uv"]):
            error = reprojection_error_gt(row["xyz"], row["uv"], R.T, -R.T @ c, row["camera"])
            out |= {f"precision_{px:g}px": np.mean(error < px) for px in PRECISION_PX}
        rows.append(out)
    if "seconds" not in found:
        steps = pd.read_csv(OUT / "timing.csv").query("job == @tag").drop_duplicates("step", keep="last")
        found = found.assign(seconds=steps["seconds_per_query"].sum())
    info = {"test": test_name, "map": test["map"], "recording": test["queries"], "method": method, "setting": setting}
    table = pd.concat([
        pd.DataFrame(info | {"query": range(len(found))}),
        found.drop(columns=["pose", "uv", "xyz", "camera"], errors="ignore"),
        pd.DataFrame({"t": times, "t_since_start": times - load_groundtruth(test["queries"])["t"][0]}),
        errors.loc[found["name"], ["success", "pos_err_m", "rot_err_deg"]].reset_index(drop=True),
        pd.DataFrame(rows), conditions(test["map"], test["queries"], tuple(event_times))], axis=1)
    path = OUT / "tables" / f"{tag}.csv"
    table.to_csv(path.with_suffix(".part"), index=False)
    path.with_suffix(".part").replace(path)  # the table appears only when it is complete


# ---------------------------------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------------------------------

def jobs(only: list[str] | None = None) -> list[tuple[str, str, str]]:
    """(test, method, setting) in the order they run: what the report needs most comes first."""
    todo = [(test, method, "main") for test in MAIN for method in ("RGB", "E2VID")]
    todo += [(test, "EI-Nexus", "50ms") for test in MAIN]
    todo += [(test, *job) for test in CONTROLS for job in (("RGB", "main"), ("E2VID", "main"), ("EI-Nexus", "50ms"))]
    todo += [(test, "E2VID", setting) for test in ("light", "dark") for setting in SWEEPS]
    todo += [(test, "E2VID+prior", "main") for test in MAIN]
    todo += [(test, "EI-Nexus", window) for window in ("20ms", "5ms") for test in MAIN]
    todo += [("dark_event_map", *job) for job in (("RGB", "main"), ("E2VID", "main"), ("EI-Nexus", "50ms"))]
    todo += [(test, "E2VID", f"duration_{ms}ms") for test in ("ziggy_hdr", "running") for ms in (5, 20, 50)]
    todo += [(test, "EI-Nexus", "100ms") for test in ("dark", "ziggy_hdr")]
    return [job for job in todo if not only or job[0] in only]


def job_tag(test_name: str, method: str, setting: str) -> str:
    return f"{test_name}_{method}_{setting}".lower()


def run_job(test_name: str, method: str, setting: str, interval: float, seconds: float | None) -> None:
    """One job: queries -> localization -> table."""
    test, tag = TESTS[test_name], job_tag(test_name, method, setting)
    e2vid = e2vid_queries(test, interval, seconds, setting if setting in SWEEPS else "main", SWEEPS.get(setting))
    hidden = hidden_frames(test, e2vid[2])
    queries, gt_camera = (rgb_queries(test, e2vid[2]), "cam0") if method == "RGB" else (e2vid, "cam1")
    if method == "EI-Nexus":
        found = localize_events(e2vid, test, hidden, tag, int(setting.removesuffix("ms")))
    elif method == "E2VID+prior":
        found = localize_with_prior(e2vid, test, tag, job_tag(test_name, "E2VID", "main"))
    else:
        found = localize_images(queries, test, hidden, tag)
    if method.startswith("E2VID"):
        windows = pd.read_csv(e2vid[0] / "query_times.csv")
        found = found.assign(window_events=windows["n_events"], window_s=windows["t_end"] - windows["t_start"])
    write_table(tag, test_name, method, setting, queries, gt_camera, e2vid[2], hidden, found)


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """Per test, method and setting: medians (a failed query counts as an infinite error) and recall in percent.
    Queries with missing events or ground truth are left out, for every method."""
    table = table[~table["missing_events"] & ~table["missing_gt"]]
    ok = table["success"].astype(bool)
    table = table.assign(median_cm=(100 * table["pos_err_m"]).where(ok, np.inf),
                         median_deg=table["rot_err_deg"].where(ok, np.inf))
    recalls = {f"recall_{cm}cm_{deg}deg": (cm, deg) for cm, deg in ((5, 2), (10, 5), (25, 10))}
    for name, (cm, deg) in recalls.items():
        table[name] = 100.0 * ((table["median_cm"] <= cm) & (table["median_deg"] <= deg))
    groups = table.groupby(["test", "method", "setting"], sort=False)
    return pd.concat([groups.size().rename("queries"), groups[["median_cm", "median_deg"]].median(),
                      groups[list(recalls)].mean()], axis=1).round(2)


def run_all(interval: float, seconds: float | None, only: list[str] | None) -> None:
    """Every job without a table yet, then all tables joined, the summary and the list of failed jobs."""
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    settings, path = {"interval": interval, "seconds": seconds, "top_k": TOP_K, "seed": SEED}, OUT / "settings.yaml"
    if path.exists() and yaml.safe_load(path.read_text()) != settings:
        raise SystemExit(f"{OUT} was made with other settings ({path.read_text().split()}): move or delete it first")
    path.write_text(yaml.safe_dump(settings))
    # hloc reads its files in helper processes, and starting them takes ~45 s per job on macOS. Reading in the main
    # process is faster here; the results do not change.
    loader = torch.utils.data.DataLoader
    start_loader = loader.__init__
    loader.__init__ = lambda self, *args, **kwargs: start_loader(self, *args, **{**kwargs, "num_workers": 0})
    todo, failed = jobs(only), []
    for number, job in enumerate(todo, 1):
        tag = job_tag(*job)
        if (OUT / "tables" / f"{tag}.csv").exists():
            continue
        print(f"\n##### [{number}/{len(todo)}] {tag}, started {time.strftime('%a %H:%M:%S')}", flush=True)
        start = time.time()
        try:
            run_job(*job, interval, seconds)
            print(f"##### {tag} done in {(time.time() - start) / 60:.1f} min", flush=True)
        except (Exception, SystemExit):  # Ctrl+C still stops the run
            traceback.print_exc()
            failed.append(tag)
    tables = [path for job in jobs() if (path := OUT / "tables" / f"{job_tag(*job)}.csv").exists()]
    if not tables:
        raise SystemExit("every job failed: see the errors above")
    table = pd.concat([pd.read_csv(path) for path in tables], ignore_index=True)
    table.to_csv(OUT / "all_queries.csv", index=False)
    summary(table).to_csv(OUT / "summary.csv")
    print(f"\n{summary(table).to_string()}\n\n{len(table)} rows, {table.shape[1]} columns -> {OUT / 'all_queries.csv'}")
    empty = [c for c in table if table[c].isna().all()]
    print(f"empty columns: {empty or 'none'}\nfailed jobs: {failed or 'none'}")


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", action="store_true", help="show the tests and their queries, and stop")
    parser.add_argument("--quick", action="store_true", help="every job on the first 3 s of each recording")
    parser.add_argument("--only", nargs="+", choices=list(TESTS), metavar="TEST", help="only these tests")
    parser.add_argument("--interval", type=float, default=INTERVAL_S, help="seconds between queries (default: %(default)s)")
    args = parser.parse_args()
    check_inputs(args.only or list(TESTS))
    if args.plan:
        print_plan(args.only or list(TESTS), args.interval)
    elif args.quick:
        OUT = REPO_ROOT / "outputs" / "final_run_quick"
        run_all(0.4, 3.0, args.only)
    else:
        run_all(args.interval, None, args.only)


if __name__ == "__main__":
    main()
