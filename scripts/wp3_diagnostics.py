"""WP3 diagnostics behind WP3_notebook.ipynb, step 4 (why WP3 failed in the dark / under HDR). Each subcommand writes
to outputs/wp3/diagnostics/ (git-ignored), which the notebook reads:

    python scripts/wp3_diagnostics.py nearest-view       # U2: distance from each query to its nearest map view
    python scripts/wp3_diagnostics.py oracle             # U3: pose from the frames with the most CORRECT matches
    python scripts/wp3_diagnostics.py hide-near-views --cut 4 --rank-by matches   # U1: light queries, near views hidden
    python scripts/wp3_diagnostics.py cross-map --name D1a_light_events_in_running_map --map 08_peanuts_running \\
        --seq 01_peanuts_light --query-times outputs/wp2/runs/full_0-25s_30000_norectification/query_times.csv
    python scripts/wp3_diagnostics.py frame-offset --map-a 01_peanuts_light --map-b 08_peanuts_running   # U1

nearest-view and oracle read the results of the five tests (scripts/run_wp3_experiments.py, with and without
--rank-by matches). All WP3 runs use 50 ms windows and the settings of src/vamr/wp3/wp3_configs.yaml unless an option
says otherwise. The "nearest map view" score of a query is distance / 10 cm + angle between optical axes / 10 deg to
the map frame that minimizes it (1 = 10 cm or 10 deg away).
"""
import argparse
import os
import sys
from pathlib import Path

import torch  # noqa: F401  before pycolmap (macOS)
import numpy as np
import pandas as pd
import pycolmap
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from vamr.eds_io import load_groundtruth
from vamr.evaluation import ground_truth, rotation_error_deg
from vamr.maps import resolve_map
from vamr.pose import camera_center, estimate_pose, lift_matches_to_3d
from vamr.wp3 import pipeline
from vamr.wp3.compare import COMPARE_DIR
from vamr.wp3.experiments import RUNS_DIR, read_experiments
from vamr.wp3.load_einexus import REPO_ROOT, read_config

DIAG = REPO_ROOT / "outputs/wp3/diagnostics"
WINDOW_S = 0.05
OLD = "mnn_top10_matches"  # the match-count ranking's variant folder (step 3)


def short(test_name: str) -> str:
    return test_name.split("_")[0]  # "T2_dark" -> "T2"


def tests() -> list[dict]:
    """The tests of wp3_experiments.yaml, each with the sequence of its WP2 run."""
    return [{**t, "sequence": pipeline.wp2_run_sequence(RUNS_DIR / t["wp2_run"] / "query_times.csv")}
            for t in read_experiments()["tests"]]


def ok(e: pd.DataFrame, pos=0.05, rot=2.0) -> pd.Series:
    return e.success.fillna(False).astype(bool) & (e.pos_err_m < pos) & (e.rot_err_deg < rot)


def map_views(map_name: str) -> tuple[list[str], np.ndarray, np.ndarray, pycolmap.Reconstruction]:
    """Names, camera centres and optical axes (world) of the registered map frames."""
    model = pycolmap.Reconstruction(str(resolve_map(map_name).sfm_aligned))
    images = sorted(model.images.values(), key=lambda im: im.name)
    pose = lambda im: im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
    return ([im.name for im in images], np.array([im.projection_center() for im in images]),
            np.array([pose(im).rotation.matrix()[2] for im in images]), model)


def view_scores(centres, axes, R_wc, c) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dpos = np.linalg.norm(centres - c, axis=1)
    dang = np.degrees(np.arccos(np.clip(axes @ R_wc[:, 2], -1, 1)))
    return dpos / 0.10 + dang / 10, dpos, dang


# ---------------------------------------------------------------------------------------------------------------------

def nearest_view(args) -> None:
    rows = []
    for t in tests():
        folder = COMPARE_DIR / t["map"] / t["wp2_run"]
        files = {"wp2": folder / "wp2_per_query.csv", "wp3": folder / OLD / "wp3_mnn_50ms_per_query.csv",
                 "wp3_inliers": folder / "wp3_mnn_50ms_per_query.csv"}
        if not all(f.exists() for f in files.values()):
            print(f"{t['name']}: comparison files missing in {folder}, skipped"); continue
        e = {k: pd.read_csv(f).set_index("name") for k, f in files.items()}
        _, centres, axes, _ = map_views(t["map"])
        gt = ground_truth(t["sequence"], "cam1")
        for name in e["wp3_inliers"].index:
            try:
                R_wc, c = gt(e["wp3_inliers"].t[name])
            except ValueError:
                continue
            s, dpos, dang = view_scores(centres, axes, R_wc, c)
            j = int(np.argmin(s))
            rows.append({"test": short(t["name"]), "name": name, "dpos": dpos[j], "dang": dang[j],
                         **{k: bool(ok(v.loc[[name]]).iloc[0]) for k, v in e.items()}, "score": s[j]})
    d = pd.DataFrame(rows)
    d["nearest map view"] = pd.cut(d.score, [0, 0.5, 1, 2, 4, 8, 100], labels=["<0.5", "0.5-1", "1-2", "2-4", "4-8", ">8"])
    out = Path(args.out or DIAG) / "nearest_map_view.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)
    print(d.groupby("test")[["dpos", "dang"]].median().assign(dpos=lambda x: 100 * x.dpos).round(1).to_string())
    print("->", out)


def oracle(args) -> None:
    """For some failed and some good queries (50 ms, match-count ranking): how many correct matches (within 12 px
    under the GT pose) the top 10 frames hold, and the pose from the 10 frames with the most correct matches."""
    rows = []
    for t in [t for t in tests() if short(t["name"]) in args.tests]:
        d = pd.read_csv(REPO_ROOT / "outputs/wp3" / t["map"] / "same_queries_as" / t["wp2_run"] / OLD / "diagnostics_50ms.csv")
        d["ok"] = (d.pos_err_m < 0.05) & (d.rot_err_deg < 2)
        cfg = read_config(); cfg["paths"]["map"] = t["map"]; cfg["matching"]["rank_by"] = "matches"
        ctx = pipeline.setup(cfg, t["sequence"], args.device, t_range_s=None)
        bad, good = d.index[~d.ok], d.index[d.ok]
        spread = lambda idx, k: list(idx[::max(1, len(idx) // k)][:k]) if k else []  # k queries spread over the run
        picked = spread(bad, args.failed) + spread(good, args.good)
        for i in picked:
            r = pipeline.localize_query(ctx, d.t_end[i] - ctx["t0_gt"], WINDOW_S)
            correct = {}
            for n, m in r["per_frame"].items():
                p = lift_matches_to_3d(r["kp"], [(n, m)], ctx["model"]) if len(m) else {"xyz": np.zeros((0, 3)), "uv": np.zeros((0, 2))}
                err = pipeline.reprojection_error_gt(p["xyz"], p["uv"], r["R_gt"], r["t_gt"], ctx["cam"])
                correct[n] = int((err < 12).sum())
            best = sorted(correct, key=lambda n: -correct[n])[:10]
            p = lift_matches_to_3d(r["kp"], [(n, r["per_frame"][n]) for n in best], ctx["model"])
            pose = estimate_pose(p["uv"], p["xyz"], ctx["cam"], random_seed=0)
            _, c = ctx["gt"](d.t_end[i])
            err = np.inf if pose is None else np.linalg.norm(camera_center(pose["R"], pose["t"]) - c)
            rows.append({"test": short(t["name"]), "ok": bool(d.ok[i]),
                         "correct_in_top10": sum(correct[n] for n in r["ranked"]), "best_frame_correct": correct[best[0]],
                         "oracle10_correct": sum(correct[n] for n in best), "best_in_top10": best[0] in r["ranked"],
                         "oracle_err_cm": round(100 * err, 1), "ranked_err_cm": round(100 * d.pos_err_m[i], 1)})
        print(t["name"], "done", flush=True)
    out = Path(args.out or DIAG) / "oracle_frame_ranking.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("->", out)


def hide_near_views(args) -> None:
    """The queries of a WP2 run in their own map, with every map frame whose nearest-view score to the query's GT pose
    is below --cut hidden: the viewpoint gap of a map from another recording, without changing the light."""
    geo, kept = {}, []
    localize = pipeline.localize_query

    def localize_hidden(ctx, t_off, win, top_k=None, seed=0):
        if "centres" not in geo:
            by_name = {im.name: im for im in ctx["model"].images.values()}
            pose = lambda im: im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
            geo["centres"] = np.array([by_name[n].projection_center() for n in ctx["map_names"]])
            geo["axes"] = np.array([pose(by_name[n]).rotation.matrix()[2] for n in ctx["map_names"]])
        R_wc, c = ctx["gt"](ctx["t0_gt"] + t_off)
        keep = view_scores(geo["centres"], geo["axes"], R_wc, c)[0] >= args.cut
        kept.append((t_off, int(keep.sum()), float(view_scores(geo["centres"][keep], geo["axes"][keep], R_wc, c)[0].min())))
        names, times = ctx["map_names"], ctx["map_times"]
        ctx["map_names"], ctx["map_times"] = [n for n, k in zip(names, keep) if k], times[keep]
        try:
            return localize(ctx, t_off, win, top_k, seed)
        finally:
            ctx["map_names"], ctx["map_times"] = names, times

    pipeline.localize_query = localize_hidden  # run_on_query_times calls it through the module
    try:
        cfg = read_config(); cfg["paths"]["map"] = args.map; cfg["matching"]["rank_by"] = args.rank_by
        out = Path(args.out or DIAG / f"D3_light_events_near_views_hidden_{args.cut:.1f}") / args.rank_by
        pipeline.run_on_query_times(cfg, args.query_times, windows_s=(WINDOW_S,), out_dir=out, seq=args.seq,
                                    device=args.device)
    finally:
        pipeline.localize_query = localize
    pd.DataFrame(kept, columns=["t_offset_s", "frames_kept", "nearest_score"]).to_csv(out / "hidden_frames.csv", index=False)
    print("->", out)


def cross_map(args) -> None:
    """Events of one sequence in another sequence's map (WP3 only, no WP2), at given query times or one every
    --every seconds."""
    qt = args.query_times
    if qt is None:
        g = load_groundtruth(args.seq)["t"]
        t = np.arange(g[0] + 0.3, g[-1] - 1.0, args.every)
        qt = DIAG / "query_times" / f"{args.name}.csv"
        qt.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"name": [f"q{i:06d}.png" for i in range(len(t))], "t_end": t}).to_csv(qt, index=False, float_format="%.6f")
    cfg = read_config(); cfg["paths"]["map"] = args.map
    if args.rank_by:
        cfg["matching"]["rank_by"] = args.rank_by
    out = Path(args.out or DIAG / args.name) / ("" if cfg["matching"].get("rank_by", "inliers") == "matches" else "inliers")
    pipeline.run_on_query_times(cfg, qt, windows_s=(WINDOW_S,), out_dir=out, seq=args.seq, device=args.device)
    print("->", out)


def frame_offset(args) -> None:
    """Do two maps (each aligned to its own recording's GT) share one world frame? Rigid ICP of map B's 3D points onto
    map A's (trimmed: the closest 70 % of pairs). A large transform means GT of one recording cannot score poses in
    the other's map. Optionally rescores a cross-map run (--rescore DIR, events of --seq in map B) after the transform."""
    def points(m):
        model = pycolmap.Reconstruction(str(resolve_map(m).sfm_aligned))
        return np.array([p.xyz for p in model.points3D.values() if p.track.length() >= 3])
    A, B = points(args.map_a), points(args.map_b)
    tree = cKDTree(A)
    R, t = np.eye(3), np.zeros(3)
    before = np.median(tree.query(B)[0])
    for _ in range(40):
        X = B @ R.T + t
        d, j = tree.query(X)
        keep = d < np.percentile(d, 70)
        P, Q = X[keep], A[j[keep]]
        mp, mq = P.mean(0), Q.mean(0)
        U, _, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R2 = Vt.T @ D @ U.T
        R, t = R2 @ R, R2 @ t + mq - R2 @ mp
    after = np.median(tree.query(B @ R.T + t)[0])
    record = {"map_a": args.map_a, "map_b": args.map_b, "rotation_deg": float(np.degrees(Rotation.from_matrix(R).magnitude())),
              "translation_cm": float(100 * np.linalg.norm(t)), "point_distance_median_cm_before": float(100 * before),
              "point_distance_median_cm_after": float(100 * after), "R_a_from_b": R.tolist(), "t_a_from_b": t.tolist()}
    print(f"{args.map_b} -> {args.map_a}: {record['rotation_deg']:.2f} deg, {record['translation_cm']:.1f} cm "
          f"(median point distance {record['point_distance_median_cm_before']:.1f} -> {record['point_distance_median_cm_after']:.1f} cm)")
    if args.rescore:
        # poses of args.seq's events in map B, moved into map A's frame (= args.seq's GT frame if map A is its map)
        folder = Path(args.rescore)
        d = pd.read_csv(folder / "diagnostics_50ms.csv")
        res = {l.split()[0]: np.array(l.split()[1:], float) for l in open(folder / "results_50ms.txt") if l.strip()}
        gt, rows = ground_truth(args.seq, "cam1"), []
        for _, r in d.iterrows():
            v = res.get(os.path.basename(r["name"]))
            if v is None or r.num_inliers < 20:
                rows.append((np.nan, np.nan)); continue
            R_cw = Rotation.from_quat([v[1], v[2], v[3], v[0]]).as_matrix()
            c = R @ (-R_cw.T @ v[4:7]) + t
            R_wc_gt, c_gt = gt(r.t_end)
            rows.append((np.linalg.norm(c - c_gt), rotation_error_deg(R_cw @ R.T, R_wc_gt.T)))
        e = np.array(rows, float)
        within = lambda p, a: float(np.mean((e[:, 0] < p) & (e[:, 1] < a)))
        record["rescored"] = {"run": str(folder), "within_5cm_2deg": within(0.05, 2), "within_25cm_10deg": within(0.25, 10),
                              "median_cm": float(100 * np.nanmedian(e[:, 0]))}
        print("rescored:", record["rescored"])
    out = Path(args.out or DIAG) / f"frame_offset_{args.map_b}_to_{args.map_a}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(record, sort_keys=False))
    print("->", out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", help="output folder (default: outputs/wp3/diagnostics/...)")
    p.add_argument("--device", default=None, help="cpu / cuda / mps (default: run.device of wp3_configs.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("nearest-view", help="U2")
    o = sub.add_parser("oracle", help="U3")
    o.add_argument("--tests", nargs="+", default=["T2", "T5", "T1"])
    o.add_argument("--failed", type=int, default=10, help="failed queries per test")
    o.add_argument("--good", type=int, default=5, help="good queries per test")
    h = sub.add_parser("hide-near-views", help="U1 (D3)")
    h.add_argument("--cut", type=float, required=True, help="hide map frames with nearest-view score below this")
    h.add_argument("--rank-by", choices=("matches", "inliers"), default="inliers")
    h.add_argument("--map", default="01_peanuts_light")
    h.add_argument("--seq", default="01_peanuts_light")
    h.add_argument("--query-times", type=Path,
                   default=REPO_ROOT / "outputs/wp2/runs/relocalization_0-10s_30000_norectification/query_times.csv")
    c = sub.add_parser("cross-map", help="U1 (D1a, D1b, D2)")
    c.add_argument("--name", required=True)
    c.add_argument("--map", required=True)
    c.add_argument("--seq", required=True)
    c.add_argument("--query-times", type=Path, help="a WP2 run's query_times.csv (default: one every --every s)")
    c.add_argument("--every", type=float, default=0.25)
    c.add_argument("--rank-by", choices=("matches", "inliers"))
    f = sub.add_parser("frame-offset", help="U1: do two maps share one GT world frame?")
    f.add_argument("--map-a", required=True)
    f.add_argument("--map-b", required=True)
    f.add_argument("--rescore", help="a cross-map run folder (events of --seq in map B) to rescore in map A's frame")
    f.add_argument("--seq", help="the sequence of the --rescore run's events")
    args = p.parse_args()
    torch.set_num_threads(4)
    {"nearest-view": nearest_view, "oracle": oracle, "hide-near-views": hide_near_views, "cross-map": cross_map,
     "frame-offset": frame_offset}[args.cmd](args)


if __name__ == "__main__":
    main()
