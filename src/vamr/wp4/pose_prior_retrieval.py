"""
WP4 idea (Person 3): retrieval from the previous pose instead of NetVLAD.

Consecutive E2VID queries are ~0.1 s apart, so the camera is close to where it was. For each query, in time order:
    - previous query localized (>= min_inliers) and at most max_gap_s ago -> the k map frames nearest to the previous
      camera centre whose viewing direction differs by < max_angle_deg (the nearest ones regardless of angle if fewer)
    - otherwise (first query, after a failure, long gap)                   -> NetVLAD's top k (the run's own pairs)
then the same matching (SuperPoint + LightGlue) and the same lifting + PnP as the team's pipeline (vamr.pose), so only
the retrieval differs from the run's "ours" results.

It reuses an existing WP2 run folder (queries, features, NetVLAD pairs from scripts/localize_e2vid.py): no new E2VID run.
Outputs in out_dir: results.txt (+ _logs.pkl), per_query_retrieval.csv (source of the pairs, retrieval hit, inliers),
and the team's evaluation (<name>_summary.txt, _per_query.csv, _errors.png).

Retrieval hit (evaluation only, uses the ground truth): at least one chosen map frame is within hit_dist_m of the query's
true camera centre and looks within hit_angle_deg of its true viewing direction.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pycolmap
import yaml

from vamr.evaluation import evaluate_results_file, ground_truth, load_query_times
from vamr.pose import (camera_center, estimate_pose, lift_matches_to_3d, read_queries_with_intrinsics,
                       write_inlier_logs, write_results)

LOCAL_FEATS = "feats-superpoint-n4096-r1024.h5"


def map_frame_geometry(model: pycolmap.Reconstruction):
    """Names, camera centres (N, 3) and viewing directions (N, 3, unit) of the map frames, in the world (GT) frame."""
    names, centers, axes = [], [], []
    for im in model.images.values():
        R = im.cam_from_world().rotation.matrix()
        names.append(im.name)
        centers.append(im.projection_center())
        axes.append(R[2])                                   # row 2 of R_cam_world = optical axis in world coordinates
    return names, np.array(centers), np.array(axes)


def nearest_frames(center: np.ndarray, axis: np.ndarray, names, centers, axes, k: int, max_angle_deg: float) -> list[str]:
    """The k map frames nearest to `center` among those looking within max_angle_deg of `axis` (topped up if fewer)."""
    dist = np.linalg.norm(centers - center, axis=1)
    angle = np.degrees(np.arccos(np.clip(axes @ axis, -1, 1)))
    order = np.argsort(dist)
    chosen = [i for i in order if angle[i] < max_angle_deg][:k]
    chosen += [i for i in order if i not in chosen][: k - len(chosen)]
    return [names[i] for i in chosen]


def retrieval_hit(frames: list[str], t: float, gt, frame_index: dict, centers, axes,
                  hit_dist_m: float, hit_angle_deg: float) -> bool:
    """Evaluation only: does any chosen frame see the query's scene (close and similar direction at the GT pose)?"""
    try:
        R_wc, c = gt(t)
    except ValueError:                                      # outside the ground truth: cannot be judged
        return False
    idx = [frame_index[f] for f in frames if f in frame_index]   # unregistered map frames have no pose
    if not idx:
        return False
    close = np.linalg.norm(centers[idx] - c, axis=1) < hit_dist_m
    similar = np.degrees(np.arccos(np.clip(axes[idx] @ R_wc[:, 2], -1, 1))) < hit_angle_deg
    return bool(np.any(close & similar))


def run_settings(run_dir: Path) -> tuple[str, str]:
    """Sequence and GT camera of a WP2 run, from its config_used.yaml (unrectified -> cam1, as localize_e2vid.py)."""
    used = yaml.safe_load((run_dir / "config_used.yaml").read_text())
    camera = "cam1" if used.get("rectification", {}).get("where") == "none" else "cam0"
    return used["run"]["sequence"], camera


def localize_with_pose_prior(run_dir: str | Path, wp1_dir: str | Path, out_dir: str | Path, k: int = 10,
                             max_gap_s: float = 0.5, max_angle_deg: float = 30.0, min_inliers: int = 20,
                             ransac_thresh: float = 12.0, seed: int = 0, num_matched_netvlad: int = 10,
                             hit_dist_m: float = 0.5, hit_angle_deg: float = 30.0) -> dict:
    """
    Localizes the queries of run_dir with pose-prior retrieval (module docstring). Returns a summary dict:
    the team's localization metrics plus retrieval_hit_rate, netvlad_fraction (share of queries that needed NetVLAD)
    and runtime_s. Also computes the retrieval hit rate of the run's NetVLAD pairs (netvlad_hit_rate) for comparison.
    """
    from hloc import match_features
    from hloc.utils.io import get_keypoints, get_matches
    from hloc.utils.parsers import parse_retrieval

    run_dir, wp1_dir, out_dir = Path(run_dir), Path(wp1_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seq, camera = run_settings(run_dir)
    netvlad_pairs = run_dir / f"pairs-loc-netvlad{num_matched_netvlad}.txt"
    if not netvlad_pairs.exists():
        raise FileNotFoundError(f"{netvlad_pairs} missing: localize the run with scripts/localize_e2vid.py first")

    model = pycolmap.Reconstruction(str(wp1_dir / "sfm_aligned"))
    names, centers, axes = map_frame_geometry(model)
    frame_index = {n: i for i, n in enumerate(names)}
    queries = read_queries_with_intrinsics(run_dir / "queries_with_intrinsics.txt")
    times = load_query_times(run_dir / "query_times.csv")                       # basename -> t_end [s]
    order = sorted(queries, key=lambda q: times[q.split("/")[-1]])
    netvlad = {q: frames[:k] for q, frames in parse_retrieval(netvlad_pairs).items()}
    gt = ground_truth(seq, camera)
    conf = match_features.confs["superpoint+lightglue"]
    feats_q, feats_ref = run_dir / LOCAL_FEATS, wp1_dir / LOCAL_FEATS
    matches = out_dir / "matches-prior-lightglue.h5"
    pairs_file = out_dir / "pairs-current.txt"

    t0 = time.time()
    prev, poses, logs, rows = None, {}, {}, []
    for q in order:
        t = times[q.split("/")[-1]]
        if prev is not None and t - prev["t"] <= max_gap_s:
            frames = nearest_frames(camera_center(prev["R"], prev["t_vec"]), prev["R"][2], names, centers, axes,
                                    k, max_angle_deg)
            source = "prior"
        else:
            frames, source = netvlad.get(q, []), "netvlad"
        pairs_file.write_text("".join(f"{q} {f}\n" for f in frames))
        match_features.main(conf, pairs_file, features=feats_q, matches=matches, features_ref=feats_ref)

        kp = get_keypoints(feats_q, q)
        pairs = lift_matches_to_3d(kp, [(f, get_matches(matches, q, f)[0]) for f in frames], model)
        pose = estimate_pose(pairs["uv"], pairs["xyz"], queries[q], ransac_thresh, seed)
        ok = pose is not None and pose["num_inliers"] >= min_inliers
        poses[q] = pose if ok else None
        logs[q] = {"num_pairs_2d3d": len(pairs["uv"]), "query_idx": pairs["query_idx"],
                   "point3D_ids": pairs["point3D_ids"], "num_inliers": 0 if pose is None else pose["num_inliers"]}
        prev = {"t": t, "R": pose["R"], "t_vec": pose["t"]} if ok else None     # a failure forces NetVLAD next
        rows.append({"query": q, "t": t, "source": source, "frames": len(frames), "inliers": logs[q]["num_inliers"],
                     "localized": ok, "retrieval_hit": retrieval_hit(frames, t, gt, frame_index, centers, axes,
                                                                     hit_dist_m, hit_angle_deg) if frames else False,
                     "netvlad_hit": retrieval_hit(netvlad.get(q, []), t, gt, frame_index, centers, axes,
                                                  hit_dist_m, hit_angle_deg) if netvlad.get(q) else False})
    runtime = time.time() - t0
    pairs_file.unlink(missing_ok=True)

    results = out_dir / "results.txt"
    write_results(poses, results)
    write_inlier_logs(logs, f"{results}_logs.pkl")
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "per_query_retrieval.csv", index=False)
    _, summary, text = evaluate_results_file(results, times, out_dir / f"{out_dir.name}", seq=seq, camera=camera,
                                             min_inliers=min_inliers, title=f"pose-prior retrieval ({out_dir.name})",
                                             times_source=str(run_dir / "query_times.csv"))
    print(text)
    return {"summary": summary, "retrieval_hit_rate": table["retrieval_hit"].mean(),
            "netvlad_hit_rate": table["netvlad_hit"].mean(), "netvlad_fraction": (table["source"] == "netvlad").mean(),
            "runtime_s": round(runtime, 1), "per_query_csv": out_dir / f"{out_dir.name}_per_query.csv"}
