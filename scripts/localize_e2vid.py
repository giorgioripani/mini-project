"""Step 5: localize the E2VID queries of a WP2 run in the WP1 map, with hloc AND with our pipeline,
then score both against the ground truth (README_roles.md, section 5).

  python scripts/localize_e2vid.py --run outputs/wp2/runs/relocalization_0-10s

Steps (all inputs in hloc's file formats):
  1. retrieval: NetVLAD of each query vs. the map frames -> the `--num-matched` most similar map frames
  2. matching:  SuperPoint + LightGlue between each query and its retrieved map frames
  3. pose A:    hloc's localize_sfm on the aligned map                 -> <run>/results.txt (+ _logs.pkl)
  4. pose B:    our lift_matches_to_3d + estimate_pose (vamr.pose)     -> <run>/results_ours.txt (+ _logs.pkl)
     A and B use the same RANSAC seed, so they must give the same poses.
  5. evaluation of A and B -> outputs/wp4/<run name>_{hloc,ours}_{summary.txt,errors.png,per_query.csv}

Inputs: <run>/ from WP2 (query features, queries_with_intrinsics.txt, query_times.csv) and the WP1 map
outputs/wp1/<map>/ (map features, sfm_aligned/). The map is the one recorded in <run>/config_used.yaml (paths.map;
older runs without it: 01_peanuts_light), or --map. Writes <out>/localization_used.yaml (map, GT camera, settings).
"""
import argparse
from pathlib import Path

# torch MUST be imported before pycolmap: the other order segfaults in hloc on macOS.
import torch  # noqa: F401  isort: skip
import numpy as np
import pycolmap
from hloc import localize_sfm, match_features, pairs_from_retrieval

from vamr.evaluation import (DEFAULT_MIN_INLIERS, evaluate_results_file, load_query_times,
                             read_results, rotation_error_deg)
from vamr.maps import (LOCALIZATION_FILES, check_rectified_queries, gt_camera, is_rectified, read_run_config,
                       resolve_map, run_map_name)
from vamr.pose import (camera_center, localize_from_hloc_files, read_queries_with_intrinsics,
                       write_inlier_logs, write_results)

REPO = Path(__file__).resolve().parents[1]
MATCHER_CONF = match_features.confs["superpoint+lightglue"]  # same as the map (README_roles.md)
LOCAL_FEATS = "feats-superpoint-n4096-r1024.h5"
GLOBAL_FEATS = "global-feats-netvlad.h5"


def compare_pipelines(results_hloc: Path, results_ours: Path, queries: list[str]) -> str:
    """Pose A vs pose B per query: they must agree (same inputs, same RANSAC seed)."""
    a, b = read_results(results_hloc), read_results(results_ours)
    lines, n_same = [], 0
    for q in queries:
        name = q.split("/")[-1]
        if name not in b:  # ours writes no pose when PnP failed (hloc writes a fallback pose)
            continue
        (Ra, ta), (Rb, tb) = a[name], b[name]
        dpos = np.linalg.norm(camera_center(Ra, ta) - camera_center(Rb, tb))
        drot = rotation_error_deg(Ra, Rb)
        if dpos < 1e-6 and drot < 1e-4:
            n_same += 1
        else:
            lines.append(f"  {name}: differ by {100 * dpos:.3f} cm, {drot:.4f} deg")
    head = f"hloc vs ours: {n_same}/{len(b)} poses identical (queries where ours found a pose)"
    return "\n".join([head] + lines)


def write_localization_used(path: Path, run: Path, the_map, args) -> Path:
    """Records which map and settings this localization used: <out>/localization_used.yaml."""
    import yaml
    record = {"run": run.name, "map": the_map.record(), "gt_camera": args.camera, "seq": args.seq,
              "num_matched": args.num_matched, "seed": args.seed, "min_inliers": args.min_inliers}
    path.write_text(yaml.safe_dump(record, sort_keys=False))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path, help="WP2 run folder (outputs/wp2/runs/<name>)")
    parser.add_argument("--map", default=None,
                        help="WP1 map name (folder outputs/wp1/<map>/). Default: the map recorded in "
                             "<run>/config_used.yaml (paths.map; older runs: 01_peanuts_light)")
    parser.add_argument("--num-matched", type=int, default=10, help="map frames retrieved per query")
    parser.add_argument("--seed", type=int, default=0, help="RANSAC seed, shared by hloc and ours")
    parser.add_argument("--min-inliers", type=int, default=DEFAULT_MIN_INLIERS,
                        help="evaluation: fewer PnP inliers = failed")
    parser.add_argument("--seq", default="01_peanuts_light")
    parser.add_argument("--eval-dir", type=Path, default=REPO / "outputs" / "wp4")
    parser.add_argument("--queries", type=Path, default=None,
                        help="query cameras (default <run>/queries_with_intrinsics.txt, which WP2 writes with the "
                             "right camera: map PINHOLE if rectified, cam1 OPENCV if unrectified)")
    parser.add_argument("--camera", default=None, choices=["cam0", "cam1"],
                        help="GT camera for the evaluation. Default: cam1 if the run's queries are unrectified "
                             "(rectification.where none in <run>/config_used.yaml) or the map is an E2VID map, "
                             "otherwise cam0")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="where pairs, matches and results go (default: the run folder)")
    args = parser.parse_args()

    run_config = read_run_config(args.run)
    the_map = resolve_map(args.map or run_map_name(run_config), need=LOCALIZATION_FILES)
    check_rectified_queries(args.run, run_config, the_map)
    print(f"map: {the_map.name} ({'E2VID map, cam1' if the_map.e2vid else 'RGB map, cam0'}, {the_map.folder})")
    if args.camera is None:  # GT camera follows how the run's queries were made (WP2 writes config_used.yaml)
        where = (run_config.get("rectification") or {}).get("where", "events")
        args.camera = gt_camera(is_rectified(run_config), the_map)
        print(f"GT camera: {args.camera} (rectification.where = {where!r} in config_used.yaml, map camera {the_map.camera})")

    run = args.run
    out = args.out_dir or run
    out.mkdir(parents=True, exist_ok=True)
    p = {
        "query_local": run / LOCAL_FEATS, "query_global": run / GLOBAL_FEATS,
        "map_local": the_map.local_feats, "map_global": the_map.global_feats,
        "sfm": the_map.sfm_aligned, "queries": args.queries or run / "queries_with_intrinsics.txt",
        "query_times": run / "query_times.csv",
        "pairs": out / f"pairs-loc-netvlad{args.num_matched}.txt",
        "matches": out / f"matches-loc-netvlad{args.num_matched}-lightglue.h5",
        "results_hloc": out / "results.txt", "results_ours": out / "results_ours.txt",
    }
    missing = [str(v) for k, v in p.items() if k not in ("pairs", "matches", "results_hloc", "results_ours")
               and not v.exists()]
    if missing:
        raise SystemExit("missing inputs:\n  " + "\n  ".join(missing))
    write_localization_used(out / "localization_used.yaml", run, the_map, args)

    # 1. Retrieval: queries (this run) vs. map frames (WP1)
    pairs_from_retrieval.main(p["query_global"], p["pairs"], args.num_matched,
                              query_prefix="query_e2vid/", db_prefix="map/", db_descriptors=p["map_global"])
    # 2. Matching: query keypoints (this run) vs. map keypoints (WP1)
    match_features.main(MATCHER_CONF, p["pairs"], features=p["query_local"], matches=p["matches"],
                        features_ref=p["map_local"])

    model = pycolmap.Reconstruction(str(p["sfm"]))
    ransac = {"estimation": {"ransac": {"max_error": 12, "random_seed": args.seed}}}

    # 3. Pose A: hloc
    localize_sfm.main(model, p["queries"], p["pairs"], p["query_local"], p["matches"], p["results_hloc"],
                      config=ransac)

    # 4. Pose B: ours, from the same files and the same seed
    queries = read_queries_with_intrinsics(p["queries"])
    poses, logs = localize_from_hloc_files(model, queries, p["pairs"], p["query_local"], p["matches"],
                                           random_seed=args.seed)
    write_results(poses, p["results_ours"])
    write_inlier_logs(logs, f"{p['results_ours']}_logs.pkl")

    # 5. Evaluation of both
    comparison = compare_pipelines(p["results_hloc"], p["results_ours"], list(queries))
    query_times = load_query_times(p["query_times"])
    for tag, results in (("hloc", p["results_hloc"]), ("ours", p["results_ours"])):
        eval_out = args.eval_dir / f"{run.name}_{tag}"
        _, _, text = evaluate_results_file(
            results, query_times, eval_out, seq=args.seq, camera=args.camera, min_inliers=args.min_inliers,
            title=f"E2VID queries ({run.name}), map {the_map.name}, pose: {tag}", times_source=str(p["query_times"]))
        print("\n" + text + f"written: {eval_out}_summary.txt, _errors.png, _per_query.csv")
    print("\n" + comparison)


if __name__ == "__main__":
    main()
