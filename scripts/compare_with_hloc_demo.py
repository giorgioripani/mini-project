"""Step 3 check: our lifting + PnP (vamr.pose) vs hloc's localize_sfm, on hloc's demo images.

Uses the team's configs (superpoint_aachen, netvlad, superpoint+lightglue) on the 10 Sacre Coeur
images that ship with hloc: 7 build the map, 3 are held out as queries. Both pipelines then
localize the queries from the SAME pairs/features/matches files, and we compare:
  1. the 2D-3D pairs (must be identical: this checks lift_matches_to_3d),
  2. the poses (must agree up to RANSAC randomness: this checks the whole chain).

Run from anywhere:  python scripts/compare_with_hloc_demo.py   (add --rerun to rebuild everything)
Outputs: outputs/demo_sacre_coeur/
"""
import argparse
import pickle
import shutil
from pathlib import Path

# torch MUST be imported before pycolmap: the other order segfaults in hloc's feature extraction
# on macOS (Apple Silicon), probably because both ship their own copy of a native library.
import torch  # noqa: F401  isort: skip
import numpy as np
import pycolmap
from hloc import (extract_features, localize_sfm, match_features, pairs_from_exhaustive,
                  pairs_from_retrieval, reconstruction)
from hloc.utils.io import get_keypoints

from vamr.evaluation import read_results, rotation_error_deg
from vamr.pose import (camera_center, localize_from_hloc_files, read_queries_with_intrinsics,
                       write_results)

REPO = Path(__file__).resolve().parents[1]
IMAGES = REPO / "src" / "hloc" / "datasets" / "sacre_coeur"
OUT = REPO / "outputs" / "demo_sacre_coeur"
QUERY_INDICES = (1, 5, 8)  # which of the 10 sorted images are held out as queries


def build_inputs(rerun: bool):
    """Run hloc up to the files that both pipelines read. Returns the map and file paths."""
    if rerun and OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    names = sorted(f"mapping/{p.name}" for p in (IMAGES / "mapping").glob("*.jpg"))
    query_names = [names[i] for i in QUERY_INDICES]
    map_names = [n for n in names if n not in query_names]

    feature_conf = extract_features.confs["superpoint_aachen"]
    retrieval_conf = extract_features.confs["netvlad"]
    matcher_conf = match_features.confs["superpoint+lightglue"]
    p = {
        "features": OUT / "feats-superpoint-n4096-r1024.h5",
        "global": OUT / "global-feats-netvlad.h5",
        "sfm_pairs": OUT / "pairs-sfm.txt",
        "sfm_matches": OUT / "matches-sfm.h5",
        "sfm": OUT / "sfm",
        "loc_pairs": OUT / "pairs-loc.txt",
        "loc_matches": OUT / "matches-loc.h5",
        "queries": OUT / "queries_with_intrinsics.txt",
        "results_hloc": OUT / "results.txt",
        "results_ours": OUT / "results_ours.txt",
    }

    # Features for all images (map + queries), as Person 1 and Person 3 will deliver them
    extract_features.main(feature_conf, IMAGES, image_list=names, feature_path=p["features"])
    extract_features.main(retrieval_conf, IMAGES, image_list=names, feature_path=p["global"])

    # Map from the 7 map images (Person 1's job in the real project)
    if not (p["sfm"] / "images.bin").exists():
        pairs_from_exhaustive.main(p["sfm_pairs"], image_list=map_names)
        match_features.main(matcher_conf, p["sfm_pairs"], features=p["features"], matches=p["sfm_matches"])
        reconstruction.main(p["sfm"], IMAGES, p["sfm_pairs"], p["features"], p["sfm_matches"],
                            image_list=map_names)
    model = pycolmap.Reconstruction(str(p["sfm"]))

    # Retrieval + matching for the queries (the integration steps 1-2)
    pairs_from_retrieval.main(p["global"], p["loc_pairs"], num_matched=5,
                              query_list=query_names, db_list=map_names)
    match_features.main(matcher_conf, p["loc_pairs"], features=p["features"], matches=p["loc_matches"])

    # Query cameras: the demo photos have no calibration, so guess it like hloc's demo does
    with open(p["queries"], "w") as f:
        for q in query_names:
            cam = pycolmap.infer_camera_from_image(IMAGES / q)
            f.write(f"{q} {cam.model.name} {cam.width} {cam.height} {' '.join(map(str, cam.params))}\n")

    print(f"\nmap: {model.num_reg_images()}/{len(map_names)} images registered, "
          f"{model.num_points3D()} 3D points")
    return model, p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true", help="delete outputs and rebuild everything")
    args = parser.parse_args()

    model, p = build_inputs(args.rerun)

    # A: hloc. Both pipelines use the same RANSAC seed: unseeded, even hloc alone gives poses that
    # differ by a few degrees between runs on these weakly constrained demo queries.
    seed = 0
    localize_sfm.main(model, p["queries"], p["loc_pairs"], p["features"], p["loc_matches"],
                      p["results_hloc"],
                      config={"estimation": {"ransac": {"max_error": 12, "random_seed": seed}}})
    with open(f"{p['results_hloc']}_logs.pkl", "rb") as f:
        hloc_logs = pickle.load(f)["loc"]

    # B: ours, from the same files
    queries = read_queries_with_intrinsics(p["queries"])
    poses, our_logs = localize_from_hloc_files(model, queries, p["loc_pairs"], p["features"],
                                               p["loc_matches"], random_seed=seed)
    write_results(poses, p["results_ours"])

    # Compare
    hloc_results, our_results = read_results(p["results_hloc"]), read_results(p["results_ours"])
    centers = np.array([img.projection_center() for img in model.images.values()])
    scene_size = np.median(np.linalg.norm(centers - centers.mean(0), axis=1))

    print("\n=== ours vs hloc ===")
    print("(the map has arbitrary scale: position differences are given relative to the typical "
          "camera distance from the map centre)")
    all_ok = True
    for qname in queries:
        h, o = hloc_logs[qname], our_logs[qname]
        h_ret = h["PnP_ret"]
        same_ids = list(h["points3D_ids"]) == list(o["point3D_ids"])
        # hloc stores the query pixels of its pairs; ours are kp[query_idx] + 0.5 (in float64)
        uv_ours = get_keypoints(p["features"], qname).astype(np.float64)[o["query_idx"]] + 0.5
        max_uv_diff = np.abs(np.asarray(h["keypoints_query"], np.float64) - uv_ours).max() \
            if len(uv_ours) else 0.0

        base = qname.split("/")[-1]
        print(f"\n{qname}")
        print(f"  2D-3D pairs:   hloc {len(h['points3D_ids'])}, ours {o['num_pairs_2d3d']}, "
              f"same 3D points in same order: {same_ids}, max pixel diff {max_uv_diff:.3f} px")
        if h_ret is None or poses[qname] is None:
            print(f"  PnP: hloc {'failed' if h_ret is None else 'ok'}, "
                  f"ours {'failed' if poses[qname] is None else 'ok'}")
            all_ok &= (h_ret is None) == (poses[qname] is None) and same_ids
            continue
        (R_h, t_h), (R_o, t_o) = hloc_results[base], our_results[base]
        dpos = np.linalg.norm(camera_center(R_h, t_h) - camera_center(R_o, t_o)) / scene_size
        drot = rotation_error_deg(R_o, R_h)
        print(f"  inliers:       hloc {h_ret['num_inliers']}, ours {o['num_inliers']}")
        print(f"  pose diff:     rotation {drot:.4f} deg, position {100 * dpos:.4f}% of scene size")
        all_ok &= same_ids and max_uv_diff <= 0.5 and drot < 0.1 and dpos < 1e-3

    print(f"\n{'AGREE' if all_ok else 'DISAGREE'}: ours vs hloc on {len(queries)} queries")
    print(f"outputs in {OUT}")


if __name__ == "__main__":
    main()
