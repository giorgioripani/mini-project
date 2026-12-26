"""
Local (SuperPoint) and global (NetVLAD) features of the E2VID query images (WP2, Person 3).

Same hloc configurations as the map (superpoint_aachen, netvlad), so queries can be matched against the map frames.
Note: import hloc BEFORE src/ is put on sys.path, otherwise src/hloc/ shadows it.
"""

from pathlib import Path

from vamr.wp1.baseline import extract_query_features  


def extract_e2vid_features(run_dir: str | Path) -> tuple[Path, Path]:
    """
    Extracts SuperPoint and NetVLAD features of every query image in <run_dir>/images/query_e2vid/ and writes them
    into the run folder:
        <run_dir>/feats-superpoint-n4096-r1024.h5   group "query_e2vid/000123.png": keypoints, descriptors, scores, image_size
        <run_dir>/global-feats-netvlad.h5           group "query_e2vid/000123.png": global_descriptor
    The group names are the image paths relative to <run_dir>/images/, the same names as in query_times.csv and
    queries_with_intrinsics.txt (one line per query: name, camera model, width, height, camera parameters).

    Returns (local_features_path, global_features_path).
    """
    run_dir = Path(run_dir)
    images_dir = run_dir / "images"

    query_names = sorted(f"query_e2vid/{p.name}" for p in (images_dir / "query_e2vid").glob("*.png"))
    if not query_names:
        raise FileNotFoundError(f"no query images in {images_dir / 'query_e2vid'}")

    local_path, global_path = extract_query_features(query_names, images_dir, run_dir)  #SuperPoint + NetVLAD on a list of image names

    print(f"features of {len(query_names)} queries -> {Path(local_path).name}, {Path(global_path).name} in {run_dir}")
    return Path(local_path), Path(global_path)
