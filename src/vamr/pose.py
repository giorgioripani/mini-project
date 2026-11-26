"""From 2D-3D pairs to camera poses.

Conventions (README_roles.md, section 2):
- Poses are world->camera:  x_cam = R @ X_world + t.  Camera centre c = -R.T @ t.
- Pixel coordinates passed to PnP use the COLMAP convention: the centre of the top-left pixel
  is (0.5, 0.5). hloc's h5 keypoints use (0, 0), so add 0.5 before calling estimate_pose.
- The camera is the single undistorted PINHOLE camera from map_camera.txt.
"""
from pathlib import Path
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

# Same default as hloc's localize_sfm (ransac_thresh=12), so our poses can be compared 1:1.
DEFAULT_RANSAC_THRESH_PX = 12.0
MIN_POINTS_FOR_PNP = 4


def load_camera(path: str | Path) -> pycolmap.Camera:
    """Read map_camera.txt (one line: `PINHOLE 640 480 fx fy cx cy`) into a pycolmap camera."""
    tokens = Path(path).read_text().split()
    return camera_from_tokens(tokens)


def camera_from_tokens(tokens: list[str]) -> pycolmap.Camera:
    """Build a camera from `[model, width, height, *params]`, the format used in
    map_camera.txt and queries_with_intrinsics.txt (without the image name)."""
    model, width, height, *params = tokens
    if model != "PINHOLE":
        raise ValueError(f"expected a PINHOLE camera, got {model!r}")
    return pycolmap.Camera(
        model=model, width=int(width), height=int(height), params=[float(p) for p in params]
    )


def estimate_pose(
    uv: np.ndarray,
    xyz: np.ndarray,
    camera: pycolmap.Camera,
    ransac_thresh: float = DEFAULT_RANSAC_THRESH_PX,
    random_seed: int | None = None,
) -> dict | None:
    """Camera pose from 2D-3D pairs with PnP-RANSAC + non-linear refinement (pycolmap).

    Args:
        uv: (K, 2) query pixels, COLMAP convention (top-left pixel centre = (0.5, 0.5)).
        xyz: (K, 3) matching 3D map points, in world coordinates (metres after alignment).
        camera: the query camera (see load_camera).
        ransac_thresh: max reprojection error [px] for a pair to count as an inlier.
        random_seed: fix RANSAC's random sampling for reproducible results. None = random
            (like hloc's default). When the pose is weakly constrained, unseeded runs on the
            same input can differ noticeably.

    Returns:
        {"R": (3, 3), "t": (3,), "num_inliers": int, "inlier_mask": (K,) bool}, world->camera;
        or None if there are too few pairs or RANSAC finds no pose.
    """
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    if len(uv) != len(xyz):
        raise ValueError(f"uv has {len(uv)} points but xyz has {len(xyz)}")
    if len(uv) < MIN_POINTS_FOR_PNP:
        return None

    estimation_options = pycolmap.AbsolutePoseEstimationOptions()
    estimation_options.ransac.max_error = ransac_thresh
    if random_seed is not None:
        estimation_options.ransac.random_seed = random_seed
    ret = pycolmap.estimate_and_refine_absolute_pose(uv, xyz, camera, estimation_options)
    if ret is None:
        return None

    cam_from_world = ret["cam_from_world"]
    return {
        "R": cam_from_world.rotation.matrix(),
        "t": np.asarray(cam_from_world.translation, dtype=np.float64),
        "num_inliers": int(ret["num_inliers"]),
        "inlier_mask": np.asarray(ret["inlier_mask"], dtype=bool),
    }


def camera_center(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Camera centre in world coordinates for a world->camera pose: c = -R^T t."""
    return -R.T @ t


def rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion in OUR text order (qw, qx, qy, qz), with qw >= 0."""
    qx, qy, qz, qw = Rotation.from_matrix(R).as_quat()  # scipy uses (x, y, z, w)
    q = np.array([qw, qx, qy, qz])
    return -q if qw < 0 else q


def qvec_to_rotmat(qvec) -> np.ndarray:
    """Quaternion in OUR text order (qw, qx, qy, qz) -> rotation matrix."""
    qw, qx, qy, qz = qvec
    return Rotation.from_quat([qx, qy, qz, qw]).as_matrix()


def write_results(poses: dict[str, dict | None], path: str | Path) -> None:
    """Write poses in the results format (README_roles.md, section 3), same as hloc:
    one line per query `basename qw qx qy qz tx ty tz`, world->camera.

    Args:
        poses: query name (e.g. "query_e2vid/000123.png") -> output of estimate_pose
            (only "R" and "t" are used), or None if the query failed.
        path: output file.

    Failed queries (None) are NOT written: a query missing from the file counts as failed in
    evaluation. (hloc instead writes the pose of the closest map frame; see evaluation.py.)
    """
    with open(path, "w") as f:
        for name, pose in poses.items():
            if pose is None:
                continue
            qvec = rotmat_to_qvec(pose["R"])
            tvec = np.asarray(pose["t"], dtype=np.float64)
            basename = name.split("/")[-1]
            f.write(f"{basename} {' '.join(map(repr, map(float, qvec)))} "
                    f"{' '.join(map(repr, map(float, tvec)))}\n")


# ---------------------------------------------------------------------------------------------
# 2D-2D matches -> 2D-3D pairs
# ---------------------------------------------------------------------------------------------

def _point3D_ids_of(image: pycolmap.Image) -> np.ndarray:
    """(num_keypoints,) array: the 3D point id of each keypoint of a map image, or -1."""
    return np.array([p.point3D_id if p.has_point3D() else -1 for p in image.points2D], dtype=np.int64)


def lift_matches_to_3d(
    kp_query: np.ndarray,
    matches_per_image: list[tuple[str, np.ndarray]],
    reconstruction: pycolmap.Reconstruction,
) -> dict:
    """Turn 2D-2D matches (query <-> map images) into 2D-3D pairs for PnP.

    A match (i, j) with map image `img` says: query keypoint i shows the same scene point as
    keypoint j of `img`. If that map keypoint was triangulated, i.e.
    img.points2D[j].has_point3D(), we get the 2D-3D pair (query pixel i, 3D point).
    Map keypoint j is index j in the map's features h5, because hloc builds the COLMAP model
    from those keypoints in the same order.

    Duplicates: the same (query keypoint, 3D point) pair reached via several map images is kept
    once. A query keypoint matched to DIFFERENT 3D points keeps all of them (RANSAC decides).
    The order of pairs follows hloc's localize_sfm, so both give the same input to PnP.

    Args:
        kp_query: (N, 2) query keypoints, hloc h5 convention (top-left pixel centre = (0, 0)).
        matches_per_image: [(map image name, (M, 2) int array of [query_kp_idx, map_kp_idx])].
        reconstruction: the SfM map (pycolmap.Reconstruction).

    Returns:
        {"uv": (K, 2) float64, COLMAP convention (+0.5 px),
         "xyz": (K, 3) float64, 3D points in the map's world frame,
         "query_idx": (K,) index of each pair's query keypoint,
         "point3D_ids": (K,) id of each pair's 3D point in the reconstruction}
    """
    kp_query = np.asarray(kp_query, dtype=np.float64)  # float64 BEFORE +0.5: h5 stores float16
    kp_to_3d: dict[int, list[int]] = {}  # insertion-ordered, like hloc
    for name, matches in matches_per_image:
        image = reconstruction.find_image_with_name(name)
        if image is None:  # not registered in the map
            continue
        ids = _point3D_ids_of(image)
        matches = np.asarray(matches, dtype=np.int64).reshape(-1, 2)
        for i, j in matches[ids[matches[:, 1]] != -1]:
            ids_of_kp = kp_to_3d.setdefault(int(i), [])
            if ids[j] not in ids_of_kp:
                ids_of_kp.append(int(ids[j]))

    query_idx = np.array([i for i, ids in kp_to_3d.items() for _ in ids], dtype=np.int64)
    point3D_ids = np.array([j for ids in kp_to_3d.values() for j in ids], dtype=np.int64)
    xyz = np.array([reconstruction.points3D[j].xyz for j in point3D_ids], dtype=np.float64)
    return {
        "uv": kp_query[query_idx] + 0.5,
        "xyz": xyz.reshape(-1, 3),
        "query_idx": query_idx,
        "point3D_ids": point3D_ids,
    }


# ---------------------------------------------------------------------------------------------
# Full localization from hloc's files ("pipeline B" in README_roles.md, section 5)
# ---------------------------------------------------------------------------------------------

def localize_from_hloc_files(
    reconstruction: pycolmap.Reconstruction | str | Path,
    queries: dict[str, pycolmap.Camera],
    pairs_path: str | Path,
    features_path: str | Path,
    matches_path: str | Path,
    ransac_thresh: float = DEFAULT_RANSAC_THRESH_PX,
    random_seed: int | None = None,
) -> tuple[dict[str, dict | None], dict[str, dict]]:
    """Localize queries from hloc's pairs/features/matches files with OUR lifting + PnP.

    Args:
        reconstruction: the map (or path to the COLMAP folder).
        queries: {query name: camera}, e.g. from read_queries_with_intrinsics.
        pairs_path: pairs-*.txt, `query_name map_name` per line.
        features_path, matches_path: hloc's features h5 (with the queries) and matches h5.

    Returns:
        poses: {query name: estimate_pose output, or None}; pass to write_results.
        logs: {query name: {"num_pairs_2d3d", "query_idx", "point3D_ids", "num_inliers"}}.
    """
    from hloc.utils.io import get_keypoints, get_matches
    from hloc.utils.parsers import parse_retrieval

    if not isinstance(reconstruction, pycolmap.Reconstruction):
        reconstruction = pycolmap.Reconstruction(str(reconstruction))
    retrieval = parse_retrieval(pairs_path)

    poses, logs = {}, {}
    for qname, camera in queries.items():
        kp = get_keypoints(features_path, qname)
        matches_per_image = [(m, get_matches(matches_path, qname, m)[0])
                             for m in retrieval.get(qname, [])]
        pairs = lift_matches_to_3d(kp, matches_per_image, reconstruction)
        pose = estimate_pose(pairs["uv"], pairs["xyz"], camera, ransac_thresh, random_seed)
        poses[qname] = pose
        logs[qname] = {
            "num_pairs_2d3d": len(pairs["uv"]),
            "query_idx": pairs["query_idx"],
            "point3D_ids": pairs["point3D_ids"],
            "num_inliers": 0 if pose is None else pose["num_inliers"],
        }
    return poses, logs


def write_inlier_logs(logs: dict[str, dict], path: str | Path) -> None:
    """Save the inlier counts of localize_from_hloc_files in the layout of hloc's _logs.pkl
    ({"loc": {query: {"PnP_ret": {"num_inliers": n} or None}}}), so evaluation.load_hloc_num_inliers
    reads ours and hloc's the same way. Convention: <results file>_logs.pkl."""
    import pickle

    loc = {q: {"PnP_ret": {"num_inliers": log["num_inliers"]} if log["num_inliers"] > 0 else None,
               "covisibility_clustering": False,
               "num_pairs_2d3d": log["num_pairs_2d3d"]}
           for q, log in logs.items()}
    with open(path, "wb") as f:
        pickle.dump({"loc": loc}, f)


def read_queries_with_intrinsics(path: str | Path) -> dict[str, pycolmap.Camera]:
    """queries_with_intrinsics.txt (`name MODEL w h params...` per line) -> {name: camera}.
    Accepts any COLMAP camera model (the demo uses SIMPLE_RADIAL; our project uses PINHOLE)."""
    queries = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        name, model, width, height, *params = line.split()
        queries[name] = pycolmap.Camera(model=model, width=int(width), height=int(height),
                                        params=[float(p) for p in params])
    return queries
