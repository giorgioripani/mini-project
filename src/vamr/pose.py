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
) -> dict | None:
    """Camera pose from 2D-3D pairs with PnP-RANSAC + non-linear refinement (pycolmap).

    Args:
        uv: (K, 2) query pixels, COLMAP convention (top-left pixel centre = (0.5, 0.5)).
        xyz: (K, 3) matching 3D map points, in world coordinates (metres after alignment).
        camera: the query camera (see load_camera).
        ransac_thresh: max reprojection error [px] for a pair to count as an inlier.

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
