"""Synthetic tests for vamr.pose.estimate_pose: known pose, pixel noise, outliers.

Run with:  python tests/test_pose.py   (or `pytest tests/` if pytest is installed)
"""
import numpy as np
from scipy.spatial.transform import Rotation

from vamr.pose import camera_center, camera_from_tokens, estimate_pose

# A plausible undistorted 640x480 camera, same format as map_camera.txt
CAMERA = camera_from_tokens("PINHOLE 640 480 550.0 550.0 320.0 240.0".split())
W, H = 640, 480


def rotation_error_deg(R_est, R_gt):
    cos = (np.trace(R_est @ R_gt.T) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def make_scene(rng, n_points=500, noise_px=1.0, outlier_ratio=0.3):
    """Random world->camera pose, and 2D-3D pairs seen by it (some corrupted)."""
    R = Rotation.random(random_state=rng).as_matrix()
    c = rng.uniform(-5, 5, size=3)  # camera centre in world [m]
    t = -R @ c

    # Sample pixels inside the image and depths 2-10 m (like an indoor scene), back-project.
    fx, fy, cx, cy = CAMERA.params
    uv_true = rng.uniform([0, 0], [W, H], size=(n_points, 2))
    depth = rng.uniform(2.0, 10.0, size=n_points)
    X_cam = np.column_stack([(uv_true[:, 0] - cx) / fx, (uv_true[:, 1] - cy) / fy, np.ones(n_points)])
    X_cam *= depth[:, None]
    xyz = (X_cam - t) @ R  # = R^T (X_cam - t), i.e. camera -> world

    uv = uv_true + rng.normal(0, noise_px, size=uv_true.shape)
    is_outlier = rng.random(n_points) < outlier_ratio
    uv[is_outlier] = rng.uniform([0, 0], [W, H], size=(is_outlier.sum(), 2))  # wrong matches
    return R, t, uv, xyz, is_outlier


def test_recovers_pose_with_noise_and_outliers():
    rng = np.random.default_rng(0)
    for trial in range(20):
        R_gt, t_gt, uv, xyz, is_outlier = make_scene(rng)
        ret = estimate_pose(uv, xyz, CAMERA)
        assert ret is not None, f"trial {trial}: no pose"

        pos_err = np.linalg.norm(camera_center(ret["R"], ret["t"]) - camera_center(R_gt, t_gt))
        rot_err = rotation_error_deg(ret["R"], R_gt)
        assert pos_err < 0.01, f"trial {trial}: position error {pos_err * 1000:.2f} mm"
        assert rot_err < 0.1, f"trial {trial}: rotation error {rot_err:.4f} deg"

        # Inlier mask should separate true matches from wrong ones. A few random "outliers"
        # land within the 12 px threshold by chance, so allow a small margin.
        mask = ret["inlier_mask"]
        assert mask.shape == (len(uv),) and mask.dtype == bool
        assert mask[~is_outlier].mean() > 0.99, f"trial {trial}: true matches rejected"
        assert mask[is_outlier].mean() < 0.05, f"trial {trial}: outliers accepted"
        assert ret["num_inliers"] == mask.sum()


def test_exact_data_gives_exact_pose():
    rng = np.random.default_rng(1)
    R_gt, t_gt, uv, xyz, _ = make_scene(rng, noise_px=0.0, outlier_ratio=0.0)
    ret = estimate_pose(uv, xyz, CAMERA)
    assert np.allclose(ret["R"], R_gt, atol=1e-8)
    assert np.allclose(ret["t"], t_gt, atol=1e-6)


def test_too_few_points_returns_none():
    rng = np.random.default_rng(2)
    _, _, uv, xyz, _ = make_scene(rng, n_points=3, outlier_ratio=0.0)
    assert estimate_pose(uv, xyz, CAMERA) is None
    assert estimate_pose(np.zeros((0, 2)), np.zeros((0, 3)), CAMERA) is None


def test_mismatched_lengths_raise():
    try:
        estimate_pose(np.zeros((10, 2)), np.zeros((9, 3)), CAMERA)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def report_accuracy(n_trials=50):
    """Print error statistics (not a test): how accurate is the pose on this synthetic setup?"""
    rng = np.random.default_rng(42)
    pos, rot = [], []
    for _ in range(n_trials):
        R_gt, t_gt, uv, xyz, _ = make_scene(rng)
        ret = estimate_pose(uv, xyz, CAMERA)
        pos.append(np.linalg.norm(camera_center(ret["R"], ret["t"]) - camera_center(R_gt, t_gt)))
        rot.append(rotation_error_deg(ret["R"], R_gt))
    pos_mm, rot = np.array(pos) * 1000, np.array(rot)
    print(f"{n_trials} trials, 500 pairs, 1 px noise, 30% outliers:")
    print(f"  position error: median {np.median(pos_mm):.2f} mm, max {pos_mm.max():.2f} mm")
    print(f"  rotation error: median {np.median(rot):.4f} deg, max {rot.max():.4f} deg")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    report_accuracy()
