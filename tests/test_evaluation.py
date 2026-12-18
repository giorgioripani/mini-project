"""Tests for results I/O (vamr.pose.write_results) and evaluation (vamr.evaluation).

Run with:  python tests/test_evaluation.py   (or `pytest tests/` if pytest is installed)
"""
import pathlib
import pickle
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

from vamr.evaluation import (
    format_summary, load_frame_times_csv, load_hloc_num_inliers, load_query_times, plot_errors_over_time,
    pose_errors, read_results, rotation_error_deg, summarize,
)
from vamr.pose import camera_center, qvec_to_rotmat, rotmat_to_qvec, write_results

# Test outputs go to <repo>/outputs/tests/evaluation/ (outputs/ is git-ignored). Files are
# overwritten on every run, so nothing accumulates, on any OS.
TMP = Path(__file__).resolve().parents[1] / "outputs" / "tests" / "evaluation"
TMP.mkdir(parents=True, exist_ok=True)


def random_pose(rng):
    """Random world->camera pose (R, t)."""
    R = Rotation.random(random_state=rng).as_matrix()
    return R, -R @ rng.uniform(-5, 5, 3)


# --- quaternions and results files ----------------------------------------------------------

def test_quaternion_order_is_w_first():
    # 90 deg about z: (qw, qx, qy, qz) = (cos 45, 0, 0, sin 45)
    R = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    assert np.allclose(rotmat_to_qvec(R), [np.sqrt(0.5), 0, 0, np.sqrt(0.5)])
    assert np.allclose(qvec_to_rotmat([np.sqrt(0.5), 0, 0, np.sqrt(0.5)]), R)


def test_write_then_read_roundtrip():
    rng = np.random.default_rng(0)
    poses = {f"query_e2vid/{i:06d}.png": dict(zip("Rt", random_pose(rng))) for i in range(10)}
    poses["query_e2vid/000099.png"] = None  # failed query
    path = TMP / "results_roundtrip.txt"
    write_results(poses, path)

    results = read_results(path)
    assert set(results) == {f"{i:06d}.png" for i in range(10)}  # basenames, failure left out
    for name, pose in poses.items():
        if pose is None:
            continue
        R, t = results[name.split("/")[-1]]
        assert np.allclose(R, pose["R"], atol=1e-12) and np.allclose(t, pose["t"], atol=1e-12)


def test_reads_files_written_by_hloc():
    """Our reader must understand hloc's results files (same quaternion order and naming)."""
    from hloc.utils.io import write_poses

    rng = np.random.default_rng(1)
    gt = {f"query_e2vid/{i:06d}.png": random_pose(rng) for i in range(5)}
    rigid = {name: pycolmap.Rigid3d(pycolmap.Rotation3d(R), t) for name, (R, t) in gt.items()}
    path = TMP / "results_hloc.txt"
    write_poses(rigid, str(path), prepend_camera_name=False)

    results = read_results(path)
    for name, (R, t) in gt.items():
        R_read, t_read = results[name.split("/")[-1]]
        assert np.allclose(R_read, R, atol=1e-6) and np.allclose(t_read, t, atol=1e-6)


# --- errors -----------------------------------------------------------------------------------

def perturb(R, t, dpos_m, drot_deg, rng):
    """Same camera, moved by exactly dpos_m and rotated by exactly drot_deg (random directions)."""
    axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
    direction = rng.normal(size=3); direction /= np.linalg.norm(direction)
    R_new = Rotation.from_rotvec(np.radians(drot_deg) * axis).as_matrix() @ R
    c_new = camera_center(R, t) + dpos_m * direction
    return R_new, -R_new @ c_new


def make_gt(rng, n):
    """n queries at times 0.1, 0.2, ...; GT as a callable like PoseInterpolator (camera-in-world)."""
    times = {f"{i:06d}.png": 0.1 * (i + 1) for i in range(n)}
    gt_w2c = {t: random_pose(rng) for t in times.values()}

    def gt_pose(t):
        R, tvec = gt_w2c[t]
        return R.T, camera_center(R, tvec)  # (R_world_cam, c)

    return times, gt_w2c, gt_pose


def test_errors_match_known_perturbations():
    rng = np.random.default_rng(2)
    times, gt_w2c, gt_pose = make_gt(rng, 4)
    offsets = [(0.0, 0.0), (0.03, 1.0), (0.2, 4.0), (1.5, 30.0)]  # (m, deg)
    results = {name: perturb(*gt_w2c[t], dp, dr, rng)
               for (name, t), (dp, dr) in zip(times.items(), offsets)}

    df = pose_errors(results, times, gt_pose)
    assert np.allclose(df["pos_err_m"], [o[0] for o in offsets], atol=1e-9)
    assert np.allclose(df["rot_err_deg"], [o[1] for o in offsets], atol=1e-6)
    assert df["success"].all()


def test_rotation_error_formula():
    R = Rotation.random(random_state=3).as_matrix()
    assert rotation_error_deg(R, R) < 1e-6
    R2 = Rotation.from_euler("x", 180, degrees=True).as_matrix() @ R
    assert abs(rotation_error_deg(R2, R) - 180) < 1e-6


def test_failures_count_against_recall():
    rng = np.random.default_rng(4)
    times, gt_w2c, gt_pose = make_gt(rng, 10)
    names = list(times)
    # 0-3: 1 cm / 0.5 deg (pass all thresholds)   4-5: 8 cm / 3 deg (pass only 10cm,5deg and up)
    # 6: 50 cm (passes none)   7: hloc-style fallback pose with 0 inliers   8: too few inliers
    # 9: missing from results
    spec = {0: (0.01, 0.5), 1: (0.01, 0.5), 2: (0.01, 0.5), 3: (0.01, 0.5),
            4: (0.08, 3.0), 5: (0.08, 3.0), 6: (0.5, 1.0), 7: (0.01, 0.5), 8: (0.01, 0.5)}
    results = {names[i]: perturb(*gt_w2c[times[names[i]]], dp, dr, rng) for i, (dp, dr) in spec.items()}
    num_inliers = {n: 100 for n in names}
    num_inliers[names[7]] = 0   # PnP failed, hloc wrote a fallback pose anyway
    num_inliers[names[8]] = 5   # below min_inliers

    df = pose_errors(results, times, gt_pose, num_inliers=num_inliers, min_inliers=10)
    assert list(df["success"]) == [True] * 7 + [False] * 3
    assert not df.loc[9, "has_pose"] and np.isnan(df.loc[9, "pos_err_m"])

    s = summarize(df)
    assert s["num_queries"] == 10 and s["num_success"] == 7
    assert s["recall"][(0.05, 2.0)] == 0.4    # 4 of 10, not 4 of 7
    assert s["recall"][(0.10, 5.0)] == 0.6
    assert s["recall"][(0.25, 10.0)] == 0.6
    assert abs(s["median_pos_err_m"] - 0.01) < 1e-9  # median over the 7 successes
    print(format_summary(s, title="example summary"))


def test_queries_without_ground_truth_are_left_out():
    rng = np.random.default_rng(6)
    times, gt_w2c, inner = make_gt(rng, 5)
    names = list(times)
    t_outside = times[names[4]]

    def gt_pose(t):  # like PoseInterpolator: raises outside the GT time range
        if t == t_outside:
            raise ValueError("time outside the ground truth")
        return inner(t)

    # 0-2 accurate, 3 inaccurate (50 cm), 4 has a pose but no GT at its time
    spec = {0: (0.01, 0.5), 1: (0.01, 0.5), 2: (0.01, 0.5), 3: (0.5, 1.0), 4: (0.01, 0.5)}
    results = {names[i]: perturb(*gt_w2c[times[names[i]]], dp, dr, rng) for i, (dp, dr) in spec.items()}
    df = pose_errors(results, times, gt_pose)

    assert list(df["has_gt"]) == [True, True, True, True, False]
    assert not df.loc[4, "success"] and np.isnan(df.loc[4, "pos_err_m"])
    s = summarize(df)
    assert s["num_queries"] == 4 and s["num_no_gt"] == 1
    assert s["recall"][(0.05, 2.0)] == 0.75  # 3 of 4: the query without GT is not in the denominator
    assert "not evaluated" in format_summary(s)
    plot_errors_over_time(df, TMP / "errors_no_gt.png")  # must not fail on NaN rows


def test_load_frame_times_csv_keeps_held_out_frames():
    path = TMP / "map_frames.csv"
    path.write_text("name,t\nmap/frame_0000000000.png,10.0\n"
                    "query_frames/frame_0000000005.png,10.5\nmap/frame_0000000010.png,11.0\n")
    assert load_frame_times_csv(path) == {"frame_0000000005.png": 10.5}
    assert len(load_frame_times_csv(path, prefix="map/")) == 2


# --- other inputs -----------------------------------------------------------------------------

def test_load_query_times_uses_t_end_and_basenames():
    path = TMP / "query_times.csv"
    path.write_text("name,t_start,t_end,n_events\n"
                    "query_e2vid/000000.png,1.00,1.05,50000\n"
                    "query_e2vid/000001.png,1.05,1.10,50000\n")
    assert load_query_times(path) == {"000000.png": 1.05, "000001.png": 1.10}


def test_load_hloc_logs():
    """Same structure as the logs hloc's localize_sfm pickles (with and without clustering)."""
    logs = {"loc": {
        "query_e2vid/000000.png": {"PnP_ret": {"num_inliers": 57}, "covisibility_clustering": False},
        "query_e2vid/000001.png": {"PnP_ret": None, "covisibility_clustering": False},
        "query_e2vid/000002.png": {"best_cluster": 1, "covisibility_clustering": True,
                                   "log_clusters": [{"PnP_ret": None}, {"PnP_ret": {"num_inliers": 33}}]},
        "query_e2vid/000003.png": {"best_cluster": None, "covisibility_clustering": True,
                                   "log_clusters": [{"PnP_ret": None}]},
    }}
    path = TMP / "results.txt_logs.pkl"
    path.write_bytes(pickle.dumps(logs))
    assert load_hloc_num_inliers(path) == {"000000.png": 57, "000001.png": 0,
                                           "000002.png": 33, "000003.png": 0}


def test_load_hloc_logs_from_another_os():
    """Logs pickled on Windows contain WindowsPath objects (and PosixPath on macOS/Linux): both load everywhere."""
    class Foreign:  # pickles as a path of the given class, without creating one on this OS
        def __init__(self, cls):
            self.cls = cls

        def __reduce__(self):
            return self.cls, ("outputs", "wp1", "feats.h5")

    path = TMP / "foreign_logs.pkl"
    for cls in (pathlib.WindowsPath, pathlib.PosixPath):
        path.write_bytes(pickle.dumps({"features": Foreign(cls), "loc": {
            "query_e2vid/000000.png": {"PnP_ret": {"num_inliers": 57}, "covisibility_clustering": False}}}))
        assert load_hloc_num_inliers(path) == {"000000.png": 57}


def test_plot_is_written():
    rng = np.random.default_rng(5)
    times, gt_w2c, gt_pose = make_gt(rng, 30)
    results = {n: perturb(*gt_w2c[t], rng.uniform(0.005, 0.3), rng.uniform(0.1, 8), rng)
               for n, t in list(times.items())[:25]}  # last 5 fail
    df = pose_errors(results, times, gt_pose)
    out = TMP / "errors.png"
    plot_errors_over_time(df, out, title="synthetic")
    assert out.stat().st_size > 0


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print(f"(files written to {TMP})")
