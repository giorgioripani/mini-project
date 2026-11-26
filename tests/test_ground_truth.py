"""Evaluation against the REAL EDS ground truth (step 4): checks all conventions on real data.

Needs data/EDS/calib.yaml and data/EDS/01_peanuts_light/; every test is skipped without them.
Run with:  python tests/test_ground_truth.py   (or `pytest tests/` if pytest is installed)

Idea: build "perfect" estimates from the ground truth itself at the real frame times, push them
through the same path real results take (write_results -> file -> read_results -> pose_errors),
and check that the errors are ~0, then that known offsets come back exactly. A wrong unit,
quaternion order, camera-in-world vs world->camera, or cam0 vs cam1 would show up here.
"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from vamr.eds_io import DATA_ROOT, load_calib, load_frame_times, load_groundtruth
from vamr.evaluation import ground_truth, pose_errors, read_results, summarize
from vamr.pose import write_results

SEQ = "01_peanuts_light"
HAVE_DATA = (DATA_ROOT / "calib.yaml").exists() and (DATA_ROOT / SEQ / "stamped_groundtruth.txt").exists()
OUT = Path(__file__).resolve().parents[1] / "outputs" / "tests" / "ground_truth"

try:
    import pytest
    needs_data = pytest.mark.skipif(not HAVE_DATA, reason="EDS data not in data/EDS/")
except ImportError:  # plain `python tests/test_ground_truth.py`
    def needs_data(fn):
        return fn


def frame_queries(step=20):
    """Every `step`-th real frame time of the sequence, as {fake query name: t}."""
    t = load_frame_times(SEQ)
    return {f"{i:06d}.png": float(t[i]) for i in range(0, len(t), step)}


def gt_as_results(gt, times, offsets=None, rng=None):
    """World->camera poses taken from the GT itself; optionally moved by exact (m, deg) offsets."""
    poses = {}
    for k, (name, t) in enumerate(times.items()):
        try:
            R_world_cam, c = gt(t)
        except ValueError:
            continue  # no GT at that time
        R = R_world_cam.T
        if offsets is not None:
            dp, dr = offsets[k % len(offsets)]
            axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
            direction = rng.normal(size=3); direction /= np.linalg.norm(direction)
            R = Rotation.from_rotvec(np.radians(dr) * axis).as_matrix() @ R
            c = c + dp * direction
        poses[f"query_e2vid/{name}"] = {"R": R, "t": -R @ c}
    return poses


@needs_data
def test_perfect_poses_give_zero_error():
    OUT.mkdir(parents=True, exist_ok=True)
    gt, times = ground_truth(SEQ, "cam0"), frame_queries()
    write_results(gt_as_results(gt, times), OUT / "results_perfect.txt")
    df = pose_errors(read_results(OUT / "results_perfect.txt"), times, gt)
    ok = df[df["has_gt"]]
    assert len(ok) > 80 and ok["success"].all()
    assert ok["pos_err_m"].max() < 1e-6, ok["pos_err_m"].max()   # < 1 micrometre
    assert ok["rot_err_deg"].max() < 1e-5, ok["rot_err_deg"].max()


@needs_data
def test_known_offsets_come_back():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    gt, times = ground_truth(SEQ, "cam0"), frame_queries()
    offsets = [(0.0, 0.0), (0.03, 1.0), (0.2, 4.0)]  # (m, deg), cycled over the queries
    write_results(gt_as_results(gt, times, offsets, rng), OUT / "results_offsets.txt")
    df = pose_errors(read_results(OUT / "results_offsets.txt"), times, gt)
    df = df[df["has_gt"]].reset_index(drop=True)
    expected = [offsets[k % 3] for k in range(len(df))]
    assert np.allclose(df["pos_err_m"], [e[0] for e in expected], atol=1e-6)
    assert np.allclose(df["rot_err_deg"], [e[1] for e in expected], atol=1e-5)
    s = summarize(df)
    assert abs(s["recall"][(0.05, 2.0)] - np.mean([e[0] <= 0.05 and e[1] <= 2 for e in expected])) < 1e-12


@needs_data
def test_cam0_vs_cam1_differ_by_the_calibration():
    """Evaluating cam0 poses against the cam1 GT must show exactly the camera-to-camera offset."""
    T = load_calib()["T_cam1_cam0"]
    rot_deg = np.degrees(Rotation.from_matrix(T[:3, :3]).magnitude())
    shift_m = np.linalg.norm(T[:3, 3])
    times = frame_queries(step=100)
    cam0_poses = gt_as_results(ground_truth(SEQ, "cam0"), times)
    results = {n.split("/")[-1]: (p["R"], p["t"]) for n, p in cam0_poses.items()}
    df = pose_errors(results, times, ground_truth(SEQ, "cam1"))
    df = df[df["has_gt"]]
    assert np.allclose(df["rot_err_deg"], rot_deg, atol=1e-6)
    assert np.allclose(df["pos_err_m"], shift_m, atol=1e-9)
    print(f"  cam0 vs cam1: {rot_deg:.3f} deg, {1000 * shift_m:.2f} mm (from calib.yaml)")


@needs_data
def test_last_frame_is_outside_the_ground_truth():
    """In 01_peanuts_light the last frame is just after the last GT pose: it must be has_gt=False,
    not an exception."""
    t_frames, t_gt = load_frame_times(SEQ), load_groundtruth(SEQ)["t"]
    times = {"last.png": float(t_frames[-1]), "inside.png": float(t_frames[len(t_frames) // 2])}
    assert t_frames[-1] > t_gt[-1]
    df = pose_errors({}, times, ground_truth(SEQ)).set_index("name")
    assert not df.loc["last.png", "has_gt"] and df.loc["inside.png", "has_gt"]


if __name__ == "__main__":
    if not HAVE_DATA:
        print(f"SKIPPED: EDS data not found in {DATA_ROOT}")
    else:
        for name, fn in list(globals().items()):
            if name.startswith("test_") and callable(fn):
                fn()
                print(f"PASS {name}")
