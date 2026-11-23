"""
Alignment of the COLMAP map to the ground truth (GR).

SfM gives a map with an arbitrary scale, orientation and origin. align_model_to_gt finds the
similarity transform that moves it into the ground-truth frame, in metres:

    x_gt = s * R @ x_model + t

using both the camera centres and the camera orientations of the map frames.
Works with pycolmap 0.6, 3.x and 4.x.
"""

import csv
from pathlib import Path

import numpy as np
import pycolmap
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from vamr.eds_io import PoseInterpolator, load_groundtruth

REPO_ROOT = Path(__file__).resolve().parents[2]
WP1_DIR = REPO_ROOT / "outputs" / "wp1"


class Sim3:
    """
    This class represents a simililarity transformation 
    Similarity transform x_new = s * R @ x + t: 
    scale s, rotation R (3, 3), translation t (3,).
    """

    def __init__(self, s: float, R: np.ndarray, t: np.ndarray) -> None:
        # this is the builder which takes as input s,R and t
        self.s = float(s)
        self.R = np.asarray(R, dtype=float)
        self.t = np.asarray(t, dtype=float)

    def apply(self, points: np.ndarray) -> np.ndarray:
        """
        Transform points of shape (3,) or (N, 3).
        moving them in a new frame depending on how the class was built
        """
        return self.s * points @ self.R.T + self.t

    def matrix(self) -> np.ndarray:
        """
        Returns the (4, 4) matrix [[s R, t], [0, 1]]
        that can be used for the trasformations.
        """
        S = np.eye(4)
        S[:3, :3] = self.s * self.R
        S[:3, 3] = self.t
        return S



def load_map_frame_times(path: str | Path = WP1_DIR / "map_frames.csv") -> dict[str, float]:
    """
    Read map_frames.csv (columns name, t) into {image name: time in seconds}.
    """
    with open(path, newline="") as file:
        return {row["name"]: float(row["t"]) for row in csv.DictReader(file)}


def model_camera_poses(model: pycolmap.Reconstruction) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Pose of every registered image of a COLMAP model, as {image name: (R_world_cam (3, 3), c (3,))}.
    COLMAP stores world-to-camera poses (x_cam = R x_world + t), so R_world_cam = R.T and c = -R.T t.
    """
    poses = {}
    for image in _registered_images(model):
        R_cam_world, t_cam_world = _cam_from_world(image)
        poses[image.name] = (R_cam_world.T, -R_cam_world.T @ t_cam_world)
    return poses


def umeyama(src: np.ndarray, dst: np.ndarray) -> Sim3:
    """Closed-form similarity that best maps the points src (N, 3) onto dst (N, 3), in least squares."""
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    Sigma = dst_c.T @ src_c / len(src)
    U, D, Vt = np.linalg.svd(Sigma)
    S = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])

    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / np.mean(np.sum(src_c**2, axis=1))
    t = mu_dst - s * R @ mu_src
    return Sim3(s, R, t)


def alignment_errors(
    sim: Sim3, c_model: np.ndarray, R_model: np.ndarray, c_gt: np.ndarray, R_gt: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Position error (N,) in metres and rotation error (N,) in degrees of every camera after alignment."""
    pos_err = np.linalg.norm(sim.apply(c_model) - c_gt, axis=1)
    R_diff = np.transpose(R_gt, (0, 2, 1)) @ sim.R @ R_model
    rot_err = np.degrees(Rotation.from_matrix(R_diff).magnitude())
    return pos_err, rot_err


def refine(
    sim: Sim3,
    c_model: np.ndarray,
    R_model: np.ndarray,
    c_gt: np.ndarray,
    R_gt: np.ndarray,
    rot_weight: float = 1.0,
) -> Sim3:
    """
    Improve sim with least squares on the camera centres and orientations together.
    Every camera gives 3 position residuals (metres) and 3 rotation residuals (radians * rot_weight),
    so rot_weight = 1 m/rad makes 1 degree of rotation error count like 1.7 cm of position error.
    """
    R_gt_inv = Rotation.from_matrix(R_gt).inv()
    rot_model = Rotation.from_matrix(R_model)

    def residuals(x: np.ndarray) -> np.ndarray:
        R = Rotation.from_rotvec(x[:3])
        candidate = Sim3(np.exp(x[6]), R.as_matrix(), x[3:6])
        pos_res = candidate.apply(c_model) - c_gt
        rot_res = (R_gt_inv * R * rot_model).as_rotvec() * rot_weight
        return np.concatenate([pos_res.ravel(), rot_res.ravel()])

    x0 = np.concatenate([Rotation.from_matrix(sim.R).as_rotvec(), sim.t, [np.log(sim.s)]])
    x = least_squares(residuals, x0).x
    return Sim3(np.exp(x[6]), Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6])


def align_model_to_gt(
    model: pycolmap.Reconstruction,
    frame_time: dict[str, float],
    gt: PoseInterpolator | dict[str, np.ndarray],
    rot_weight: float = 1.0,
    outlier_factor: float = 3.0,
    min_outlier_error: float = 0.05,
) -> dict:
    """
    Similarity transform that puts the COLMAP map in the ground-truth frame, in metres.

    model:      COLMAP reconstruction of the map (pycolmap.Reconstruction)
    frame_time: {image name: time in seconds} of the map images (load_map_frame_times)
    gt:         PoseInterpolator of the camera that took the map images, or the dictionary of
                load_groundtruth (then the poses of cam0 are used)

    Steps: Umeyama on the camera centres, then least squares on centres and orientations together,
    then the same again without the outliers (position error > outlier_factor * median and
    > min_outlier_error metres).

    Returns a dictionary:
        "sim":     Sim3, with x_gt = sim.s * sim.R @ x_model + sim.t
        "names":   (N,) names of the images used
        "pos_err": (N,) position error of every camera after alignment, metres
        "rot_err": (N,) rotation error of every camera after alignment, degrees
        "inlier":  (N,) True for the cameras used in the final fit
    """
    if not isinstance(gt, PoseInterpolator):
        gt = PoseInterpolator(gt)

    times_by_file = {Path(name).name: t for name, t in frame_time.items()}
    names, c_model, R_model, times = [], [], [], []
    for name, (R_world_cam, c) in model_camera_poses(model).items():
        t = times_by_file.get(Path(name).name)
        if t is None or not gt.t_start <= t <= gt.t_end:
            continue
        names.append(name)
        R_model.append(R_world_cam)
        c_model.append(c)
        times.append(t)

    if len(names) < 3:
        raise ValueError(f"only {len(names)} map images have both a pose and a ground-truth time")

    c_model = np.array(c_model)
    R_model = np.array(R_model)
    R_gt, c_gt = gt(np.array(times))

    inlier = np.ones(len(names), dtype=bool)
    for _ in range(2):
        sim = umeyama(c_model[inlier], c_gt[inlier])
        sim = refine(sim, c_model[inlier], R_model[inlier], c_gt[inlier], R_gt[inlier], rot_weight)
        pos_err, rot_err = alignment_errors(sim, c_model, R_model, c_gt, R_gt)
        threshold = max(outlier_factor * np.median(pos_err), min_outlier_error)
        inlier = pos_err <= threshold

    return {"sim": sim, "names": np.array(names), "pos_err": pos_err, "rot_err": rot_err, "inlier": inlier}


def transform_model(model: pycolmap.Reconstruction, sim: Sim3) -> None:
    """Apply sim to the model in place: 3D points and camera poses move into the new frame."""
    quat_xyzw = Rotation.from_matrix(sim.R).as_quat()
    model.transform(pycolmap.Sim3d(sim.s, pycolmap.Rotation3d(quat_xyzw), sim.t))


def alignment_report(result: dict) -> str:
    """Text for alignment.txt: scale and residuals of the alignment."""
    sim = result["sim"]
    inlier = result["inlier"]
    pos_cm = result["pos_err"][inlier] * 100
    rot_deg = result["rot_err"][inlier]
    lines = [
        f"scale {sim.s:.6f}",
        f"cameras used {inlier.sum()} of {len(inlier)}",
        f"position residual median {np.median(pos_cm):.2f} cm, max {pos_cm.max():.2f} cm",
        f"rotation residual median {np.median(rot_deg):.3f} deg, max {rot_deg.max():.3f} deg",
        "similarity x_gt = s R x_model + t, as a 4x4 matrix [[s R, t], [0, 1]]:",
    ]
    lines += [" ".join(f"{value: .9f}" for value in row) for row in sim.matrix()]
    outliers = result["names"][~inlier]
    if len(outliers):
        lines.append("outliers: " + " ".join(outliers))
    return "\n".join(lines) + "\n"


def align_map(
    sfm_dir: str | Path = WP1_DIR / "sfm",
    out_dir: str | Path = WP1_DIR / "sfm_aligned",
    frames_csv: str | Path = WP1_DIR / "map_frames.csv",
    report_path: str | Path = WP1_DIR / "alignment.txt",
    seq: str = "01_peanuts_light",
) -> dict:
    """Align the SfM map of WP1 to the ground truth and write sfm_aligned/ and alignment.txt."""
    model = pycolmap.Reconstruction(str(sfm_dir))
    result = align_model_to_gt(model, load_map_frame_times(frames_csv), load_groundtruth(seq))

    transform_model(model, result["sim"])
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.write(str(out_dir))

    report = alignment_report(result)
    Path(report_path).write_text(report)
    print(report)
    return result


def _registered_images(model: pycolmap.Reconstruction) -> list:
    if hasattr(model, "reg_image_ids"):
        return [model.images[image_id] for image_id in model.reg_image_ids()]
    return [image for image in model.images.values() if image.has_pose]


def _cam_from_world(image) -> tuple[np.ndarray, np.ndarray]:
    if not hasattr(image, "cam_from_world"):
        return np.asarray(image.rotmat()), np.asarray(image.tvec)

    cam_from_world = image.cam_from_world
    if callable(cam_from_world):
        cam_from_world = cam_from_world()
    return np.asarray(cam_from_world.rotation.matrix()), np.asarray(cam_from_world.translation)


if __name__ == "__main__":
    align_map()
