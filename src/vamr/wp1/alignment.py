"""
Alignment of the COLMAP map to the ground truth (GR).

SfM gives a map with an arbitrary scale, orientation and origin. align_model_to_gt finds the
similarity transform that moves it into the ground-truth frame, in metres:

    x_gt = s * R @ x_model + t

using both the camera centres and the camera orientations of the map frames.
Written for pycolmap >= 3.13, the version required by hloc.
"""

import csv
from pathlib import Path

import numpy as np
import pycolmap
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from vamr.eds_io import PoseInterpolator, load_calib, load_groundtruth
from vamr.maps import DEFAULT_MAP, map_dir

REPO_ROOT = Path(__file__).resolve().parents[3]
WP1_DIR = map_dir(DEFAULT_MAP)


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
    this creates a dictionary that connects every image to its timestamps 
    map_frames.csv contains both the images for the sfm and the heldout images
    """
    with open(path, newline="") as file:
        return {row["name"]: float(row["t"]) for row in csv.DictReader(file)}


def model_camera_poses(model: pycolmap.Reconstruction) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Pose of every registered image of a COLMAP model, as {image name: (R_world_cam (3, 3), c (3,))}.
    COLMAP stores world-to-camera poses (x_cam = R x_world + t), so R_world_cam = R.T and c = -R.T t.
    """
    poses = {}
    for image_id in model.reg_image_ids():# we read all the registred IDs
        image = model.images[image_id]
        cam_from_world = image.cam_from_world()
        R_cam_world = cam_from_world.rotation.matrix()
        t_cam_world = cam_from_world.translation
        poses[image.name] = (R_cam_world.T, -R_cam_world.T @ t_cam_world)# we create for every function the pose which is a tuple of R_world_cam and t_world_cam
    return poses


def umeyama(src: np.ndarray, dst: np.ndarray) -> Sim3:
    """
    Closed-form similarity that best maps the points src (N, 3) onto dst (N, 3), in least squares.
    src: camera positions obtained by the sfm 
    dst:gt camera centers
    """
    # i do the mean value of both with the values on the rows
    mu_src = src.mean(axis=0)# average position of the src
    mu_dst = dst.mean(axis=0)# average position of the dst

    # iget the values with mean zero 
    src_c = src - mu_src
    dst_c = dst - mu_dst

    Sigma = dst_c.T @ src_c / len(src)# we obtain in this way the covariance matrix( since covariance is the average of products)
    U, D, Vt = np.linalg.svd(Sigma)# i do the svd on sigma 
    S = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])# from the result on sigma i can compute S

    R = U @ S @ Vt# this the formula that comes out for R
    s = np.trace(np.diag(D) @ S) / np.mean(np.sum(src_c**2, axis=1))# this is the formula to get s
    t = mu_dst - s * R @ mu_src# from r and s i get t
    return Sim3(s, R, t)


def alignment_errors(
    sim: Sim3, c_model: np.ndarray, R_model: np.ndarray, c_gt: np.ndarray, R_gt: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    after applying sim, gives each camera's position error (metres) and rotation error (degrees) against the GT.
    c_model, shape (N, 3): row i is the centre of camera i in the map's coordinates (arbitrary scale and axes).
    R_model, shape (N, 3, 3): matrix i is the camera→world rotation of camera i in the map's coordinates, R^T of COLMAP's pose
    """
    pos_err = np.linalg.norm(sim.apply(c_model) - c_gt, axis=1)
    R_diff = np.transpose(R_gt, (0, 2, 1)) @ sim.R @ R_model
    rot_err = np.degrees(Rotation.from_matrix(R_diff).magnitude())
    return pos_err, rot_err


def refine(
    sim: Sim3,# it starts from udeyama
    c_model: np.ndarray,# position cameras is sfm
    R_model: np.ndarray,# orientation cameras in sfm
    c_gt: np.ndarray,# position cameras is gt
    R_gt: np.ndarray,# orientation cameras in sfm
    rot_weight: float = 1.0,
) -> Sim3:
    """
    Improve sim with least squares on the camera centres and orientations together.
    Every camera gives 3 position residuals (metres) and 3 rotation residuals (radians * rot_weight),
    so rot_weight = 1 m/rad makes 1 degree of rotation error count like 1.7 cm of position error.
    """
    # it creates scipy object that contains the N rotations and then inverts them 
    R_gt_inv = Rotation.from_matrix(R_gt).inv()# for the gt it also has to reverse it so it is the same as the R_model 
    rot_model = Rotation.from_matrix(R_model)

    def residuals(x: np.ndarray) -> np.ndarray:
        R = Rotation.from_rotvec(x[:3])# turns the first three numbers of the input x in a rotation
        candidate = Sim3(np.exp(x[6]), R.as_matrix(), x[3:6])# builds the similarity with the other 4 elements of x, the scale is stored as exponential so it is always positive
        pos_res = candidate.apply(c_model) - c_gt#we use the similarity on c_model and compute the position of the center error
        rot_res = (R_gt_inv * R * rot_model).as_rotvec() * rot_weight# we compute the rotation error, Multiplying by the inverse of the true orientation leaves only the error rotation, which is the identity if they agree
        return np.concatenate([pos_res.ravel(), rot_res.ravel()]) # we return the error flattened with ravel(), goes from 3xN to 3N

    x0 = np.concatenate([Rotation.from_matrix(sim.R).as_rotvec(), sim.t, [np.log(sim.s)]])# we transform sim which will be udeyama in the x initial guess
    x = least_squares(residuals, x0).x# we do the least square estimation and extract the value we liked
    return Sim3(np.exp(x[6]), Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6])# we return the similarity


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
                load_groundtruth (the GT is cam1, converted to cam0 with T_cam1_cam0)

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
        T_cam1_cam0 = load_calib()["T_cam1_cam0"]
        gt = PoseInterpolator(gt, np.linalg.inv(T_cam1_cam0))# we move the GT so it is posed in the RGB camera

    times_by_file = {Path(name).name: t for name, t in frame_time.items()}# creates a new dictionary in which the key is the photo name, not the path
    names, c_model, R_model, times = [], [], [], []# we initialize these lists
    for name, (R_world_cam, c) in model_camera_poses(model).items():# from the model we extract the position + orientation of all the cameras centers
        t = times_by_file.get(Path(name).name)# we get the timestamp
        if t is None or not gt.t_start <= t <= gt.t_end:
            continue
        # we fill the lists with the parameters with all the frames in the camera frames
        names.append(name)
        R_model.append(R_world_cam)
        c_model.append(c)
        times.append(t)

    if len(names) < 3:
        raise ValueError(f"only {len(names)} map images have both a pose and a ground-truth time")# since it is taken from the csv file it is the data that has both ground truth and pose

    # we transform in numpy array
    c_model = np.array(c_model)
    R_model = np.array(R_model)
    R_gt, c_gt = gt(np.array(times))# from the gt function i get the interpolation of the ground truth with the timestamp

    inlier = np.ones(len(names), dtype=bool)
    for _ in range(2):
        sim = umeyama(c_model[inlier], c_gt[inlier])# i do the udeyama initial guess
        sim = refine(sim, c_model[inlier], R_model[inlier], c_gt[inlier], R_gt[inlier], rot_weight)# i refine 
        pos_err, rot_err = alignment_errors(sim, c_model, R_model, c_gt, R_gt)#i compute the error after the refinment
        threshold = max(outlier_factor * np.median(pos_err), min_outlier_error)# if the error is too big i call it an outlier
        inlier = pos_err <= threshold# we define this bool to see if one frame is an outlier or not

    return {"sim": sim, "names": np.array(names), "pos_err": pos_err, "rot_err": rot_err, "inlier": inlier}


def transform_model(model: pycolmap.Reconstruction, sim: Sim3) -> None:
    """
    Apply sim to the model, it doesn't return anything but changes the instance of the model so now i has the similarity transform applied
    """
    quat_xyzw = Rotation.from_matrix(sim.R).as_quat()# i transform sim R of the similarity transform in a quaternion 
    model.transform(pycolmap.Sim3d(sim.s, pycolmap.Rotation3d(quat_xyzw), sim.t))# i apply the similarity transform to the model


def alignment_report(result: dict) -> str:#takes as input the result dictionary and uses it to create the report
    """
    Text for alignment.txt: scale and residuals of the alignment.
    """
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
    sfm_dir: str | Path = WP1_DIR / "sfm",# the directory of the sfm folder
    out_dir: str | Path = WP1_DIR / "sfm_aligned",# where to write the aligned map
    frames_csv: str | Path = WP1_DIR / "map_frames.csv",# the directory of map_frames.csv
    report_path: str | Path = WP1_DIR / "alignment.txt",#where to write the report
    seq: str = "01_peanuts_light",# the sequence
    rot_weight: float = 1.0,
    outlier_factor: float = 3.0,
    min_outlier_error: float = 0.05,
    camera: str = "cam0",
) -> dict:# returns the result dictionary
    """
    Align the SfM map of WP1 to the ground truth and write sfm_aligned/ and alignment.txt.
    camera: camera that took the map images, "cam0" (RGB frames: GT converted with T_cam1_cam0) or "cam1"
    (E2VID images: the EDS ground truth is already the pose of cam1).
    """
    model = pycolmap.Reconstruction(str(sfm_dir))
    gt = load_groundtruth(seq)
    if camera == "cam1":
        gt = PoseInterpolator(gt)
    elif camera != "cam0":
        raise ValueError(f"camera must be 'cam0' or 'cam1', got {camera!r}")
    result = align_model_to_gt(model, load_map_frame_times(frames_csv), gt,
                               rot_weight=rot_weight, outlier_factor=outlier_factor, min_outlier_error=min_outlier_error)

    transform_model(model, result["sim"])
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.write(str(out_dir))# writes the colmap binary file 

    report = alignment_report(result)# writes the report
    Path(report_path).write_text(report)# puts the report in the folder
    print(report)# also prints the report and return the result
    return result


if __name__ == "__main__":
    align_map()# this makes the file start
