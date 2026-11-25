"""
Readers for the EDS dataset (README_roles.md, Person 2).

Everything returned here uses the conventions of README_roles.md:
    - time in seconds
    - cam0 = frame (RGB) camera, cam1 = event camera

Default data location: <repo>/data/EDS/<sequence>/ and <repo>/data/EDS/calib.yaml
"""

import bisect
from pathlib import Path

import h5py
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data" / "EDS"
DEFAULT_CALIB = DATA_ROOT / "calib.yaml"


class CamData:
    """Intrinsics of one camera: K (3, 3), distortion D (4,) radtan = OpenCV (k1, k2, p1, p2), size (W, H)."""

    def __init__(self, K: np.ndarray, D: np.ndarray, size: tuple[int, int]) -> None:
        self.K = K
        self.D = D
        self.size = size


def load_calib(path: str | Path = DEFAULT_CALIB) -> dict[str, CamData | np.ndarray]:
    """
    Read a Kalibr calibration file (for EDS: calib.yaml), with any number of cameras.

    Returns a dictionary with, for every camera "camN" in the file:
        "camN":           CamData of that camera
        "T_camN_camN-1":  (4, 4) transform from the previous camera to camN coordinates
                          (Kalibr's T_cn_cnm1), only for N >= 1:  p_camN = T @ p_camN-1
    For EDS: "cam0" = frame camera, "cam1" = event camera, "T_cam1_cam0".
    """
    with open(path) as file:
        calib = yaml.safe_load(file)
        #it loads the yaml file inside the calib, which now becomes a dictionary
        # the dictionary contains two keys cam 0 and cam1 which both contain another two dictionaries

    out = {}
    prev = None
    for name, cam in calib.items():
        if not name.startswith("cam"):# if the name doesn't start with cam ( which is the Kalibr standard) we skip it 
            continue

        fx, fy, cx, cy = cam["intrinsics"]# we load the instrisics from the dictionary 
        K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1],
        ])# use the instrinsics to build K
        D = np.array(cam["distortion_coeffs"])
        W, H = cam["resolution"]
        out[name] = CamData(K, D, (W, H))

        if "T_cn_cnm1" in cam and prev is not None:
            out[f"T_{name}_{prev}"] = np.array(cam["T_cn_cnm1"])

        prev = name

    return out


def frame_name(i: int) -> str:
    """File name of frame i in <sequence>/images/, e.g. 40 -> 'frame_0000000040.png'."""
    return f"frame_{i:010d}.png"


def load_frame_times(seq: str="01_peanuts_light", data_root: str | Path = DATA_ROOT) -> np.ndarray:
    """
    Time of every frame of a sequence( like 01_peanuts_light), in seconds.
    default seq ="01_peanuts_light"

    Reads <data_root>/<seq>/images_timestamps.txt (which contains for every frame its timestamp, in microseconds).
    Returns an array of shape (F,), in which every element i is the time of frame_name(i) in seconds.
    """
    t_us = np.loadtxt(Path(data_root) / seq / "images_timestamps.txt", dtype=np.int64)
    return t_us.astype(np.float64) * 1e-6



def load_groundtruth(seq: str="01_peanuts_light", data_root: str | Path = DATA_ROOT) -> dict[str, np.ndarray]:
    """
    Ground-truth poses of the event camera (cam1), from <data_root>/<seq>/stamped_groundtruth.txt.
    default seq ="01_peanuts_light"

    Returns a dictionary with three keys and each key has inside a list with the groundtruth at every timestamp:
        "t": (N,)    time in seconds
        "c": (N, 3)  camera centre in world coordinates
        "q": (N, 4)  camera-to-world rotation as a quaternion (qx, qy, qz, qw)
    """
    data = np.loadtxt(Path(data_root) / seq / "stamped_groundtruth.txt")
    return {"t": data[:, 0], "c": data[:, 1:4], "q": data[:, 4:8]}# we build a dictionary with 3 keys, every key returns a list of N elements


class PoseInterpolator:
    """
    this class can be used to get the position of a camera in the ground truth
    first of all you need to run the constructor which needs as input the ground truth that you can take with function "load_groundtruth"
    interpolates the position linearly and the orientation with slerp
    the ground truth is the pose of the event camera (cam1): with no T_cam_cam1 you get cam1,
    for the frame camera (cam0) pass T_cam_cam1 = np.linalg.inv(load_calib()["T_cam1_cam0"])

    once you have built one instance of the class you can use the method __call__, so do name_of_the_instance(timestamp in seconds) to get two ndarrays with R matrix and position 
    """

    def __init__(self, gt: dict[str, np.ndarray], T_cam_cam1: np.ndarray | None = None) -> None:
        # this is the builder and takes as input the gt as created by the load_groundtruth 
        #and also the relative pose between the event camera and the rgb camera if we are using the rgb camera
        if T_cam_cam1 is None:
            T_cam_cam1 = np.eye(4)

        self.t = gt["t"]# the timestamps fromt the ground truth
        self.c = gt["c"]# the position of the center of the camera in the trajectory 
        self.slerp = Slerp(gt["t"], Rotation.from_quat(gt["q"]))# we use the slerp to interpolate the orientation, if we want the orientation in between two timestamps
        self.R_cam_cam1 = T_cam_cam1[:3, :3]# orientation rgb camera wrt the event one
        self.t_cam_cam1 = T_cam_cam1[:3, 3]# position rgb camera wrt the event one
        self.t_start = self.t[0]# initial timestamp
        self.t_end = self.t[-1]# last timestamp

    def __call__(self, t: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        this function takes as input a timestamp and gives the interpolation of R and t(called c here) of the camera with respect to the world frame,
        obtained with the ground truth 
        """
        t = np.asarray(t)
        if np.any(t < self.t_start) or np.any(t > self.t_end):
            raise ValueError(f"time outside the ground truth [{self.t_start:.6f}, {self.t_end:.6f}] s")

        R_world_cam1 = self.slerp(t).as_matrix()# we use the slerp to interpolate the orientation
        c_cam1 = np.stack([np.interp(t, self.t, self.c[:, k]) for k in range(3)], axis=-1)# we build a np vector with the linear interpolation of the position in t

        # here we take into account the trasformations in case we are dealing with the rgb camera
        R_world_cam = R_world_cam1 @ self.R_cam_cam1.T
        c = c_cam1 - R_world_cam @ self.t_cam_cam1
        return R_world_cam, c # return the R matrix and position of the center


def load_events(
    seq: str ="01_peanuts_light",
    t_start: float | None = None,
    t_end: float | None = None,
    data_root: str | Path = DATA_ROOT,
) -> dict[str, np.ndarray]:
    """
    We load the events of a sequence from the dataset, the path is <data_root>/<seq>/events.h5 (datasets x, y, t in microseconds, p in {0, 1}).
    default seq ="01_peanuts_light"

    t_start, t_end (seconds, optional): read only the events with t_start <= t < t_end.
    The whole of 01_peanuts_light (341 million events) needs about 6 GB of RAM, so prefer a time window.

    Returns a dictionary of arrays of shape (E,), sorted by time:
        "x", "y": float32 pixel coordinates
        "t":      float64 time in seconds
        "p":      int8 polarity, +1 (brighter) or -1 (darker)
    """
    with h5py.File(Path(data_root) / seq / "events.h5", "r") as file:# it reads the event h5 file 
        t_us = file["t"]# it loads the time stamp in t_us
        first = 0 if t_start is None else bisect.bisect_left(t_us, round(t_start * 1e6))# we convert in microseconds and round to an integer the first timestamp
        last = len(t_us) if t_end is None else bisect.bisect_left(t_us, round(t_end * 1e6))# we convert in microseconds and round to an integer the last timestamp

        # we load the events that are in the window
        x = file["x"][first:last]
        y = file["y"][first:last]
        t = t_us[first:last]
        p = file["p"][first:last]
    # we return a dictionary with 4 entries and all of them are the values of the events
    return {
        "x": x.astype(np.float32),
        "y": y.astype(np.float32),
        "t": t.astype(np.float64) * 1e-6,# we reconvert in seconds
        "p": p.astype(np.int8) * 2 - 1,# we convert so instead of going from [0,1] it goes from [-1,+1]
    }


def events_between(ev: dict[str, np.ndarray], t0: float, t1: float) -> dict[str, np.ndarray]:
    """
    Takes as input the dictionary obtained by load_events and slices it, with t0 <= t < t1, in seconds.
    """
    first, last = np.searchsorted(ev["t"], [t0, t1])
    return {key: value[first:last] for key, value in ev.items()}
