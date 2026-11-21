"""
Readers for the EDS dataset (README_roles.md, Person 2).

Everything returned here uses the conventions of README_roles.md:
    - time in seconds
    - cam0 = frame (RGB) camera, cam1 = event camera

Default data location: <repo>/data/EDS/<sequence>/ and <repo>/data/EDS/calib.yaml
"""

from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]          # mini-project/
DATA_ROOT = REPO_ROOT / "data" / "EDS"
DEFAULT_CALIB = DATA_ROOT / "calib.yaml"


class CamData:
    """Intrinsics of one camera: K (3, 3), distortion D (4,) radtan = OpenCV (k1, k2, p1, p2), size (W, H)."""

    def __init__(self, K: np.ndarray, D: np.ndarray, size: tuple[int, int]):
        self.K = K
        self.D = D
        self.size = size


def load_calib(path: str | Path = DEFAULT_CALIB) -> dict:
    """
    Read the Kalibr calibration file of EDS (calib.yaml).

    Returns a dictionary:
        "cam0":        CamData of the frame camera
        "cam1":        CamData of the event camera
        "T_cam1_cam0": (4, 4) transform from cam0 to cam1 coordinates (Kalibr's T_cn_cnm1 of cam1):
                       p_cam1 = T_cam1_cam0 @ p_cam0
    """
    with open(path) as file:
        calib = yaml.safe_load(file)

    out = {}
    for name in ("cam0", "cam1"):
        cam = calib[name]
        fx, fy, cx, cy = cam["intrinsics"]
        K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1],
        ])
        D = np.array(cam["distortion_coeffs"])
        W, H = cam["resolution"]
        out[name] = CamData(K, D, (W, H))

    out["T_cam1_cam0"] = np.array(calib["cam1"]["T_cn_cnm1"])
    return out


def frame_name(i: int) -> str:
    """File name of frame i in <sequence>/images/, e.g. 40 -> 'frame_0000000040.png'."""
    return f"frame_{i:010d}.png"


def load_frame_times(seq: str, data_root: str | Path = DATA_ROOT) -> np.ndarray:
    """
    Time of every frame of a sequence, in seconds.

    Reads <data_root>/<seq>/images_timestamps.txt (one integer per line, in microseconds).
    Returns an array of shape (F,): element i is the time of frame_name(i).
    """
    t_us = np.loadtxt(Path(data_root) / seq / "images_timestamps.txt", dtype=np.int64)
    return t_us.astype(np.float64) * 1e-6
