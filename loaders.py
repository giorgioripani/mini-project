import numpy as np
from pathlib import Path
import yaml

class CamData:
    def __init__(self, K: np.ndarray, D: np.ndarray, size: tuple[int, int]):
        self.K = K
        self.D = D
        self.size = size

class Undistorter:
    def __init__(self, cam_data: CamData, map1, map2, K_new: np.ndarray):
        self.cam_data = cam_data
        self.map1 = map1
        self.map2 = map2
        self.K_new = K_new


def read_cam_intrinsics(cam: str) -> CamData:
    """
    "cam0", "cam1"
    """
    calib_path = Path.home() / "mini-project/data/EDS/calib.yaml"
    
    with open(calib_path) as file:
        calib = yaml.safe_load(file)
    cam0 = calib[cam]

    fx, fy, cx, cy = cam0["intrinsics"]
    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1],
    ])

    D = np.array(cam0["distortion_coeffs"])
    W, H = cam0["resolution"]
    img_size = tuple((W, H))

    return CamData(K, D, img_size)