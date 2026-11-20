import numpy as np
from pathlib import Path
import yaml

class CamData:
    def __init__(self, K: np.ndarray, D: np.ndarray, size: tuple[int, int]):
        self.K = K
        self.D = D
        self.size = size

ROOT = Path(__file__).resolve().parent
CALIB_FILES = {
    "cam0":    ROOT / "data/EDS/calib.yaml",
    "cam1":    ROOT / "data/EDS/calib.yaml",
    "map_cam": ROOT / "outputs/wp1/map_camera.yaml",
}

def read_cam_intrinsics(camera: str) -> CamData:
    """
    "cam0", "cam1", "map_cam"
    """
    if camera not in CALIB_FILES:
        raise ValueError(f"unknown camera '{camera}', expected one of {list(CALIB_FILES)}")
    
    with open(CALIB_FILES[camera]) as file:
        cam = yaml.safe_load(file)[camera]

    fx, fy, cx, cy = cam["intrinsics"]
    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1],
    ])

    D = np.array(cam["distortion_coeffs"])
    W, H = cam["resolution"]
    img_size = tuple((W, H))

    return CamData(K, D, img_size)