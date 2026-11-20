import numpy as np
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent

class CamData:
    def __init__(self, K: np.ndarray, D: np.ndarray, size: tuple[int, int]):
        self.K = K
        self.D = D
        self.size = size


def load_cam_intrinsics(camera: str) -> CamData:
    """
    "cam0", "cam1", "map_cam"
    """

    CALIB_FILES = {
        "cam0":    ROOT / "data/EDS/calib.yaml",
        "cam1":    ROOT / "data/EDS/calib.yaml",
        "map_cam": ROOT / "outputs/wp1/map_camera.yaml",
    }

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


def load_timestamps(which: str) -> dict[str, float]:
    """
    Frame -> timestamp [s]
    "all", "map", "query"
    """
    WHICH_TIMESTAMP = {
        "all":    ROOT / "data/EDS/01_peanuts_light/images/timestamps.txt",
        "map":    ROOT / "outputs/wp1/map_frames.csv",
        "query":  ROOT / "outputs/wp1/query_frames.csv",
    }

    if which not in WHICH_TIMESTAMP:
        raise ValueError(f"unknown '{which}', expected one of {list(WHICH_TIMESTAMP)}")

    if which == "all":
        data = np.loadtxt(WHICH_TIMESTAMP["all"], comments="#", dtype=str)
        return {row[4]: float(row[1]) for row in data} # name: timestamp}

    """with open(WHICH_TIMESTAMP[which]) as f:
        next(f)                                           # skip header "name,t"
        for line in f:
            name, t = line.strip().split(",")
            if name.startswith(which + "/"):
                out[name] = float(t)
    return out
    """
