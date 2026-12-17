"""
This function takes every distorted image from \data\EDS\01_peanuts_light and creates another forlder with undistorted images.
While doing so we return the undistortion map to the caller
"""

import cv2
from pathlib import Path
from tqdm import tqdm
import yaml
import numpy as np

from vamr.eds_io import load_calib, CamData
from vamr.maps import DEFAULT_MAP, map_dir

REPO_ROOT = Path(__file__).resolve().parents[3]                      # mini-project/
MAP_CAMERA_PATH = map_dir(DEFAULT_MAP) / "map_camera.txt"


def undistort_dataset(src_dir: str | Path, dst_dir: str | Path, alpha: float = 0.0, overwrite: bool = False, camera: str = "cam0") -> list[CamData, np.ndarray, np.ndarray]:
    """
    src_dir = Directory of DISTORTED imgs
    dst_dir = Directory of UNDISTORTED imgs
    camera  = camera of calib.yaml that took the images: "cam0" (RGB frames) or "cam1" (event camera, E2VID images)

    Size is the preserved!
    """
    src_dir, dst_dir = Path(src_dir), Path(dst_dir) # Convert strings into paths

    cam = load_calib()[camera]          # cam0 = frame (RGB) camera, cam1 = event camera

    K_new, _ = cv2.getOptimalNewCameraMatrix(cam.K, cam.D, cam.size, alpha = alpha, newImgSize = cam.size)
    map1, map2 = cv2.initUndistortRectifyMap(cam.K, cam.D, None, K_new, cam.size, cv2.CV_32FC1)

    # Create a new folder with the undistorted images
    img_dir = dst_dir / "undistorted"
    img_dir.mkdir(parents=True, exist_ok=True)

    frames = sorted(src_dir.glob("frame_*.png"))
    if not frames:
        raise FileNotFoundError(f"no frames in {src_dir}")

    for src in tqdm(frames, desc="undistort"):
        dst = img_dir / src.name
        if dst.exists() and not overwrite:
            continue
        img = cv2.imread(str(src))
        if img is None:
            raise IOError(f"cannot read {src}")
        und = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
        cv2.imwrite(str(dst), und)

    # Create a txt file with the intrinsics of the new camera
    W, H = cam.size
    fx, fy, cx, cy = K_new[0, 0], K_new[1, 1], K_new[0, 2], K_new[1, 2]

    map_cam = {
    "map_cam": {
        "camera_model": "pinhole",
        "intrinsics": [float(fx), float(fy), float(cx), float(cy)],
        "distortion_model": "radtan",
        "distortion_coeffs": [0.0, 0.0, 0.0, 0.0],
        "resolution": [int(W), int(H)],
        }
    }
    with open(dst_dir / "map_camera.yaml", "w") as f:
        yaml.safe_dump(map_cam, f, sort_keys=False, default_flow_style=None)

    (dst_dir / "map_camera.txt").write_text(f"PINHOLE {W} {H} {fx:.6f} {fy:.6f} {cx + 0.5:.6f} {cy + 0.5:.6f}\n")   # COLMAP: pixel centre (0.5, 0.5)

    new_cam = CamData(K = K_new, D = np.zeros(4), size = cam.size)

    return [new_cam, map1, map2]



def read_map_intrinsics(path: str | Path = MAP_CAMERA_PATH) -> tuple[int, int, list[float]]: 
    """
    Reads map_camera.txt, written by undistort_dataset.

    Format: 'PINHOLE W H fx fy cx cy', COLMAP pixel convention (top-left pixel centre = (0.5, 0.5)).
    Returns (W, H, [fx, fy, cx, cy]).
    For an OpenCV K matrix subtract 0.5 from cx and cy.
    """
    model, W, H, *params = Path(path).read_text().split()
    if model != "PINHOLE" or len(params) != 4:
        raise ValueError(f"expected 'PINHOLE W H fx fy cx cy' in {path}")
    return int(W), int(H), [float(p) for p in params]