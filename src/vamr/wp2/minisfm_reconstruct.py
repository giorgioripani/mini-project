"""
COLMAP step of image_quality.mini_sfm, run as a SEPARATE PROCESS:
    python -m vamr.wp2.minisfm_reconstruct <work_dir> <sequence>

Why a separate process: on macOS, torch (already loaded in the notebook for SuperPoint / LightGlue / E2VID) and
pycolmap each bring their own OpenMP library; COLMAP's multithreaded mapper can then crash the whole Jupyter kernel.
This script imports no torch, and a crash here only fails this one reconstruction.

Reads from <work_dir>: images/, pairs.txt, feats-superpoint.h5, matches-lightglue.h5, times.csv, camera.txt
Writes <work_dir>/result.json (map statistics + camera position errors after alignment to the ground truth).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pycolmap
from hloc import reconstruction

from vamr.eds_io import PoseInterpolator, load_groundtruth


def umeyama(src: np.ndarray, dst: np.ndarray):
    """Similarity (s, R, t) with dst ~ s R src + t (least squares)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    E = np.eye(3)
    E[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ E @ Vt
    s = np.trace(np.diag(S) @ E) / xs.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def main(work: Path, sequence: str) -> dict:
    names = sorted(p.name for p in (work / "images").glob("*.png"))
    camera_params = (work / "camera.txt").read_text().strip()      # "fx,fy,cx,cy" (COLMAP convention)
    model = reconstruction.main(work / "sfm", work / "images", work / "pairs.txt", work / "feats-superpoint.h5",
                                work / "matches-lightglue.h5", camera_mode=pycolmap.CameraMode.SINGLE, image_list=names,
                                image_options={"camera_model": "PINHOLE", "camera_params": camera_params},
                                mapper_options={"ba_refine_focal_length": False, "ba_refine_principal_point": False,
                                                "ba_refine_extra_params": False})
    result = {"images": len(names), "registered": 0, "points3D": 0, "mean_track_length": None,
              "mean_reproj_px": None, "median_pos_err_cm": None, "max_pos_err_cm": None}
    if model is not None:
        result["registered"] = model.num_reg_images()
    if model is None or model.num_reg_images() < 3:
        return result

    times = pd.read_csv(work / "times.csv", dtype={"name": str})
    t_of = dict(zip(times["name"], times["t_end"]))
    gt = PoseInterpolator(load_groundtruth(sequence))               # cam1 (event camera) poses
    imgs = list(model.images.values())
    src = np.array([im.projection_center() for im in imgs])
    dst = np.array([gt(t_of[Path(im.name).stem])[1] for im in imgs])
    s, R, t = umeyama(src, dst)
    err = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
    result.update(points3D=model.num_points3D(), mean_track_length=round(model.compute_mean_track_length(), 2),
                  mean_reproj_px=round(model.compute_mean_reprojection_error(), 3),
                  median_pos_err_cm=round(float(np.median(err)) * 100, 2), max_pos_err_cm=round(float(err.max()) * 100, 2))
    return result


if __name__ == "__main__":
    work_dir = Path(sys.argv[1])
    out = main(work_dir, sys.argv[2])
    (work_dir / "result.json").write_text(json.dumps(out))
    print(out)
