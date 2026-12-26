"""The failure examples of the report (Section 4.4): three HDR queries, seen by the two event-based methods,
and the map image that each method ranks first.

    python scripts/plot_failures.py    # -> outputs/final_run/report/failures_column.pdf

Needs the images and point pairs of scripts/run_all_tests.py and the recordings in data/EDS. Every dot is a 2D-3D match
given to PnP: correct (blue) if the 3D point, seen from the true pose, is within 12 px of the keypoint, otherwise wrong.
"""
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # macOS: torch and pycolmap both bring OpenMP

import torch  # noqa: F401, before pycolmap (macOS)
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from hloc.utils.read_write_model import read_images_binary
from vamr.eds_io import REPO_ROOT, load_calib, load_events
from vamr.maps import resolve_map

RUN = REPO_ROOT / "outputs" / "final_run"
FINAL = {"RGB": "main", "E2VID": "main", "EI-Nexus": "50ms"}
METHODS = ["E2VID", "EI-Nexus"]  # the rows; "RGB" can be added
CASES = {"slow": ("ziggy_hdr", 459), "fast": ("ziggy_hdr", 267),
         "very fast": ("ziggy_hdr", 342)}  # title -> test, query number in all_queries.csv
CORRECT, WRONG = "#19b5ff", "#ff4d3d"


def load_case(row: pd.Series) -> tuple:
    """(image, keypoints, 3D points, camera matrix, distortion) of one query. EI-Nexus: the events of its window."""
    tag = f"{row['test']}_{row['method']}_{row['setting']}".lower()
    if row["method"] == "RGB":
        folder = RUN / "rgb" / row["recording"]
        fx, fy, cx, cy = map(float, (folder / "map_camera.txt").read_text().split()[3:7])
        pairs = np.load(folder / tag / "pairs.npz")
        image = cv2.imread(str(folder / "undistorted" / row["name"]), cv2.IMREAD_GRAYSCALE)
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        return image, pairs[f"{row['name']}/uv"], pairs[f"{row['name']}/xyz"], K, None
    camera = load_calib()["cam1"]
    K = camera.K.copy()
    K[:2, 2] += 0.5  # COLMAP's pixel convention
    if row["method"] == "E2VID":
        folder = RUN / "e2vid" / row["recording"] / "main"
        pairs = np.load(folder / tag / "pairs.npz")
        image = cv2.imread(str(folder / "images" / "query_e2vid" / row["name"]), cv2.IMREAD_GRAYSCALE)
        return image, pairs[f"{row['name']}/uv"], pairs[f"{row['name']}/xyz"], K, np.asarray(camera.D)
    pairs = np.load(RUN / "einexus" / tag / "pairs" / f"{Path(row['name']).stem}.npz")
    events, total = load_events(row["recording"], row["t"] - row["window_s"], row["t"]), np.zeros((480, 640))
    np.add.at(total, (events["y"].astype(int), events["x"].astype(int)), np.where(events["p"] > 0, 1, -1))
    scale = max(np.percentile(np.abs(total[total != 0]), 95), 1)
    return np.clip(128 + 110 * total / scale, 0, 255), pairs["uv"], pairs["xyz"], K, np.asarray(camera.D)


def correct_matches(row: pd.Series, uv: np.ndarray, xyz: np.ndarray, K: np.ndarray, distortion) -> np.ndarray:
    R = Rotation.from_quat(row[["gt_qx", "gt_qy", "gt_qz", "gt_qw"]].to_numpy(dtype=float)).as_matrix()
    t = -R @ row[["gt_x", "gt_y", "gt_z"]].to_numpy(dtype=float)
    projected = cv2.projectPoints(xyz.astype(float), cv2.Rodrigues(R)[0], t, K, distortion)[0][:, 0]
    return (np.linalg.norm(projected - uv, axis=1) < 12) & ((xyz @ R.T + t)[:, 2] > 0)


def map_poses(map_name: str) -> dict:
    """Name -> (R world to camera, camera centre) of every registered map frame."""
    images = read_images_binary(resolve_map(map_name).sfm_aligned / "images.bin")
    return {image.name: (image.qvec2rotmat(), -image.qvec2rotmat().T @ image.tvec) for image in images.values()}


def label(ax, text: str) -> None:
    ax.text(10, 470, text, fontsize=6, va="bottom", bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})


def main() -> None:
    d = pd.read_csv(RUN / "all_queries.csv", low_memory=False)
    d = d[d["setting"] == d["method"].map(FINAL)].set_index(["test", "query", "method"], drop=False)
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "pdf.fonttype": 42})
    rows = 2 * len(METHODS)
    fig, axes = plt.subplots(rows, len(CASES), figsize=(3.3, 0.3 + 0.8 * rows))
    fig.subplots_adjust(left=0.075, right=1, top=0.92, bottom=0, wspace=0.03, hspace=0.04)
    for column, (title, (test, query)) in enumerate(CASES.items()):
        for k, method in enumerate(METHODS):
            row = d.loc[(test, query, method)]
            image, uv, xyz, K, distortion = load_case(row)
            ok = correct_matches(row, uv, xyz, K, distortion)
            ax, below = axes[2 * k, column], axes[2 * k + 1, column]
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.plot(*uv[~ok].T, ".", ms=1.6, mew=0, color=WRONG)
            ax.plot(*uv[ok].T, ".", ms=1.6, mew=0, color=CORRECT)
            error = f"{100 * row['pos_err_m']:.0f} cm" if row["pos_err_m"] < 1 else f"{row['pos_err_m']:.1f} m"
            label(ax, f"{error if row['success'] else 'failed'} ({ok.sum()}/{len(ok)})")

            best = row["map_frames"].split()[0]  # the map frame ranked first
            R, centre = map_poses(row["map"])[best]
            true_axis = Rotation.from_quat(row[["gt_qx", "gt_qy", "gt_qz", "gt_qw"]].to_numpy(dtype=float)).as_matrix()[2]
            distance = np.linalg.norm(centre - row[["gt_x", "gt_y", "gt_z"]].to_numpy(dtype=float))
            angle = np.degrees(np.arccos(np.clip(R[2] @ true_axis, -1, 1)))
            below.imshow(cv2.imread(str(resolve_map(row["map"]).images / best), cv2.IMREAD_GRAYSCALE), cmap="gray")
            label(below, f"{distance:.1f} m, {angle:.0f}° away")
            print(f"{title}, {method}: {error}, {row['num_inliers']} inliers, {ok.sum()}/{len(ok)} correct, "
                  f"first map frame {distance:.2f} m, {angle:.0f} deg away; closest of the 10: "
                  f"{row['best_chosen_distance_m']:.2f} m, {row['best_chosen_angle_deg']:.0f} deg")
            for axis in (ax, below):
                axis.set(xticks=[], yticks=[], xlim=(0, 640), ylim=(480, 0))
                axis.spines[:].set_visible(False)
            if column == 0:
                ax.set_ylabel(method, labelpad=3)
                below.set_ylabel("map image\nfound", labelpad=1, fontsize=6.5)
        speed, turn = d.loc[(test, query, "E2VID"), ["image_motion_px_s", "angular_speed_deg_s"]]
        axes[0, column].set_title(f"HDR, {title}\n{speed:.0f} px/s, {turn:.0f}°/s", fontsize=6.5, pad=2)
    for extension in ("pdf", "png"):
        fig.savefig(RUN / "report" / f"failures_column.{extension}", dpi=400)
    print(f"-> {RUN / 'report' / 'failures_column.pdf'}")


if __name__ == "__main__":
    main()
