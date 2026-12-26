"""The failure examples of the report (Section 4.4): four queries, seen by the three methods.

    python scripts/plot_failures.py    # -> outputs/final_run/report/failures.pdf

Needs the images and point pairs of scripts/run_all_tests.py and the recordings in data/EDS. Every dot is a 2D-3D match
given to PnP: correct (blue) if the 3D point, seen from the true pose, is within 12 px of the keypoint, otherwise wrong.
"""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from vamr.eds_io import REPO_ROOT, load_calib, load_events

RUN = REPO_ROOT / "outputs" / "final_run"
FINAL = {"RGB": "main", "E2VID": "main", "EI-Nexus": "50ms"}
CASES = {"Dark, slow": ("dark", 79), "HDR, slow": ("ziggy_hdr", 459), "HDR, fast": ("ziggy_hdr", 267),
         "HDR, very fast": ("ziggy_hdr", 342)}  # title -> test, query number in all_queries.csv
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


def main() -> None:
    d = pd.read_csv(RUN / "all_queries.csv", low_memory=False)
    d = d[d["setting"] == d["method"].map(FINAL)].set_index(["test", "query", "method"], drop=False)
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, len(CASES), figsize=(6.9, 3.95))
    fig.subplots_adjust(left=0.03, right=1, top=0.92, bottom=0, wspace=0.03, hspace=0.03)
    for column, (title, (test, query)) in enumerate(CASES.items()):
        for ax, method in zip(axes[:, column], FINAL):
            row = d.loc[(test, query, method)]
            image, uv, xyz, K, distortion = load_case(row)
            ok = correct_matches(row, uv, xyz, K, distortion)
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.plot(*uv[~ok].T, ".", ms=2, mew=0, color=WRONG)
            ax.plot(*uv[ok].T, ".", ms=2, mew=0, color=CORRECT)
            result = f"{100 * row['pos_err_m']:.0f} cm" if row["success"] else "failed"
            ax.text(12, 462, f"{result}  ({ok.sum()}/{len(ok)})", fontsize=7, va="bottom",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
            ax.set(xticks=[], yticks=[], xlim=(0, 640), ylim=(480, 0))
            ax.spines[:].set_visible(False)
            if column == 0:
                ax.set_ylabel(method)
            print(f"{title}, {method}: {100 * row['pos_err_m']:.1f} cm, {row['num_inliers']} inliers, {ok.sum()}/{len(ok)} correct")
        axes[0, column].set_title(f"{title} ({d.loc[(test, query, 'E2VID'), 'image_motion_px_s']:.0f} px/s)", fontsize=8)
    for extension in ("pdf", "png"):
        fig.savefig(RUN / "report" / f"failures.{extension}", dpi=300)
    print(f"-> {RUN / 'report' / 'failures.pdf'}")


if __name__ == "__main__":
    main()
