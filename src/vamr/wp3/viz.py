"""Small plotting helpers for WP3 (event windows, keypoints, matches). Used by WP3_notebook.ipynb.

All keypoints are in hloc convention (x, y), top-left pixel centre = (0, 0) (see conventions.py).
"""
import numpy as np


def event_image(events: dict, height: int = 480, width: int = 640) -> np.ndarray:
    """RGB picture of an event window: white background, positive events red, negative blue
    (darker = more events on that pixel)."""
    pos = np.zeros((height, width))
    neg = np.zeros((height, width))
    x, y, p = events["x"].astype(int), events["y"].astype(int), events["p"]
    np.add.at(pos, (y[p > 0], x[p > 0]), 1)
    np.add.at(neg, (y[p < 0], x[p < 0]), 1)
    scale = max(1.0, np.percentile(np.concatenate([pos[pos > 0], neg[neg > 0], [1]]), 99))
    pos, neg = np.clip(pos / scale, 0, 1), np.clip(neg / scale, 0, 1)
    img = np.ones((height, width, 3))
    img[..., 1] -= np.maximum(pos, neg)        # green channel down wherever there are events
    img[..., 2] -= pos                          # red stays for positive
    img[..., 0] -= neg                          # blue stays for negative
    return np.clip(img, 0, 1)


def gray_to_rgb(img: np.ndarray) -> np.ndarray:
    img = img.astype(float) / 255.0 if img.dtype == np.uint8 else img
    return np.repeat(img[..., None], 3, axis=2) if img.ndim == 2 else img


def draw_matches(ax, img0: np.ndarray, img1: np.ndarray, kp0: np.ndarray, kp1: np.ndarray, colors,
                 title: str = "", lw: float = 0.6, max_lines: int = 400, seed: int = 0) -> None:
    """img0 left, img1 right (same height), a line per match kp0[i] <-> kp1[i] in colors[i]."""
    h, w = img0.shape[:2]
    canvas = np.concatenate([gray_to_rgb(img0), np.ones((h, 10, 3)), gray_to_rgb(img1)], axis=1)
    ax.imshow(canvas)
    idx = np.arange(len(kp0))
    if len(idx) > max_lines:
        idx = np.random.default_rng(seed).choice(idx, max_lines, replace=False)
    colors = np.asarray(colors, dtype=object)
    for i in idx:
        ax.plot([kp0[i, 0], kp1[i, 0] + w + 10], [kp0[i, 1], kp1[i, 1]], color=colors[i], lw=lw, alpha=0.8)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
