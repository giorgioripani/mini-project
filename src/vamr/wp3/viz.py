"""Small plotting helpers for WP3 (event windows, keypoints, matches). Used by WP3_notebook.ipynb and WP3_run.ipynb
(through compare.example_figures).

All keypoints are in hloc convention (x, y), top-left pixel centre = (0, 0) (see conventions.py).
The figure functions take the prototype context (prototype.setup) and a prototype.localize_query result `r`; map
keypoints and images are read from the context's map (vamr.maps: local_feats .h5, images/).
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


def map_image(ctx: dict, frame: str) -> np.ndarray:
    """The map frame `frame` (grayscale) from the context's map images."""
    import cv2
    return cv2.imread(str(ctx["map"].images / frame), cv2.IMREAD_GRAYSCALE)


def map_keypoints(ctx: dict, frame: str) -> np.ndarray:
    """WP1's keypoints (N, 2) of map frame `frame`, from the context's map local_feats .h5."""
    import h5py
    with h5py.File(ctx["map"].local_feats, "r") as h5:
        return h5[frame]["keypoints"][()]


def match_colors(ctx: dict, r: dict, frame: str, px: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    """Matches (M, 2) [event kp, map kp] of `r` with `frame` and one colour per match: "limegreen" if the map
    keypoint's 3D point, projected with the GT pose into the event camera, lands within `px` of the event keypoint
    (confirmed), "red" if farther, "lightgrey" if the map keypoint has no 3D point. The GT is used only for this
    colouring, never for the pose."""
    from vamr.wp3.prototype import reprojection_error_gt
    m = r["per_frame"][frame]
    img_ = ctx["model"].find_image_with_name(frame)
    pid = np.array([pt.point3D_id if pt.has_point3D() else -1 for pt in img_.points2D])[m[:, 1]]
    colors = np.array(["lightgrey"] * len(m), dtype=object)
    has = pid >= 0
    xyz = np.array([ctx["model"].points3D[i].xyz for i in pid[has]]).reshape(-1, 3)
    err = reprojection_error_gt(xyz, r["kp"][m[has, 0]] + 0.5, r["R_gt"], r["t_gt"], ctx["cam"])
    colors[np.nonzero(has)[0]] = np.where(err < px, "limegreen", "red")
    return m, colors


def confirmed_per_rank(ctx: dict, r: dict, px: float = 12.0) -> list[int]:
    """Number of confirmed (green) matches of each top-K frame of `r`, in rank order."""
    return [int(np.sum(match_colors(ctx, r, f, px)[1] == "limegreen")) for f in r["ranked"]]


def show_matches(ax, ctx: dict, r: dict, label: str, frame: str | None = None, px: float = 12.0) -> None:
    """Draws on `ax` the coloured matches (match_colors) of `r` with `frame` (default: rank 1), event window left,
    map frame right; title: label, rank, frame, match counts, pose error and inliers."""
    frame = frame or r["ranked"][0]
    rank = r["ranked"].index(frame) + 1
    m, colors = match_colors(ctx, r, frame, px)
    k = map_keypoints(ctx, frame)
    n_g, n_r = int(np.sum(colors == "limegreen")), int(np.sum(colors == "red"))
    res = r["row"]
    height, width = ctx["image_size"]
    draw_matches(ax, event_image(r["events"], height, width), map_image(ctx, frame), r["kp"][m[:, 0]], k[m[:, 1]],
                 colors, title=f"{label}: rank {rank} {frame}: {len(m)} matches ({n_g} confirmed, {n_r} wrong) -> pose "
                               f"error {100 * res['pos_err_m']:.1f} cm / {res['rot_err_deg']:.2f} deg, "
                               f"{res['num_inliers']} inliers")


def matches_figure(ctx: dict, r: dict, frame: str | None = None, px: float = 12.0, label: str | None = None,
                   title: str | None = None):
    """Figure of show_matches (default frame: rank 1; default label: the window length), with an optional overall
    title above it. Returns the figure."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 4.5))
    show_matches(ax, ctx, r, f"{r['row']['window_ms']} ms" if label is None else label, frame, px)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def keypoints_figure(ctx: dict, r: dict, frame: str | None = None, title: str | None = None):
    """Left: the event window with EI-Nexus's event keypoints; right: map frame `frame` (default: rank 1) with
    WP1's keypoints. Optional overall title. Returns the figure."""
    import matplotlib.pyplot as plt
    frame = frame or r["ranked"][0]
    k = map_keypoints(ctx, frame)
    height, width = ctx["image_size"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].imshow(event_image(r["events"], height, width)); axes[0].scatter(*r["kp"].T, s=3, c="k")
    axes[0].set_title(f"event keypoints ({len(r['kp'])})")
    axes[1].imshow(map_image(ctx, frame), cmap="gray"); axes[1].scatter(*k.T, s=3, c="yellow")
    axes[1].set_title(f"WP1 keypoints of {frame} ({len(k)})")
    for ax in axes:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
