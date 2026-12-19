"""Keypoint conventions between EI-Nexus and hloc (src/vamr/wp3/README.md, section 2, "Pixels").

This is the ONLY place where the conversion happens:

    hloc (our h5 files):  (x, y),         top-left pixel centre = (0, 0)
    EI-Nexus positions:   (y, x, score),  top-left pixel centre = (0.5, 0.5)   (ordering "yx")
    COLMAP / PnP:         (x, y),         top-left pixel centre = (0.5, 0.5)   (vamr.pose adds the 0.5 itself)

EI-Nexus builds its positions as `torch.nonzero(score_map > thr) + 0.5` (row, col) = (y, x) + 0.5, so a keypoint on
pixel column c, row r is (r + 0.5, c + 0.5) in EI-Nexus and (c, r) in hloc.
A forgotten axis swap breaks every match; a forgotten 0.5 shifts every pose (src/vamr/wp3/README.md, section 5).
"""
import numpy as np

EINEXUS_PIXEL_OFFSET = 0.5  # EI-Nexus position of a pixel's centre minus hloc's


def _to_numpy(a) -> np.ndarray:
    if hasattr(a, "detach"):  # torch tensor
        a = a.detach().cpu().numpy()
    return np.asarray(a)


def einexus_to_hloc(positions) -> np.ndarray:
    """EI-Nexus `sparse_positions` (N, 2 or 3) = (y, x[, score]), +0.5 convention
    -> (N, 2) float64 (x, y), hloc convention. Accepts numpy arrays or torch tensors."""
    pos = _to_numpy(positions).astype(np.float64)
    if pos.ndim != 2 or pos.shape[1] not in (2, 3):
        raise ValueError(f"expected EI-Nexus positions of shape (N, 2) or (N, 3), got {pos.shape}")
    return pos[:, [1, 0]] - EINEXUS_PIXEL_OFFSET


def hloc_to_einexus(xy, scores=None) -> np.ndarray:
    """hloc keypoints (N, 2) = (x, y), hloc convention -> EI-Nexus positions (N, 3) float32 = (y, x, score),
    +0.5 convention. `scores` (N,) fills the third column (EI-Nexus matchers ignore it; default 1)."""
    xy = _to_numpy(xy).astype(np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"expected hloc keypoints of shape (N, 2), got {xy.shape}")
    s = np.ones(len(xy)) if scores is None else _to_numpy(scores).astype(np.float64).reshape(-1)
    if len(s) != len(xy):
        raise ValueError(f"{len(xy)} keypoints but {len(s)} scores")
    yx = xy[:, [1, 0]] + EINEXUS_PIXEL_OFFSET
    return np.column_stack([yx, s]).astype(np.float32)
