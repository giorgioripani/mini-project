"""
Which E2VID settings give the best images for building a COLMAP map from events?

Three kinds of settings are compared (image_quality_test.ipynb runs them in this order):

1. Network side (E2VID must run again for each value): events per window N, overlapping windows (stride), and
   how much past the recurrent memory sees (continuous = all past windows; context k = a fresh memory fed only
   the last k windows before each image).
2. Output side (offline, seconds): E2VID's memory is updated from the RAW network output; unsharp mask, contrast
   scaling and the bilateral filter are applied afterwards to the saved image only (image_reconstructor.py).
   So the raw outputs are saved once and every post-processing is tried on them offline.
3. Tests: a pair test (SuperPoint + LightGlue + essential matrix on pairs 0.2 / 0.4 / 0.8 s apart, relative pose
   checked against the ground truth), keypoint coverage, and a mini SfM (hloc + COLMAP) for the finalists.

All images are unrectified event-camera (cam1) images, as in the COLMAP export. Outputs go to
outputs/wp2/image_quality/ and are reused when a step is run again (delete a folder to redo it).
"""

import copy
import json
import subprocess
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation

from vamr.eds_io import PoseInterpolator, load_calib, load_groundtruth
from vamr.wp2.event_windows import iter_windows, resolve_span
from vamr.wp2.load_e2vid import load_e2vid_model, make_e2vid_options, new_reconstructor
from vamr.wp2.make_queries import compute_event_voxel
from vamr.maps import resolve_map
from vamr.wp2.rectify import load_map_camera, rectification_from_config

REPO_ROOT = Path(__file__).resolve().parents[3]  # mini-project/
OUT_ROOT = REPO_ROOT / "outputs" / "wp2" / "image_quality"

# E2VID's own post-processing as the team uses it now (wp2_configs.yaml): the baseline of every comparison
BASELINE_POST = {"unsharp": 0.3, "rescale": "auto_hdr", "denoise": "none", "enhance": "none", "clahe_clip": 2.0}


# =====================================================================================================================
# Test segments: the slowest and the fastest part of each sequence, from the ground truth
# =====================================================================================================================

def angular_speed(sequence: str) -> pd.DataFrame:
    """Ground-truth angular speed [deg/s] and linear speed [m/s] over time [s after the first GT time]."""
    gt = load_groundtruth(sequence)
    t, R = gt["t"], Rotation.from_quat(gt["q"])
    dt = np.diff(t)
    omega = np.degrees((R[:-1].inv() * R[1:]).magnitude()) / dt
    v = np.linalg.norm(np.diff(gt["c"], axis=0), axis=1) / dt
    return pd.DataFrame({"t": t[1:] - t[0], "omega_deg_s": omega, "v_m_s": v})


def pick_segments(sequence: str, length: float = 1.6, margin: float = 1.0) -> list[dict]:
    """
    The `length`-second span with the lowest and the one with the highest mean angular speed, keeping `margin`
    seconds from both ends of the ground truth (room for E2VID's warm-up). Times in seconds after the first GT time.
    """
    s = angular_speed(sequence)
    starts = np.arange(margin, s["t"].iloc[-1] - margin - length, 0.25)
    means = np.array([s.loc[(s["t"] >= a) & (s["t"] < a + length), "omega_deg_s"].mean() for a in starts])
    out = []
    for label, a in [("slow", starts[np.nanargmin(means)]), ("fast", starts[np.nanargmax(means)])]:
        seg = s[(s["t"] >= a) & (s["t"] < a + length)]
        out.append({"name": f"{sequence}_{label}", "sequence": sequence, "t_start": round(float(a), 2),
                    "t_end": round(float(a + length), 2), "omega_deg_s": round(seg["omega_deg_s"].mean(), 1),
                    "v_m_s": round(seg["v_m_s"].mean(), 3)})
    return out


# =====================================================================================================================
# 1. Network side: run E2VID and save its RAW output (before any post-processing)
# =====================================================================================================================

def variant_name(window_size: int, stride: int | None = None, context: int | None = None) -> str:
    """e.g. N30000, N30000_stride15000, N30000_ctx20"""
    name = f"N{window_size}"
    if stride:
        name += f"_stride{stride}"
    if context:
        name += f"_ctx{context}"
    return name


def raw_config(base_cfg: dict, segment: dict, window_size: int, stride: int | None, pre_roll: float) -> dict:
    """WP2 settings for one raw run: unrectified, fixed_events windows, no post-processing inside E2VID."""
    cfg = copy.deepcopy(base_cfg)
    cfg["run"].update(sequence=segment["sequence"], t_start=segment["t_start"], t_end=segment["t_end"])
    cfg["rectification"]["where"] = "none"
    cfg["windowing"].update(mode="fixed_events", window_size=window_size, stride=stride)
    cfg["warmup"]["pre_roll"] = pre_roll
    cfg["e2vid"].update(unsharp_mask_amount=0.0, bilateral_filter_sigma=0.0)  # done offline instead
    return cfg


def _raw_reconstructor(model, H, W, num_bins, cfg):
    """Fresh reconstructor whose output is the raw network image in [0, 1] (float), not E2VID's 8-bit image."""
    rec = new_reconstructor(model, H, W, num_bins, make_e2vid_options(cfg))
    rec.intensity_rescaler = lambda img: img  # skip E2VID's contrast scaling: done offline
    return rec


def run_raw(base_cfg: dict, segment: dict, window_size: int, stride: int | None = None, context: int | None = None,
            interval: float = 0.04, pre_roll: float = 0.5, model=None) -> Path:
    """
    Runs E2VID over one segment and saves the raw output at every `interval`-second mark as float16 .npy, plus
    times.csv (name, t_end [s], window index). The image of a mark = the window that overlaps it (first window
    ending at or after it), as in the COLMAP export.

    context None: one continuous run (memory sees all past windows; the first `pre_roll` s only warm it up).
    context k:    for every mark, a FRESH memory fed only the last k windows (ending with the one at the mark).
                  Costs k windows per image, so use a coarse interval (e.g. 0.2 s) for the pair test.
    Skips the run if its folder already has times.csv. Returns the folder.
    """
    out = OUT_ROOT / segment["name"] / variant_name(window_size, stride, context) / f"raw_{int(round(interval * 1e3))}ms"
    if (out / "times.csv").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)

    cfg = raw_config(base_cfg, segment, window_size, stride, pre_roll)  # context runs: pre_roll must cover k windows
    _, W, H = load_map_camera(resolve_map(cfg["paths"]["map"]).map_camera)
    device = cfg["run"]["device"]
    if model is None:
        model, _ = load_e2vid_model(cfg, REPO_ROOT / cfg["paths"]["e2vid_weights"])
    num_bins = model.num_bins
    t_start, t_end = resolve_span(cfg)
    marks = list(t_start + interval * np.arange(1, int((t_end - t_start) / interval) + 1))

    rows, rec, history = [], None, deque(maxlen=context or 1)
    if context is None:
        rec = _raw_reconstructor(model, H, W, num_bins, cfg)

    for idx, window in enumerate(iter_windows(cfg, rectification_from_config(cfg))):
        t_w = window["t"][-1]
        voxel = compute_event_voxel(window, num_bins, W, H, device)
        if context is None:
            rec.update_reconstruction(voxel, event_tensor_id=idx, stamp=t_w)
        else:
            history.append(voxel)
        if not marks or t_w < marks[0] or t_w < t_start:
            continue
        if context is not None:
            if len(history) < context:
                raise RuntimeError(f"only {len(history)} windows before the first mark: increase pre_roll")
            rec = _raw_reconstructor(model, H, W, num_bins, cfg)  # fresh memory
            for j, v in enumerate(history):
                rec.update_reconstruction(v, event_tensor_id=j, stamp=t_w)
        name = f"{len(rows):06d}"
        np.save(out / f"{name}.npy", rec.image_writer.image.astype(np.float16))
        rows.append({"name": name, "t_end": t_w, "window": idx})
        while marks and marks[0] <= t_w:
            marks.pop(0)
        if not marks:
            break

    pd.DataFrame(rows).to_csv(out / "times.csv", index=False)
    (out / "settings.json").write_text(json.dumps({"segment": segment, "window_size": window_size, "stride": stride,
                                                   "context": context, "interval": interval, "pre_roll": pre_roll}))
    return out


# =====================================================================================================================
# 2. Output side: post-processing of a raw image (offline)
# =====================================================================================================================

def read_times(raw_dir: Path) -> pd.DataFrame:
    """times.csv of a raw run, with the image names kept as text ("000012")."""
    return pd.read_csv(Path(raw_dir) / "times.csv", dtype={"name": str})


def postprocess(raw: np.ndarray, unsharp: float = 0.3, rescale: str = "auto_hdr", denoise: str = "none",
                enhance: str = "none", clahe_clip: float = 2.0) -> np.ndarray:
    """
    Raw E2VID output (H, W) in [0, 1] -> 8-bit image, in E2VID's order: unsharp mask -> contrast scaling -> 8 bit
    -> denoising, then our enhancement.
        unsharp:  amount (E2VID: 5x5 Gaussian, sigma 1; 0 = off)
        rescale:  auto_hdr   = E2VID's: min/max of the image, Imin <= 0.45, Imax >= 0.55
                  percentile = 1st / 99th percentile (robust to a few very bright or dark pixels)
        denoise:  none | bilateral (E2VID's: 5 px, sigma 25) | median (3x3)
        enhance:  none | clahe (clip limit clahe_clip, 8x8 tiles) | hist_eq
    """
    img = raw.astype(np.float32)
    if unsharp > 0:
        img = (1 + unsharp) * img - unsharp * cv2.GaussianBlur(img, (5, 5), 1.0)
    if rescale == "auto_hdr":
        lo, hi = np.clip(img.min(), 0.0, 0.45), np.clip(img.max(), 0.55, 1.0)
    elif rescale == "percentile":
        lo, hi = np.percentile(img, [1, 99])
        hi = max(hi, lo + 1e-3)
    else:
        raise ValueError(f"unknown rescale {rescale!r}")
    img = np.clip(255.0 * (img - lo) / (hi - lo), 0, 255).astype(np.uint8)
    if denoise == "bilateral":
        img = cv2.bilateralFilter(img, 5, 25.0, 25.0)
    elif denoise == "median":
        img = cv2.medianBlur(img, 3)
    elif denoise != "none":
        raise ValueError(f"unknown denoise {denoise!r}")
    if enhance == "clahe":
        img = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8)).apply(img)
    elif enhance == "hist_eq":
        img = cv2.equalizeHist(img)
    elif enhance != "none":
        raise ValueError(f"unknown enhance {enhance!r}")
    return img


def post_name(post: dict) -> str:
    """e.g. us0.3_auto_hdr_none_none ; clahe gets its clip limit: ..._clahe2.0"""
    enh = f"clahe{post['clahe_clip']}" if post["enhance"] == "clahe" else post["enhance"]
    return f"us{post['unsharp']}_{post['rescale']}_{post['denoise']}_{enh}"


def write_images(raw_dir: Path, post: dict, names: list[str] | None = None) -> Path:
    """Post-processes the raw images of a run (all, or only `names`) into <raw_dir>/../img_<post>/<name>.png."""
    out = raw_dir.parent / f"img_{raw_dir.name}_{post_name(post)}"
    out.mkdir(exist_ok=True)
    for name in names if names is not None else read_times(raw_dir)["name"]:
        path = out / f"{name}.png"
        if not path.exists():
            cv2.imwrite(str(path), postprocess(np.load(raw_dir / f"{name}.npy"), **post))
    return out


# =====================================================================================================================
# 3a. Pair test
# =====================================================================================================================

def make_pairs(times: pd.DataFrame, deltas=(0.2, 0.4, 0.8), anchor_every: float = 0.2, tol: float = 0.03):
    """(name_a, name_b, delta): anchors every `anchor_every` s, partner = image closest to anchor + delta."""
    t = times["t_end"].to_numpy()
    names = times["name"].astype(str).to_numpy()
    pairs, next_anchor = [], t[0]
    for i in range(len(t)):
        if t[i] + 1e-9 < next_anchor:
            continue
        next_anchor = t[i] + anchor_every
        for d in deltas:
            j = int(np.argmin(np.abs(t - (t[i] + d))))
            if j > i and abs(t[j] - t[i] - d) <= tol:
                pairs.append((names[i], names[j], d))
    return pairs


def coverage(kpts: np.ndarray, W: int, H: int, grid: int = 8) -> float:
    """Share of the grid x grid cells of the image that contain at least one keypoint."""
    if len(kpts) == 0:
        return 0.0
    cx = np.clip((kpts[:, 0] / W * grid).astype(int), 0, grid - 1)
    cy = np.clip((kpts[:, 1] / H * grid).astype(int), 0, grid - 1)
    return len(set(zip(cx, cy))) / grid ** 2


def rotation_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def pair_test(img_dir: Path, times: pd.DataFrame, segment: dict, pairs=None, ransac_px: float = 1.0) -> pd.DataFrame:
    """
    For every pair: SuperPoint keypoints (and their coverage), LightGlue matches, essential-matrix RANSAC inliers on
    undistorted points (cam1 calibration), and the error of the estimated relative pose against the ground truth:
    rotation error [deg] and translation-direction error [deg] (the latter only when the camera moved > 2 cm).
    Same feature configs as the map (superpoint_aachen, superpoint+lightglue). Returns one row per pair.
    """
    from hloc import extract_features, match_features
    from hloc.utils.io import get_keypoints, get_matches

    pairs = pairs if pairs is not None else make_pairs(times)
    work = img_dir / "pairtest"
    work.mkdir(exist_ok=True)
    names = sorted({f"{n}.png" for a, b, _ in pairs for n in (a, b)})
    feats = work / "feats-superpoint.h5"
    matches = work / "matches-lightglue.h5"
    pairs_txt = work / "pairs.txt"
    pairs_txt.write_text("".join(f"{a}.png {b}.png\n" for a, b, _ in pairs))
    extract_features.main(extract_features.confs["superpoint_aachen"], img_dir, image_list=names, feature_path=feats)
    match_features.main(match_features.confs["superpoint+lightglue"], pairs_txt, features=feats, matches=matches)

    calib = load_calib(REPO_ROOT / "data" / "EDS" / "calib.yaml")["cam1"]
    K, D, (W, H) = calib.K, calib.D, calib.size
    gt = PoseInterpolator(load_groundtruth(segment["sequence"]))  # cam1 poses
    t_of = dict(zip(times["name"].astype(str), times["t_end"]))
    kp = {n: get_keypoints(feats, n) for n in names}

    rows = []
    for a, b, d in pairs:
        ka, kb = kp[f"{a}.png"], kp[f"{b}.png"]
        m, _ = get_matches(matches, f"{a}.png", f"{b}.png")
        row = {"a": a, "b": b, "delta_s": d, "kp_a": len(ka), "kp_b": len(kb),
               "coverage_a": coverage(ka, W, H), "matches": len(m), "inliers": 0, "inlier_ratio": 0.0,
               "rot_err_deg": np.nan, "trans_err_deg": np.nan}
        R_wa, c_a = gt(t_of[a])
        R_wb, c_b = gt(t_of[b])
        R_gt, t_gt = R_wb.T @ R_wa, R_wb.T @ (c_a - c_b)  # x_b = R x_a + t
        row["baseline_m"] = float(np.linalg.norm(c_a - c_b))
        row["gt_rot_deg"] = rotation_angle_deg(R_gt)
        if len(m) >= 8:
            pa = cv2.undistortPoints(ka[m[:, 0]].astype(np.float64).reshape(-1, 1, 2), K, D).reshape(-1, 2)
            pb = cv2.undistortPoints(kb[m[:, 1]].astype(np.float64).reshape(-1, 1, 2), K, D).reshape(-1, 2)
            E, mask = cv2.findEssentialMat(pa, pb, np.eye(3), cv2.RANSAC, 0.999, ransac_px / K[0, 0])
            if E is not None and E.shape == (3, 3):
                n_in, R, t, _ = cv2.recoverPose(E, pa, pb, np.eye(3), mask=mask)
                row["inliers"] = int(mask.sum())
                row["inlier_ratio"] = row["inliers"] / len(m)
                row["rot_err_deg"] = rotation_angle_deg(R.T @ R_gt)
                if row["baseline_m"] > 0.02:
                    cos = float(t.ravel() @ t_gt / (np.linalg.norm(t) * np.linalg.norm(t_gt)))
                    row["trans_err_deg"] = float(np.degrees(np.arccos(np.clip(cos, -1, 1))))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_pairs(df: pd.DataFrame, max_rot_err: float = 2.0, min_inliers: int = 30) -> dict:
    """
    One line per tested setting. A pair is a success when it has >= min_inliers inliers AND its rotation error is
    below max_rot_err degrees (many inliers with a wrong pose = consistent matches on artefacts, not a success).
    """
    ok = (df["inliers"] >= min_inliers) & (df["rot_err_deg"] < max_rot_err)
    return {
        "pairs": len(df),
        "success_rate": round(ok.mean(), 3),
        "median_inliers": float(df["inliers"].median()),
        "median_inlier_ratio": round(float(df["inlier_ratio"].median()), 3),
        "median_rot_err_deg": round(float(df["rot_err_deg"].median()), 2),
        "median_trans_err_deg": round(float(df["trans_err_deg"].median()), 1),
        "median_keypoints": float(pd.concat([df["kp_a"], df["kp_b"]]).median()),
        "median_coverage": round(float(df["coverage_a"].median()), 3),
    }


# =====================================================================================================================
# 3b. Mini SfM (hloc + COLMAP) on one segment, aligned to the ground truth
# =====================================================================================================================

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


def mini_sfm(img_dir: Path, times: pd.DataFrame, segment: dict, overlap: int = 10) -> dict:
    """
    SfM on all images of img_dir (one segment): undistort to PINHOLE (cam1 K), SuperPoint + LightGlue on sequential
    pairs (each image with the next `overlap`), hloc/COLMAP reconstruction with fixed intrinsics, then a similarity
    alignment of the camera centres to the ground truth (cam1). Returns the map statistics and camera position errors.
    """
    from hloc import extract_features, match_features

    calib = load_calib(REPO_ROOT / "data" / "EDS" / "calib.yaml")["cam1"]
    K, D = calib.K, calib.D
    work = img_dir / "minisfm"
    if (work / "result.json").exists():  # same images already reconstructed (e.g. two finalists with equal settings)
        return json.loads((work / "result.json").read_text())
    und = work / "images"
    und.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in img_dir.glob("*.png"))
    for n in names:
        if not (und / n).exists():
            cv2.imwrite(str(und / n), cv2.undistort(cv2.imread(str(img_dir / n), cv2.IMREAD_GRAYSCALE), K, D, None, K))

    pairs = work / "pairs.txt"
    pairs.write_text("".join(f"{names[i]} {names[j]}\n" for i in range(len(names))
                             for j in range(i + 1, min(i + 1 + overlap, len(names)))))
    feats = extract_features.main(extract_features.confs["superpoint_aachen"], und, image_list=names,
                                  feature_path=work / "feats-superpoint.h5")
    match_features.main(match_features.confs["superpoint+lightglue"], pairs, features=feats,
                        matches=work / "matches-lightglue.h5")
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2] + 0.5, K[1, 2] + 0.5  # +0.5: COLMAP pixel convention
    (work / "camera.txt").write_text(f"{fx},{fy},{cx},{cy}")
    times.to_csv(work / "times.csv", index=False)

    # COLMAP in a separate process without torch (macOS: torch + pycolmap OpenMP clash can crash the kernel)
    proc = subprocess.run([sys.executable, "-m", "vamr.wp2.minisfm_reconstruct", str(work), segment["sequence"]],
                          cwd=REPO_ROOT)
    if proc.returncode != 0 or not (work / "result.json").exists():
        result = {"images": len(names), "registered": None, "error": f"reconstruction crashed (exit code {proc.returncode})"}
        (work / "result.json").write_text(json.dumps(result))
        return result
    return json.loads((work / "result.json").read_text())
