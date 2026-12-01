"""WP3 PROTOTYPE (not a README_WP3 component): does EI-Nexus give usable event <-> map matches on EDS at all?

End to end on a few queries, before the real components (4.2-4.4) are built:
    events (cam1, raw) -> EI-Nexus voxel grid + mask -> event keypoints (stage-1 extractor)
    map: WP1 keypoints + EI-Nexus SuperPoint descriptors (option A, README_WP3 4.3), all registered map frames
    MNN against every map frame -> the top-K frames by number of matches
    -> vamr.pose.lift_matches_to_3d -> vamr.pose.estimate_pose (cam1 OPENCV camera) -> errors vs cam1 GT

Diagnostics per query (so a failure can be explained, README_WP3 section 5):
    match precision   share of 2D-3D pairs whose 3D point, projected with the GT pose, lands within 5 px of the
                      event keypoint (the pose step can only work if this is clearly above chance)
    nearest_in_topk   whether the map frame closest in time to the query is among the top-K frames
Writes only to outputs/wp3/prototype/ (git-ignored).
"""
import time
from pathlib import Path

import torch  # noqa: F401  before pycolmap (macOS)
import h5py
import numpy as np
import pandas as pd
import pycolmap

from vamr.eds_io import load_calib, load_events, load_groundtruth
from vamr.evaluation import ground_truth, rotation_error_deg
from vamr.pose import camera_center, estimate_pose, lift_matches_to_3d
from vamr.wp3.conventions import einexus_to_hloc, hloc_to_einexus
from vamr.wp3.load_einexus import (REPO_ROOT, einexus_modules, load_event_extractor, load_image_extractor,
                                   load_matcher, load_representations)

WP1 = REPO_ROOT / "outputs" / "wp1"
OUT = REPO_ROOT / "outputs" / "wp3" / "prototype"
H, W = 480, 640
PRECISION_PX = (5.0, 12.0)  # 12 px = PnP's inlier threshold; 5 px ~ the GT/map accuracy (0.5 deg ~ 5 px here)


def cam1_camera() -> pycolmap.Camera:
    """The event camera exactly as WP2 writes it for unrectified queries (make_queries.py): OPENCV, cx/cy + 0.5."""
    cam1 = load_calib()["cam1"]
    fx, fy, cx, cy = cam1.K[0, 0], cam1.K[1, 1], cam1.K[0, 2] + 0.5, cam1.K[1, 2] + 0.5
    return pycolmap.Camera(model="OPENCV", width=cam1.size[0], height=cam1.size[1],
                           params=[fx, fy, cx, cy, *cam1.D])


# ---------------------------------------------------------------------------------------------------------------------
# Map side (option A): WP1 keypoints, EI-Nexus descriptors
# ---------------------------------------------------------------------------------------------------------------------

def map_features_option_a(cfg: dict, names: list[str], device, cache: Path = OUT / "map_features_sp_wp1kp.pt") -> dict:
    """{map name: {"positions" (N,3) EI convention, "descriptors" (N,256), "n": N}}; WP1's keypoints in WP1's
    order, descriptors re-sampled with EI-Nexus's own function (validated in WP3_notebook E5). Cached."""
    if cache.exists():
        feats = torch.load(cache, weights_only=True)
        if all(n in feats for n in names):
            return feats
    net = load_image_extractor(cfg, device)
    sparsify = einexus_modules(cfg).sparsify_low_resolution_descriptors
    feats = {}
    import cv2
    with h5py.File(WP1 / "feats-superpoint-n4096-r1024.h5", "r") as h5:
        for name in names:
            img = cv2.imread(str(WP1 / "images" / name), cv2.IMREAD_GRAYSCALE)
            with torch.no_grad():
                raw = net(torch.from_numpy(img).float()[None, None].to(device))["raw_descriptors"]
            kp = h5[name]["keypoints"][()].astype(np.float64)
            pos = torch.from_numpy(hloc_to_einexus(kp, h5[name]["scores"][()])).to(device)
            desc = sparsify(raw, [pos], (H, W))[0]
            feats[name] = {"positions": pos.cpu(), "descriptors": desc.cpu(), "n": len(kp)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(feats, cache)
    return feats


# ---------------------------------------------------------------------------------------------------------------------
# Event side
# ---------------------------------------------------------------------------------------------------------------------

def event_features(cfg: dict, net, events: dict, device) -> dict:
    """Voxel grid (EI-Nexus's own function) + mask (pixels with >= 1 event) -> EI-Nexus event features."""
    rep = load_representations(cfg)
    ev = {k: np.asarray(v).copy() for k, v in events.items()}
    voxel = rep.events_to_voxel_grid(ev, (16, H, W))
    mask = np.zeros((H, W), dtype=bool)
    mask[events["y"].astype(int), events["x"].astype(int)] = True
    with torch.no_grad():
        return net(voxel[None].to(device), torch.from_numpy(mask)[None, None].to(device))


def match_one(matcher, fe: dict, fm: dict, device) -> np.ndarray:
    """MNN between one event window and one map frame -> (M, 2) [event kp index, WP1 map kp index]."""
    feats1 = {"sparse_positions": [fm["positions"].to(device)], "sparse_descriptors": [fm["descriptors"].to(device)],
              "image_size": [torch.tensor([H, W], device=device)]}
    m0 = matcher(fe, feats1)["matches0"][0].reshape(-1).cpu().numpy()
    a = np.nonzero(m0 > -1)[0]
    return np.column_stack([a, m0[a]]).astype(np.int64)


# ---------------------------------------------------------------------------------------------------------------------
# The prototype run
# ---------------------------------------------------------------------------------------------------------------------

def run(cfg: dict, windows_s=(0.005, 0.02, 0.05), query_offsets_s=None, top_k: int = 10,
        seq: str = "01_peanuts_light", device: str = "cpu", seed: int = 0) -> pd.DataFrame:
    device = torch.device(device)
    query_offsets_s = np.arange(0.2, 2.01, 0.2) if query_offsets_s is None else np.asarray(query_offsets_s)
    t0_gt = load_groundtruth(seq)["t"][0]
    q_times = t0_gt + query_offsets_s

    model = pycolmap.Reconstruction(str(WP1 / "sfm_aligned"))
    map_names = sorted(img.name for img in model.images.values())
    frame_t = pd.read_csv(WP1 / "map_frames.csv").set_index("name")["t"]
    map_times = np.array([frame_t[n] for n in map_names])

    t = time.time()
    map_feats = map_features_option_a(cfg, map_names, device)
    print(f"map features: {len(map_names)} frames ({time.time() - t:.0f} s)", flush=True)

    ev_net, matcher = load_event_extractor(cfg, device), load_matcher(cfg, device)
    cam, gt = cam1_camera(), ground_truth(seq, "cam1")
    events_all = load_events(seq, q_times.min() - max(windows_s) - 0.01, q_times.max() + 0.001)

    rows = []
    for tq, off in zip(q_times, query_offsets_s):
        R_wc, c_gt = gt(tq)
        R_gt = R_wc.T
        t_gt = -R_gt @ c_gt
        nearest = map_names[int(np.argmin(np.abs(map_times - tq)))]
        for win in windows_s:
            t = time.time()
            sel = (events_all["t"] > tq - win) & (events_all["t"] <= tq)
            events = {k: v[sel] for k, v in events_all.items()}
            fe = event_features(cfg, ev_net, events, device)
            kp = einexus_to_hloc(fe["sparse_positions"][0])

            per_frame = {n: match_one(matcher, fe, map_feats[n], device) for n in map_names}
            ranked = sorted(map_names, key=lambda n: -len(per_frame[n]))[:top_k]
            pairs = lift_matches_to_3d(kp, [(n, per_frame[n]) for n in ranked], model)

            # GT match precision: project each pair's 3D point with the GT pose into the event camera
            if len(pairs["uv"]):
                p_cam = pairs["xyz"] @ R_gt.T + t_gt
                front = p_cam[:, 2] > 0
                err = np.full(len(p_cam), np.inf)
                err[front] = np.linalg.norm(cam.img_from_cam(p_cam[front]) - pairs["uv"][front], axis=1)
                precision = [float(np.mean(err < px)) for px in PRECISION_PX]
            else:
                precision = [np.nan, np.nan]

            pose = estimate_pose(pairs["uv"], pairs["xyz"], cam, random_seed=seed)
            pos_err = rot_err = np.nan
            if pose is not None:
                pos_err = float(np.linalg.norm(camera_center(pose["R"], pose["t"]) - c_gt))
                rot_err = rotation_error_deg(pose["R"], R_gt)
            rows.append({
                "t_offset_s": round(float(off), 3), "window_ms": round(1000 * win), "n_events": int(sel.sum()),
                "event_kps": len(kp), "best_frame_matches": len(per_frame[ranked[0]]),
                "matches_topk": int(sum(len(per_frame[n]) for n in ranked)), "pairs_2d3d": len(pairs["uv"]),
                "precision_5px": precision[0], "precision_12px": precision[1], "nearest_in_topk": nearest in ranked,
                "num_inliers": 0 if pose is None else pose["num_inliers"],
                "pos_err_m": pos_err, "rot_err_deg": rot_err, "runtime_s": round(time.time() - t, 1),
            })
            r = rows[-1]
            print(f"t+{off:.1f}s win {r['window_ms']:3d} ms: {r['n_events']:>7d} ev, {r['event_kps']} kps, "
                  f"best frame {r['best_frame_matches']} matches, pairs {r['pairs_2d3d']}, "
                  f"precision@5/12px {r['precision_5px']:.2f}/{r['precision_12px']:.2f}, "
                  f"nearest-in-top{top_k} {r['nearest_in_topk']}, "
                  f"inliers {r['num_inliers']}, err {100 * pos_err:.1f} cm / {rot_err:.2f} deg ({r['runtime_s']} s)",
                  flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"prototype_{cfg['matching']['matcher']}.csv", index=False)
    return df
