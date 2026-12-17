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
The map is paths.map of wp3_configs.yaml (folder outputs/wp1/<map>/, vamr.maps).
Writes only to outputs/wp3/prototype/ and outputs/wp3/<map>/ (git-ignored); every output records the map it used.
"""
import time
from pathlib import Path

import torch  # noqa: F401  before pycolmap (macOS)
import h5py
import numpy as np
import pandas as pd
import pycolmap
import yaml

from vamr.eds_io import load_calib, load_events, load_groundtruth
from vamr.evaluation import ground_truth, rotation_error_deg
from vamr.maps import Map, gt_camera, resolve_map
from vamr.pose import camera_center, estimate_pose, lift_matches_to_3d
from vamr.wp3.conventions import einexus_to_hloc, hloc_to_einexus
from vamr.wp3.load_einexus import (REPO_ROOT, einexus_modules, load_event_extractor, load_image_extractor,
                                   load_matcher, load_representations, resolve_device)

WP3_ROOT = REPO_ROOT / "outputs" / "wp3"
OUT = WP3_ROOT / "prototype"
MAP_FEATURES_CACHE = "map_features_sp_wp1kp.pt"
H, W = 480, 640
PRECISION_PX = (5.0, 12.0)  # 12 px = PnP's inlier threshold; 5 px ~ the GT/map accuracy (0.5 deg ~ 5 px here)


def wp1_map(cfg: dict) -> Map:
    """The WP1 map of the config (paths.map), with the files WP3 reads."""
    return resolve_map(cfg["paths"]["map"], need=("sfm_aligned", "map_frames", "local_feats", "images"))


def map_features_cache(cfg: dict) -> Path:
    """Cache of the option-A map features of the config's map: outputs/wp3/<map>/map_features_sp_wp1kp.pt."""
    return WP3_ROOT / wp1_map(cfg).name / MAP_FEATURES_CACHE


def write_config_used(path: Path, cfg: dict, the_map: Map, **settings) -> Path:
    """Records the WP3 config, the map (name, camera) and the run settings of an output in a YAML file."""
    record = {"map": the_map.record(), "settings": settings, "config": cfg}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(record, sort_keys=False, default_flow_style=None))
    return path


def cam1_camera() -> pycolmap.Camera:
    """The event camera exactly as WP2 writes it for unrectified queries (make_queries.py): OPENCV, cx/cy + 0.5."""
    cam1 = load_calib()["cam1"]
    fx, fy, cx, cy = cam1.K[0, 0], cam1.K[1, 1], cam1.K[0, 2] + 0.5, cam1.K[1, 2] + 0.5
    return pycolmap.Camera(model="OPENCV", width=cam1.size[0], height=cam1.size[1],
                           params=[fx, fy, cx, cy, *cam1.D])


# ---------------------------------------------------------------------------------------------------------------------
# Map side (option A): WP1 keypoints, EI-Nexus descriptors
# ---------------------------------------------------------------------------------------------------------------------

def map_features_option_a(cfg: dict, names: list[str], device, cache: Path | None = None) -> dict:
    """{map name: {"positions" (N,3) EI convention, "descriptors" (N,256), "n": N}}; WP1's keypoints in WP1's
    order, descriptors re-sampled with EI-Nexus's own function (validated in WP3_notebook E5). Cached once per map
    (cache None = outputs/wp3/<paths.map>/map_features_sp_wp1kp.pt), re-read when it exists."""
    the_map = wp1_map(cfg)
    cache = WP3_ROOT / the_map.name / MAP_FEATURES_CACHE if cache is None else Path(cache)
    if cache.exists():
        feats = torch.load(cache, weights_only=True)
        if all(n in feats for n in names):
            return feats
    net = load_image_extractor(cfg, device)
    sparsify = einexus_modules(cfg).sparsify_low_resolution_descriptors
    feats = {}
    import cv2
    with h5py.File(the_map.local_feats, "r") as h5:
        for name in names:
            img = cv2.imread(str(the_map.images / name), cv2.IMREAD_GRAYSCALE)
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

def setup(cfg: dict, seq: str = "01_peanuts_light", device: str | None = None, t_range_s=(0.0, 2.1)) -> dict:
    """Everything a query needs, loaded once: map, map features, networks, camera, GT, events of t_range_s
    (seconds after the first GT time, with margin for the longest window). t_range_s=None: no events are
    preloaded and every query reads its own window from events.h5 (for long spans: 10 s of events is ~2.5 GB).
    device None = run.device of the config (auto: cuda if available, else cpu)."""
    device = resolve_device(cfg["run"]["device"] if device is None else str(device))
    the_map = wp1_map(cfg)
    t0_gt = load_groundtruth(seq)["t"][0]
    model = pycolmap.Reconstruction(str(the_map.sfm_aligned))
    map_names = sorted(img.name for img in model.images.values())
    frame_t = pd.read_csv(the_map.map_frames).set_index("name")["t"]

    t = time.time()
    map_feats = map_features_option_a(cfg, map_names, device)
    print(f"map {the_map.name}, features: {len(map_names)} frames ({time.time() - t:.0f} s)", flush=True)
    return {
        "cfg": cfg, "seq": seq, "device": device, "t0_gt": t0_gt, "map": the_map, "model": model, "map_names": map_names,
        "map_times": np.array([frame_t[n] for n in map_names]), "map_feats": map_feats,
        "ev_net": load_event_extractor(cfg, device), "matcher": load_matcher(cfg, device),
        "cam": cam1_camera(), "gt": ground_truth(seq, gt_camera(False, the_map)),
        "events": None if t_range_s is None else load_events(seq, t0_gt + t_range_s[0] - 0.06, t0_gt + t_range_s[1]),
    }


def localize_query(ctx: dict, t_offset_s: float, window_s: float, top_k: int = 10, seed: int = 0) -> dict:
    """One event window ending at (first GT time + t_offset_s): matches, 2D-3D pairs, pose, diagnostics.
    Returns a dict with the summary `row` (one line of the prototype CSV) and the details used for figures."""
    tq = ctx["t0_gt"] + t_offset_s
    R_wc, c_gt = ctx["gt"](tq)
    R_gt = R_wc.T
    t_gt = -R_gt @ c_gt
    cam, model, map_names = ctx["cam"], ctx["model"], ctx["map_names"]
    nearest = map_names[int(np.argmin(np.abs(ctx["map_times"] - tq)))]

    t = time.time()
    ev = ctx["events"]
    if ev is None:  # read just this window (plus a margin) from events.h5
        ev = load_events(ctx["seq"], tq - window_s - 0.001, tq + 0.001)
    sel = (ev["t"] > tq - window_s) & (ev["t"] <= tq)
    events = {k: v[sel] for k, v in ev.items()}
    fe = event_features(ctx["cfg"], ctx["ev_net"], events, ctx["device"])
    kp = einexus_to_hloc(fe["sparse_positions"][0])

    per_frame = {n: match_one(ctx["matcher"], fe, ctx["map_feats"][n], ctx["device"]) for n in map_names}
    ranked = sorted(map_names, key=lambda n: -len(per_frame[n]))[:top_k]
    pairs = lift_matches_to_3d(kp, [(n, per_frame[n]) for n in ranked], model)

    # GT match precision: project each pair's 3D point with the GT pose into the event camera
    err = reprojection_error_gt(pairs["xyz"], pairs["uv"], R_gt, t_gt, cam)
    precision = [float(np.mean(err < px)) if len(err) else np.nan for px in PRECISION_PX]

    pose = estimate_pose(pairs["uv"], pairs["xyz"], cam, random_seed=seed)
    pos_err = rot_err = np.nan
    if pose is not None:
        pos_err = float(np.linalg.norm(camera_center(pose["R"], pose["t"]) - c_gt))
        rot_err = rotation_error_deg(pose["R"], R_gt)
    row = {
        "t_offset_s": round(float(t_offset_s), 3), "window_ms": round(1000 * window_s), "n_events": int(sel.sum()),
        "event_kps": len(kp), "best_frame_matches": len(per_frame[ranked[0]]),
        "matches_topk": int(sum(len(per_frame[n]) for n in ranked)), "pairs_2d3d": len(pairs["uv"]),
        "precision_5px": precision[0], "precision_12px": precision[1], "nearest_in_topk": nearest in ranked,
        "num_inliers": 0 if pose is None else pose["num_inliers"],
        "pos_err_m": pos_err, "rot_err_deg": rot_err, "runtime_s": round(time.time() - t, 1),
    }
    return {"row": row, "events": events, "kp": kp, "scores": fe["sparse_positions"][0][:, 2].cpu().numpy(),
            "per_frame": per_frame, "ranked": ranked, "nearest": nearest, "pairs": pairs, "pair_err_px": err,
            "pose": pose, "R_gt": R_gt, "t_gt": t_gt}


def reprojection_error_gt(xyz: np.ndarray, uv: np.ndarray, R_gt: np.ndarray, t_gt: np.ndarray,
                          cam: pycolmap.Camera) -> np.ndarray:
    """Pixel distance between `uv` (COLMAP convention) and `xyz` projected with the GT pose; inf behind the camera."""
    if len(xyz) == 0:
        return np.zeros(0)
    p_cam = np.asarray(xyz) @ R_gt.T + t_gt
    front = p_cam[:, 2] > 0
    err = np.full(len(p_cam), np.inf)
    err[front] = np.linalg.norm(cam.img_from_cam(p_cam[front]) - np.asarray(uv)[front], axis=1)
    return err


def run_on_query_times(cfg: dict, query_times_csv: str | Path, windows_s=(0.02, 0.05), out_dir: Path = OUT,
                       top_k: int = 10, seq: str = "01_peanuts_light", device: str | None = None, seed: int = 0) -> dict:
    """WP3 on the query times of another run (e.g. a WP2 query_times.csv: same names, each window ending at that
    query's t_end), so WP2 and WP3 are compared on the same moments. Per window length, writes in out_dir:
        results_<w>ms.txt (+ _logs.pkl)   results format + inlier counts in hloc's log layout (vamr.evaluation reads both)
        diagnostics_<w>ms.csv             one row per query (prototype columns + name, t_end)
        config_used.yaml                  the map (name, camera), the settings and the WP3 config
    Returns {window_ms: results path}."""
    from vamr.pose import write_inlier_logs, write_results

    qt = pd.read_csv(query_times_csv)
    ctx = setup(cfg, seq, device, t_range_s=None)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_config_used(out_dir / "config_used.yaml", cfg, ctx["map"], query_times=str(query_times_csv),
                      windows_ms=[round(1000 * w) for w in windows_s], top_k=top_k, seq=seq, seed=seed)
    paths = {}
    for win in windows_s:
        poses, logs, rows = {}, {}, []
        for k, (name, t_end) in enumerate(zip(qt["name"], qt["t_end"])):
            r = localize_query(ctx, float(t_end) - ctx["t0_gt"], win, top_k, seed)
            poses[name] = r["pose"]
            logs[name] = {"num_inliers": r["row"]["num_inliers"], "num_pairs_2d3d": r["row"]["pairs_2d3d"]}
            rows.append({"name": name, "t_end": float(t_end), **r["row"]})
            if k % 10 == 0:
                print(f"{round(1000 * win)} ms: {k + 1}/{len(qt)} queries", flush=True)
        ms = round(1000 * win)
        paths[ms] = out_dir / f"results_{ms}ms.txt"
        write_results(poses, paths[ms])
        write_inlier_logs(logs, f"{paths[ms]}_logs.pkl")
        pd.DataFrame(rows).to_csv(out_dir / f"diagnostics_{ms}ms.csv", index=False)
    return paths


def run(cfg: dict, windows_s=(0.005, 0.02, 0.05), query_offsets_s=None, top_k: int = 10,
        seq: str = "01_peanuts_light", device: str | None = None, seed: int = 0) -> pd.DataFrame:
    """All queries x windows -> outputs/wp3/prototype/prototype_<matcher>.csv (one row per query and window),
    with the map and settings in prototype_<matcher>_config_used.yaml."""
    query_offsets_s = np.arange(0.2, 2.01, 0.2) if query_offsets_s is None else np.asarray(query_offsets_s)
    ctx = setup(cfg, seq, device, t_range_s=(float(query_offsets_s.min()) - max(windows_s),
                                             float(query_offsets_s.max()) + 0.001))
    rows = []
    for off in query_offsets_s:
        for win in windows_s:
            r = localize_query(ctx, off, win, top_k, seed)["row"]
            rows.append(r)
            print(f"t+{off:.1f}s win {r['window_ms']:3d} ms: {r['n_events']:>7d} ev, {r['event_kps']} kps, "
                  f"best frame {r['best_frame_matches']} matches, pairs {r['pairs_2d3d']}, "
                  f"precision@5/12px {r['precision_5px']:.2f}/{r['precision_12px']:.2f}, "
                  f"nearest-in-top{top_k} {r['nearest_in_topk']}, inliers {r['num_inliers']}, "
                  f"err {100 * r['pos_err_m']:.1f} cm / {r['rot_err_deg']:.2f} deg ({r['runtime_s']} s)", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"prototype_{cfg['matching']['matcher']}.csv", index=False)
    write_config_used(OUT / f"prototype_{cfg['matching']['matcher']}_config_used.yaml", cfg, ctx["map"],
                      windows_ms=[round(1000 * w) for w in windows_s], query_offsets_s=[float(o) for o in query_offsets_s],
                      top_k=top_k, seq=seq, seed=seed)
    return df
