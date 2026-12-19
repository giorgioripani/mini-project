"""The WP3 pipeline: localize the event camera from a window of events with EI-Nexus, without a reconstructed image.

    events (cam1, raw) -> EI-Nexus voxel grid + mask -> event keypoints (stage-1 extractor)
    map: WP1 keypoints + EI-Nexus SuperPoint descriptors (option A, src/vamr/wp3/README.md section 3), all registered map frames
    MNN (or LightGlue) against the map frames -> the top-K frames by PnP inliers per frame (matching.rank_by)
    -> vamr.pose.lift_matches_to_3d -> vamr.pose.estimate_pose (cam1 OPENCV camera) -> errors vs cam1 GT

Entry points: setup() once, then localize_query() per query; run_on_query_times() for all query times of a WP2 run
(what scripts/run_wp3_experiments.py and the notebooks use); run() is the first prototype run of WP3_notebook (P1)
and writes to outputs/wp3/prototype/.

Diagnostics per query (so a failure can be explained):
    match precision   share of 2D-3D pairs whose 3D point, projected with the GT pose, lands within 5 / 12 px of the
                      event keypoint (the pose step can only work if this is clearly above chance)
    nearest_in_topk   whether the map frame closest in time to the query is among the top-K frames (meaningless
                      when the map comes from another recording than the events)
The map is paths.map of wp3_configs.yaml (folder outputs/wp1/<map>/, vamr.maps).
Writes only to outputs/wp3/prototype/ and outputs/wp3/<map>/ (git-ignored); every output records the map it used.

Settings from wp3_configs.yaml: run.sequence (default sequence), matching.matcher, matching.top_k_frames (K),
matching.map_frames (all, or a stride S for coarse-to-fine frame selection, see rank_frames), matching.rank_by
(inliers / matches) and verify_frames, matching.lightglue_frames (frame_ranking, lightglue_shortlist).

Speed: the map features live on the device from setup() on, and MNN matching against all map frames is done in
batches of frames (match_frames), with exactly the matches of EI-Nexus's matcher (see match_mnn). LightGlue keeps
EI-Nexus's per-frame matcher. run_on_query_times saves after every query and resumes an interrupted run.
"""
import copy
import os
import pickle
import subprocess
import time
from pathlib import Path

import torch  # noqa: F401  before pycolmap (macOS)
import h5py
import numpy as np
import pandas as pd
import pycolmap
import yaml

from vamr.eds_io import load_calib, load_events, load_groundtruth
from vamr.evaluation import ground_truth, load_pickle, rotation_error_deg
from vamr.maps import Map, gt_camera, resolve_map
from vamr.pose import camera_center, estimate_pose, lift_matches_to_3d
from vamr.wp3.conventions import einexus_to_hloc, hloc_to_einexus
from vamr.wp3.load_einexus import (REPO_ROOT, einexus_modules, load_event_extractor, load_image_extractor,
                                   load_matcher, load_representations, resolve_device)

WP3_ROOT = REPO_ROOT / "outputs" / "wp3"
OUT = WP3_ROOT / "prototype"
MAP_FEATURES_CACHE = "map_features_sp_wp1kp.pt"
MATCH_CHUNK_FRAMES = 64
FRAME_CHECK_TRIALS = 2000  # RANSAC trials of the per-frame check (frame_inliers): same best frames as the default
                            # (10000) on the tested queries, ~4x faster
PRECISION_PX = (5.0, 12.0)  # 12 px = PnP's inlier threshold; 5 px ~ the GT/map accuracy (0.5 deg ~ 5 px here)


def wp1_map(cfg: dict) -> Map:
    """The WP1 map of the config (paths.map), with the files WP3 reads."""
    return resolve_map(cfg["paths"]["map"], need=("sfm_aligned", "map_frames", "local_feats", "images"))


def map_features_cache(cfg: dict) -> Path:
    """Cache of the option-A map features of the config's map: outputs/wp3/<map>/map_features_sp_wp1kp.pt."""
    return WP3_ROOT / wp1_map(cfg).name / MAP_FEATURES_CACHE


def same_queries_dir(map_name: str, wp2_run: str) -> Path:
    """Folder of the WP3 results on the query times of a WP2 run: outputs/wp3/<map>/same_queries_as/<wp2 run>/."""
    return WP3_ROOT / map_name / "same_queries_as" / wp2_run


def write_config_used(path: Path, cfg: dict, the_map: Map, **settings) -> Path:
    """Records the WP3 config, the map (name, camera) and the run settings of an output in a YAML file. The recorded
    config's run.sequence is the sequence really used (settings["seq"]), not the default of wp3_configs.yaml."""
    cfg = copy.deepcopy(cfg)
    if settings.get("seq"):
        cfg["run"]["sequence"] = settings["seq"]
    record = {"map": the_map.record(), "settings": settings, "config": cfg}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(record, sort_keys=False, default_flow_style=None))
    return path


def code_version() -> dict:
    """The git commit of the code and whether tracked files in src/ or scripts/ have uncommitted changes (None, None
    without git)."""
    def git(*args):
        return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=True).stdout
    try:
        return {"git_commit": git("rev-parse", "--short", "HEAD").strip(),
                "uncommitted_changes": bool(git("status", "--porcelain", "-uno", "--", "src", "scripts").strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "uncommitted_changes": None}


def window_records(out_dir: Path, windows_ms: list[int], record: dict) -> dict[int, dict]:
    """How the results of every window in out_dir were made, {window_ms: record}: `record` for the windows of this
    run, and what the existing config_used.yaml says for the other windows that have results. Files written before
    these records existed give the top_k, seed, matching and keypoints they were made with."""
    path = out_dir / "config_used.yaml"
    old = (yaml.safe_load(path.read_text()) or {}) if path.is_file() else {}
    settings, config = old.get("settings") or {}, old.get("config") or {}
    known = settings.get("windows") or {
        w: {**{k: settings[k] for k in ("top_k", "seed") if k in settings},
            **{k: config[k] for k in ("matching", "keypoints") if k in config}}
        for w in settings.get("windows_ms") or []}
    kept = {int(w): r for w, r in known.items() if (out_dir / f"results_{w}ms.txt").exists()}
    return dict(sorted({**kept, **{w: copy.deepcopy(record) for w in windows_ms}}.items()))


def cam1_camera() -> pycolmap.Camera:
    """The event camera exactly as WP2 writes it for unrectified queries (make_queries.py): OPENCV, cx/cy + 0.5."""
    cam1 = load_calib()["cam1"]
    fx, fy, cx, cy = cam1.K[0, 0], cam1.K[1, 1], cam1.K[0, 2] + 0.5, cam1.K[1, 2] + 0.5
    return pycolmap.Camera(model="OPENCV", width=cam1.size[0], height=cam1.size[1],
                           params=[fx, fy, cx, cy, *cam1.D])


def event_image_size() -> tuple[int, int]:
    """(H, W) of the event sensor (cam1), from the calibration."""
    width, height = load_calib()["cam1"].size
    return int(height), int(width)


def map_image_size(the_map: Map) -> tuple[int, int]:
    """(H, W) of the map images, from the map's map_camera.txt ("PINHOLE W H fx fy cx cy")."""
    _, width, height, *_ = the_map.camera_line().split()
    return int(height), int(width)


def map_frames_stride(cfg: dict) -> int | None:
    """matching.map_frames: "all" (or null) -> None (every map frame), an integer S >= 1 -> S (coarse-to-fine)."""
    value = cfg["matching"].get("map_frames", "all")
    if value is None or value == "all":
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"matching.map_frames must be 'all' or an integer >= 1, got {value!r}")
    return value


def frame_ranking(cfg: dict) -> dict:
    """matching.rank_by (inliers = geometric check per frame, frame_inliers, the default / matches = number of
    matches, the default before 19 Dec) and matching.verify_frames (inliers only: how many frames, by number of matches, are checked;
    null / "all" = every matched frame)."""
    rank_by = cfg["matching"].get("rank_by", "inliers")
    if rank_by not in ("matches", "inliers"):
        raise ValueError(f"matching.rank_by must be 'matches' or 'inliers', got {rank_by!r}")
    verify = cfg["matching"].get("verify_frames")
    if verify == "all":
        verify = None
    if verify is not None and (isinstance(verify, bool) or not isinstance(verify, int) or verify < 1):
        raise ValueError(f"matching.verify_frames must be 'all' or an integer >= 1, got {verify!r}")
    return {"rank_by": rank_by, "verify_frames": verify}


def lightglue_shortlist(cfg: dict) -> int | None:
    """matching.lightglue_frames for matcher lightglue: N >= 1 = MNN shortlists N frames for LightGlue (rank_frames);
    null / "all" = LightGlue on every frame (slow on a CPU). None for matcher mnn."""
    if cfg["matching"]["matcher"] != "lightglue":
        return None
    value = cfg["matching"].get("lightglue_frames")
    if value is None or value == "all":
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"matching.lightglue_frames must be 'all' or an integer >= 1, got {value!r}")
    return value


# ---------------------------------------------------------------------------------------------------------------------
# Map side (option A): WP1 keypoints, EI-Nexus descriptors
# ---------------------------------------------------------------------------------------------------------------------

def map_features_option_a(cfg: dict, names: list[str], device, cache: Path | None = None) -> dict:
    """{map name: {"positions" (N,3) EI convention, "descriptors" (N,256), "n": N}}; WP1's keypoints in WP1's
    order, descriptors re-sampled with EI-Nexus's own function (validated in WP3_notebook E5). Cached once per map
    (cache None = outputs/wp3/<paths.map>/map_features_sp_wp1kp.pt), re-read when it exists."""
    the_map = wp1_map(cfg)
    cache = map_features_cache(cfg) if cache is None else Path(cache)
    if cache.exists():
        feats = torch.load(cache, weights_only=True)
        if all(n in feats for n in names):
            return feats
    net = load_image_extractor(cfg, device)
    sparsify = einexus_modules(cfg).sparsify_low_resolution_descriptors
    image_size = map_image_size(the_map)
    feats = {}
    import cv2
    with h5py.File(the_map.local_feats, "r") as h5:
        for name in names:
            img = cv2.imread(str(the_map.images / name), cv2.IMREAD_GRAYSCALE)
            with torch.no_grad():
                raw = net(torch.from_numpy(img).float()[None, None].to(device))["raw_descriptors"]
            kp = h5[name]["keypoints"][()].astype(np.float64)
            pos = torch.from_numpy(hloc_to_einexus(kp, h5[name]["scores"][()])).to(device)
            desc = sparsify(raw, [pos], image_size)[0]
            feats[name] = {"positions": pos.cpu(), "descriptors": desc.cpu(), "n": len(kp)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(feats, cache)
    return feats


def map_features_on_device(map_feats: dict, names: list[str], device) -> dict:
    """The map features of `names`, moved to the device ONCE: positions and descriptors concatenated over all frames
    ("positions" (sum N, 3), "descriptors" (sum N, 256)), with each frame's "offsets" and "counts" into them, and
    per-frame views ("frame_positions", "frame_descriptors") of the same memory."""
    positions = torch.cat([map_feats[n]["positions"] for n in names]).to(device)
    descriptors = torch.cat([map_feats[n]["descriptors"] for n in names]).to(device)
    counts = [len(map_feats[n]["descriptors"]) for n in names]
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(int).tolist()
    return {
        "names": list(names), "index": {n: i for i, n in enumerate(names)}, "counts": counts, "offsets": offsets,
        "positions": positions, "descriptors": descriptors,
        "frame_positions": [positions[o:o + c] for o, c in zip(offsets, counts)],
        "frame_descriptors": [descriptors[o:o + c] for o, c in zip(offsets, counts)],
    }


# ---------------------------------------------------------------------------------------------------------------------
# Event side
# ---------------------------------------------------------------------------------------------------------------------

def event_features(cfg: dict, net, events: dict, device, image_size: tuple[int, int] | None = None) -> dict:
    """Voxel grid (EI-Nexus's own function) + mask (pixels with >= 1 event) -> EI-Nexus event features.
    image_size (H, W): the event sensor's, from the calibration if None."""
    H, W = event_image_size() if image_size is None else image_size
    rep = load_representations(cfg)
    ev = {k: np.asarray(v).copy() for k, v in events.items()}
    voxel = rep.events_to_voxel_grid(ev, (16, H, W))
    mask = np.zeros((H, W), dtype=bool)
    mask[events["y"].astype(int), events["x"].astype(int)] = True
    with torch.no_grad():
        return net(voxel[None].to(device), torch.from_numpy(mask)[None, None].to(device))


def match_one(matcher, fe: dict, fm: dict, device, image_size: tuple[int, int] | None = None) -> np.ndarray:
    """EI-Nexus's matcher (MNN or LightGlue) between one event window and one map frame -> (M, 2) [event kp index,
    WP1 map kp index]. image_size (H, W) of the map frame (the event sensor's if None)."""
    H, W = event_image_size() if image_size is None else image_size
    feats1 = {"sparse_positions": [fm["positions"].to(device)], "sparse_descriptors": [fm["descriptors"].to(device)],
              "image_size": [torch.tensor([H, W], device=device)]}
    m0 = matcher(fe, feats1)["matches0"][0].reshape(-1).cpu().numpy()
    a = np.nonzero(m0 > -1)[0]
    return np.column_stack([a, m0[a]]).astype(np.int64)


def match_mnn(ctx: dict, fe: dict, names: list[str]) -> dict[str, np.ndarray]:
    """MNN between one event window and the map frames `names`, with exactly the matches of EI-Nexus's MNN matcher
    (core/modules/matchers/MNN.py: no descriptor normalisation, similarity = einsum of the descriptors, nearest
    neighbour = topk(1) in both directions, mutual check), but batched over frames and without its per-keypoint
    Python loop (one GPU sync per event keypoint and frame, ~99 % of the old query time).

    Per chunk of MATCH_CHUNK_FRAMES frames:
      1. each frame's similarity with EI-Nexus's own call, torch.einsum("bnd,bmd->bnm") on (1, N, D) x (1, M, D),
         so the values are bit-identical (a single big matrix product gives values up to ~1e-6 different, which
         could flip a near-tie, so it is not used);
      2. stacked into (B, N, max M) with -inf padding; nearest neighbours of all frames with one topk(1) per
         direction, mutual check as in EI-Nexus;
      3. a frame where some row or column maximum is not unique (an exact tie, where topk's choice could depend on
         the tensor layout), or a matcher with a ratio / distance threshold, is redone with EI-Nexus's find_nn and
         mutual_check on its own similarity. A frame or window without keypoints has no matches (as in EI-Nexus).
    Returns {frame name: (M, 2) int64 [event kp index, map kp index]}, event kp index ascending."""
    mf, device = ctx["map_dev"], ctx["device"]
    mnn = einexus_modules(ctx["cfg"])
    if ctx["cfg"]["matching"]["matcher"] == "mnn":
        ratio, distance = ctx["matcher"].matcher.ratio_thresh, ctx["matcher"].matcher.distance_thresh
    else:  # MNN only shortlists frames for LightGlue (rank_frames): plain mutual nearest neighbours
        ratio = distance = None
    d0 = fe["sparse_descriptors"][0]
    n_events = d0.shape[0]
    empty = np.zeros((0, 2), dtype=np.int64)
    out = {}
    if n_events == 0:
        return {name: empty for name in names}
    ids = [mf["index"][name] for name in names if mf["counts"][mf["index"][name]] > 0]
    out.update({name: empty for name in names if mf["counts"][mf["index"][name]] == 0})
    inds0 = torch.arange(n_events, device=device)
    with torch.no_grad():
        for a in range(0, len(ids), MATCH_CHUNK_FRAMES):
            chunk = ids[a:a + MATCH_CHUNK_FRAMES]
            counts = [mf["counts"][i] for i in chunk]
            sims = [torch.einsum("bnd,bmd->bnm", d0[None], mf["frame_descriptors"][i][None]) for i in chunk]
            buf = d0.new_full((len(chunk), n_events, max(counts)), float("-inf"))
            for j, s in enumerate(sims):
                buf[j, :, :counts[j]] = s[0]
            m0 = buf.topk(1, dim=-1).indices[..., 0]
            m1 = buf.topk(1, dim=-2).indices[:, 0, :]
            valid = torch.arange(buf.shape[2], device=device)[None, :] < torch.tensor(counts, device=device)[:, None]
            tie0 = ((buf == buf.max(dim=-1, keepdim=True).values).sum(-1) > 1).any(-1)
            tie1 = (((buf == buf.max(dim=-2, keepdim=True).values).sum(-2) > 1) & valid).any(-1)
            m0 = torch.where(torch.gather(m1, 1, m0) == inds0[None, :], m0, m0.new_tensor(-1))
            redo = (tie0 | tie1).cpu().numpy() | bool(ratio or distance)
            for j in np.nonzero(redo)[0]:
                sim = sims[j]
                m0_j, _ = mnn.mutual_check(mnn.find_nn(sim, ratio, distance),
                                           mnn.find_nn(sim.transpose(1, 2), ratio, distance))
                m0[j] = m0_j[0]
            m0 = m0.cpu().numpy()
            for j, i in enumerate(chunk):
                k = np.nonzero(m0[j] > -1)[0]
                out[mf["names"][i]] = np.column_stack([k, m0[j][k]]).astype(np.int64)
    return {name: out[name] for name in names}


def match_frames(ctx: dict, fe: dict, names: list[str] | None = None, matcher: str | None = None) -> dict[str, np.ndarray]:
    """Matches of one event window with the map frames `names` (None = every registered map frame):
    {frame name: (M, 2) [event kp index, WP1 map kp index]}. MNN: batched (match_mnn); LightGlue: EI-Nexus's
    matcher frame by frame (match_one), with the map features already on the device. matcher None = the config's."""
    names = ctx["map_names"] if names is None else list(names)
    if (matcher or ctx["cfg"]["matching"]["matcher"]) == "mnn":
        return match_mnn(ctx, fe, names)
    mf = ctx["map_dev"]
    return {n: match_one(ctx["matcher"], fe, {"positions": mf["frame_positions"][mf["index"][n]],
                                              "descriptors": mf["frame_descriptors"][mf["index"][n]]},
                         ctx["device"], ctx["map_image_size"]) for n in names}


def frame_inliers(ctx: dict, kp: np.ndarray, name: str, matches: np.ndarray, seed: int = 0) -> int:
    """Geometric check of one map frame: PnP-RANSAC (12 px, without refinement) on the 2D-3D pairs of this frame
    alone -> its number of inliers (0 below 6 pairs or without a pose). Correct matches agree on one pose, random
    ones do not, so this separates the frames that really show the query's view from frames with many chance matches."""
    if len(matches) < 6:
        return 0
    pairs = lift_matches_to_3d(kp, [(name, matches)], ctx["model"])
    if len(pairs["uv"]) < 6:
        return 0
    options = pycolmap.AbsolutePoseEstimationOptions()
    options.ransac.max_error = 12.0
    options.ransac.random_seed = seed
    options.ransac.max_num_trials = FRAME_CHECK_TRIALS
    ret = pycolmap.estimate_absolute_pose(pairs["uv"], pairs["xyz"], ctx["cam"], options)
    return 0 if ret is None else int(ret["num_inliers"])


def rank_frames(ctx: dict, fe: dict, top_k: int, kp: np.ndarray | None = None,
                seed: int = 0) -> tuple[list[str], dict[str, np.ndarray]]:
    """The top_k map frames by number of matches (ties: map-name order) and the matches of every frame matched.
    matching.map_frames all: every registered frame is matched (as before). An integer stride S (coarse-to-fine):
    every S-th frame is matched, then the frames within S of the top_k best of those, and all frames matched so far
    are ranked. With matcher lightglue and matching.lightglue_frames N: MNN (batched, on the same event features)
    shortlists the N frames with the most matches, LightGlue matches only those (it takes ~0.3 s per frame on a CPU,
    too slow for every frame), and the top_k are ranked by LightGlue's matches.
    matching.rank_by inliers (needs kp, the event keypoints in hloc convention): the matched frames (all, or the
    matching.verify_frames with the most matches) are ranked by frame_inliers instead of their number of matches;
    ctx["last_frame_inliers"] keeps {frame: inliers} for the diagnostics.
    Returns (ranked names, {frame name: matches}); with a shortlist, the matches are LightGlue's."""
    names, stride = ctx["map_names"], ctx["map_frames_stride"]
    shortlist = ctx["lightglue_frames"]
    first = "mnn" if shortlist else None
    if stride is None or stride == 1:
        per_frame = match_frames(ctx, fe, matcher=first)
    else:
        per_frame = match_frames(ctx, fe, names[::stride], matcher=first)
        best = sorted(per_frame, key=lambda n: (-len(per_frame[n]), ctx["map_dev"]["index"][n]))[:top_k]
        position = {n: i for i, n in enumerate(names)}
        near = sorted({names[j] for n in best for j in range(max(0, position[n] - stride),
                                                             min(len(names), position[n] + stride + 1))}
                      - set(per_frame), key=position.get)
        per_frame.update(match_frames(ctx, fe, near, matcher=first))
    candidates = [n for n in names if n in per_frame]
    if shortlist:
        short = sorted(candidates, key=lambda n: -len(per_frame[n]))[:shortlist]
        per_frame = match_frames(ctx, fe, short)  # LightGlue
        candidates = [n for n in names if n in per_frame]
    by_count = sorted(candidates, key=lambda n: -len(per_frame[n]))
    if ctx["rank_by"] == "inliers":
        verify = by_count if ctx["verify_frames"] is None else by_count[:ctx["verify_frames"]]
        inliers = {n: frame_inliers(ctx, kp, n, per_frame[n], seed) for n in verify}
        ctx["last_frame_inliers"] = inliers
        return sorted(verify, key=lambda n: (-inliers[n], -len(per_frame[n])))[:top_k], per_frame
    return by_count[:top_k], per_frame


# ---------------------------------------------------------------------------------------------------------------------
# Running queries: setup once, then one call per query
# ---------------------------------------------------------------------------------------------------------------------

def setup(cfg: dict, seq: str | None = None, device: str | None = None, t_range_s=(0.0, 2.1)) -> dict:
    """Everything a query needs, loaded once: map, map features (moved to the device once), networks, camera, GT,
    events of t_range_s (seconds after the first GT time, with margin for the longest window). t_range_s=None: no
    events are preloaded and every query reads its own window from events.h5 (for long spans: 10 s of events is
    ~2.5 GB). seq None = run.sequence of the config. device None = run.device of the config (auto: cuda if
    available, else cpu). top_k_frames and map_frames come from the config's matching section."""
    seq = seq or cfg["run"]["sequence"]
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
        "map_dev": map_features_on_device(map_feats, map_names, device),
        "image_size": event_image_size(), "map_image_size": map_image_size(the_map),
        "top_k": int(cfg["matching"]["top_k_frames"]), "map_frames_stride": map_frames_stride(cfg),
        "lightglue_frames": lightglue_shortlist(cfg), **frame_ranking(cfg),
        "ev_net": load_event_extractor(cfg, device), "matcher": load_matcher(cfg, device),
        "cam": cam1_camera(), "gt": ground_truth(seq, gt_camera(False, the_map)),
        "events": None if t_range_s is None else load_events(seq, t0_gt + t_range_s[0] - 0.06, t0_gt + t_range_s[1]),
    }


def localize_query(ctx: dict, t_offset_s: float, window_s: float, top_k: int | None = None, seed: int = 0) -> dict:
    """One event window ending at (first GT time + t_offset_s): matches, 2D-3D pairs, pose, diagnostics.
    top_k None = matching.top_k_frames of the config.
    Returns a dict with the summary `row` (one line of the prototype CSV) and the details used for figures."""
    top_k = ctx["top_k"] if top_k is None else top_k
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
    fe = event_features(ctx["cfg"], ctx["ev_net"], events, ctx["device"], ctx["image_size"])
    kp = einexus_to_hloc(fe["sparse_positions"][0])

    ranked, per_frame = rank_frames(ctx, fe, top_k, kp, seed)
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
        "frames_matched": len(per_frame),
        "top_frame_inliers": (ctx.get("last_frame_inliers") or {}).get(ranked[0]) if ctx["rank_by"] == "inliers" else None,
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


def wp2_run_sequence(query_times_csv: str | Path) -> str | None:
    """run.sequence of the WP2 run a query_times.csv belongs to (its config_used.yaml), None if there is none."""
    path = Path(query_times_csv).parent / "config_used.yaml"
    if not path.is_file():
        return None
    return ((yaml.safe_load(path.read_text()) or {}).get("run") or {}).get("sequence")


def run_settings(ctx: dict, query_times_csv: Path, window_ms: int, top_k: int, seed: int) -> dict:
    """Everything that decides the results of one window of run_on_query_times: a partial run is resumed only if
    these are equal."""
    cfg = ctx["cfg"]
    return {"map": ctx["map"].record(), "sequence": ctx["seq"], "query_times": Path(query_times_csv).as_posix(),
            "window_ms": window_ms, "top_k": top_k, "seed": seed,
            "matching": {"matcher": cfg["matching"]["matcher"], "map_frames": cfg["matching"].get("map_frames", "all"),
                         **({"lightglue_frames": cfg["matching"].get("lightglue_frames")}
                            if cfg["matching"]["matcher"] == "lightglue" else {}),
                         **frame_ranking(cfg)},
            "keypoints": dict(cfg["keypoints"])}


def partial_paths(out_dir: Path, window_ms: int) -> tuple[Path, Path]:
    """The files of an unfinished window: partial_<w>ms.pkl (settings, poses, logs, rows) and a readable
    diagnostics_<w>ms.partial.csv."""
    return out_dir / f"partial_{window_ms}ms.pkl", out_dir / f"diagnostics_{window_ms}ms.partial.csv"


def load_partial(out_dir: Path, window_ms: int, settings: dict) -> dict:
    """The saved state of an unfinished window, if it was made with the same settings; otherwise an empty state
    (and a message saying why it starts over)."""
    state = {"settings": settings, "poses": {}, "logs": {}, "rows": []}
    path, _ = partial_paths(out_dir, window_ms)
    if not path.is_file():
        return state
    saved = load_pickle(path)
    if saved.get("settings") != settings:
        old = saved.get("settings") or {}
        changed = sorted(k for k in set(old) | set(settings) if old.get(k) != settings.get(k))
        print(f"{window_ms} ms: {path.name} was made with other settings ({', '.join(changed)}): starting over", flush=True)
        return state
    print(f"{window_ms} ms: resuming, {len(saved['rows'])} queries already done ({path.name})", flush=True)
    return saved


def save_partial(out_dir: Path, window_ms: int, state: dict) -> None:
    """Saves the state of an unfinished window (written to a temporary file first, so an interruption while saving
    never leaves a broken file)."""
    path, csv = partial_paths(out_dir, window_ms)
    tmp = path.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(state, f)
    os.replace(tmp, path)
    pd.DataFrame(state["rows"]).to_csv(csv, index=False)


def format_seconds(seconds: float) -> str:
    """e.g. 75 -> "1 min 15 s", 3725 -> "1 h 02 min"."""
    seconds = int(round(seconds))
    if seconds >= 3600:
        return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"
    if seconds >= 60:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds} s"


def run_on_query_times(cfg: dict, query_times_csv: str | Path, windows_s=(0.02, 0.05), out_dir: Path | None = None,
                       top_k: int | None = None, seq: str | None = None, device: str | None = None,
                       seed: int = 0) -> dict:
    """WP3 on the query times of another run (e.g. a WP2 query_times.csv: same names, each window ending at that
    query's t_end), so WP2 and WP3 are compared on the same moments. Per window length, writes in out_dir:
        results_<w>ms.txt (+ _logs.pkl)   results format + inlier counts in hloc's log layout (vamr.evaluation reads both)
        diagnostics_<w>ms.csv             one row per query (prototype columns + name, t_end)
        config_used.yaml                  the map (name, camera), the settings and the WP3 config of the last run, and
                                          settings.windows: for every window with results, its top_k, seed, matching
                                          and keypoint settings, device and code version
    Defaults: out_dir None = outputs/wp3/<map>/same_queries_as/<folder of query_times_csv>/; top_k None =
    matching.top_k_frames; seq None = run.sequence of the WP2 run's config_used.yaml (else of the WP3 config).
    Resumable: after every query the window's state is saved (partial_<w>ms.pkl, diagnostics_<w>ms.partial.csv);
    a restart skips the queries already done if map, sequence, query times, window, top_k, seed, matching and
    keypoint settings are the same, otherwise it starts the window over. The partial files are removed when the
    window is complete.
    Returns {window_ms: results path}."""
    from vamr.pose import write_inlier_logs, write_results

    query_times_csv = Path(query_times_csv)
    qt = pd.read_csv(query_times_csv)
    seq = seq or wp2_run_sequence(query_times_csv) or cfg["run"]["sequence"]
    ctx = setup(cfg, seq, device, t_range_s=None)
    top_k = ctx["top_k"] if top_k is None else top_k
    out_dir = same_queries_dir(ctx["map"].name, query_times_csv.parent.name) if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    windows = window_records(out_dir, [round(1000 * w) for w in windows_s],
                             {"top_k": top_k, "seed": seed, "matching": cfg["matching"], "keypoints": cfg["keypoints"],
                              "device": str(ctx["device"]), **code_version()})
    write_config_used(out_dir / "config_used.yaml", cfg, ctx["map"], query_times=str(query_times_csv),
                      windows_ms=list(windows), top_k=top_k, seq=seq, seed=seed,
                      map_frames=cfg["matching"].get("map_frames", "all"), device=str(ctx["device"]), windows=windows)
    paths = {}
    for win in windows_s:
        ms = round(1000 * win)
        state = load_partial(out_dir, ms, run_settings(ctx, query_times_csv, ms, top_k, seed))
        done = {row["name"] for row in state["rows"]}
        todo = [(name, float(t_end)) for name, t_end in zip(qt["name"], qt["t_end"]) if name not in done]
        t_window, n_new = time.time(), 0
        for name, t_end in todo:
            r = localize_query(ctx, t_end - ctx["t0_gt"], win, top_k, seed)
            state["poses"][name] = r["pose"]
            state["logs"][name] = {"num_inliers": r["row"]["num_inliers"], "num_pairs_2d3d": r["row"]["pairs_2d3d"]}
            state["rows"].append({"name": name, "t_end": t_end, **r["row"]})
            save_partial(out_dir, ms, state)
            n_new += 1
            n_done = len(state["rows"])
            if n_new == 1 or n_done % 10 == 0 or n_done == len(qt):
                elapsed = time.time() - t_window
                left = elapsed / n_new * (len(todo) - n_new)
                print(f"{ms} ms: {n_done}/{len(qt)} queries | {format_seconds(elapsed)} elapsed, "
                      f"~{format_seconds(left)} left", flush=True)
        order = {name: i for i, name in enumerate(qt["name"])}
        rows = sorted(state["rows"], key=lambda row: order[row["name"]])
        paths[ms] = out_dir / f"results_{ms}ms.txt"
        write_results({row["name"]: state["poses"][row["name"]] for row in rows}, paths[ms])
        write_inlier_logs({row["name"]: state["logs"][row["name"]] for row in rows}, f"{paths[ms]}_logs.pkl")
        pd.DataFrame(rows).to_csv(out_dir / f"diagnostics_{ms}ms.csv", index=False)
        for path in partial_paths(out_dir, ms):
            path.unlink(missing_ok=True)
        print(f"{ms} ms: done -> {paths[ms]}", flush=True)
    return paths


def run(cfg: dict, windows_s=(0.005, 0.02, 0.05), query_offsets_s=None, top_k: int | None = None,
        seq: str | None = None, device: str | None = None, seed: int = 0) -> pd.DataFrame:
    """All queries x windows -> outputs/wp3/prototype/prototype_<matcher>.csv (one row per query and window),
    with the map and settings in prototype_<matcher>_config_used.yaml. seq None = run.sequence, top_k None =
    matching.top_k_frames of the config."""
    seq = seq or cfg["run"]["sequence"]
    query_offsets_s = np.arange(0.2, 2.01, 0.2) if query_offsets_s is None else np.asarray(query_offsets_s)
    ctx = setup(cfg, seq, device, t_range_s=(float(query_offsets_s.min()) - max(windows_s),
                                             float(query_offsets_s.max()) + 0.001))
    top_k = ctx["top_k"] if top_k is None else top_k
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
                      top_k=top_k, seq=seq, seed=seed, map_frames=cfg["matching"].get("map_frames", "all"),
                      device=str(ctx["device"]), **code_version())
    return df
