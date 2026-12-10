"""
Comparison of WP1 maps built with different settings (features, pairs, seed, frame selection, ...).

For every map folder (outputs/wp1/<map name>/) it reads:
    config_used.yaml   the settings the map was built with
    map_report.txt     registered frames, 3D points, mean reprojection error
    alignment.txt      scale and alignment residuals (cameras used in the final fit)
    sfm_aligned/       the aligned map, to compute the error of every map camera against the ground truth,
                       also inside chosen frame ranges (e.g. the fast final part of 01_peanuts_light)

Nothing is recomputed in the map folders: this module only reads them.
"""

import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pycolmap
import yaml

from vamr.eds_io import DATA_ROOT, PoseInterpolator, load_calib, load_groundtruth
from vamr.wp1.alignment import Sim3, alignment_errors, model_camera_poses

REPO_ROOT = Path(__file__).resolve().parents[3]
WP1_DIR = REPO_ROOT / "outputs" / "wp1"

# Settings shown in the table: column name -> keys in config_used.yaml
SETTINGS = {
    "sequence": ("map", "sequence"),
    "camera": ("map", "camera"),
    "local": ("features", "local"),
    "matcher": ("features", "matcher"),
    "pairs": ("pairs", "method"),
    "window": ("pairs", "window"),
    "top_k": ("pairs", "top_k"),
    "baseline_deg": ("frame_selection", "baseline_threshold_deg"),
    "seed": ("sfm", "random_seed"),
}
# Maps built before the features: section existed in the config used SuperPoint + LightGlue
DEFAULT_SETTINGS = {"local": "superpoint_aachen", "matcher": "superpoint+lightglue"}


def find_maps(root: str | Path = WP1_DIR) -> list[Path]:
    """
    Every map folder that has an aligned map and its reports: root itself first (maps built before map.name
    existed were written directly in outputs/wp1/), then its subfolders sorted by name.
    """
    root = Path(root)
    needed = ("sfm_aligned", "map_report.txt", "alignment.txt", "map_frames.csv")
    folders = [root] + sorted(d for d in root.iterdir() if d.is_dir())
    return [d for d in folders if all((d / n).exists() for n in needed)]


def read_settings(map_dir: str | Path, sequence_if_missing: str | None = None) -> dict:
    """
    The settings of SETTINGS read from <map_dir>/config_used.yaml (None if a key is missing).
    Maps built before config_used.yaml existed have no such file: then only the sequence (from the folder
    name if it is an EDS sequence in data/EDS/, else sequence_if_missing), the camera (cam0) and the default
    features are known.
    """
    map_dir = Path(map_dir)
    path = map_dir / "config_used.yaml"
    if path.is_file():
        with open(path) as file:
            cfg = yaml.safe_load(file)
    elif (DATA_ROOT / map_dir.name).is_dir() or sequence_if_missing:
        sequence = map_dir.name if (DATA_ROOT / map_dir.name).is_dir() else sequence_if_missing
        cfg = {"map": {"sequence": sequence, "camera": "cam0"}}
    else:
        raise FileNotFoundError(f"{path} is missing and the folder name is not an EDS sequence: pass "
                                f"sequence_if_missing, or write a config_used.yaml there with  map: {{sequence: ..., camera: cam0}}")
    settings = {}
    for column, keys in SETTINGS.items():
        value = cfg
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        settings[column] = DEFAULT_SETTINGS.get(column) if value is None else value
    return settings


def read_map_report(path: str | Path) -> dict:
    """
    Numbers of map_report.txt (written by build_sfm.write_map_report).
    """
    text = Path(path).read_text()
    registered, total = re.search(r"registered frames: (\d+) / (\d+)", text).groups()
    return {
        "registered": int(registered),
        "map frames": int(total),
        "registered [%]": 100 * int(registered) / int(total),
        "3D points": int(re.search(r"3D points: (\d+)", text).group(1)),
        "reproj. error [px]": float(re.search(r"mean reprojection error \[px\]: ([\d.]+)", text).group(1)),
    }


def read_alignment_report(path: str | Path) -> dict:
    """
    Numbers of alignment.txt (written by alignment.alignment_report). The residuals are over the cameras
    used in the final fit, i.e. without the alignment outliers.
    """
    text = Path(path).read_text()
    used, total = re.search(r"cameras used (\d+) of (\d+)", text).groups()
    pos_med, pos_max = re.search(r"position residual median ([\d.]+) cm, max ([\d.]+) cm", text).groups()
    rot_med, rot_max = re.search(r"rotation residual median ([\d.]+) deg, max ([\d.]+) deg", text).groups()
    return {
        "scale": float(re.search(r"scale ([\d.]+)", text).group(1)),
        "align. outliers": int(total) - int(used),
        "pos. median [cm]": float(pos_med),
        "pos. max [cm]": float(pos_max),
        "rot. median [deg]": float(rot_med),
        "rot. max [deg]": float(rot_max),
    }


def frame_index(name: str) -> int:
    """map/frame_0000001480.png -> 1480"""
    return int(Path(name).stem.split("_")[1])


def read_map_frames(map_dir: str | Path) -> dict[str, float]:
    """
    {name: time in seconds} of the map frames only (not the held-out frames) from <map_dir>/map_frames.csv.
    """
    with open(Path(map_dir) / "map_frames.csv", newline="") as file:
        return {row["name"]: float(row["t"]) for row in csv.DictReader(file) if row["name"].startswith("map/")}


def camera_errors(map_dir: str | Path, sequence_if_missing: str | None = None) -> pd.DataFrame:
    """
    Error of every registered map camera of sfm_aligned/ against the ground truth, one row per camera:
    name, frame, t [s], pos_err [cm], rot_err [deg].

    sfm_aligned/ is the map already moved by the final similarity of the alignment, so comparing it with
    the GT directly gives the same per-camera errors as align_model_to_gt (outliers of the alignment included).
    """
    map_dir = Path(map_dir)
    settings = read_settings(map_dir, sequence_if_missing)
    gt = load_groundtruth(settings["sequence"])
    if settings["camera"] == "cam0":
        gt = PoseInterpolator(gt, np.linalg.inv(load_calib()["T_cam1_cam0"]))   # GT is cam1, map is cam0
    else:
        gt = PoseInterpolator(gt)

    times = {Path(name).name: t for name, t in read_map_frames(map_dir).items()}
    model = pycolmap.Reconstruction(str(map_dir / "sfm_aligned"))

    names, c_model, R_model, t = [], [], [], []
    for name, (R_world_cam, c) in model_camera_poses(model).items():
        time = times.get(Path(name).name)
        if time is None or not gt.t_start <= time <= gt.t_end:
            continue
        names.append(name)
        R_model.append(R_world_cam)
        c_model.append(c)
        t.append(time)

    R_gt, c_gt = gt(np.array(t))
    identity = Sim3(1.0, np.eye(3), np.zeros(3))
    pos_err, rot_err = alignment_errors(identity, np.array(c_model), np.array(R_model), c_gt, R_gt)

    errors = pd.DataFrame({
        "name": names,
        "frame": [frame_index(n) for n in names],
        "t": t,
        "pos_err [cm]": 100 * pos_err,
        "rot_err [deg]": rot_err,
    })
    return errors.sort_values("frame", ignore_index=True)


def segment_summary(errors: pd.DataFrame, map_frames: list[str], first: int, last: int, label: str) -> dict:
    """
    Registration and errors of the map frames with first <= frame index <= last (all cameras, outliers included).
    """
    in_segment = [n for n in map_frames if first <= frame_index(n) <= last]
    seg = errors[(errors["frame"] >= first) & (errors["frame"] <= last)]
    return {
        f"{label}: map frames": len(in_segment),
        f"{label}: registered": len(seg),
        f"{label}: pos. median [cm]": seg["pos_err [cm]"].median() if len(seg) else np.nan,
        f"{label}: pos. max [cm]": seg["pos_err [cm]"].max() if len(seg) else np.nan,
        f"{label}: rot. median [deg]": seg["rot_err [deg]"].median() if len(seg) else np.nan,
    }


def compare_maps(
    maps: dict[str, str | Path] | list[str | Path],
    segments: dict[str, dict[str, tuple[int, int]]] | None = None,
    sequence_if_missing: str | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    One row per map: its settings, map_report.txt, alignment.txt and, for the segments of its sequence,
    registration and errors inside those frame ranges.

    maps:     {label: map folder}, e.g. {"run10": WP1_DIR, "sift": WP1_DIR / "01_peanuts_light_sift"},
              or a list of map folders (then the label is the folder name).
    segments: {sequence: {label: (first frame, last frame)}}, e.g.
              {"01_peanuts_light": {"fast end": (1480, 1610)}}. Frame indices of the original sequence.
    sequence_if_missing: sequence of the maps without config_used.yaml whose folder name is not a sequence.

    Returns (table, errors): errors[label] is the per-camera table of camera_errors, for the plots.
    """
    if not isinstance(maps, dict):
        maps = {Path(m).name: m for m in maps}
    segments = segments or {}
    rows, errors = [], {}
    for label, map_dir in maps.items():
        map_dir = Path(map_dir)
        settings = read_settings(map_dir, sequence_if_missing)
        err = camera_errors(map_dir, sequence_if_missing)
        errors[label] = err

        row = {"map": label, "folder": str(map_dir), **settings}
        row.update(read_map_report(map_dir / "map_report.txt"))
        row.update(read_alignment_report(map_dir / "alignment.txt"))
        map_frames = list(read_map_frames(map_dir))
        for seg_label, (first, last) in segments.get(settings["sequence"], {}).items():
            row.update(segment_summary(err, map_frames, first, last, seg_label))
        rows.append(row)
    return pd.DataFrame(rows), errors


KEY_COLUMNS = ["registered [%]", "3D points", "reproj. error [px]", "pos. median [cm]", "rot. median [deg]"]
KEY_SEGMENT_COLUMNS = ["registered", "pos. median [cm]", "rot. median [deg]"]


def summary(table: pd.DataFrame, reference: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """
    Short version of the table of compare_maps, one row per map:
        - only the settings that differ between the maps (what was changed)
        - only the key numbers (KEY_COLUMNS) and, for every segment, registered frames and median errors
    If reference is a map name, also returns the difference of every number from that map
    (positive = more than the reference: good for registered frames and 3D points, bad for errors).
    """
    changed = [c for c in SETTINGS if c in table.columns and table[c].map(str).nunique() > 1]
    segments = [c for c in table.columns if ": " in c and c.split(": ", 1)[1] in KEY_SEGMENT_COLUMNS]
    numbers = [c for c in KEY_COLUMNS if c in table.columns] + segments
    short = table.set_index("map")[changed + numbers].round(2)
    if reference is None:
        return short, None
    diff = (table.set_index("map")[numbers] - table.set_index("map").loc[reference, numbers]).round(2)
    return short, diff.drop(index=reference)


def aggregate_seeds(table: pd.DataFrame) -> pd.DataFrame:
    """
    Maps that differ only in the COLMAP seed grouped together: mean and standard deviation of every number,
    and how many seeds were run. Useful when a result depends on the seed (e.g. the fast part of a sequence).
    """
    keys = [c for c in SETTINGS if c != "seed" and c in table.columns]
    numeric = table.select_dtypes("number").drop(columns=["seed", "window", "top_k", "baseline_deg"], errors="ignore")
    grouped = pd.concat([table[keys], numeric], axis=1).groupby(keys, dropna=False)
    out = grouped.agg(["mean", "std"])
    out.insert(0, ("seeds", "n"), grouped.size())
    return out


def plot_errors(
    errors: dict[str, pd.DataFrame],
    segments: dict[str, tuple[int, int]] | None = None,
    title: str = "",
) -> plt.Figure:
    """
    Position and rotation error of every map camera against the frame index, one line per map (log scale).
    segments: {label: (first frame, last frame)} shaded in gray (the segments of ONE sequence).
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for name, err in errors.items():
        axes[0].plot(err["frame"], err["pos_err [cm]"], ".-", ms=3, lw=0.8, label=name)
        axes[1].plot(err["frame"], err["rot_err [deg]"], ".-", ms=3, lw=0.8, label=name)
    for ax in axes:
        for label, (first, last) in (segments or {}).items():
            ax.axvspan(first, last, color="gray", alpha=0.15)
        ax.set_yscale("log")
        ax.grid(True, which="both", lw=0.3)
    axes[0].set_ylabel("position error [cm]")
    axes[1].set_ylabel("rotation error [deg]")
    axes[1].set_xlabel("frame index")
    axes[0].legend(fontsize=8)
    if title:
        axes[0].set_title(title)
    fig.tight_layout()
    return fig
