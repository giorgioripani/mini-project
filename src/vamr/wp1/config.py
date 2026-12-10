"""
Reads wp1_configs.yaml, the settings of one WP1 map (frame selection, pairs, SfM, alignment, baseline).
"""

import shutil
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = Path(__file__).resolve().parent / "wp1_configs.yaml"


def read_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    """
    Reads the config into a nested dictionary and fills in the values the code needs:
        map.images_dir  folder with images/ and images_timestamps.txt: data/EDS/<sequence> for a normal map,
                        e2vid_map.frames_dir for an E2VID map
        map.camera      "cam0" (RGB frames) or "cam1" (E2VID images: event camera, unrectified)
        map.sequence    for an E2VID map: run.sequence of the WP2 config_used.yaml in frames_dir (for the GT)
        map.name        null -> the sequence name (normal map) or the frames folder name (E2VID map)
        map.device      "auto" -> "cuda" if an NVIDIA GPU is available, else "cpu"
    """
    with open(path) as file:
        cfg = yaml.safe_load(file)

    e2vid = cfg.get("e2vid_map") or {}
    if e2vid.get("enabled"):
        frames_dir = Path(e2vid["frames_dir"])
        cfg["map"]["sequence"] = read_e2vid_sequence(REPO_ROOT / frames_dir)
        cfg["map"]["images_dir"] = frames_dir.as_posix()
        cfg["map"]["camera"] = "cam1"
        default_name = frames_dir.name if frames_dir.name != cfg["map"]["sequence"] else f"{frames_dir.name}_e2vid"
    else:
        cfg["map"]["images_dir"] = f"{cfg['paths']['data_root']}/{cfg['map']['sequence']}"
        cfg["map"]["camera"] = "cam0"
        default_name = cfg["map"]["sequence"]

    if not cfg["map"].get("name"):
        cfg["map"]["name"] = default_name
    if cfg["map"]["device"] == "auto":
        cfg["map"]["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    cfg.setdefault("features", {})
    cfg["features"].setdefault("local", "superpoint_aachen")
    cfg["features"].setdefault("matcher", "superpoint+lightglue")
    
    return cfg


def read_e2vid_sequence(frames_dir: Path) -> str:
    """
    Checks an E2VID frames folder (images/, images_timestamps.txt, config_used.yaml of the WP2 run) and returns
    the EDS sequence the images were made from. Stops if something is missing or the images are rectified.
    """
    for needed in ("images", "images_timestamps.txt", "config_used.yaml"):
        if not (frames_dir / needed).exists():
            raise FileNotFoundError(f"{frames_dir / needed} is missing: an E2VID frames folder needs images/, "
                                    f"images_timestamps.txt and the WP2 config_used.yaml")
    with open(frames_dir / "config_used.yaml") as file:
        wp2 = yaml.safe_load(file)
    where = wp2.get("rectification", {}).get("where")
    if where != "none":
        raise ValueError(f"the E2VID images in {frames_dir} were made with rectification.where: {where}; "
                         f"the E2VID map needs unrectified images (rectification.where: none)")
    n_images = len(list((frames_dir / "images").glob("frame_*.png")))
    n_times = len((frames_dir / "images_timestamps.txt").read_text().split())
    if n_images != n_times:
        raise ValueError(f"{frames_dir}: {n_images} images but {n_times} times in images_timestamps.txt")
    return wp2["run"]["sequence"]


def map_dirs(cfg: dict) -> tuple[Path, Path]:
    """
    Returns the folder of this map, <map.output_root>/<map.name>/, and the folder of its baseline:
    <map folder>/baseline/ if baseline.output_dir is null, else baseline.output_dir.
    """
    map_dir = REPO_ROOT / cfg["map"]["output_root"] / cfg["map"]["name"]
    custom = cfg["baseline"].get("output_dir")
    return map_dir, (REPO_ROOT / custom if custom else map_dir / "baseline")


def prepare_map_dirs(cfg: dict) -> tuple[Path, Path]:
    """
    Creates the map and baseline folders and writes config_used.yaml in both.
    If the map folder already has content: map.overwrite false stops with an error, true deletes the map folder
    first (with the baseline inside it), so old frames never stay in the .h5 files. A baseline folder set by hand
    in baseline.output_dir is never deleted.
    """
    map_dir, baseline_dir = map_dirs(cfg)
    if map_dir.exists() and any(f.is_file() and f.name != "config_used.yaml" for f in map_dir.rglob("*")):
        if not cfg["map"]["overwrite"]:
            raise FileExistsError(f"{map_dir} already has a map: change map.name or set map.overwrite: true")
        shutil.rmtree(map_dir)
    for folder in (map_dir, baseline_dir):
        write_config_used(cfg, folder)
    return map_dir, baseline_dir


def write_config_used(cfg: dict, out_dir: str | Path) -> Path:
    """
    Writes the settings actually used into <out_dir>/config_used.yaml, so every map keeps a record of how it was built.
    """
    path = Path(out_dir) / "config_used.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as file:
        yaml.safe_dump(cfg, file, sort_keys=False)
    return path
