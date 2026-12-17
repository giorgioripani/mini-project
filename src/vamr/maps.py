"""
WP1 maps by name.

Every map lives in its own folder outputs/wp1/<map name>/ (built by WP1, src/vamr/wp1/config.py). WP2 and WP3 choose
a map by that name in their config file (paths.map) and take every map file from that folder with resolve_map().

    from vamr.maps import resolve_map, list_maps
    m = resolve_map("01_peanuts_light")
    m.sfm_aligned, m.map_camera, m.map_frames, m.local_feats, m.global_feats, m.images, m.baseline
    m.e2vid       True for an E2VID map (map camera = undistorted event camera, cam1), False for an RGB map (cam0)

Ground-truth camera of a set of queries (gt_camera): cam1 if the queries are unrectified or the map is an E2VID map,
cam0 otherwise (rectified queries in an RGB map).
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
MAPS_ROOT = REPO_ROOT / "outputs" / "wp1"
DEFAULT_MAP = "01_peanuts_light"
LEGACY_MAP = "01_peanuts_light"
LEGACY_MAP_CAMERA = "outputs/wp1/map_camera.txt"
LOCAL_FEATS = "feats-superpoint-n4096-r1024.h5"
GLOBAL_FEATS = "global-feats-netvlad.h5"

MAP_FILES = {
    "sfm_aligned": "sfm_aligned",
    "map_camera": "map_camera.txt",
    "map_frames": "map_frames.csv",
    "local_feats": LOCAL_FEATS,
    "global_feats": GLOBAL_FEATS,
    "images": "images",
    "baseline": "baseline",
    "config_used": "config_used.yaml",
}
LOCALIZATION_FILES = ("sfm_aligned", "map_camera", "local_feats", "global_feats")


def map_dir(name: str) -> Path:
    """Folder of the map called `name`: outputs/wp1/<name>/ (not checked; see resolve_map)."""
    return MAPS_ROOT / name


def list_maps() -> list[str]:
    """Names of the maps in outputs/wp1/: every subfolder with a config_used.yaml or an sfm_aligned/ folder."""
    if not MAPS_ROOT.is_dir():
        return []
    return sorted(d.name for d in MAPS_ROOT.iterdir()
                  if d.is_dir() and ((d / "config_used.yaml").is_file() or (d / "sfm_aligned").is_dir()))


def map_camera_kind(map_config: dict) -> str:
    """
    "cam1" for an E2VID map (e2vid_map.enabled true or map.camera cam1), "cam0" for an RGB map, from the map's
    config_used.yaml.
    """
    if (map_config.get("e2vid_map") or {}).get("enabled") or (map_config.get("map") or {}).get("camera") == "cam1":
        return "cam1"
    return "cam0"


@dataclass(frozen=True)
class Map:
    """One WP1 map: its name, folder, camera kind (cam0 = RGB map, cam1 = E2VID map) and config_used.yaml."""

    name: str
    folder: Path
    camera: str
    config: dict = field(repr=False)

    @property
    def e2vid(self) -> bool:
        return self.camera == "cam1"

    @property
    def sequence(self) -> str:
        return (self.config.get("map") or {}).get("sequence", self.name)

    @property
    def sfm_aligned(self) -> Path:
        return self.folder / MAP_FILES["sfm_aligned"]

    @property
    def map_camera(self) -> Path:
        return self.folder / MAP_FILES["map_camera"]

    @property
    def map_frames(self) -> Path:
        return self.folder / MAP_FILES["map_frames"]

    @property
    def local_feats(self) -> Path:
        return self.folder / MAP_FILES["local_feats"]

    @property
    def global_feats(self) -> Path:
        return self.folder / MAP_FILES["global_feats"]

    @property
    def images(self) -> Path:
        return self.folder / MAP_FILES["images"]

    @property
    def baseline(self) -> Path:
        return self.folder / MAP_FILES["baseline"]

    def camera_line(self) -> str:
        """The line of map_camera.txt, e.g. "PINHOLE 640 480 fx fy cx cy"."""
        return self.map_camera.read_text().strip()

    def record(self) -> dict:
        """What an output stores about the map it used: name, camera kind and map camera line."""
        return {"name": self.name, "camera": self.camera,
                "map_camera": self.camera_line() if self.map_camera.exists() else None}


def resolve_map(name: str | None = None, need=("map_camera",)) -> Map:
    """
    The map called `name` (folder outputs/wp1/<name>/; None = DEFAULT_MAP). Stops with a clear error, listing the
    available maps, if the folder, its config_used.yaml or one of the files in `need` (keys of MAP_FILES) is missing.
    """
    name = name or DEFAULT_MAP
    folder = map_dir(name)
    available = ", ".join(list_maps()) or "none"
    if not folder.is_dir():
        raise FileNotFoundError(f"map {name!r} not found: no folder {folder}. Maps available in {MAPS_ROOT}: "
                                f"{available}. (Old layout? Run `python scripts/migrate_maps.py --apply` from mini-project/.)")
    config_path = folder / MAP_FILES["config_used"]
    if not config_path.is_file():
        raise FileNotFoundError(f"map {name!r}: {config_path} is missing, so it is unknown whether it is an RGB or an "
                                f"E2VID map. Maps available: {available}. (Old map? Run "
                                f"`python scripts/migrate_maps.py --apply` from mini-project/.)")
    with open(config_path) as file:
        config = yaml.safe_load(file) or {}
    missing = [MAP_FILES[key] for key in need if not (folder / MAP_FILES[key]).exists()]
    if missing:
        raise FileNotFoundError(f"map {name!r} ({folder}) is missing: {', '.join(missing)}. Maps available: {available}")
    return Map(name=name, folder=folder, camera=map_camera_kind(config), config=config)


def gt_camera(rectified: bool, the_map: Map) -> str:
    """Ground-truth camera of queries localized in the_map: cam1 if unrectified or E2VID map, cam0 otherwise."""
    return "cam1" if (not rectified or the_map.e2vid) else "cam0"


def read_run_config(run_dir: str | Path) -> dict:
    """The config_used.yaml of a WP2 run folder ({} if it has none)."""
    path = Path(run_dir) / "config_used.yaml"
    if not path.is_file():
        return {}
    with open(path) as file:
        return yaml.safe_load(file) or {}


def is_rectified(run_config: dict) -> bool:
    """True if the run's queries were rectified into the map camera (rectification.where other than none)."""
    return (run_config.get("rectification") or {}).get("where", "events") != "none"


def run_map_name(run_config: dict) -> str:
    """
    The map a WP2 run made its queries with: paths.map of its config_used.yaml. Legacy runs (no paths.map, only
    paths.map_camera: outputs/wp1/map_camera.txt) used the old map, now called LEGACY_MAP (01_peanuts_light).
    """
    paths = run_config.get("paths") or {}
    if paths.get("map"):
        return paths["map"]
    camera = paths.get("map_camera")
    if camera is None or Path(camera).parent == Path(LEGACY_MAP_CAMERA).parent:
        return LEGACY_MAP
    return Path(camera).parent.name


def localization_map_name(run_dir: str | Path, results_dir: str | Path | None = None) -> str:
    """
    The map the results of a WP2 run were localized in: map.name of localization_used.yaml in results_dir (the folder
    of the results file; None = the run folder), written by scripts/localize_e2vid.py and the WP2 notebook, else the
    map the run's queries were made with (run_map_name).
    """
    path = Path(results_dir or run_dir) / "localization_used.yaml"
    if path.is_file():
        with open(path) as file:
            record = yaml.safe_load(file) or {}
        if (record.get("map") or {}).get("name"):
            return record["map"]["name"]
    return run_map_name(read_run_config(run_dir))


def check_rectified_queries(run_dir: str | Path, run_config: dict, the_map: Map) -> None:
    """
    Rectified queries are images in the camera of the map they were made with. Stops if that camera (kind cam0/cam1
    and map_camera.txt line) differs from the camera of the_map. Unrectified queries are not checked.
    """
    if not is_rectified(run_config):
        return
    run_map = run_map_name(run_config)
    recorded = run_config.get("map_used") or {}
    kind, line = recorded.get("camera"), recorded.get("map_camera")
    if kind is None or line is None:
        try:
            made_with = resolve_map(run_map)
        except FileNotFoundError as error:
            raise ValueError(f"{run_dir}: rectified queries made with map {run_map!r}, which cannot be read to check "
                             f"its camera against map {the_map.name!r}: {error}") from error
        kind = kind or made_with.camera
        line = line or made_with.camera_line()
    if (kind, line.strip()) != (the_map.camera, the_map.camera_line()):
        raise ValueError(f"{run_dir}: its queries are rectified into the camera of map {run_map!r} ({kind}: {line.strip()}), "
                         f"but map {the_map.name!r} has another camera ({the_map.camera}: {the_map.camera_line()}). "
                         f"Localize them in map {run_map!r}, or make the queries again with paths.map: {the_map.name}.")
