"""Move your local outputs/ to the one-folder-per-map layout (outputs/ is not in git: everyone runs this once).

Run it FROM THE REPO ROOT (the folder mini-project/), on Windows, macOS or Linux:

  python scripts/migrate_maps.py            dry run: prints every move, changes nothing
  python scripts/migrate_maps.py --apply    does the moves

What it does (each step skips what is missing, never overwrites a non-empty target, and does nothing the second time):
  1. the old RGB map of 01_peanuts_light, loose in the top level of outputs/wp1/ (alignment.txt, feature/match .h5,
     pairs .txt, images/, map_camera.txt/.yaml, map_frames.csv, map_report.txt, sfm/, sfm_aligned/, undistorted/)
     -> outputs/wp1/01_peanuts_light/
  2. writes outputs/wp1/01_peanuts_light/config_used.yaml if it is missing (RGB map, cam0, built before the WP1 config)
  3. its real-frame baseline: outputs/wp4/{results_query_frames.txt(+_logs.pkl), summary_query_frames.txt,
     errors_query_frames.png, feats-superpoint-n4096-r1024.h5, global-feats-netvlad.h5,
     matches-query_frames-lightglue.h5, pairs-query_frames-netvlad10.txt, queries_with_intrinsics.txt}
     -> outputs/wp1/01_peanuts_light/baseline/, and outputs/wp4/00_peanuts_dark/
     -> outputs/wp1/01_peanuts_light/baseline/00_peanuts_dark/ (everything else in outputs/wp4/ stays)
  4. the WP3 map-feature cache outputs/wp3/prototype/map_features_sp_wp1kp.pt -> outputs/wp3/01_peanuts_light/
  5. the WP3 results on WP2 query times, outputs/wp3/prototype/same_queries_as/<wp2 run>/
     -> outputs/wp3/01_peanuts_light/same_queries_as/<wp2 run>/, each with a config_used.yaml (map 01_peanuts_light)
     if it has none
"""
import argparse
import shutil
import sys
from pathlib import Path

OLD_MAP = "01_peanuts_light"
LOOSE_MAP_FOLDERS = ("images", "sfm", "sfm_aligned", "undistorted")
BASELINE_FILES = (
    "results_query_frames.txt",
    "results_query_frames.txt_logs.pkl",
    "summary_query_frames.txt",
    "errors_query_frames.png",
    "feats-superpoint-n4096-r1024.h5",
    "global-feats-netvlad.h5",
    "matches-query_frames-lightglue.h5",
    "pairs-query_frames-netvlad10.txt",
    "queries_with_intrinsics.txt",
)
BASELINE_FOLDERS = ("00_peanuts_dark",)
WP3_CACHE = "map_features_sp_wp1kp.pt"
WP3_RESULTS = "same_queries_as"
MIGRATED_FLAG = "built_before_wp1_config"
CONFIG_USED = f"""map:
  sequence: {OLD_MAP}
  name: {OLD_MAP}
  output_root: outputs/wp1
  images_dir: data/EDS/{OLD_MAP}
  camera: cam0
e2vid_map:
  enabled: false
{MIGRATED_FLAG}: true
note: written by scripts/migrate_maps.py. This RGB map was built before the WP1 config existed (it was loose in
  outputs/wp1/), so its exact build settings are not recorded.
"""


class Migration:
    """Collects and (with apply) performs the moves; counts what was done, skipped and refused."""

    def __init__(self, root: Path, apply: bool):
        self.root, self.apply = root, apply
        self.counts = {"move": 0, "write": 0, "done": 0, "skip": 0, "refuse": 0}

    def rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def say(self, kind: str, text: str) -> None:
        self.counts[kind] += 1
        prefix = "" if self.apply or kind not in ("move", "write") else "[dry run] would "
        print(f"{prefix}{kind.upper():6s} {text}")

    def move(self, source: Path, target: Path) -> None:
        """Moves source to target; skips a missing source, refuses a non-empty target, replaces an empty one."""
        if not source.exists():
            if target.exists():
                self.say("done", f"{self.rel(target)} (already there)")
            else:
                self.say("skip", f"{self.rel(source)} (not found)")
            return
        if target.exists():
            if target.is_dir() and not any(target.iterdir()):
                if self.apply:
                    target.rmdir()
            else:
                self.say("refuse", f"{self.rel(source)} -> {self.rel(target)} (target exists and is not empty: "
                                   f"check by hand)")
                return
        self.say("move", f"{self.rel(source)} -> {self.rel(target)}")
        if self.apply:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target))

    def write(self, path: Path, text: str) -> None:
        """Writes a new file; leaves an existing one as it is."""
        if path.exists():
            self.say("done", f"{self.rel(path)} (already there)")
            return
        self.say("write", self.rel(path))
        if self.apply:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)


def loose_map_items(wp1: Path) -> list[Path]:
    """The old map's files and folders in the top level of outputs/wp1/ (files, and the known map folders)."""
    if not wp1.is_dir():
        return []
    files = [p for p in wp1.iterdir() if p.is_file() and not p.name.startswith(".")]
    folders = [wp1 / name for name in LOOSE_MAP_FOLDERS if (wp1 / name).is_dir()]
    return sorted(files + folders)


def migrate_old_map(m: Migration, outputs: Path) -> Path:
    """Steps 1 and 2: the loose old map -> outputs/wp1/01_peanuts_light/, plus its config_used.yaml."""
    wp1 = outputs / "wp1"
    map_folder = wp1 / OLD_MAP
    print(f"\n1. old map, loose in {m.rel(wp1)}/ -> {m.rel(map_folder)}/")
    items = loose_map_items(wp1)
    existing_config = map_folder / "config_used.yaml"
    if items and existing_config.exists() and MIGRATED_FLAG not in existing_config.read_text():
        m.say("refuse", f"{m.rel(map_folder)}/ is already a map built with the WP1 config: the loose files in "
                        f"{m.rel(wp1)}/ are not mixed into it (move them by hand)")
        items = []
    if not items:
        m.say("done" if map_folder.exists() else "skip", f"no loose map files in {m.rel(wp1)}/")
    for item in items:
        m.move(item, map_folder / item.name)

    print(f"\n2. {m.rel(map_folder)}/config_used.yaml")
    if map_folder.exists() or items:
        m.write(map_folder / "config_used.yaml", CONFIG_USED)
    else:
        m.say("skip", f"{m.rel(map_folder)}/ does not exist (no old map on this PC)")
    return map_folder


def migrate_baseline(m: Migration, outputs: Path, map_folder: Path) -> None:
    """Step 3: the old map's real-frame baseline in outputs/wp4/ -> <map folder>/baseline/."""
    wp4, baseline = outputs / "wp4", map_folder / "baseline"
    print(f"\n3. baseline of the old map, {m.rel(wp4)}/ -> {m.rel(baseline)}/")
    for name in BASELINE_FILES + BASELINE_FOLDERS:
        m.move(wp4 / name, baseline / name)


def migrate_wp3_cache(m: Migration, outputs: Path) -> None:
    """Step 4: the WP3 option-A map-feature cache -> outputs/wp3/01_peanuts_light/."""
    source = outputs / "wp3" / "prototype" / WP3_CACHE
    target = outputs / "wp3" / OLD_MAP / WP3_CACHE
    print(f"\n4. WP3 map-feature cache -> {m.rel(target.parent)}/")
    m.move(source, target)


def wp3_config_used(outputs: Path) -> str:
    """config_used.yaml of WP3 results made before they were stored per map: map 01_peanuts_light."""
    camera_txt = outputs / "wp1" / OLD_MAP / "map_camera.txt"
    camera_line = camera_txt.read_text().strip() if camera_txt.is_file() else "null"
    return f"""map:
  name: {OLD_MAP}
  camera: cam0
  map_camera: {camera_line}
note: written by scripts/migrate_maps.py. These WP3 results were computed with map {OLD_MAP} before WP3 results
  were stored per map (they were in outputs/wp3/prototype/{WP3_RESULTS}/), so their exact settings are not recorded.
"""


def migrate_wp3_results(m: Migration, outputs: Path) -> None:
    """Step 5: WP3 results on WP2 query times -> outputs/wp3/01_peanuts_light/same_queries_as/<wp2 run>/."""
    source_root = outputs / "wp3" / "prototype" / WP3_RESULTS
    target_root = outputs / "wp3" / OLD_MAP / WP3_RESULTS
    print(f"\n5. WP3 results on WP2 query times, {m.rel(source_root)}/<wp2 run>/ -> {m.rel(target_root)}/<wp2 run>/")
    runs = sorted(p for p in source_root.iterdir() if p.is_dir()) if source_root.is_dir() else []
    if not runs:
        m.say("done" if target_root.is_dir() else "skip", f"no run folders in {m.rel(source_root)}/")
    for run in runs:
        m.move(run, target_root / run.name)
    moved = {target_root / run.name for run in runs}
    existing = {p for p in target_root.iterdir() if p.is_dir()} if target_root.is_dir() else set()
    for folder in sorted(moved | existing):
        m.write(folder / "config_used.yaml", wp3_config_used(outputs))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="do the moves (default: dry run, only print them)")
    args = parser.parse_args()

    root = Path.cwd()
    if not ((root / "scripts" / "migrate_maps.py").is_file() and (root / "src" / "vamr").is_dir()):
        print(f"error: run this from the repo root mini-project/ (the folder with scripts/ and src/), "
              f"not from {root}:\n  cd <path to>/mini-project\n  python scripts/migrate_maps.py [--apply]")
        return 2
    outputs = root / "outputs"
    if not outputs.is_dir():
        print(f"nothing to do: no outputs/ folder in {root}")
        return 0

    m = Migration(root, args.apply)
    print(("APPLY" if args.apply else "DRY RUN (nothing is changed; add --apply to do it)") + f" in {root}")
    map_folder = migrate_old_map(m, outputs)
    migrate_baseline(m, outputs, map_folder)
    migrate_wp3_cache(m, outputs)
    migrate_wp3_results(m, outputs)

    c = m.counts
    verb = "done" if args.apply else "to do"
    print(f"\n{c['move']} moves and {c['write']} files {verb}, {c['done']} already done, {c['skip']} not found "
          f"(skipped), {c['refuse']} refused")
    if c["refuse"]:
        print("some targets already exist and are not empty: nothing was overwritten, check those by hand")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
