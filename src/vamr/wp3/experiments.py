"""WP3 experiments: WP2 vs WP3 on the same query times, for the tests listed in wp3_experiments.yaml.
The functions behind scripts/run_wp3_experiments.py (and the test list of WP3_notebook.ipynb, step 3).

Per test (one WP2 run and one WP1 map):
  1. prepare_run     make the WP2 run as a subset of another run's queries, if the test says so (subset_of)
  2. ensure_wp2      WP2 localized in the test's map: query features (if missing), then scripts/localize_e2vid.py.
                     Results localized in another map are moved to <run>/localization_<that map>/ first.
  3. run_wp3         WP3 on the run's query times for every window (vamr.wp3.compare: resumable, only what is missing)
  4. compare_test    both scored with the same call (vamr.wp3.compare.compare_methods) ->
                     outputs/wp4/compare/<map>/<wp2 run>/[<variant>/]: comparison.csv, errors_over_time.png, per-method
                     files, experiment.yaml (the test, the settings and the code version)
A variant (another matcher or top_k_frames than wp3_configs.yaml's mnn / 10) keeps its WP3 results and comparison in a
subfolder named after it, so it never mixes with the default results.
"""
import copy
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from vamr.maps import list_maps, localization_map_name, read_run_config, resolve_map
from vamr.wp3 import compare, prototype
from vamr.wp3.load_einexus import REPO_ROOT

DEFAULT_EXPERIMENTS = Path(__file__).with_name("wp3_experiments.yaml")
RUNS_DIR = compare.RUNS_DIR
LOCALIZE_SCRIPT = REPO_ROOT / "scripts" / "localize_e2vid.py"
RESULT_FILES = ("results.txt", "results.txt_logs.pkl", "results_ours.txt", "results_ours.txt_logs.pkl",
                "localization_used.yaml", "pairs-loc-netvlad10.txt", "matches-loc-netvlad10-lightglue.h5")


def read_experiments(path: str | Path = DEFAULT_EXPERIMENTS) -> dict:
    """wp3_experiments.yaml: {"windows_ms": [...], "tests": [{name, description, map, wp2_run, subset_of?}, ...]}."""
    with open(path) as f:
        exp = yaml.safe_load(f)
    names = [t["name"] for t in exp["tests"]]
    if len(set(names)) != len(names):
        raise ValueError(f"test names must be unique: {names}")
    for t in exp["tests"]:
        missing = {"name", "map", "wp2_run"} - set(t)
        if missing:
            raise ValueError(f"test {t.get('name')!r} is missing {sorted(missing)}")
    return exp


def variant_name(cfg: dict) -> str | None:
    """None for the default WP3 settings (mnn, top_k_frames 10, every map frame), else e.g. "lightglue_top20"."""
    m = cfg["matching"]
    if m["matcher"] == "mnn" and int(m["top_k_frames"]) == 10 and m.get("map_frames", "all") in ("all", None):
        return None
    name = f"{m['matcher']}_top{int(m['top_k_frames'])}"
    return name if m.get("map_frames", "all") in ("all", None) else f"{name}_stride{m['map_frames']}"


def test_config(base_cfg: dict, test: dict, windows_ms) -> dict:
    """The WP3 config of a test: the base config with the test's map, WP2 run and windows."""
    cfg = copy.deepcopy(base_cfg)
    cfg["paths"]["map"] = test["map"]
    cfg["compare"]["wp2_run"] = test["wp2_run"]
    cfg["compare"]["wp3_windows_ms"] = [int(w) for w in windows_ms]
    return cfg


# ---------------------------------------------------------------------------------------------------------------------
# 1. The WP2 run (subset of another run, if the test says so)
# ---------------------------------------------------------------------------------------------------------------------

def subset_indices(t_end, every_s: float) -> list[int]:
    """Indices of the queries to keep: the first query, then the first one at or after each further step of every_s
    seconds (queries at irregular times, e.g. fixed-event windows, keep their own t_end)."""
    keep, next_t = [], None
    for i, t in enumerate(t_end):
        if next_t is None or t >= next_t - 1e-6:
            keep.append(i)
            next_t = t if next_t is None else next_t
            while next_t <= t + 1e-6:
                next_t += every_s
    return keep


def prepare_run(test: dict, runs_dir: Path = RUNS_DIR) -> Path:
    """The test's WP2 run folder. With subset_of, it is made once from the source run (query images, query times,
    query cameras and settings copied; config_used.yaml records subset_of); the source run is not changed."""
    run = runs_dir / test["wp2_run"]
    sub = test.get("subset_of")
    if not sub or (run / "query_times.csv").exists():
        if not (run / "query_times.csv").exists():
            raise FileNotFoundError(f"{test['name']}: WP2 run {run} has no query_times.csv")
        return run
    src = runs_dir / sub["run"]
    if not (src / "query_times.csv").exists():
        raise FileNotFoundError(f"{test['name']}: source run {src} has no query_times.csv")
    queries = pd.read_csv(src / "query_times.csv")
    kept = queries.iloc[subset_indices(queries["t_end"].to_numpy(), float(sub["every_s"]))]
    (run / "images" / "query_e2vid").mkdir(parents=True, exist_ok=True)
    for name in kept["name"]:
        shutil.copy2(src / "images" / name, run / "images" / name)
    cams = {line.split()[0]: line for line in (src / "queries_with_intrinsics.txt").read_text().splitlines() if line.strip()}
    (run / "queries_with_intrinsics.txt").write_text("".join(cams[n] + "\n" for n in kept["name"]))
    config = read_run_config(src)
    config.setdefault("run", {})["name"] = run.name
    config["subset_of"] = {"run": src.name, "one_query_every_s": float(sub["every_s"]), "queries": len(kept),
                           "of": len(queries)}
    (run / "config_used.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    if (src / "e2vid_settings.txt").exists():
        shutil.copy2(src / "e2vid_settings.txt", run / "e2vid_settings.txt")
    kept.to_csv(run / "query_times.csv", index=False, float_format="%.6f")  # last: marks the subset as complete
    print(f"{test['name']}: {run.name} = {len(kept)} of the {len(queries)} queries of {src.name}", flush=True)
    return run


# ---------------------------------------------------------------------------------------------------------------------
# 2. WP2 localized in the test's map
# ---------------------------------------------------------------------------------------------------------------------

def wp2_results(run: Path) -> Path | None:
    """The run's WP2 results file (the first of compare.WP2_RESULT_NAMES that exists), None if it has none."""
    return next((run / n for n in compare.WP2_RESULT_NAMES if (run / n).exists()), None)


def wp2_map(run: Path) -> str | None:
    """The map the run's WP2 results were localized in (vamr.maps.localization_map_name), None without results."""
    results = wp2_results(run)
    return None if results is None else localization_map_name(run, results.parent)


def archive_wp2_results(run: Path) -> Path:
    """Moves the run's WP2 localization (results, logs, pairs, matches, localization_used.yaml) to
    <run>/localization_<map it was localized in>/, so the run can be localized in another map without losing it."""
    results = wp2_results(run)
    old_map = wp2_map(run)
    target = run / f"localization_{old_map}"
    if target.exists():
        raise FileExistsError(f"{target} exists already: move or delete it by hand")
    if results.parent != run:  # e.g. <run>/localization/: the whole folder
        shutil.move(str(results.parent), str(target))
    else:
        target.mkdir()
        for name in RESULT_FILES:
            if (run / name).exists():
                shutil.move(str(run / name), str(target / name))
    print(f"{run.name}: WP2 results localized in map {old_map} moved to {target.relative_to(run)}/", flush=True)
    return target


def ensure_wp2(run: Path, the_map: str, sequence: str) -> Path:
    """The run's WP2 results, localized in the_map: computed if missing (query features if missing, then
    scripts/localize_e2vid.py with --map and --seq; evaluation files in <run>/evaluation/)."""
    if wp2_results(run) is not None and wp2_map(run) == the_map:
        return wp2_results(run)
    if wp2_results(run) is not None:
        archive_wp2_results(run)
    if not (run / "global-feats-netvlad.h5").exists() or not (run / "feats-superpoint-n4096-r1024.h5").exists():
        from vamr.wp2.extract_features import extract_e2vid_features
        extract_e2vid_features(run)
    (run / "evaluation").mkdir(exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "KMP_DUPLICATE_LIB_OK": "TRUE"}  # macOS: hloc + pycolmap + torch
    subprocess.run([sys.executable, str(LOCALIZE_SCRIPT), "--run", str(run), "--map", the_map, "--seq", sequence,
                    "--eval-dir", str(run / "evaluation")], check=True, env=env)
    return wp2_results(run)


# ---------------------------------------------------------------------------------------------------------------------
# 3-4. WP3 and the comparison
# ---------------------------------------------------------------------------------------------------------------------

def setup_test(cfg: dict) -> dict:
    """compare.comparison_setup for a test's config, with the WP3 results and the comparison of a variant in their
    own subfolder. Stops if WP2 and WP3 would use different maps."""
    info = compare.comparison_setup(cfg)
    if info["map2"].name != info["map3"].name:
        raise ValueError(f"{info['wp2_run']}: WP2 results localized in map {info['map2'].name}, WP3 uses "
                         f"{info['map3'].name}")
    variant = variant_name(cfg)
    if variant:
        info["wp3_dir"] = info["wp3_dir"] / variant
        info["compare_dir"] = info["compare_dir"] / variant
    info["variant"] = variant
    return info


def run_wp3(cfg: dict, info: dict, device: str | None = None) -> dict:
    """WP3 on the run's query times for every window without results (resumable)."""
    return compare.run_missing_wp3(cfg, info, device=device)


def compare_test(cfg: dict, info: dict, test: dict) -> pd.DataFrame:
    """Scores WP2, WP3 (every window) and the map's baseline with the same call and writes, in info["compare_dir"]:
    comparison.csv, errors_over_time.png, the per-method files and experiment.yaml. Returns the comparison table."""
    import matplotlib.pyplot as plt

    table, per_query = compare.compare_methods(cfg, info)
    out = info["compare_dir"]
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "comparison.csv")
    fig = compare.plot_errors_over_time(per_query, out / "errors_over_time.png")
    if fig is not None:
        plt.close(fig)
    record = {"test": test, "sequence": info["sequence"], "map": info["map3"].record(), "variant": info["variant"],
              "windows_ms": list(info["windows_ms"]), "wp2_results": str(info["wp2_results"]),
              "wp3_results": str(info["wp3_dir"]), "matching": cfg["matching"], "keypoints": cfg["keypoints"],
              **prototype.code_version()}
    (out / "experiment.yaml").write_text(yaml.safe_dump(record, sort_keys=False))
    return table


def status(base_cfg: dict, exp: dict, windows_ms=None) -> pd.DataFrame:
    """What exists for every test, without running anything: WP2 run, WP2 results in the test's map, WP3 windows
    done, comparison done."""
    windows_ms = list(windows_ms or exp["windows_ms"])
    maps_here, rows = set(list_maps()), []
    for test in exp["tests"]:
        cfg = test_config(base_cfg, test, windows_ms)
        run = RUNS_DIR / test["wp2_run"]
        has_run = (run / "query_times.csv").exists()
        wp3_dir = prototype.same_queries_dir(test["map"], test["wp2_run"])
        compare_dir = compare.COMPARE_DIR / test["map"] / test["wp2_run"]
        if variant_name(cfg):
            wp3_dir, compare_dir = wp3_dir / variant_name(cfg), compare_dir / variant_name(cfg)
        done = [w for w in windows_ms if (wp3_dir / f"results_{w}ms.txt").exists()]
        rows.append({"test": test["name"], "map": test["map"], "wp2 run": test["wp2_run"],
                     "run exists": has_run or bool(test.get("subset_of")),
                     "wp2 in map": has_run and wp2_map(run) == test["map"],
                     "map exists": test["map"] in maps_here,
                     "wp3 windows done": f"{len(done)}/{len(windows_ms)}",
                     "compared": (compare_dir / "comparison.csv").exists()})
    return pd.DataFrame(rows).set_index("test")


def summary(base_cfg: dict, exp: dict, windows_ms=None) -> pd.DataFrame:
    """One table over all tests that have a comparison: recall at 5 cm / 2° and 25 cm / 10°, median errors, per
    method (rows test x method)."""
    windows_ms = list(windows_ms or exp["windows_ms"])
    tables = []
    for test in exp["tests"]:
        cfg = test_config(base_cfg, test, windows_ms)
        folder = compare.COMPARE_DIR / test["map"] / test["wp2_run"]
        if variant_name(cfg):
            folder = folder / variant_name(cfg)
        if (folder / "comparison.csv").exists():
            t = pd.read_csv(folder / "comparison.csv")
            t.insert(0, "test", test["name"])
            tables.append(t)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def check_test(test: dict) -> None:
    """Stops early with a clear message if the test's map or (source) WP2 run is not on this PC."""
    resolve_map(test["map"], need=("sfm_aligned", "map_frames", "local_feats", "images"))
    src = (test.get("subset_of") or {}).get("run", test["wp2_run"])
    if not (RUNS_DIR / test["wp2_run"] / "query_times.csv").exists() and not (RUNS_DIR / src / "query_times.csv").exists():
        raise FileNotFoundError(f"{test['name']}: WP2 run {src} not found in {RUNS_DIR}")
