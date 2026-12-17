"""
Experiments with the WP2 pipeline (Person 3): one normal run, or a sweep over one parameter.

    from vamr.wp2.load_e2vid import read_config
    from vamr.wp2.sweep import run_experiment
    run_experiment(read_config())

sweep.parameter null -> one normal run (queries + features), exactly as before, in outputs/wp2/runs/<run.name>/.
sweep.parameter set  -> for every value in sweep.values: run -> features -> localization + evaluation
                        (scripts/localize_e2vid.py, the team's evaluation), each value in its own run folder under
                        outputs/wp2/sweeps/<sweep name>/, plus one summary table sweep_results.csv for plots.

The localization script needs the project installed once per machine: `pip install -e .` in mini-project/.
"""

import copy
import subprocess
import sys
from pathlib import Path
import yaml

import pandas as pd

from vamr.evaluation import summarize
from vamr.wp2.extract_features import extract_e2vid_features
from vamr.wp2.load_e2vid import resolve_automatic_values
from vamr.wp2.make_queries import REPO_ROOT, run

LOCALIZE_SCRIPT = REPO_ROOT / "scripts" / "localize_e2vid.py"
LOCAL_FEATURES = "feats-superpoint-n4096-r1024.h5"


def run_experiment(configs: dict):
    """
    Entry point. Without a sweep: one normal run, returns its run folder.
    With a sweep: runs every value, returns the sweep's results table (pandas DataFrame).
    """
    if configs["sweep"]["parameter"] is None:
        run(configs)
        run_dir = REPO_ROOT / configs["paths"]["output_root"] / configs["run"]["name"]
        extract_e2vid_features(run_dir)
        return run_dir

    return run_sweep(configs)


def run_sweep(configs: dict) -> pd.DataFrame:
    """
    Runs the pipeline once per value of sweep.parameter and collects the performance of each in
    <sweep folder>/sweep_results.csv (one row per value). A value that fails is recorded as failed and the sweep
    goes on. Values whose results already exist are not recomputed, so an interrupted sweep can simply be restarted.
    """
    parameter = configs["sweep"]["parameter"]                 # e.g. "windowing.window_size"
    values = configs["sweep"]["values"]                       # e.g. [15000, 30000, 60000, None]
    sweep_name = sweep_dir(configs).name
    sweep_folder = f"{configs['paths']['sweep_root']}/{sweep_name}"   # relative to mini-project/

    rows = []
    for value in values:
        step_configs = copy.deepcopy(configs)                 # fresh copy: run() writes into the configs
        set_parameter(step_configs, parameter, value)
        resolve_automatic_values(step_configs)                # e.g. window_size null -> ~107 520 events
        step_configs["paths"]["output_root"] = sweep_folder
        step_configs["run"]["name"] = f"{parameter.split('.')[-1]}={value}"
        run_dir = REPO_ROOT / sweep_folder / step_configs["run"]["name"]

        print(f"\n=== sweep {sweep_name}: {parameter} = {value} ===")
        row = {"parameter": parameter, "value": value, "run": step_configs["run"]["name"]}
        try:
            evaluation_csv = sweep_step(step_configs, run_dir)
            row.update(performance(evaluation_csv))
            row.update(run_statistics(run_dir))
            row["status"] = "ok"
        except Exception as error:                            # one bad value must not stop the whole sweep
            row["status"] = f"failed: {error}"
            print(f"failed: {error}")
        rows.append(row)

        results = pd.DataFrame(rows)                          # rewritten after every value: progress is never lost
        results.to_csv(REPO_ROOT / sweep_folder / "sweep_results.csv", index=False)

    return results


def sweep_dir(configs: dict) -> Path:
    """Folder of the configured sweep: <paths.sweep_root>/<sweep.name>, or the parameter's key if name is null."""
    sweep_name = configs["sweep"]["name"] or configs["sweep"]["parameter"].split(".")[-1]
    return REPO_ROOT / configs["paths"]["sweep_root"] / sweep_name


def set_parameter(configs: dict, parameter: str, value) -> None:
    """Sets a value given as a dotted path, e.g. set_parameter(cfg, "windowing.window_size", 60000)."""
    section, key = parameter.split(".")
    if section not in configs or key not in configs[section]:
        raise KeyError(f"sweep.parameter {parameter!r} is not a setting in wp2_configs.yaml")
    configs[section][key] = value


def sweep_step(configs: dict, run_dir: Path) -> Path:
    """
    One value of the sweep: queries -> features -> localization + evaluation. Steps whose output already exists
    are skipped (restarted sweep). Returns the per-query evaluation table of the hloc poses.
    """
    evaluation_csv = run_dir / f"{run_dir.name}_hloc_per_query.csv"     # written by scripts/localize_e2vid.py

    if not (run_dir / "query_times.csv").exists():           # not run yet, or crashed half-way: run from scratch
        configs["run"]["overwrite"] = True
        run(configs)
    if not (run_dir / LOCAL_FEATURES).exists():
        extract_e2vid_features(run_dir)
    if not evaluation_csv.exists():
        localize_and_evaluate(run_dir, (configs.get("localization") or {}).get("map"))

    return evaluation_csv


def localize_and_evaluate(run_dir: Path, map_name: str | None = None) -> None:
    """
    Runs the team's localization + evaluation (scripts/localize_e2vid.py) on one run folder. Pairs, matches,
    poses and evaluation tables are written into the run folder itself. The map is the one recorded in the run's
    config_used.yaml (paths.map), unless map_name (localization.map) is given. The GT camera follows the run's
    config_used.yaml and the map (cam1 for unrectified queries or an E2VID map).
    """
    used = yaml.safe_load((run_dir / "config_used.yaml").read_text())
    command = [sys.executable, str(LOCALIZE_SCRIPT), "--run", str(run_dir), "--eval-dir", str(run_dir),
               "--seq", used["run"]["sequence"]]
    if map_name:
        command += ["--map", map_name]
    elif used["paths"].get("wp1_map"):                          # map of this sequence (experiments: outputs/wp1/<sequence>/)
        command += ["--map", Path(used["paths"]["wp1_map"]).name]
    subprocess.run(command, check=True, cwd=REPO_ROOT)


def performance(evaluation_csv: Path) -> dict:
    """Localization performance of one run, from its per-query table (same numbers as the team's summary)."""
    summary = summarize(pd.read_csv(evaluation_csv))
    row = {
        "num_queries": summary["num_queries"],
        "success_rate": summary["success_rate"],
        "median_pos_err_cm": summary["median_pos_err_m"] * 100,
        "median_rot_err_deg": summary["median_rot_err_deg"],
    }
    for (max_pos_m, max_rot_deg), recall in summary["recall"].items():
        row[f"recall_{max_pos_m * 100:g}cm_{max_rot_deg:g}deg"] = recall     # e.g. recall_5cm_2deg
    return row


def run_statistics(run_dir: Path) -> dict:
    """The run statistics (windows, queries, runtime) from the [run statistics] section of e2vid_settings.txt."""
    statistics, in_section = {}, False
    for line in (run_dir / "e2vid_settings.txt").read_text().splitlines():
        if line.startswith("["):
            in_section = line == "[run statistics]"
        elif in_section and ":" in line:
            key, value = line.split(":", 1)
            statistics[key.strip()] = float(value)
    return statistics
