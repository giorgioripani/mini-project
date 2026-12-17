"""
Runs the WP2 parameter experiments of src/vamr/wp2/experiments/ (README.md there) on several sequences.

    from vamr.wp2.experiment_configs import run_experiment_file
    run_experiment_file("A_window_size")                                   # every sequence listed in the file
    run_experiment_file("A_window_size", ["01_peanuts_light"], t_start=10, t_end=20, dry_run=True)

Settings of one run = wp2_configs.yaml <- experiments/base.yaml <- experiments/<name>.yaml (later files win), plus,
per sequence: run.sequence, the sequence's WP1 map (outputs/wp1/<sequence>/) and the output folder
outputs/wp2/experiments/<name>/<sequence>/. Each sequence is one sweep of sweep.py (run -> features -> localization
-> evaluation per value; finished values are skipped when restarted). wp2_configs.yaml itself is never changed.

After each sequence, its sweep_results.csv is copied to experiments/results/<name>__<sequence>.csv (small, meant to be
committed so the whole team sees the numbers); then one figure over all finished sequences is drawn and one summary
table per metric is printed (summary_tables). Winners are chosen by hand from these: there is no ranking formula.
"""

import copy
import inspect
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

from vamr.wp2 import sweep
from vamr.wp2.load_e2vid import DEFAULT_CONFIG, resolve_automatic_values
from vamr.wp2.make_queries import REPO_ROOT

EXPERIMENTS_DIR = Path(__file__).resolve().parent / "experiments"
RESULTS_DIR = EXPERIMENTS_DIR / "results"
OUTPUT_ROOT = "outputs/wp2/experiments"          # relative to mini-project/ (not in git)


def deep_merge(base: dict, override: dict) -> dict:
    """Copy of base with override's values on top (nested sections merged key by key)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        out[key] = deep_merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def experiment_path(name: str | Path) -> Path:
    """'A_window_size' or a path -> the experiment's yaml file."""
    path = Path(name)
    return path if path.suffix == ".yaml" else EXPERIMENTS_DIR / f"{name}.yaml"


def map_dir(sequence: str) -> str:
    """WP1 map of a sequence (wp1_configs.yaml: one folder per map, named like the sequence)."""
    return f"outputs/wp1/{sequence}"


def experiment_config(name: str | Path, sequence: str, t_start: float | None = None, t_end: float | None = None,
                      wp1_map: str | None = None) -> dict:
    """The full WP2 settings of experiment `name` on `sequence` (see module docstring)."""
    exp = yaml.safe_load(experiment_path(name).read_text())
    cfg = yaml.safe_load(Path(DEFAULT_CONFIG).read_text())
    cfg = deep_merge(cfg, yaml.safe_load((EXPERIMENTS_DIR / "base.yaml").read_text()))
    cfg = deep_merge(cfg, {k: v for k, v in exp.items() if k not in ("experiment", "variants")})

    exp_name = exp["experiment"]["name"]
    wp1_map = wp1_map or map_dir(sequence)
    cfg["run"]["sequence"] = sequence
    if t_start is not None or t_end is not None:
        cfg["run"].update(t_start=t_start, t_end=t_end)
    cfg["paths"]["wp1_map"] = wp1_map                                   # read by sweep.localize_and_evaluate
    cfg["paths"]["map"] = Path(wp1_map).name
    cfg["paths"]["map_camera"] = f"{wp1_map}/map_camera.txt"
    cfg["paths"]["map_frames_csv"] = f"{wp1_map}/map_frames.csv"
    cfg["paths"]["sweep_root"] = f"{OUTPUT_ROOT}/{exp_name}"
    cfg["sweep"]["name"] = sequence + ("" if t_start is None and t_end is None else f"_{t_start}-{t_end}s")
    cfg["experiment"] = exp["experiment"]                               # recorded in every config_used.yaml
    return cfg


def missing_inputs(cfg: dict) -> list[str]:
    """Files a run needs that are not there (sequence data, WP1 map, E2VID weights)."""
    seq = REPO_ROOT / "data" / "EDS" / cfg["run"]["sequence"]
    wp1 = REPO_ROOT / cfg["paths"]["wp1_map"]
    needed = [seq / "events.h5", seq / "stamped_groundtruth.txt", wp1 / "map_camera.txt", wp1 / "sfm_aligned",
              wp1 / "feats-superpoint-n4096-r1024.h5", wp1 / "global-feats-netvlad.h5",
              REPO_ROOT / cfg["paths"]["e2vid_weights"], REPO_ROOT / cfg["paths"]["calib"]]
    return [str(p.relative_to(REPO_ROOT)) for p in needed if not p.exists()]


def run_experiment_file(name: str | Path, sequences: list[str] | None = None, t_start: float | None = None,
                        t_end: float | None = None, wp1_maps: dict | None = None, dry_run: bool = False) -> pd.DataFrame:
    """
    Runs experiment `name` on `sequences` (default: the list in its yaml file). t_start / t_end (seconds after the
    first GT time) shorten every run, e.g. for a quick test; results then go to <sequence>_<t_start>-<t_end>s/.
    wp1_maps: {sequence: map folder} for maps not in outputs/wp1/<sequence>/. dry_run: only print what would run.
    Sequences with missing inputs are skipped with a message. Returns the combined results of all finished sequences.
    """
    if "wp1_map" not in inspect.getsource(sweep.localize_and_evaluate):
        raise RuntimeError("sweep.py does not pass paths.wp1_map to the localization yet: every sequence would be "
                           "localized in outputs/wp1/. Update sweep.localize_and_evaluate first (README.md).")
    exp = yaml.safe_load(experiment_path(name).read_text())["experiment"]
    sequences = sequences or exp["sequences"]
    print(f"{exp['name']}: {exp['question']}")

    variants = yaml.safe_load(experiment_path(name).read_text()).get("variants")
    for sequence in sequences:
        cfg = experiment_config(name, sequence, t_start, t_end, (wp1_maps or {}).get(sequence))
        if variants:
            run_variants(cfg, exp["name"], variants, dry_run)
            continue
        if exp.get("kind") == "pose_prior":
            run_pose_prior(cfg, exp, dry_run)
            continue
        s = cfg["sweep"]
        missing = missing_inputs(cfg)
        print(f"\n--- {sequence}: {s['parameter']} = {s['values']} | span {cfg['run']['t_start']}-{cfg['run']['t_end']} s"
              f" | map {cfg['paths']['wp1_map']} -> {cfg['paths']['sweep_root']}/{s['name']}/")
        for value in s["values"]:                       # check every value is a valid setting before hours of compute
            sweep.set_parameter(copy.deepcopy(cfg), s["parameter"], value)
        if missing:
            print("    skipped, missing:\n      " + "\n      ".join(missing))
            continue
        if dry_run:
            continue
        resolve_automatic_values(cfg)
        sweep.run_experiment(cfg)
        RESULTS_DIR.mkdir(exist_ok=True)
        shutil.copy2(sweep.sweep_dir(cfg) / "sweep_results.csv", RESULTS_DIR / f"{exp['name']}__{s['name']}.csv")

    table = combined_results(exp["name"])
    if not dry_run and len(table):
        plot_experiment(exp["name"], table)
        summary_tables(exp["name"])
    return table


def run_variants(cfg: dict, exp_name: str, variants: dict, dry_run: bool) -> None:
    """
    Experiments with `variants:` instead of a sweep (e.g. V_validation): each variant is a set of settings merged over
    the experiment's settings, run once (run -> features -> localization -> evaluation) in
    outputs/wp2/experiments/<experiment>/<sequence>/<variant>/. One row per variant in the results table.
    """
    sequence = cfg["sweep"]["name"]
    missing = missing_inputs(cfg)
    print(f"\n--- {sequence}: variants {list(variants)} | span {cfg['run']['t_start']}-{cfg['run']['t_end']} s"
          f" | map {cfg['paths']['wp1_map']} -> {cfg['paths']['sweep_root']}/{sequence}/")
    if missing:
        print("    skipped, missing:\n      " + "\n      ".join(missing))
        return
    if dry_run:
        return
    rows = []
    for variant, overrides in variants.items():
        v = deep_merge(cfg, overrides or {})
        v["paths"]["sweep_root"] = f"{cfg['paths']['sweep_root']}/{sequence}"
        v["sweep"].update(parameter="run.name", values=[variant], name=variant)   # a one-value sweep = one full run
        resolve_automatic_values(v)
        row = sweep.run_experiment(v).iloc[0].to_dict()
        row.update(parameter="variant", value=variant)
        rows.append(row)
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / f"{exp_name}__{sequence}.csv", index=False)


def run_pose_prior(cfg: dict, exp: dict, dry_run: bool) -> None:
    """
    WP4 pose-prior retrieval (experiments/P_pose_prior.yaml): reuses the run named by experiment.source (e.g.
    A_window_size/window_size=107520, same sequence and span) and localizes its queries again with retrieval from the
    previous pose, once per value of the swept setting. The run's own NetVLAD results ("ours" pipeline: same matching
    and PnP) are the reference row. Results: outputs/wp2/experiments/P_pose_prior/<sequence>/<setting>=<value>/.
    """
    from vamr.wp4.pose_prior_retrieval import localize_with_pose_prior

    src_exp, src_run = exp["source"].split("/")
    seq_name, s = cfg["sweep"]["name"], cfg["sweep"]
    run_dir = REPO_ROOT / OUTPUT_ROOT / src_exp / seq_name / src_run
    reference = run_dir / f"{run_dir.name}_ours_per_query.csv"            # written by scripts/localize_e2vid.py
    wp1 = REPO_ROOT / cfg["paths"]["wp1_map"]
    print(f"\n--- {seq_name}: pose-prior retrieval, {s['parameter']} = {s['values']} | reuses {run_dir.relative_to(REPO_ROOT)}"
          f" | map {cfg['paths']['wp1_map']}")
    missing = [str(p.relative_to(REPO_ROOT)) for p in (reference, wp1 / "sfm_aligned", wp1 / "feats-superpoint-n4096-r1024.h5")
               if not p.exists()]
    if missing:
        print(f"    skipped, missing (run {src_exp} on this sequence first):\n      " + "\n      ".join(missing))
        return
    if dry_run:
        return

    rows = [{"parameter": s["parameter"], "value": "netvlad", "run": str(run_dir.relative_to(REPO_ROOT)), "status": "ok",
             **sweep.performance(reference), "netvlad_fraction": 1.0}]
    settings = cfg["pose_prior"]
    for value in s["values"]:
        key = s["parameter"].split(".")[-1]
        out_dir = REPO_ROOT / cfg["paths"]["sweep_root"] / seq_name / f"{key}={value}"
        per_query, retrieval = out_dir / f"{out_dir.name}_per_query.csv", out_dir / "per_query_retrieval.csv"
        row = {"parameter": s["parameter"], "value": value, "run": str(out_dir.relative_to(REPO_ROOT))}
        try:
            if not (per_query.exists() and retrieval.exists()):        # finished values are not recomputed
                localize_with_pose_prior(run_dir, wp1, out_dir, **{**settings, key: value})
            table = pd.read_csv(retrieval)
            row.update(sweep.performance(per_query), status="ok", retrieval_hit_rate=table["retrieval_hit"].mean(),
                       netvlad_hit_rate=table["netvlad_hit"].mean(), netvlad_fraction=(table["source"] == "netvlad").mean())
        except Exception as error:
            row["status"] = f"failed: {error}"
            print(f"failed: {error}")
        rows.append(row)
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / f"{exp['name']}__{seq_name}.csv", index=False)


def combined_results(name: str) -> pd.DataFrame:
    """All finished sequences of experiment `name`, from experiments/results/<name>__<sequence>.csv."""
    frames = []
    for path in sorted(RESULTS_DIR.glob(f"{name}__*.csv")):
        df = pd.read_csv(path)
        df.insert(0, "sequence", path.stem.split("__", 1)[1])
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# Metrics shown in the summary tables (columns of sweep_results.csv), with readable names
SUMMARY_METRICS = {
    "median_pos_err_cm": "median position error [cm]",
    "median_rot_err_deg": "median rotation error [deg]",
    "recall_5cm_2deg": "recall < 5 cm and < 2 deg",
    "recall_10cm_5deg": "recall < 10 cm and < 5 deg",
    "recall_25cm_10deg": "recall < 25 cm and < 10 deg",
    "success_rate": "success rate (PnP found a pose)",
    "runtime_s": "runtime of the E2VID run [s]",
    "retrieval_hit_rate": "retrieval hit rate (P: a chosen map frame sees the query's scene)",
    "netvlad_hit_rate": "NetVLAD hit rate, same number of frames (P)",
    "netvlad_fraction": "share of queries that needed NetVLAD (P)",
}


def summary_tables(name: str, show: bool = True) -> dict[str, pd.DataFrame]:
    """
    One small table per metric: rows = swept values, columns = sequences (+ their mean), for choosing the winner by
    hand. No ranking or formula: look at all metrics and all sequences (README: Choosing the winners).
    Also saved as experiments/results/<name>_summary.csv (long format: metric, value, sequence, number).
    """
    table = combined_results(name)
    table = table[table["status"] == "ok"]
    tables, long = {}, []
    for col, label in SUMMARY_METRICS.items():
        if col not in table:
            continue
        pivot = table.pivot_table(index="value", columns="sequence", values=col, sort=False)
        pivot["mean over sequences"] = pivot.mean(axis=1)
        tables[label] = pivot.round(3)
        long.append(table[["value", "sequence", col]].rename(columns={col: "number"}).assign(metric=col))
        if show:
            print(f"\n{label}\n{tables[label].to_string()}")
    if long:
        pd.concat(long)[["metric", "value", "sequence", "number"]].to_csv(RESULTS_DIR / f"{name}_summary.csv", index=False)
    return tables


def plot_experiment(name: str, table: pd.DataFrame | None = None) -> plt.Figure:
    """
    Median position error, median rotation error, recall (10 cm, 5°) and success rate against the swept value,
    one line per sequence. Saved as experiments/results/<name>.png.
    """
    table = combined_results(name) if table is None else table
    table = table[table["status"] == "ok"]
    metrics = [("median_pos_err_cm", "median position error [cm]"), ("median_rot_err_deg", "median rotation error [°]"),
               ("recall_10cm_5deg", "recall (< 10 cm and < 5°)"), ("success_rate", "success rate")]
    order = list(dict.fromkeys(table["value"].astype(str)))
    numeric = pd.to_numeric(table["value"], errors="coerce").notna().all()
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics), 4))
    for seq, g in table.groupby("sequence"):
        x = pd.to_numeric(g["value"]) if numeric else g["value"].astype(str).map(order.index)
        for ax, (col, _) in zip(axes, metrics):
            if col in g:
                ax.plot(x, g[col], "o-", label=seq)
    for ax, (_, label) in zip(axes, metrics):
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=0.3)
        if not numeric:
            ax.set_xticks(range(len(order)), order)
        ax.set_xlabel(table["parameter"].iloc[0])
    axes[0].legend(fontsize=8)
    fig.suptitle(name)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / f"{name}.png", dpi=150)
    return fig
