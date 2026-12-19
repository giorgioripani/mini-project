"""WP3 vs WP2 (and the real-frame baseline) on the same query times: the functions behind src/vamr/wp3/WP3_run.ipynb.

    from vamr.wp3.load_einexus import read_config
    from vamr.wp3 import compare
    cfg = read_config()
    info = compare.comparison_setup(cfg)           # WP2 run, maps, GT cameras, folders (compare section of the config)
    compare.run_missing_wp3(cfg, info)             # WP3 on the run's query times, only what is missing (resumable)
    table, per_query = compare.compare_methods(cfg, info)
    figures = compare.example_figures(cfg, info)    # keypoint / match figures of a few queries (compare.example_queries)
    compare.plot_errors_over_time(per_query)

Same rules as WP3_notebook.ipynb (C1, D17): every method scored with vamr.evaluation.evaluate_results_file,
min_inliers = 20, GT camera from vamr.maps.gt_camera (cam1 for WP3 and unrectified E2VID or an E2VID map).
WP3 results: outputs/wp3/<paths.map>/same_queries_as/<wp2 run>/ (example figures in its figures/); evaluation files:
outputs/wp4/compare/<paths.map>/<wp2 run>/.
"""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from vamr.evaluation import evaluate_results_file, load_frame_times_csv, load_query_times
from vamr.maps import gt_camera, is_rectified, localization_map_name, resolve_map
from vamr.wp3 import prototype, viz
from vamr.wp3.load_einexus import REPO_ROOT

RUNS_DIR = REPO_ROOT / "outputs" / "wp2" / "runs"
COMPARE_DIR = REPO_ROOT / "outputs" / "wp4" / "compare"
WP2_RESULT_NAMES = ("localization/results_e2vid.txt", "results_ours.txt", "results.txt")
MIN_INLIERS = 20


def wp2_runs() -> pd.DataFrame:
    """The WP2 runs on this PC (folders with a query_times.csv): name, sequence, whether they have localization
    results."""
    rows = []
    for d in sorted(p for p in RUNS_DIR.iterdir() if (p / "query_times.csv").exists()) if RUNS_DIR.is_dir() else []:
        used = yaml.safe_load((d / "config_used.yaml").read_text()) if (d / "config_used.yaml").exists() else {}
        rows.append({"run": d.name, "sequence": (used.get("run") or {}).get("sequence", "?"),
                     "has WP2 localization": any((d / n).exists() for n in WP2_RESULT_NAMES)})
    return pd.DataFrame(rows, columns=["run", "sequence", "has WP2 localization"])


def variant_name(cfg: dict) -> str | None:
    """None for the default WP3 settings (mnn, top_k_frames 10, every map frame, frames ranked by inliers of all
    frames), else e.g. "lightglue_top10_from20" or "mnn_top10_matches" (frames ranked by number of matches)."""
    m = cfg["matching"]
    rank_by = m.get("rank_by", "inliers")
    verify = m.get("verify_frames")
    if (m["matcher"] == "mnn" and int(m["top_k_frames"]) == 10 and m.get("map_frames", "all") in ("all", None)
            and rank_by == "inliers" and verify in (None, "all")):
        return None
    name = f"{m['matcher']}_top{int(m['top_k_frames'])}"
    if m["matcher"] == "lightglue":
        name += f"_from{m.get('lightglue_frames') or 'all'}"
    if rank_by == "matches":
        name += "_matches"
    elif verify not in (None, "all"):
        name += f"_inliers{verify}"
    return name if m.get("map_frames", "all") in ("all", None) else f"{name}_stride{m['map_frames']}"


def comparison_setup(cfg: dict) -> dict:
    """Everything the comparison needs, from the compare section of the WP3 config: the WP2 run and its sequence,
    its results file, the maps (WP3: paths.map; WP2: the map its results were localized in), the GT cameras,
    the windows, and the folders of the WP3 results and of the evaluation files (a variant's in a subfolder named
    after it, variant_name)."""
    wp2_run = cfg["compare"]["wp2_run"]
    run = RUNS_DIR / wp2_run
    if not (run / "query_times.csv").exists():
        raise FileNotFoundError(f"WP2 run {wp2_run!r} has no query_times.csv in {run}; runs on this PC: "
                                f"{', '.join(wp2_runs()['run']) or 'none'}")
    used = yaml.safe_load((run / "config_used.yaml").read_text())
    wp2_results = next((run / n for n in WP2_RESULT_NAMES if (run / n).exists()), None)
    map3 = resolve_map(cfg["paths"]["map"], need=("map_frames",))
    map2 = resolve_map(localization_map_name(run, wp2_results.parent if wp2_results else None), need=())
    variant = variant_name(cfg)  # settings other than the default: own subfolders, never mixed with the default results
    return {
        "wp2_run": wp2_run, "run_dir": run, "sequence": used["run"]["sequence"], "query_times": run / "query_times.csv",
        "wp2_results": wp2_results, "map2": map2, "map3": map3,
        "cam2": gt_camera(is_rectified(used), map2), "cam3": gt_camera(False, map3),
        "windows_ms": tuple(cfg["compare"]["wp3_windows_ms"]), "with_baseline": cfg["compare"]["with_baseline"],
        "wp3_dir": prototype.same_queries_dir(map3.name, wp2_run) / (variant or ""),
        "compare_dir": COMPARE_DIR / map3.name / wp2_run / (variant or ""), "variant": variant,
    }


def describe(info: dict) -> str:
    """One readable summary of comparison_setup's result."""
    wp3 = ", ".join(f"{w} ms {'done' if (info['wp3_dir'] / f'results_{w}ms.txt').exists() else 'missing'}"
                    for w in info["windows_ms"])
    return (f"WP2 run {info['wp2_run']} (sequence {info['sequence']}, {len(pd.read_csv(info['query_times']))} queries)\n"
            f"  WP2: results {info['wp2_results'].relative_to(info['run_dir']) if info['wp2_results'] else 'none'}, "
            f"map {info['map2'].name}, GT camera {info['cam2']}\n"
            f"  WP3: map {info['map3'].name}, GT camera {info['cam3']}, windows {wp3}\n"
            f"  WP3 results in {info['wp3_dir']}")


def run_missing_wp3(cfg: dict, info: dict, device: str | None = None) -> dict:
    """Runs WP3 on the WP2 run's query times for every window of compare.wp3_windows_ms without a results file
    (an interrupted window resumes where it stopped). Returns {window_ms: results path} of what was run."""
    missing = [w for w in info["windows_ms"] if not (info["wp3_dir"] / f"results_{w}ms.txt").exists()]
    if not missing:
        print(f"WP3 results for {list(info['windows_ms'])} ms already in {info['wp3_dir']}")
        return {}
    print(f"running WP3 on the {len(pd.read_csv(info['query_times']))} query times of {info['wp2_run']}, "
          f"windows {missing} ms ...")
    return prototype.run_on_query_times(cfg, info["query_times"], windows_s=tuple(w / 1000 for w in missing),
                                        out_dir=info["wp3_dir"], seq=info["sequence"], device=device)


def compare_methods(cfg: dict, info: dict) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Scores WP2 (if the run has localization results), every WP3 window with results and the baseline of
    paths.map (compare.with_baseline, if it exists) with the same evaluation call. Returns the comparison table
    (one row per method) and {tag: per-query table indexed by name} (tags wp2, wp3_mnn_<w>ms, baseline)."""
    queries = load_query_times(info["query_times"])
    runs = []
    if info["wp2_results"] is None:
        print(f"no WP2 localization results in {info['run_dir']}: run the WP2 localization on it first "
              f"(WP2 notebook or scripts/localize_e2vid.py)")
    else:
        runs.append((f"WP2 E2VID ({info['wp2_results'].relative_to(info['run_dir'])})", info["wp2_results"], queries,
                     info["cam2"], info["sequence"], "wp2", info["map2"].name))
    matcher = cfg["matching"]["matcher"]
    for w in info["windows_ms"]:
        results = info["wp3_dir"] / f"results_{w}ms.txt"
        if results.exists():
            runs.append((f"WP3 EI-Nexus {matcher.upper()} {w} ms", results, queries, info["cam3"], info["sequence"],
                         f"wp3_{matcher}_{w}ms", info["map3"].name))
        else:
            print(f"no WP3 results for {w} ms in {info['wp3_dir']} (run_missing_wp3)")
    baseline = info["map3"].baseline / "results_query_frames.txt"
    if info["with_baseline"] and baseline.exists():
        runs.append(("Baseline: real frames", baseline, load_frame_times_csv(info["map3"].map_frames),
                     gt_camera(True, info["map3"]), info["map3"].sequence, "baseline", info["map3"].name))

    per_query, rows = {}, []
    for label, results, times, camera, seq, tag, map_name in runs:
        df, s, _ = evaluate_results_file(results, times, info["compare_dir"] / tag, seq=seq, camera=camera,
                                         min_inliers=MIN_INLIERS, title=f"{label}, map {map_name}", times_source="")
        per_query[tag] = df.set_index("name")
        rows.append({"method": label, "map": map_name, "queries": s["num_queries"], "localized %": 100 * s["success_rate"],
                     "recall 5cm/2° %": 100 * s["recall"][(0.05, 2.0)], "recall 10cm/5° %": 100 * s["recall"][(0.10, 5.0)],
                     "recall 25cm/10° %": 100 * s["recall"][(0.25, 10.0)],
                     "median cm": 100 * s["median_pos_err_m"], "median °": s["median_rot_err_deg"]})
    return pd.DataFrame(rows).set_index("method").round(2) if rows else pd.DataFrame(), per_query


def plot_errors_over_time(per_query: dict[str, pd.DataFrame], out_path: str | Path | None = None):
    """Position and rotation error of every localized query over time (log scale, dashed lines at 5 cm and 2 deg),
    one line per method (the baseline is left out: other query times). Returns the figure, or None if empty."""
    import matplotlib.pyplot as plt

    methods = [t for t in per_query if t != "baseline"]
    if not methods:
        print("nothing to plot: no WP2/WP3 results")
        return None
    t0 = min(per_query[t].t.min() for t in methods)
    colors = dict(zip(methods, ["tab:purple", "tab:blue", "tab:green", "tab:orange", "tab:red", "tab:brown"]))
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for tag in methods:
        q = per_query[tag][per_query[tag].success.fillna(False).astype(bool)]
        label = "WP2 E2VID" if tag == "wp2" else "WP3 " + tag.split("_")[-1]
        ax[0].plot(q.t - t0, 100 * q.pos_err_m, ".-", color=colors[tag], ms=4, lw=0.8, label=label)
        ax[1].plot(q.t - t0, q.rot_err_deg, ".-", color=colors[tag], ms=4, lw=0.8, label=label)
    ax[0].axhline(5, color="k", ls="--", lw=0.8)
    ax[1].axhline(2, color="k", ls="--", lw=0.8)
    for a, label in zip(ax, ("position error [cm]", "rotation error [deg]")):
        a.set_yscale("log")
        a.set_ylabel(label)
        a.grid(alpha=0.3)
    ax[0].legend(ncol=4, fontsize=8)
    ax[1].set_xlabel("time since the first query [s]")
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=120)
    return fig


def pick_queries(diag: pd.DataFrame, which) -> list[tuple[str, int]]:
    """Rows of a diagnostics table to show: "first" (first query), "worst" (largest position error; a query without
    a pose counts as worst), "best" (smallest position error), or an integer query index. Returns [(label, row)]."""
    err = diag["pos_err_m"].astype(float)
    picked = []
    for w in which:
        if w == "first":
            picked.append(("first", 0))
        elif w == "worst":
            picked.append(("worst", int(err.fillna(np.inf).to_numpy().argmax())))
        elif w == "best":
            picked.append(("best", int(err.fillna(np.inf).to_numpy().argmin())))
        elif isinstance(w, int) and not isinstance(w, bool) and -len(diag) <= w < len(diag):
            picked.append((f"q{w % len(diag)}", w % len(diag)))
        else:
            raise ValueError(f"compare.example_queries: {w!r} is not first, worst, best or a query index "
                             f"in 0..{len(diag) - 1}")
    return picked


def saved_run_settings(cfg: dict, info: dict) -> tuple[dict, int, int]:
    """The WP3 config, top_k and seed of the saved WP3 results (their config_used.yaml): the config's matching and
    keypoints sections are taken from there, so a re-run gives the saved matches. Results without recorded settings
    (made before WP3 recorded them) use the current config, top_k_frames and seed 0."""
    path = info["wp3_dir"] / "config_used.yaml"
    used = yaml.safe_load(path.read_text()) if path.exists() else {}
    settings, saved = used.get("settings") or {}, used.get("config") or {}
    run_cfg = copy.deepcopy(cfg)
    for section in ("matching", "keypoints"):
        if section in saved:
            run_cfg[section] = copy.deepcopy(saved[section])
    if not saved:
        print(f"{path.name} records no WP3 settings: re-running with the current config")
    return run_cfg, int(settings.get("top_k", run_cfg["matching"]["top_k_frames"])), int(settings.get("seed", 0))


def example_figures(cfg: dict, info: dict, which=None, windows_ms=None, device: str | None = None) -> list[dict]:
    """Keypoint and match figures (viz.keypoints_figure, viz.matches_figure) of a few WP3 queries per window.

    which: the queries, as compare.example_queries (default) - "first", "worst", "best" or query indices, picked
    from diagnostics_<w>ms.csv of the saved WP3 results; an empty list = no figures. windows_ms: default
    compare.wp3_windows_ms (windows without results are skipped).
    Each picked query is re-run with prototype.localize_query (setup once, events read per query) with the settings
    of the saved run (saved_run_settings); a warning is printed if its inliers or errors differ from the diagnostics
    row. Figures are saved as figures/keypoints_<w>ms_<label>.png and figures/matches_<w>ms_<label>.png in the WP3
    results folder. Returns one dict per figure pair: window_ms, label, name, t_end, same_as_saved, keypoints,
    matches (closed matplotlib figures; display them with IPython's display)."""
    import matplotlib.pyplot as plt

    which = list(cfg["compare"].get("example_queries", ["first", "worst"]) if which is None else which)
    windows_ms = info["windows_ms"] if windows_ms is None else tuple(windows_ms)
    tables = {}
    for w in windows_ms:
        path = info["wp3_dir"] / f"diagnostics_{w}ms.csv"
        if path.exists():
            tables[w] = pd.read_csv(path)
        else:
            print(f"no WP3 diagnostics for {w} ms in {info['wp3_dir']} (run_missing_wp3): no figures for {w} ms")
    if not which or not tables:
        return []
    run_cfg, top_k, seed = saved_run_settings(cfg, info)
    ctx = prototype.setup(run_cfg, info["sequence"], device, t_range_s=None)
    out_dir = info["wp3_dir"] / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = []
    for w, diag in tables.items():
        for label, i in pick_queries(diag, which):
            saved = diag.iloc[i]
            name, t_end = saved["name"], float(saved["t_end"])
            r = prototype.localize_query(ctx, t_end - ctx["t0_gt"], w / 1000, top_k, seed)
            same = int(r["row"]["num_inliers"]) == int(saved["num_inliers"]) and all(
                np.isclose(r["row"][c], saved[c], rtol=1e-9, atol=1e-12, equal_nan=True)
                for c in ("pos_err_m", "rot_err_deg"))
            print(f"{w} ms, {label}: {name} | inliers {r['row']['num_inliers']} (saved {int(saved['num_inliers'])}), "
                  f"error {100 * r['row']['pos_err_m']:.2f} cm / {r['row']['rot_err_deg']:.2f} deg "
                  f"(saved {100 * saved['pos_err_m']:.2f} cm / {saved['rot_err_deg']:.2f} deg)"
                  + ("" if same else " | WARNING: the re-run differs from the saved diagnostics row"))
            title = f"{w} ms, {label} query: {name}, t_end {t_end:.3f} s (t+{t_end - ctx['t0_gt']:.2f} s)"
            fig_k = viz.keypoints_figure(ctx, r, title=title)
            fig_m = viz.matches_figure(ctx, r, label=f"{w} ms", title=title)
            fig_k.savefig(out_dir / f"keypoints_{w}ms_{label}.png", dpi=120)
            fig_m.savefig(out_dir / f"matches_{w}ms_{label}.png", dpi=120)
            plt.close(fig_k)
            plt.close(fig_m)
            figures.append({"window_ms": w, "label": label, "name": name, "t_end": t_end, "same_as_saved": same,
                            "keypoints": fig_k, "matches": fig_m})
    print(f"figures saved in {out_dir}")
    return figures
