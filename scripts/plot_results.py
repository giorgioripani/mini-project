"""Figures and tables of the report's Experiments section, from the results of scripts/run_all_tests.py.

    python scripts/plot_results.py    # outputs/final_run/all_queries.csv -> outputs/final_run/report/ (one file per figure)

Queries without events or ground truth are left out for every method. A failed query (< 20 inliers) counts as an
infinite error. Change a figure here and run the script again: the experiments do not have to run again.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

RUN = Path(__file__).resolve().parents[1] / "outputs" / "final_run"
TESTS = {"light": "Light", "dark": "Dark", "running": "Running", "ziggy": "Ziggy", "ziggy_hdr": "Ziggy HDR"}
FINAL = {"RGB": "main", "E2VID": "main", "EI-Nexus": "50ms"}  # method -> its setting in the main results
STYLE = {"RGB": ("#257de0", "s"), "E2VID": ("#f47230", "o"), "EI-Nexus": ("#00b894", "^")}  # colour, marker
RECALLS = {"r5": (5, 2), "r10": (10, 5), "r25": (25, 10)}  # cm, degrees
SPEEDS = [0, 200, 400, 700, 1000, np.inf]  # px/s
DURATIONS = [5, 20, 50, 100]  # ms
COLUMN, PAGE = 3.3, 6.9  # widths of one column and of the page in the CVPR template [inches]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "font.family": "serif", "mathtext.fontset": "stix",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.edgecolor": "#888888", "lines.linewidth": 1.5, "lines.markersize": 4.5, "pdf.fonttype": 42})


def load(path: Path) -> pd.DataFrame:
    """The queries that count, with errors in cm and degrees (failed = infinite) and the three recalls (0 or 100)."""
    d = pd.read_csv(path, low_memory=False)
    d = d[~d["missing_events"] & ~d["missing_gt"]].copy()
    d["cm"] = (100 * d["pos_err_m"]).where(d["success"], np.inf)
    d["deg"] = d["rot_err_deg"].where(d["success"], np.inf)
    for name, (cm, deg) in RECALLS.items():
        d[name] = 100.0 * ((d["cm"] <= cm) & (d["deg"] <= deg))
    d["speed"] = pd.cut(d["image_motion_px_s"], SPEEDS, labels=range(len(SPEEDS) - 1))
    return d


def final(d: pd.DataFrame, tests) -> pd.DataFrame:
    """Only the final setting of the three methods, on the given tests."""
    return d[d["test"].isin(list(tests)) & (d["setting"] == d["method"].map(FINAL))]


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=250)
    plt.close(fig)


def legend_above(fig, ax) -> None:
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, frameon=False,
               handletextpad=0.4, columnspacing=1.2)


def window_figure(d: pd.DataFrame, out: Path) -> None:
    """Recall against window duration for the two event methods."""
    fig, axes = plt.subplots(1, 3, figsize=(COLUMN, 1.45), sharey=True, layout="constrained")
    for ax, test in zip(axes, ("dark", "running", "ziggy_hdr")):
        for method, prefix in (("E2VID", "duration_"), ("EI-Nexus", "")):
            g = d[(d["test"] == test) & (d["method"] == method)]
            recall = g.groupby("setting")["r5"].mean()
            ms = [w for w in DURATIONS if f"{prefix}{w}ms" in recall]
            colour, marker = STYLE[method]
            ax.plot([DURATIONS.index(w) for w in ms], [recall[f"{prefix}{w}ms"] for w in ms], color=colour,
                    marker=marker, label=method, clip_on=False)
        ax.set_xticks(range(len(DURATIONS)), DURATIONS)
        ax.set(title=TESTS[test], ylim=(50, 101), xlim=(-0.3, 3.3))
        ax.grid(axis="x", visible=False)
    axes[1].set_xlabel("window duration [ms]")
    axes[0].set_ylabel("recall at 5 cm, 2° [%]")
    legend_above(fig, axes[0])
    save(fig, out, "window")


def time_figure(d: pd.DataFrame, out: Path, test: str) -> None:
    """Position and rotation error of every query over time, and the image motion. Failed queries: ticks on top."""
    g = final(d, [test])
    fig, axes = plt.subplots(3, 1, figsize=(PAGE, 2.9), sharex=True, layout="constrained", height_ratios=[2, 2, 1])
    panels = ((axes[0], "cm", "position\nerror [cm]", 5, 0.2, 1000), (axes[1], "deg", "rotation\nerror [°]", 2, 0.1, 200))
    for ax, error, label, limit, low, high in panels:
        for k, (method, (colour, marker)) in enumerate(STYLE.items()):
            q = g[g["method"] == method]
            ok = q[np.isfinite(q[error])]
            ax.plot(ok["t_since_start"], ok[error].clip(low, high), marker, ms=2.2, mew=0, color=colour, label=method)
            failed = q.loc[~np.isfinite(q[error]), "t_since_start"]
            ax.plot(failed, np.full(len(failed), 0.98 - 0.07 * k), "|", ms=4, mew=0.8, color=colour,
                    transform=ax.get_xaxis_transform())
        ax.axhline(limit, color="#555555", lw=0.8, ls="--")
        ax.set(yscale="log", ylabel=label, ylim=(low, high * 5))
        ax.minorticks_off()
    speed = g[g["method"] == "E2VID"]
    axes[2].fill_between(speed["t_since_start"], speed["image_motion_px_s"] / 1000, color="#b9b9b9", lw=0)
    axes[2].set(ylabel="motion\n[10³ px/s]", xlabel="time [s]", ylim=(0, None))
    axes[2].set_xlim(0, g["t_since_start"].max() + 0.5)
    fig.align_ylabels(axes)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, frameon=False, markerscale=2.5)
    save(fig, out, f"time_{test}")


def timeline_figure(d: pd.DataFrame, out: Path) -> None:
    """When does each method fail? One row per method, coloured by the error of every query, with the image motion above
    it. One column wide; Running and Ziggy are left out because almost nothing fails there."""
    levels = {"within 5 cm, 2°": "#dfe6ec", "within 25 cm, 10°": "#f5a623", "lost": "#a3122a"}
    colours, tests = np.array(list(levels.values())), ("light", "dark", "ziggy_hdr")
    fig = plt.figure(figsize=(COLUMN, 2.75))
    grid = fig.add_gridspec(3, 1, hspace=0.33)
    for k, test in enumerate(tests):
        g = final(d, [test]).sort_values("t_since_start")
        motion, rows = grid[k].subgridspec(2, 1, height_ratios=[0.7, 1], hspace=0.08).subplots()
        for row, method in enumerate(STYLE):
            q = g[g["method"] == method]
            level = np.where(q["r5"] > 0, 0, np.where(q["r25"] > 0, 1, 2))
            rows.bar(q["t_since_start"], 0.86, width=0.115, bottom=row + 0.07, color=colours[level], lw=0)
        q = g[g["method"] == "E2VID"]
        motion.fill_between(q["t_since_start"], q["image_motion_px_s"] / 1000, color="#8a8a8a", lw=0)
        motion.set(ylim=(0, 3), yticks=[0, 2], xticks=[])
        rows.set(ylim=(3, 0), yticks=np.arange(3) + 0.5)
        rows.set_yticklabels(list(STYLE), fontsize=6.5)
        rows.tick_params(axis="y", length=0)
        rows.tick_params(axis="x", length=2, pad=1, labelsize=6.5)
        for ax in (motion, rows):
            ax.set_xlim(1, q["t_since_start"].max() + 0.05)
            ax.grid(False)
        motion.text(0.01, 0.98, TESTS[test], transform=motion.transAxes, va="top")
    rows.set_xlabel("time [s]", labelpad=1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours]
    fig.legend(handles, list(levels), loc="lower center", bbox_to_anchor=(0.5, 0.88), ncol=3, frameon=False, fontsize=7,
               handlelength=1, handletextpad=0.4, columnspacing=1)
    save(fig, out, "timeline")


def light_figure(d: pd.DataFrame, out: Path) -> None:
    """Effect of the light alone: the control queries (normal light, near map frames hidden) against the dark / HDR
    queries, at the same distance to the map and only in slow motion, at a strict and a loose threshold."""
    scenes = {"Peanuts": {"light_control": "normal", "dark": "dark"},
              "Ziggy": {"ziggy_control": "normal", "ziggy_hdr": "HDR"}}
    fig, axes = plt.subplots(2, 2, figsize=(COLUMN, 2.4), sharey=True, sharex="col", layout="constrained")
    for column, (scene, tests) in enumerate(scenes.items()):
        g = final(d, tests)
        g = g[g["image_motion_px_s"] < 400]
        count = g[g["method"] == "RGB"].groupby("test").size()
        for ax, recall in zip(axes[:, column], ("r5", "r25")):
            for k, (method, (colour, _)) in enumerate(STYLE.items()):
                values = g[g["method"] == method].groupby("test")[recall].mean()[list(tests)]
                bars = ax.bar(np.arange(2) + 0.3 * (k - 1), values, 0.27, color=colour, label=method)
                ax.bar_label(bars, fmt="%.0f", fontsize=6.5, padding=1)
            ax.set(ylim=(0, 112), yticks=[0, 50, 100])
            ax.grid(axis="x", visible=False)
        axes[0, column].set_title(scene)
        axes[1, column].set_xticks(range(2), [f"{name}\n({count[test]})" for test, name in tests.items()])
    axes[0, 0].set_ylabel("recall [%] at\n5 cm, 2°")
    axes[1, 0].set_ylabel("recall [%] at\n25 cm, 10°")
    legend_above(fig, axes[0, 0])
    save(fig, out, "light")


def motion_figure(d: pd.DataFrame, out: Path) -> None:
    """Recall against image motion at a strict and a loose threshold (rows), one column per lighting. Bins with fewer
    than 15 queries are left out."""
    lighting = {"Normal light": ["light", "running", "ziggy"], "Dark": ["dark"], "HDR": ["ziggy_hdr"]}
    fig, axes = plt.subplots(2, 3, figsize=(COLUMN, 2.5), sharex=True, sharey=True, layout="constrained")
    for column, (name, tests) in enumerate(lighting.items()):
        g = final(d, tests)
        count = g[g["method"] == "RGB"].groupby("speed", observed=False).size()
        for ax, threshold in zip(axes[:, column], ("r5", "r25")):
            for method, (colour, marker) in STYLE.items():
                recall = g[g["method"] == method].groupby("speed", observed=False)[threshold].mean()[count >= 15]
                ax.plot(recall.index.astype(int), recall, color=colour, marker=marker, label=method, clip_on=False)
            ax.set_xticks(np.arange(0.5, len(SPEEDS) - 2), [f"{x / 1000:g}" for x in SPEEDS[1:-1]], fontsize=6.5)
            ax.set(ylim=(20, 101), xlim=(-0.4, 4.4))
        axes[0, column].set_title(name)
    axes[1, 1].set_xlabel("image motion [10³ px/s]")
    axes[0, 0].set_ylabel("recall [%] at\n5 cm, 2°")
    axes[1, 0].set_ylabel("recall [%] at\n25 cm, 10°")
    legend_above(fig, axes[0, 0])
    save(fig, out, "motion")


def against_figure(d: pd.DataFrame, out: Path, name: str, value: pd.Series, edges: list, label: str) -> None:
    """Recall, median position error and median rotation error against one quantity, the five tests together. The ticks
    are the borders of the bins."""
    g = final(d, TESTS)
    bins = pd.cut(value.loc[g.index], [-np.inf, *edges, np.inf], labels=range(len(edges) + 1))
    print(f"{name}: queries per bin {(bins.value_counts(sort=False) // 3).tolist()}")
    fig, axes = plt.subplots(1, 3, figsize=(COLUMN, 1.5), layout="constrained")
    panels = (("r5", "mean", "recall [%]"), ("cm", "median", "position [cm]"), ("deg", "median", "rotation [°]"))
    for ax, (error, statistic, title) in zip(axes, panels):
        table = g.groupby([bins, "method"], observed=True)[error].agg(statistic).unstack()
        for method, (colour, marker) in STYLE.items():
            ax.plot(table.index.astype(int), table[method], color=colour, marker=marker, label=method, clip_on=False)
        ax.set_xticks(np.arange(0.5, len(edges)), edges, fontsize=6.5)
        ax.set(title=title, ylim=(0, 101 if error == "r5" else None), xlim=(-0.3, len(edges) + 0.3))
    axes[1].set_xlabel(label)
    legend_above(fig, axes[0])
    save(fig, out, name)


def sweep_figure(d: pd.DataFrame, out: Path, name: str, label: str, settings: dict) -> None:
    """One E2VID setting on Light and Dark: recall (left) and median inliers (right). * = our final setting."""
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.5), layout="constrained")
    for test, (colour, marker) in {"light": ("#f2a600", "o"), "dark": ("#6a4ce2", "s")}.items():
        g = d[(d["method"] == "E2VID") & (d["test"] == test)].groupby("setting")
        for ax, values in zip(axes, (g["r5"].mean(), g["num_inliers"].median())):
            ax.plot(list(settings), values[list(settings.values())], color=colour, marker=marker, label=TESTS[test],
                    clip_on=False)
    axes[0].set(ylabel="recall at 5 cm, 2° [%]", xlabel=label, ylim=(80, 100))
    axes[1].set(ylabel="median inliers", xlabel=label, ylim=(0, 700))
    legend_above(fig, axes[0])
    save(fig, out, name)


def prior_figure(d: pd.DataFrame, timing: Path, out: Path) -> None:
    """E2VID with NetVLAD retrieval against retrieval from the previous pose: recall, and seconds per query without
    making the E2VID image. Pose prior = SuperPoint + matching and PnP + NetVLAD for the queries that fall back to it."""
    t = pd.read_csv(timing).drop_duplicates(["job", "step"], keep="last").set_index(["job", "step"])["seconds_per_query"]
    g = d[d["test"].isin(list(TESTS)) & (d["setting"] == "main")]
    prior = g[g["method"] == "E2VID+prior"]
    fallback = (prior["chosen_by"] == "netvlad").groupby(prior["test"]).mean()
    recall = g.groupby(["method", "test"])["r5"].mean()
    seconds = {"E2VID": [t[f"{x}_e2vid_main"].sum() for x in TESTS],
               "E2VID+prior": [t[f"{x}_e2vid_main", "superpoint"] + fallback[x] * t[f"{x}_e2vid_main", "netvlad"]
                               + t[f"{x}_e2vid+prior_main", "matching+pnp"] for x in TESTS]}
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 2.5), sharex=True, layout="constrained")
    for k, (method, colour, name) in enumerate((("E2VID", "#f47230", "NetVLAD"), ("E2VID+prior", "#6a4ce2", "pose prior"))):
        x = np.arange(len(TESTS)) + 0.4 * (k - 0.5)
        for ax, values, form in ((axes[0], recall[method][list(TESTS)], "%.0f"), (axes[1], seconds[method], "%.1f")):
            ax.bar_label(ax.bar(x, values, 0.37, color=colour, label=name), fmt=form, fontsize=6.5, padding=1)
    axes[0].set(ylabel="recall [%] at\n5 cm, 2°", ylim=(0, 115), yticks=[0, 50, 100])
    axes[1].set(ylabel="time per\nquery [s]", ylim=(0, 2.1))
    axes[1].set_xticks(range(len(TESTS)), ["HDR" if x == "ziggy_hdr" else TESTS[x] for x in TESTS])
    for ax in axes:
        ax.grid(axis="x", visible=False)
    print("pose prior, seconds per query:", {m: np.round(v, 2).tolist() for m, v in seconds.items()})
    legend_above(fig, axes[0])
    save(fig, out, "pose_prior")


def summary(d: pd.DataFrame) -> pd.DataFrame:
    return d.groupby(["test", "method"]).agg(cm=("cm", "median"), deg=("deg", "median"), r5=("r5", "mean"),
                                             r10=("r10", "mean"), r25=("r25", "mean"), inliers=("num_inliers", "median"))


def main_table(d: pd.DataFrame, out: Path) -> None:
    """LaTeX table of the main results: one row per test and method, best value of each test in bold."""
    s, lines = summary(final(d, TESTS)), []
    for test, name in TESTS.items():
        t = s.loc[test].loc[list(STYLE)]
        count = len(final(d, [test])) // 3
        best = {"cm": t["cm"].round(2).min(), "deg": t["deg"].round(2).min()}
        best |= {r: t[r].round(1).max() for r in RECALLS}
        for k, (method, row) in enumerate(t.iterrows()):
            cells = [f"{row[c]:.{n}f}" for c, n in (("cm", 2), ("deg", 2), ("r5", 1), ("r10", 1), ("r25", 1))]
            cells = [rf"\textbf{{{x}}}" if float(x) == round(best[c], 2) else x for x, c in zip(cells, best)]
            first = name if k == 0 else (f"({count})" if k == 1 else "")
            lines.append(f"{first} & {method} & " + " & ".join(cells) + rf" & {row['inliers']:.0f} \\")
        lines.append(r"\midrule")
    head = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
            r" & & \multicolumn{2}{c}{Median error} & \multicolumn{3}{c}{Recall [\%] at} & \\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}",
            r"Test & Method & [cm] & [$^\circ$] & 5\,cm, 2$^\circ$ & 10, 5 & 25, 10 & Inl. \\", r"\midrule"]
    (out / "table_main.tex").write_text("\n".join(head + lines[:-1] + [r"\bottomrule", r"\end{tabular}"]) + "\n")


def distance_table(d: pd.DataFrame, out: Path) -> None:
    """LaTeX table: recall at 5 cm, 2 deg with the full map (close) and with the closest map frames hidden (far)."""
    tests = ["light", "light_control", "ziggy", "ziggy_control"]
    s = summary(final(d, tests))
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Light} & \multicolumn{2}{c}{Ziggy} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
             r"Method & close & far & close & far \\", r"\midrule"]
    lines += [f"{m} & " + " & ".join(f"{s.loc[(t, m), 'r5']:.1f}" for t in tests) + r" \\" for m in STYLE]
    (out / "table_distance.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")


def event_map_table(d: pd.DataFrame, out: Path) -> None:
    """LaTeX table: the dark queries in the map built from RGB images and in the one built from events."""
    tests = ["dark", "dark_event_map"]
    s = summary(final(d, tests))
    lines = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{5\,cm, 2$^\circ$} & \multicolumn{2}{c}{25\,cm, 10$^\circ$} & "
             r"\multicolumn{2}{c}{Inliers} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
             r"Map from & RGB & events & RGB & events & RGB & events \\", r"\midrule"]
    for method in STYLE:
        cells = [f"{s.loc[(t, method), c]:.{n}f}" for c, n in (("r5", 1), ("r25", 1), ("inliers", 0)) for t in tests]
        lines.append(f"{method} & " + " & ".join(cells) + r" \\")
    (out / "table_event_map.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")


def numbers(d: pd.DataFrame, out: Path) -> None:
    """The other numbers quoted in the text -> numbers.txt."""
    g = final(d, TESTS).copy()
    # Position error along the viewing direction (+ = too close to the scene), for poses within 10 cm and 5 degrees
    view = Rotation.from_quat(g[["gt_qx", "gt_qy", "gt_qz", "gt_qw"]].to_numpy()).as_matrix()[:, 2]
    g["forward_cm"] = 100 * np.sum(view * (g[["x", "y", "z"]].to_numpy() - g[["gt_x", "gt_y", "gt_z"]].to_numpy()), axis=1)
    g["good_map_frame"] = (g["best_chosen_distance_m"] < 0.5) & (g["best_chosen_angle_deg"] < 20)
    windows = d[d["method"].isin(["E2VID", "EI-Nexus"]) & d["test"].isin(["light", "running", "ziggy_hdr"])]
    windows = windows[windows["setting"].isin(["main"] + [f"{p}{w}ms" for p in ("", "duration_") for w in DURATIONS])]
    prior = d[d["method"].isin(["E2VID", "E2VID+prior"]) & (d["setting"] == "main") & d["test"].isin(list(TESTS))]
    sweep = d[(d["method"] == "E2VID") & d["test"].isin(["light", "dark"])]
    tables = {
        "median shift along the viewing direction [cm]": g[g["r10"] > 0].pivot_table(
            index="test", columns="method", values="forward_cm", aggfunc="median"),
        "recall at 5 cm, 2 deg above 1000 px/s, per window": windows[windows["image_motion_px_s"] > 1000].pivot_table(
            index=["method", "setting"], columns="test", values="r5"),
        "Ziggy HDR, recall at 25 cm, 10 deg: is a map frame within 50 cm and 20 deg among the 10?":
            g[g["test"] == "ziggy_hdr"].pivot_table(index="method", columns="good_map_frame", values="r25",
                                                    aggfunc=["size", "mean"]),
        "pose prior: recall at 5 cm, 2 deg and at 25 cm, 10 deg": prior.pivot_table(
            index="test", columns="method", values=["r5", "r25"]),
        "E2VID sweeps: recall at 5 cm, 2 deg": sweep.pivot_table(index="setting", columns="test", values="r5"),
    }
    (out / "numbers.txt").write_text("\n\n".join(f"{k}\n{t.round(1).to_string()}" for k, t in tables.items()) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=RUN / "all_queries.csv")
    parser.add_argument("--out", type=Path, default=RUN / "report")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = load(args.csv)
    main_table(d, args.out)
    distance_table(d, args.out)
    event_map_table(d, args.out)
    numbers(d, args.out)
    # 4.3 Robustness
    light_figure(d, args.out)
    motion_figure(d, args.out)
    window_figure(d, args.out)
    against_figure(d, args.out, "linear_speed", d["linear_speed_m_s"], [0.5, 1, 1.5], "linear speed [m/s]")
    against_figure(d, args.out, "angular_speed", d["angular_speed_deg_s"], [30, 60, 120], "angular speed [°/s]")
    against_figure(d, args.out, "map_distance", 100 * d["map_distance_m"], [2, 10, 30],
                   "distance to the nearest map frame [cm]")
    against_figure(d, args.out, "brightness", d["brightness"], [18, 40, 60], "mean brightness of the RGB frame [0–255]")
    sweep_figure(d, args.out, "sweep_events", "events per window",
                 {"30k": "events_30000", "60k": "events_60000", "108k*": "main", "200k": "events_200000"})
    sweep_figure(d, args.out, "sweep_sigma", "bilateral filter σ",
                 {"0": "bilateral_0", "0.5": "bilateral_0.5", "1*": "main", "2": "bilateral_2"})
    # 4.5 Extra work
    prior_figure(d, args.csv.parent / "timing.csv", args.out)
    # 4.4 Failure analysis
    timeline_figure(d, args.out)
    for test in TESTS:
        time_figure(d, args.out, test)
    print(f"figures and tables -> {args.out}")


if __name__ == "__main__":
    main()
