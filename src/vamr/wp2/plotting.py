"""
Plots of WP2 experiment results (Person 3).

    from vamr.wp2.plotting import plot_sweep
    plot_sweep(sweep_dir)        # sweep_dir = outputs/wp2/sweeps/<sweep name>/

New kinds of plots (e.g. errors over time of one run) can be added here as further functions.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Readable x-axis labels (with units) for parameters that are likely to be swept; others show "section.key"
PARAMETER_LABELS = {
    "windowing.window_size": "events per window",
    "windowing.window_duration": "window duration [s]",
    "windowing.stride": "stride [events or s]",
    "windowing.mode": "window mode",
    "warmup.num_windows": "warm-up windows",
    "warmup.pre_roll": "pre-roll [s]",
    "reconstruction.mode": "reconstruction mode",
    "queries.interval": "query interval [s]",
    "enhancement.method": "image enhancement",
    "enhancement.clahe_clip_limit": "CLAHE clip limit",
}

RECALL_LABELS = {  # legend text for the recall columns of sweep_results.csv
    "recall_5cm_2deg": "error < 5 cm and < 2°",
    "recall_10cm_5deg": "error < 10 cm and < 5°",
    "recall_25cm_10deg": "error < 25 cm and < 10°",
}


def plot_sweep(sweep_dir: str | Path) -> plt.Figure:
    """
    Localization performance against the swept parameter, from <sweep_dir>/sweep_results.csv, as line plots:
    median position error, median rotation error, recall at the three thresholds, and runtime.
    Numeric values (e.g. window sizes) are placed at their value on the x axis; other values (e.g. none / clahe,
    null) are placed evenly in sweep order and labelled with their name. Failed values are left out.
    The figure is saved as <sweep_dir>/plots/sweep_performance.png and returned.
    """
    sweep_dir = Path(sweep_dir)
    results = pd.read_csv(sweep_dir / "sweep_results.csv")
    results = results[results["status"] == "ok"]
    if results.empty:
        raise ValueError(f"no successful values in {sweep_dir / 'sweep_results.csv'}")

    parameter = results["parameter"].iloc[0]
    numeric_values = pd.to_numeric(results["value"], errors="coerce")
    is_numeric = numeric_values.notna().all()                # all values are numbers -> real x axis
    if is_numeric:
        results = results.assign(x=numeric_values).sort_values("x")
    else:                                                    # words / null: evenly spaced, in sweep order
        results = results.assign(x=range(len(results)), x_label=results["value"].fillna("null").astype(str))

    recall_columns = [c for c in results.columns if c.startswith("recall_")]
    panels = [
        ("median position error [cm]", {"median_pos_err_cm": None}),
        ("median rotation error [°]", {"median_rot_err_deg": None}),
        ("recall [share of all queries]", {c: RECALL_LABELS.get(c, c) for c in recall_columns}),
        ("runtime of the run [s]", {"runtime_s": None}),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (y_label, lines) in zip(axes.ravel(), panels):
        for column, legend in lines.items():
            ax.plot(results["x"], results[column], "o-", label=legend)
        if not is_numeric:
            ax.set_xticks(results["x"], results["x_label"])
        ax.set_xlabel(PARAMETER_LABELS.get(parameter, parameter))
        ax.set_ylabel(y_label)
        ax.grid(alpha=0.3)
        if len(lines) > 1:
            ax.legend()
    axes[1, 0].set_ylim(0, 1)                                 # recall is a share between 0 and 1

    fig.suptitle(f"Localization performance vs {PARAMETER_LABELS.get(parameter, parameter)} (sweep '{sweep_dir.name}')")
    fig.tight_layout()

    (sweep_dir / "plots").mkdir(exist_ok=True)
    fig.savefig(sweep_dir / "plots" / "sweep_performance.png", dpi=150)
    return fig
