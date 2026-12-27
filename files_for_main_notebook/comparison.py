"""Compare the localization of the RGB frames, of the E2VID images (WP2) and of EI-Nexus (WP3) in one graph.

Used by main_notebook.ipynb, with this folder in sys.path:

    from comparison import show_comparison
    show_comparison(RGB_FRAMES)

show_comparison() runs in the notebook and starts this file as a separate process. The WP2 run and the WP3 results are
the ones of src/vamr/wp3/wp3_configs.yaml, the RGB frames the ones of section 6. Every method is scored with
evaluate_results_file() of src/vamr/evaluation.py, like in src/vamr/wp3/compare.py. The graph is saved in
outputs/comparison/<map>/<wp2 run>/, and the errors of every query in its evaluation/ folder.
"""
import json
import sys
from pathlib import Path

from run_rgb import TIMES_NAME, find_map, is_done, read_choices, results_folder, results_path
from run_wp2 import import_own_vamr
from run_wp3 import check_files, missing_input, read_setup, report_steps, run_in_process, start_log
from run_wp3 import is_done as is_wp3_done

REPO = Path(__file__).resolve().parents[1]
LOG_NAME = "comparison.log"
GRAPH_NAME = "errors_over_time"
RGB_STYLE = ("#000000", "o")
E2VID_STYLE = ("#E69F00", "s")
WP3_COLORS = ("#0072B2", "#CC79A7", "#009E73", "#56B4E9", "#882255")
WP3_MARKERS = ("^", "D", "v", "P", "X", "*")


def check_same_queries(choices: dict, info: dict) -> None:
    """Stop if the RGB frames are not of the sequence and map of the WP2 run (the same as WP3, see read_setup)."""
    for key, name in (("sequence", info["sequence"]), ("map", info["map3"].name)):
        if choices[key] != name:
            raise ValueError(f"the {key} of the RGB frames is {choices[key]}, but the {key} of the WP2 run "
                             f"{info['wp2_run']} and of its WP3 results is {name}: write {key}: {name} in RGB_FRAMES "
                             f"and run section 6 (RGB relocalization) again, or change compare.wp2_run and paths.map "
                             f"in wp3_configs.yaml.")


def check_event_results(cfg: dict, info: dict) -> None:
    """Stop if the ground truth or the results of WP2 or WP3 are missing, or if the WP3 results were made with another
    map, WP2 run or settings."""
    from vamr.eds_io import DATA_ROOT, DEFAULT_CALIB

    check_files((DATA_ROOT / info["sequence"] / "stamped_groundtruth.txt", DEFAULT_CALIB), "2 (Data)")
    if info["wp2_results"] is None:
        raise missing_input(f"the WP2 run {info['wp2_run']} has no localization results.", "4 (Work package 2)")
    for window in info["windows_ms"]:
        if not is_wp3_done(cfg, info, window):
            raise missing_input(f"the WP3 results of the {window} ms window are missing or not complete, or they were "
                                f"made with another map, WP2 run or settings.", "5 (Work package 3)")


def check_results(cfg: dict, choices: dict, info: dict, the_map) -> None:
    """Stop if the results of a method are missing, or were made with another map or other settings."""
    check_event_results(cfg, info)
    if not is_done(choices, the_map):
        raise missing_input("the RGB frames chosen in RGB_FRAMES are not localized yet.", "6 (RGB relocalization)",
                            "RGB_FRAMES")


def score_methods(choices: dict, info: dict, the_map, folder: Path) -> list[dict]:
    """The errors of every method: name with the localized queries, colour, marker and table with one row per query.

    The ground truth of the RGB frames is always the one of their camera (cam0), also in a map built from events.
    """
    from vamr.evaluation import evaluate_results_file, load_query_times
    from vamr.wp3.compare import MIN_INLIERS

    rgb_times = load_query_times(results_folder(choices) / TIMES_NAME)
    event_times = load_query_times(info["query_times"])
    methods = [("RGB frames", "rgb", results_path(choices, the_map), rgb_times, "cam0", RGB_STYLE),
               ("E2VID", "e2vid", info["wp2_results"], event_times, info["cam2"], E2VID_STYLE)]
    for i, window in enumerate(info["windows_ms"]):
        name = "EI-Nexus" if len(info["windows_ms"]) == 1 else f"EI-Nexus {window} ms"
        style = (WP3_COLORS[i % len(WP3_COLORS)], WP3_MARKERS[i % len(WP3_MARKERS)])
        methods.append((name, f"einexus_{window}ms", info["wp3_dir"] / f"results_{window}ms.txt", event_times,
                        info["cam3"], style))

    scores = []
    for name, tag, results, times, camera, (color, marker) in methods:
        table, summary, text = evaluate_results_file(results, times, folder / "evaluation" / tag, seq=info["sequence"],
                                                     camera=camera, min_inliers=MIN_INLIERS, title=name)
        print(text)
        scores.append({"label": f"{name} ({summary['num_success']}/{summary['num_queries']})", "color": color,
                       "marker": marker, "table": table})
    return scores


def comparison_graph(scores: list[dict], sequence: str, folder: Path) -> str:
    """Position and rotation error of every method over time, saved as png and pdf. Returns the path of the png."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    from vamr.eds_io import load_groundtruth

    t0 = load_groundtruth(sequence)["t"][0]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, layout="constrained")
    panels = ((axes[0], "pos_err_m", 100, 5, "Position error [cm]"),
              (axes[1], "rot_err_deg", 1, 2, "Rotation error [deg]"))
    for ax, column, scale, limit, label in panels:
        for score in scores:
            table = score["table"]
            errors = scale * table[column].where(table["success"].astype(bool))
            ax.plot(table["t"] - t0, errors, color=score["color"], marker=score["marker"], ms=4, lw=1.4,
                    label=score["label"])
        ax.axhline(limit, color="0.35", ls="--", lw=1.2)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xlabel("Time after the first ground-truth time [s]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=min(len(labels), 4), frameon=False, markerscale=1.8)

    path = folder / f"{GRAPH_NAME}.png"
    fig.savefig(path, dpi=130)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return str(path)


def run_steps(send) -> None:
    """Score the three methods and draw the graph. send(key, value) reports to the notebook."""
    send("step", "Reading the results")
    choices = json.loads(sys.argv[1])
    import_own_vamr()
    cfg, info = read_setup()
    check_same_queries(choices, info)
    the_map = find_map(choices)
    check_results(cfg, choices, info, the_map)

    folder = REPO / "outputs" / "comparison" / the_map.name / info["wp2_run"]
    start_log(folder / LOG_NAME, send)
    send("step", "Evaluation")
    scores = score_methods(choices, info, the_map, folder)
    send("step", "Graph")
    send("result", comparison_graph(scores, info["sequence"], folder))


def show_comparison(text: str | None) -> None:
    """Compare the methods in a separate process, showing only the current step, then show only the graph.

    text: the YAML text RGB_FRAMES of section 6, None if its cell was not run.
    """
    from IPython.display import Image, display

    if text is None:
        raise ValueError("RGB_FRAMES is not defined: run the cell of section 6 (RGB relocalization) of "
                         "main_notebook.ipynb first.")
    display(Image(filename=run_in_process(__file__, "Comparison", json.dumps(read_choices(text)))))


if __name__ == "__main__":
    sys.exit(report_steps(run_steps))
