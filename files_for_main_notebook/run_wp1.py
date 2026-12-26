"""Run work package 1 with the settings of src/vamr/wp1/wp1_configs.yaml and show the 3D map.

Used by main_notebook.ipynb, with this folder in sys.path:

    from run_wp1 import run_wp1
    run_wp1()

run_wp1() runs in the notebook. It starts this file as a separate process, which runs all the steps of
src/vamr/wp1/WP1_notebook.ipynb with run_steps() and reports to the notebook with one JSON message per line. Everything
that the steps print goes to run_wp1.log in the map folder.
"""
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOG_NAME = "run_wp1.log"
LOG_LINES = 30
MESSAGE = "@run_wp1 "


def import_own_vamr() -> None:
    """Import vamr from the src/ folder of this repo, also if another copy of the repo is the one installed.

    src/ does not stay in sys.path, because it can also contain the clone of hloc.
    """
    source = str(REPO / "src")
    sys.path.insert(0, source)
    import vamr
    sys.path.remove(source)


def check_inputs(cfg: dict) -> None:
    """Stop if an input of the settings is missing. Called before anything is deleted."""
    from vamr.eds_io import DATA_ROOT, DEFAULT_CALIB

    others = cfg["baseline"]["other_sequences"]
    if others and cfg["map"]["camera"] != "cam0":
        raise ValueError("other_sequences localizes RGB frames: only for maps built from RGB frames "
                         "(e2vid_map.enabled: no)")
    images = REPO / cfg["map"]["images_dir"]
    folders = [(images, cfg["map"]["sequence"])]
    folders += [(DATA_ROOT / other["sequence"], other["sequence"]) for other in others]
    for folder, sequence in folders:
        if not any((folder / "images").glob("frame_*.png")):
            raise FileNotFoundError(f"no images in {folder / 'images'}: check the sequence names in wp1_configs.yaml, "
                                    f"or download the sequence. Nothing was changed.")
        for path in (folder / "images_timestamps.txt", DATA_ROOT / sequence / "stamped_groundtruth.txt",
                     DEFAULT_CALIB):
            if not path.is_file():
                raise FileNotFoundError(f"{path} is missing. Nothing was changed.")


def map_figure(sfm_dir: Path, html_path: Path):
    """The interactive 3D map of WP1_notebook.ipynb, also saved as an html file."""
    import pycolmap
    from hloc.utils import viz_3d

    model = pycolmap.Reconstruction(str(sfm_dir))
    fig = viz_3d.init_figure()
    viz_3d.plot_reconstruction(fig, model, color="rgba(255,0,0,0.5)", name="map", points_rgb=True)
    fig.update_traces(marker=dict(size=2), selector=dict(mode="markers"))
    html_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(html_path)
    return fig


def run_steps(send) -> None:
    """All the steps of WP1_notebook.ipynb, in the same order. send(key, value) reports to the notebook."""
    send("step", "Reading the settings")
    import_own_vamr()
    from vamr.wp1.config import prepare_map_dirs, read_config

    cfg = read_config()
    check_inputs(cfg)
    wp1, baseline_dir = prepare_map_dirs(cfg)
    log_path = wp1 / LOG_NAME
    with open(log_path, "w", encoding="utf-8") as log:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    send("log", str(log_path))

    sequence, camera = cfg["map"]["sequence"], cfg["map"]["camera"]
    images = REPO / cfg["map"]["images_dir"]
    print(f"map {cfg['map']['name']} of {sequence} ({camera}, images from {images}) -> {wp1} | "
          f"baseline -> {baseline_dir} | device {cfg['map']['device']}")

    send("step", "Undistortion")
    from vamr.wp1.undistortion import undistort_dataset
    undistort_dataset(src_dir=images / "images", dst_dir=wp1, alpha=cfg["undistortion"]["alpha"], camera=camera)

    send("step", "Frame selection")
    from vamr.wp1.select_frames import select_frames
    selection = cfg["frame_selection"]
    total, clean, in_map, queries = select_frames(
        src_dir=wp1 / "undistorted",
        out_dir=wp1,
        frae_time_path=images.name,
        data_root=images.parent,
        blur_threshold=selection["blur_threshold"],
        blur_window=selection["blur_window"],
        baseline_threshold=selection["baseline_threshold_deg"],
        baseline_match_threshold=selection["baseline_match_threshold"],
        baseline_search_limit=selection["baseline_search_limit"],
        device=cfg["map"]["device"],
    )
    print(f"Total frames: {total}\nAfter cleaning: {clean}\nMap frames: {in_map}\nQuery frames: {queries}")

    send("step", "Features")
    from vamr.wp1.extract_features import extract_features_local_global
    local_feats, global_feats = extract_features_local_global(images_dir=wp1 / "images", out_dir=wp1)

    send("step", "Pairs and matches")
    from vamr.wp1.match_features import make_sfm_pairs, match_pairs
    pairs = make_sfm_pairs(method=cfg["pairs"]["method"], global_feats=global_feats, out_dir=wp1,
                           top_k=cfg["pairs"]["top_k"], window=cfg["pairs"]["window"])
    matches = match_pairs(pairs_path=pairs, local_feats=local_feats, out_dir=wp1)

    send("step", "3D map")
    from vamr.wp1.build_sfm import build_sfm, write_map_report
    sfm = cfg["sfm"]
    model = build_sfm(
        sfm_dir=wp1 / "sfm",
        img_dir=wp1 / "images",
        pairs=pairs,
        local_feats=local_feats,
        matches=matches,
        intr_txt=wp1 / "map_camera.txt",
        mapper={**sfm["mapper"], "random_seed": sfm["random_seed"]},
        mapper_options={"min_num_matches": sfm["min_num_matches"], "random_seed": sfm["random_seed"]},
    )
    print(write_map_report(model, local_feats=local_feats, report_path=wp1 / "map_report.txt"))
    figure = map_figure(wp1 / "sfm", wp1 / "figures" / "map_3d.html")

    send("step", "Alignment")
    from vamr.wp1.alignment import align_map
    alignment = cfg["alignment"]
    align_map(
        sfm_dir=wp1 / "sfm",
        out_dir=wp1 / "sfm_aligned",
        frames_csv=wp1 / "map_frames.csv",
        report_path=wp1 / "alignment.txt",
        seq=sequence,
        rot_weight=alignment["rot_weight"],
        outlier_factor=alignment["outlier_factor"],
        min_outlier_error=alignment["min_outlier_error_m"],
        camera=camera,
    )

    send("step", "Baseline")
    from vamr.wp1.baseline import run_baseline, run_baseline_sequence
    baseline = cfg["baseline"]
    run_baseline(
        images_dir=wp1 / "images",
        map_dir=wp1,
        sfm_dir=wp1 / "sfm_aligned",
        out_dir=baseline_dir,
        num_matched=baseline["num_matched"],
        seq=sequence,
        camera=camera,
        relocalize=baseline["relocalize"],
    )
    for other in baseline["other_sequences"]:
        send("step", f"Baseline of {other['sequence']}")
        run_baseline_sequence(
            seq=other["sequence"],
            out_dir=baseline_dir / other["sequence"],
            map_dir=wp1,
            sfm_dir=wp1 / "sfm_aligned",
            stride=other.get("stride", 10),
            offset=other.get("offset", 5),
            t_start=other.get("t_start", 0.0),
            t_end=other.get("t_end"),
            num_matched=baseline["num_matched"],
        )

    send("figure", figure.to_json())


def main() -> int:
    """The separate process. Its messages keep the original output, also after the steps are sent to the log."""
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as channel:
        def send(key: str, value: str) -> None:
            channel.write(MESSAGE + json.dumps({key: value}) + "\n")
            channel.flush()

        try:
            run_steps(send)
        except Exception as error:
            traceback.print_exc()
            send("error", f"{type(error).__name__}: {error}")
            return 1
    return 0


def last_lines(text: str) -> str:
    """The last lines of a log. Progress bars rewrite their line, so only their last state counts."""
    lines = [line.rstrip().rsplit("\r", 1)[-1] for line in text.split("\n")]
    return "\n".join([line for line in lines if line.strip()][-LOG_LINES:])


def run_wp1() -> None:
    """Run WP1 in a separate process, showing only the current step, then show only the interactive 3D map.

    If a step fails, print the last lines of the log and raise RuntimeError.
    """
    import plotly.io
    from IPython.display import clear_output

    env = dict(os.environ, MPLBACKEND="Agg")
    command = [sys.executable, "-X", "utf8", "-u", str(Path(__file__).resolve())]
    state, other_output = {}, []
    process = subprocess.Popen(command, cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    try:
        for line in process.stdout:
            if not line.startswith(MESSAGE):
                other_output.append(line)
                continue
            message = json.loads(line[len(MESSAGE):])
            state.update(message)
            if "step" in message:
                clear_output(wait=True)
                print(f"Work package 1: {message['step']}...", flush=True)
        process.wait()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()

    clear_output(wait=True)
    if process.returncode != 0 or "figure" not in state:
        reason = state.get("error", f"the process stopped with exit code {process.returncode}")
        if "log" in state:
            log = Path(state["log"])
            print(last_lines(log.read_text(encoding="utf-8", errors="replace")))
            reason += f"\nFull log: {log}"
        elif "error" not in state:
            print(last_lines("".join(other_output)))
        raise RuntimeError(f'Work package 1 stopped at the step "{state.get("step", "start")}". {reason}')
    plotly.io.from_json(state["figure"]).show()


if __name__ == "__main__":
    sys.exit(main())
