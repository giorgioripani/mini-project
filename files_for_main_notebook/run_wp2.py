"""Run work package 2 with the settings of src/vamr/wp2/wp2_configs.yaml and show an E2VID image next to a real frame.

Used by main_notebook.ipynb, with this folder in sys.path:

    from run_wp2 import run_wp2
    run_wp2()

run_wp2() runs in the notebook. It starts this file as a separate process, which runs the steps of
WP2 with run_steps() (E2VID query images, features, localization and evaluation) and reports
to the notebook with one JSON message per line. Everything that the steps print goes to run_wp2.log in the run folder
(in the sweep folder for a sweep). The log is copied there at the end, because the run folder must be empty at the
start.

At the end of a run, map_checksum.yaml in the run folder records the checksum of the map used for the localization, so
that run_wp3.py and comparison.py stop if the map has changed since then.

If run.overwrite is false and the run is already there, nothing is computed: the figure is shown again, with one line
that says that the run was reused. The run must be complete, and from the same sequence and map.
"""
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from contextlib import contextmanager
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
LOG_NAME = "run_wp2.log"
MAP_RECORD_NAME = "map_checksum.yaml"
FIGURE_NAME = "figures/e2vid_vs_real.png"
RUN_FILES = ("config_used.yaml", "query_times.csv", "queries_with_intrinsics.txt", "feats-superpoint-n4096-r1024.h5",
             "global-feats-netvlad.h5")
NOT_COMPARED = ("run.name", "run.overwrite", "run.sequence", "run.device", "paths.map", "paths.output_root",
                "paths.sweep_root", "loading", "validation", "localization", "sweep")
LOG_LINES = 30
MESSAGE = "@run_wp2 "


def import_own_vamr() -> None:
    """Import vamr from the src/ folder of this repo, also if another copy of the repo is the one installed.

    src/ does not stay in sys.path, because it can also contain the clone of hloc. Only if another copy is installed,
    src/ goes to PYTHONPATH, so that scripts/localize_e2vid.py, which is a new process, also uses this repo.
    """
    source = str(REPO / "src")
    installed = importlib.util.find_spec("vamr")
    if installed is None or not installed.origin or Path(installed.origin).resolve().parents[1] != REPO / "src":
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [source, os.environ.get("PYTHONPATH")]))
    sys.path.insert(0, source)
    import vamr
    sys.path.remove(source)


def missing_input(problem: str, section: str) -> FileNotFoundError:
    """The error for a missing input, with the section of main_notebook.ipynb that makes it."""
    return FileNotFoundError(f"{problem}\nRun section {section} of main_notebook.ipynb, or check the names in "
                             f"wp2_configs.yaml. Nothing was changed.")


def files_checksum(files) -> str:
    """One checksum of the names and contents of several files. A missing file is left out."""
    checksum = hashlib.sha256()
    for path in files:
        if path.is_file():
            checksum.update(path.name.encode())
            checksum.update(hashlib.sha256(path.read_bytes()).digest())
    return checksum.hexdigest()


def map_checksum(the_map) -> str:
    """A checksum of the files of a WP1 map that the localization reads. It changes if the map is rebuilt."""
    return files_checksum([*sorted(the_map.sfm_aligned.glob("*.bin")), the_map.map_camera, the_map.map_frames,
                           the_map.local_feats, the_map.global_feats])


def read_record(path: Path) -> dict:
    """The content of a YAML record, or {} if it is missing or not readable."""
    try:
        record = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return {}
    return record if isinstance(record, dict) else {}


def write_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(record, sort_keys=False), encoding="utf-8")


def flat_settings(settings: dict, prefix: str = "") -> dict:
    """{"section.key": value} of nested settings."""
    flat = {}
    for key, value in settings.items():
        name = f"{prefix}{key}"
        flat.update(flat_settings(value, f"{name}.") if isinstance(value, dict) else {name: value})
    return flat


def different_settings(settings: dict, used: dict, ignored: tuple) -> list[str] | None:
    """The names of the settings that are not the ones in the record used, or None if it has none of them.

    ignored: names of settings, or of whole sections, that are not compared.
    """
    used = flat_settings(used)
    wanted = {name: value for name, value in flat_settings(settings).items()
              if not any(name == skip or name.startswith(f"{skip}.") for skip in ignored)}
    if not any(name in used for name in wanted):
        return None
    return [name if name in used else f"{name} (not recorded)" for name, value in wanted.items()
            if name not in used or used[name] != value]


@contextmanager
def map_needed():
    """Inside this block, a missing map stops with an error that says how to build it."""
    try:
        yield
    except FileNotFoundError as error:
        raise missing_input(str(error), "3 (Work package 1)") from error


def configs_of_runs(cfg: dict) -> list[dict]:
    """The settings of every run: one for each value of the sweep, or only cfg without a sweep."""
    from vamr.wp2.load_e2vid import resolve_automatic_values
    from vamr.wp2.sweep import set_parameter

    parameter, values = cfg["sweep"]["parameter"], cfg["sweep"]["values"]
    if parameter is None:
        return [cfg]
    if not values:
        raise ValueError("sweep.values is empty in wp2_configs.yaml. Nothing was changed.")
    configs = []
    for value in values:
        run_cfg = copy.deepcopy(cfg)
        set_parameter(run_cfg, parameter, value)
        with map_needed():
            configs.append(resolve_automatic_values(run_cfg))
    return configs


def check_data(cfg: dict) -> None:
    """Stop if a file of the sequence is missing."""
    from vamr.eds_io import DATA_ROOT, DEFAULT_CALIB

    folder = DATA_ROOT / cfg["run"]["sequence"]
    for path in (folder / "events.h5", folder / "images_timestamps.txt", folder / "stamped_groundtruth.txt",
                 DEFAULT_CALIB, REPO / cfg["paths"]["calib"]):
        if not path.is_file():
            raise missing_input(f"{path} is missing.", "2 (Data)")
    if not any((folder / "images").glob("frame_*.png")):
        raise missing_input(f"no images in {folder / 'images'}.", "2 (Data)")


def check_inputs(cfg: dict) -> None:
    """Stop if an input of one run is missing. Called before anything is deleted."""
    from vamr.maps import LOCALIZATION_FILES, check_rectified_queries, resolve_map
    from vamr.wp2.event_windows import resolve_span

    check_data(cfg)
    with map_needed():
        near_frames = cfg["queries"]["mode"] == "near_frames"
        resolve_map(cfg["paths"]["map"], need=("map_camera", "map_frames") if near_frames else ("map_camera",))
        the_map = resolve_map(cfg["localization"]["map"] or cfg["paths"]["map"], need=LOCALIZATION_FILES)
    check_rectified_queries(cfg["run"]["name"], cfg, the_map)

    weights = REPO / cfg["paths"]["e2vid_weights"]
    if not weights.is_file():
        raise missing_input(f"the E2VID weights {weights} are missing.", "1 (Installation)")
    resolve_span(cfg)


def comparison_figure(run_dir: Path, title: str | None = None) -> str:
    """The saved query closest in time to a real frame of the sequence, next to that frame. Returns the path of the png.

    Only for the figure, both images are warped into the undistorted camera of the map (paths.map):
    cam0 for an RGB map, cam1 for an E2VID map. The few mm between the two cameras are ignored.
    """
    import cv2
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from vamr.eds_io import DATA_ROOT, frame_name, load_calib, load_frame_times
    from vamr.maps import is_rectified, read_run_config, resolve_map
    from vamr.wp2.rectify import load_map_camera

    used = read_run_config(run_dir)
    sequence = used["run"]["sequence"]
    queries = pd.read_csv(run_dir / "query_times.csv")
    differences = np.abs(queries["t_end"].to_numpy()[:, None] - load_frame_times(sequence)[None, :])
    query, frame = np.unravel_index(differences.argmin(), differences.shape)

    the_map = resolve_map(used["paths"]["map"])
    K_map, width, height = load_map_camera(the_map.map_camera)
    calib = load_calib(REPO / used["paths"]["calib"])
    R_cam1_cam0 = calib["T_cam1_cam0"][:3, :3]
    rotations = {"cam0": R_cam1_cam0, "cam1": np.eye(3)} if the_map.e2vid else {"cam0": np.eye(3), "cam1": R_cam1_cam0.T}

    def in_map_camera(path: Path, camera: str | None):
        """The image, undistorted and rotated into the map camera (camera None = it is already there)."""
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise OSError(f"cannot read {path}")
        if camera is None:
            return image
        warp_x, warp_y = cv2.initUndistortRectifyMap(calib[camera].K, calib[camera].D, rotations[camera], K_map,
                                                     (width, height), cv2.CV_32FC1)
        return cv2.remap(image, warp_x, warp_y, cv2.INTER_LINEAR)

    e2vid = in_map_camera(run_dir / "images" / queries["name"][query], None if is_rectified(used) else "cam1")
    real = in_map_camera(DATA_ROOT / sequence / "images" / frame_name(frame), "cam0")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6 if title else 5.2), layout="constrained")
    for ax, image, name in ((axes[0], e2vid, "E2VID image"),
                            (axes[1], real, f"Real frame (time difference {differences[query, frame] * 1e3:.2f} ms)")):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(name)
        ax.axis("off")
    if title:
        fig.suptitle(title)
    path = run_dir / FIGURE_NAME
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def missing_files(run_dir: Path, results: Path | None) -> list[str]:
    """The files of a complete run that are not in the run folder. results: its localization results, if it has any."""
    import pandas as pd

    missing = [name for name in RUN_FILES if not (run_dir / name).is_file()]
    if "query_times.csv" not in missing:
        names = list(pd.read_csv(run_dir / "query_times.csv")["name"])
        lost = [name for name in names if not (run_dir / "images" / name).is_file()]
        if lost or not names:
            missing.append(f"{len(lost)} of the {len(names)} E2VID images")
    if results is None or not Path(f"{results}_logs.pkl").is_file():
        missing.append("the localization results")
    elif results.name == "results.txt" and (run_dir / "localization_used.yaml").is_file():
        missing.append("results_ours.txt")
    return missing


def check_existing_run(cfg: dict, run_dir: Path) -> list[str]:
    """The lines to show for a run that is reused. Stops if it is another run, if it is not complete, or if its map has
    changed."""
    from vamr.maps import LOCALIZATION_FILES, localization_map_name, read_run_config, resolve_map, run_map_name
    from vamr.wp3.compare import WP2_RESULT_NAMES

    again = "Set run.overwrite: true in wp2_configs.yaml to run it again, or change run.name. Nothing was changed."
    used = read_run_config(run_dir)
    results = next((run_dir / name for name in WP2_RESULT_NAMES if (run_dir / name).is_file()), None)
    if used:
        sequence = used["run"]["sequence"]
        maps = [(run_map_name(used), cfg["paths"]["map"])]
        if results is not None:
            maps.append((localization_map_name(run_dir, results.parent), cfg["localization"]["map"] or maps[0][1]))
        if sequence != cfg["run"]["sequence"]:
            raise ValueError(f"the run in {run_dir} is from the sequence {sequence}, but wp2_configs.yaml asks for "
                             f"{cfg['run']['sequence']}. {again}")
        for used_map, wanted_map in maps:
            if used_map != wanted_map:
                raise ValueError(f"the run in {run_dir} used the map {used_map}, but wp2_configs.yaml asks for "
                                 f"{wanted_map}. {again}")
    missing = missing_files(run_dir, results)
    if missing:
        raise ValueError(f"the run in {run_dir} is not complete, this is missing: {', '.join(missing)}. {again}")

    record = run_dir / MAP_RECORD_NAME
    with map_needed():
        the_map = resolve_map(localization_map_name(run_dir, results.parent), need=LOCALIZATION_FILES)
    if record.is_file() and read_record(record).get("map_sha256") != map_checksum(the_map):
        raise ValueError(f"the map {the_map.name} has changed since the run in {run_dir} was localized in it. {again}")

    lines = [f"The run {run_dir.name} already exists, so it was reused. To run it again, set run.overwrite: true in "
             f"wp2_configs.yaml."]
    different = different_settings(cfg, used, NOT_COMPARED)
    if different is None:
        lines.append("This run did not record its settings, so they cannot be compared with wp2_configs.yaml.")
    elif different:
        lines.append(f"These settings of wp2_configs.yaml are different from the ones of this run: "
                     f"{', '.join(different)}.")
    return lines


def reuse_run(cfg: dict, run_dir: Path, send) -> None:
    """Show a run that is already there, without computing anything. The figure is made only if it is missing."""
    send("lines", check_existing_run(cfg, run_dir))
    figure = run_dir / FIGURE_NAME
    if not figure.is_file():
        send("step", "Figure")
        check_data(cfg)
        comparison_figure(run_dir)
    send("figures", [str(figure)])


def run_single(cfg: dict, send) -> list[str]:
    """One run in <paths.output_root>/<run.name>/, with the checksum of its map. Returns its figure."""
    from vamr.maps import resolve_map
    from vamr.wp2 import sweep
    from vamr.wp2.make_queries import prepare_run_dir

    run_dir = prepare_run_dir(cfg)
    send("folder", str(run_dir))
    send("step", "E2VID images")
    sweep.run(cfg)
    send("step", "Features")
    sweep.extract_e2vid_features(run_dir)
    send("step", "Localization")
    the_map = resolve_map(cfg["localization"]["map"] or cfg["paths"]["map"])
    record = {"map": the_map.name, "map_sha256": map_checksum(the_map)}
    sweep.localize_and_evaluate(run_dir, cfg["localization"]["map"])
    write_record(run_dir / MAP_RECORD_NAME, record)
    send("step", "Figure")
    return [comparison_figure(run_dir)]


def run_all_values(cfg: dict, send) -> list[str]:
    """The sweep of vamr.wp2.sweep, which skips the values that are already done. Returns one figure for each value."""
    from vamr.wp2 import sweep

    folder = sweep.sweep_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    send("folder", str(folder))
    sweep_step = sweep.sweep_step

    def reported_step(configs: dict, run_dir: Path) -> Path:
        send("step", f"Sweep, {run_dir.name}")
        return sweep_step(configs, run_dir)

    sweep.sweep_step = reported_step
    results = sweep.run_sweep(cfg)
    failed = results[results["status"] != "ok"]
    if len(failed):
        raise RuntimeError("; ".join(f"{row.run} {row.status}" for row in failed.itertuples()))

    send("step", "Figures")
    return [comparison_figure(folder / name, f"{cfg['sweep']['parameter']} = {value}")
            for name, value in zip(results["run"], cfg["sweep"]["values"])]


def run_steps(send) -> None:
    """All the steps of WP2, with the existing functions. send(key, value) reports to the notebook."""
    send("step", "Reading the settings")
    e2vid = REPO / "third_party" / "rpg_e2vid"
    if not (e2vid / "image_reconstructor.py").is_file():
        raise missing_input(f"the E2VID code is missing in {e2vid}.", "1 (Installation)")
    import_own_vamr()
    from vamr.wp2.load_e2vid import read_config

    with map_needed():
        cfg = read_config()
    if cfg["sweep"]["parameter"] is None and cfg["run"]["name"] and not cfg["run"]["overwrite"]:
        run_dir = REPO / cfg["paths"]["output_root"] / cfg["run"]["name"]
        if run_dir.is_dir() and any(run_dir.iterdir()):
            reuse_run(cfg, run_dir, send)
            return
    for run_cfg in configs_of_runs(cfg):
        check_inputs(run_cfg)

    figures = run_single(cfg, send) if cfg["sweep"]["parameter"] is None else run_all_values(cfg, send)
    send("figures", figures)


def main() -> int:
    """The separate process. Its messages keep the original output, everything else goes to the log (stderr)."""
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as channel:
        os.dup2(2, 1)

        def send(key: str, value) -> None:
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


def stop(process: subprocess.Popen) -> None:
    """Stop the separate process and the processes that it started, if it is still running."""
    import psutil

    if process.poll() is None:
        started = psutil.Process(process.pid).children(recursive=True)
        process.kill()
        process.wait()
        for child in started:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(started, timeout=10)
    process.stdout.close()


def run_wp2() -> None:
    """Run WP2 in a separate process, showing only the current step, then show only the E2VID image and the real frame.

    If the run was reused, one or two lines above say so. With a sweep, show one figure for each value.
    If a step fails, print the last lines of the log and raise RuntimeError.
    """
    from IPython.display import Image, clear_output, display

    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    command = [sys.executable, str(Path(__file__).resolve())]
    state = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        log_path = Path(temporary) / LOG_NAME
        with open(log_path, "wb") as log:
            process = subprocess.Popen(command, cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                       stderr=log, encoding="utf-8", errors="replace")
        try:
            for line in process.stdout:
                if not line.startswith(MESSAGE):
                    continue
                message = json.loads(line[len(MESSAGE):])
                state.update(message)
                if "step" in message:
                    clear_output(wait=True)
                    print(f"Work package 2: {message['step']}...", flush=True)
            process.wait()
        finally:
            stop(process)
            if "folder" in state:
                shutil.copyfile(log_path, Path(state["folder"]) / LOG_NAME)
        log_text = log_path.read_text(encoding="utf-8", errors="replace")

    clear_output(wait=True)
    if process.returncode != 0 or "figures" not in state:
        reason = state.get("error", f"the process stopped with exit code {process.returncode}")
        if "folder" in state or "error" not in state:
            print(last_lines(log_text))
        if "folder" in state:
            reason += f"\nFull log: {Path(state['folder']) / LOG_NAME}"
        raise RuntimeError(f'Work package 2 stopped at the step "{state.get("step", "start")}". {reason}')
    for line in state.get("lines", []):
        print(line)
    for figure in state["figures"]:
        display(Image(filename=figure))


if __name__ == "__main__":
    sys.exit(main())
