"""Run work package 3 with the settings of src/vamr/wp3/wp3_configs.yaml and show the keypoints figures.

Used by main_notebook.ipynb, with this folder in sys.path:

    from run_wp3 import run_wp3
    run_wp3()

run_wp3() runs in the notebook. It starts this file as a separate process, which runs EI-Nexus on the query times of the
WP2 run with the functions of src/vamr/wp3/compare.py and reports to the notebook with one JSON message per line.
Everything that the steps print goes to run_wp3.log in the folder of the WP3 results.

record_<window>ms.yaml, next to the results of each window, records what they were made with: the checksums of the map
and of the query times, and the settings. Results with another record, or without one, are never used: they are moved to
old/<date and time>/ and the window is run again. The map features in outputs/wp3/<map>/ have a record too.

run_rgb.py and comparison.py use the same functions to start their process: run_in_process() in the notebook,
report_steps() and start_log() in the separate process.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from run_wp2 import MAP_RECORD_NAME, import_own_vamr, last_lines, map_checksum, read_record, stop, write_record

REPO = Path(__file__).resolve().parents[1]
LOG_NAME = "run_wp3.log"
MESSAGE = "@main_notebook "


def missing_input(problem: str, section: str, settings: str = "wp3_configs.yaml") -> FileNotFoundError:
    """The error for a missing input, with the section of main_notebook.ipynb that makes it."""
    return FileNotFoundError(f"{problem}\nRun section {section} of main_notebook.ipynb, or check the names in "
                             f"{settings}. Nothing was changed.")


def check_files(paths, section: str, settings: str = "wp3_configs.yaml") -> None:
    """Stop if one of the files is missing."""
    for path in paths:
        if not path.is_file():
            raise missing_input(f"{path} is missing.", section, settings)


def read_setup() -> tuple[dict, dict]:
    """The settings of wp3_configs.yaml and what compare.comparison_setup() finds with them: WP2 run, map, folders.

    The checksum of the map is added as map_sha256. Stops if the map has changed since the WP2 run was localized in it.
    A run without a checksum was not made with main_notebook.ipynb, and is used as it is.
    """
    from vamr.wp3 import compare, pipeline
    from vamr.wp3.load_einexus import read_config

    cfg = read_config()
    if not cfg["compare"]["wp2_run"] or not cfg["compare"]["wp3_windows_ms"]:
        raise ValueError("compare.wp2_run and compare.wp3_windows_ms cannot be empty in wp3_configs.yaml. "
                         "Nothing was changed.")
    try:
        pipeline.wp1_map(cfg)
        info = compare.comparison_setup(cfg)
    except FileNotFoundError as error:
        section = "3 (Work package 1)" if str(error).startswith("map ") else "4 (Work package 2)"
        raise missing_input(str(error), section) from error
    if info["map2"].name != info["map3"].name:
        raise ValueError(f"the WP2 run {info['wp2_run']} was localized in the map {info['map2'].name}, but paths.map "
                         f"is {info['map3'].name}: write paths.map: {info['map2'].name} in wp3_configs.yaml, or choose "
                         f"another compare.wp2_run. Nothing was changed.")

    info["map_sha256"] = map_checksum(info["map3"])
    wp2_record = info["run_dir"] / MAP_RECORD_NAME
    if wp2_record.is_file() and read_record(wp2_record).get("map_sha256") != info["map_sha256"]:
        raise ValueError(f"the map {info['map3'].name} has changed since the WP2 run {info['wp2_run']} was localized "
                         f"in it. Run section 4 (Work package 2) of main_notebook.ipynb again, with run.name: "
                         f"{info['wp2_run']} and run.overwrite: true in wp2_configs.yaml. Nothing was changed.")
    return cfg, info


def model_keys(cfg: dict) -> list[str]:
    """The keys of paths in wp3_configs.yaml with the EI-Nexus weights and model config that the matcher uses."""
    if cfg["matching"]["matcher"] == "lightglue":
        return ["ckpt_stage1", "ckpt_stage2", "model_config_lightglue"]
    return ["ckpt_stage1", "model_config_mnn"]


def check_inputs(cfg: dict, info: dict) -> None:
    """Stop if the data, the EI-Nexus code or its weights are missing, or if an example query does not exist."""
    import pandas as pd
    from vamr.eds_io import DATA_ROOT, DEFAULT_CALIB
    from vamr.wp3 import compare
    from vamr.wp3.load_einexus import einexus_dir, einexus_path

    folder = DATA_ROOT / info["sequence"]
    check_files((folder / "events.h5", folder / "stamped_groundtruth.txt", DEFAULT_CALIB), "2 (Data)")

    code = [einexus_dir(cfg) / "core" / "modules" / "EIM.py", einexus_dir(cfg) / "datasets" / "representations.py"]
    check_files(code + [einexus_path(cfg, key) for key in model_keys(cfg)], "1 (Installation)")

    queries = pd.read_csv(info["query_times"])
    compare.pick_queries(pd.DataFrame({"pos_err_m": [0.0] * len(queries)}), cfg["compare"]["example_queries"])


def record_path(info: dict, window: int) -> Path:
    return info["wp3_dir"] / f"record_{window}ms.yaml"


def record_of(cfg: dict, info: dict, window: int) -> dict:
    """What the results of one window depend on: the map, the query times and the settings of wp3_configs.yaml.

    The settings are the ones that pipeline.py compares before it continues an interrupted window, without the path of
    query_times.csv, and the EI-Nexus files.
    """
    from vamr.wp3 import pipeline

    context = {"cfg": cfg, "map": info["map3"], "seq": info["sequence"]}
    top_k = int(cfg["matching"]["top_k_frames"])
    settings = pipeline.run_settings(context, info["query_times"], window, top_k, seed=0)
    del settings["query_times"]
    settings["paths"] = {key: cfg["paths"][key] for key in ["einexus_dir", *model_keys(cfg)]}
    return {"map_sha256": info["map_sha256"],
            "query_times_sha256": hashlib.sha256(info["query_times"].read_bytes()).hexdigest(), "settings": settings}


def is_complete(info: dict, window: int) -> bool:
    """True if the window has all its results files, and no file of an interrupted run."""
    from vamr.wp3 import pipeline

    folder = info["wp3_dir"]
    files = [folder / name for name in (f"results_{window}ms.txt", f"results_{window}ms.txt_logs.pkl",
                                        f"diagnostics_{window}ms.csv")]
    return (all(path.is_file() for path in files)
            and not any(path.exists() for path in pipeline.partial_paths(folder, window)))


def is_done(cfg: dict, info: dict, window: int) -> bool:
    """True if the results of one window are complete and were made with this map, WP2 run and settings."""
    return is_complete(info, window) and read_record(record_path(info, window)) == record_of(cfg, info, window)


def move_to_old(info: dict, window: int, old: Path) -> None:
    """Move the results of one window, also of an interrupted one, its figures and its record to the folder old."""
    folder = info["wp3_dir"]
    patterns = (f"results_{window}ms.txt*", f"diagnostics_{window}ms.*", f"partial_{window}ms.*",
                f"figures/*_{window}ms_*.png")
    files = [path for pattern in patterns for path in folder.glob(pattern)]
    if not files:
        return
    print(f"{window} ms: made with another map, WP2 run or settings, or without a record: moved to {old}")
    config = folder / "config_used.yaml"
    if config.is_file():
        old.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(config, old / config.name)
    if record_path(info, window).is_file():
        files.append(record_path(info, window))
    for path in files:
        target = old / path.relative_to(folder)
        target.parent.mkdir(parents=True, exist_ok=True)
        path.replace(target)


def prepare_windows(cfg: dict, info: dict) -> None:
    """Leave in the results folder only what compare.run_missing_wp3() can use or continue.

    The record of a window is written before its run, so that an interrupted window can continue where it stopped.
    """
    old = info["wp3_dir"] / "old" / time.strftime("%Y-%m-%d_%H-%M-%S")
    for window in info["windows_ms"]:
        record = record_of(cfg, info, window)
        if read_record(record_path(info, window)) != record:
            move_to_old(info, window, old)
            write_record(record_path(info, window), record)
        elif not is_complete(info, window):
            (info["wp3_dir"] / f"results_{window}ms.txt").unlink(missing_ok=True)


def prepare_map_features(cfg: dict, info: dict) -> None:
    """Delete the saved map features if they were made with another map or weights: pipeline.py makes them again."""
    from vamr.wp3 import pipeline

    features = pipeline.map_features_cache(cfg)
    record = {"map_sha256": info["map_sha256"], "ckpt_stage1": cfg["paths"]["ckpt_stage1"]}
    if read_record(features.with_suffix(".yaml")) != record:
        features.unlink(missing_ok=True)
        write_record(features.with_suffix(".yaml"), record)


def keypoints_figures(cfg: dict, info: dict) -> list[str]:
    """The paths of the keypoints figures of compare.example_queries, for every window.

    compare.example_figures() makes them, only for the windows where a figure is missing or older than the results.
    """
    import pandas as pd
    from vamr.wp3 import compare

    paths, windows = [], []
    for window in info["windows_ms"]:
        table = info["wp3_dir"] / f"diagnostics_{window}ms.csv"
        picked = compare.pick_queries(pd.read_csv(table), cfg["compare"]["example_queries"])
        figures = [info["wp3_dir"] / "figures" / f"keypoints_{window}ms_{label}.png" for label, _ in picked]
        if any(not path.is_file() or path.stat().st_mtime < table.stat().st_mtime for path in figures):
            windows.append(window)
        paths += figures
    if windows:
        compare.example_figures(cfg, info, windows_ms=windows)
    return [str(path) for path in paths]


def run_steps(send) -> None:
    """All the steps of WP3, with the existing functions. send(key, value) reports to the notebook."""
    send("step", "Reading the settings")
    import_own_vamr()
    cfg, info = read_setup()
    check_inputs(cfg, info)
    start_log(info["wp3_dir"] / LOG_NAME, send)

    from vamr.wp3 import compare
    prepare_map_features(cfg, info)
    prepare_windows(cfg, info)
    print(compare.describe(info))
    send("step", "EI-Nexus localization")
    compare.run_missing_wp3(cfg, info)
    send("step", "Figures")
    send("result", keypoints_figures(cfg, info))


def start_log(path: Path, send, mode: str = "w") -> None:
    """From now on, everything that the separate process prints goes to this file. mode "a" continues it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode, encoding="utf-8") as log:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    send("log", str(path))


def report_steps(steps) -> int:
    """Run steps(send) in the separate process. Its messages keep the original output, also after start_log()."""
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as channel:
        def send(key: str, value) -> None:
            channel.write(MESSAGE + json.dumps({key: value}) + "\n")
            channel.flush()

        try:
            steps(send)
        except Exception as error:
            traceback.print_exc()
            send("error", f"{type(error).__name__}: {error}")
            return 1
    return 0


def run_in_process(script: str, title: str, *arguments: str):
    """Run a file of this folder as a separate process, showing only the current step, and return its result.

    If a step fails, print the last lines of the log and raise RuntimeError.
    """
    from IPython.display import clear_output

    env = dict(os.environ, MPLBACKEND="Agg")
    command = [sys.executable, "-X", "utf8", "-u", str(Path(script).resolve()), *arguments]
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
                print(f"{title}: {message['step']}...", flush=True)
        process.wait()
    finally:
        stop(process)

    clear_output()
    if process.returncode != 0 or "result" not in state:
        reason = state.get("error", f"the process stopped with exit code {process.returncode}")
        if "log" in state:
            log = Path(state["log"])
            print(last_lines(log.read_text(encoding="utf-8", errors="replace")))
            reason += f"\nFull log: {log}"
        elif "error" not in state:
            print(last_lines("".join(other_output)))
        raise RuntimeError(f'{title} stopped at the step "{state.get("step", "start")}". {reason}')
    return state["result"]


def run_wp3() -> None:
    """Run WP3 in a separate process, showing only the current step, then show only the keypoints figures."""
    from IPython.display import Image, display

    for figure in run_in_process(__file__, "Work package 3"):
        display(Image(filename=figure))


if __name__ == "__main__":
    sys.exit(report_steps(run_steps))
