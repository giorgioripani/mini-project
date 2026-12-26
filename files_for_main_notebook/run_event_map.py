"""Build a map from E2VID images instead of RGB frames, and localize the event queries of a WP2 run in it.

Used by main_notebook.ipynb, with this folder in sys.path:

    from run_event_map import run_event_map
    run_event_map()

run_event_map() runs in the notebook and starts this file as a separate process. The map is the one of e2vid_map in
src/vamr/wp1/wp1_configs.yaml, the WP2 run and the EI-Nexus settings are the ones of src/vamr/wp3/wp3_configs.yaml:
    E2VID images   colmap_config() and export_for_colmap() of src/vamr/wp2/export_for_colmap.py, if they are missing
    map            run_steps() of run_wp1.py, in outputs/wp1/<event map>/, with its own log run_wp1.log
    localization   scripts/localize_e2vid.py and the functions of run_wp3.py
Everything else is saved in outputs/event_map/<event map>/<wp2 run>/: e2vid/ and einexus/ (the poses), evaluation/ (the
errors of every query), table.csv and run_event_map.log. The results of sections 4 and 5 are only read.
"""
import copy
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

import run_wp1
from comparison import check_event_results
from run_wp2 import files_checksum, import_own_vamr, map_checksum, map_needed, read_record, write_record
from run_wp3 import (check_files, check_inputs, missing_input, prepare_map_features, prepare_windows, read_setup,
                     report_steps, run_in_process, start_log)

REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / "outputs" / "event_map"
E2VID_RUN = "outputs/event_map/_e2vid_run"
LOG_NAME = "run_event_map.log"
RECORD_NAME = "record.yaml"
SETTINGS = "wp1_configs.yaml"
IMAGE_INTERVAL = 0.04
RUN_FILES = ("feats-superpoint-n4096-r1024.h5", "global-feats-netvlad.h5", "queries_with_intrinsics.txt",
             "query_times.csv")


def read_settings() -> dict:
    """The settings of wp1_configs.yaml as they are written."""
    from vamr.wp1.config import DEFAULT_CONFIG

    return yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))


def read_event_map() -> dict:
    """The event map of wp1_configs.yaml: name, sequence, folder of the images, and what must still be made.

    window: the events per image, None if the images do not have to be made. build: False if the map is already there
    and map.overwrite is false. Stops if the settings are wrong, or if the name belongs to an RGB map.
    """
    from vamr.maps import LOCALIZATION_FILES, map_dir, resolve_map
    from vamr.wp1.config import read_config, read_e2vid_sequence

    cfg = read_settings()
    if not cfg["e2vid_map"]["frames_dir"]:
        raise ValueError("e2vid_map.frames_dir is empty: in src/vamr/wp1/wp1_configs.yaml, write the folder of the "
                         "E2VID images, for example data/E2VID/01_peanuts_light_N107520. Nothing was changed.")

    images = REPO / cfg["e2vid_map"]["frames_dir"]
    has_images = images.is_dir() and any(images.iterdir())
    if has_images:
        try:
            sequence = read_e2vid_sequence(images)
        except (FileNotFoundError, ValueError) as error:
            raise ValueError(f"{error}\nThe folder {images} is not complete: move it away, and the images are made "
                             f"again, or change e2vid_map.frames_dir. Nothing was changed.") from error
        name = read_config()["map"]["name"]
    else:
        name = cfg["map"]["name"] or images.name

    folder = map_dir(name)
    if run_wp1.has_map(folder):
        the_map = resolve_map(name, need=())
        if not the_map.e2vid:
            raise ValueError(f"{name} is a map made from RGB frames: change map.name in {SETTINGS}, null gives the "
                             f"name of e2vid_map.frames_dir. Nothing was changed.")
        if not cfg["map"]["overwrite"]:
            check_existing_map(name, images, LOCALIZATION_FILES)
            return {"name": name, "sequence": the_map.sequence, "images": images, "window": None, "build": False}
    if has_images:
        return {"name": name, "sequence": sequence, "images": images, "window": None, "build": True}

    parts = re.fullmatch(r"(.+)_N([1-9]\d*)", images.name)
    if parts is None:
        raise ValueError(f"there are no E2VID images in {images}, and they cannot be made from this name: "
                         f"e2vid_map.frames_dir must end with <sequence>_N<events per image>, for example "
                         f"data/E2VID/01_peanuts_light_N107520. Nothing was changed.")
    return {"name": name, "sequence": parts[1], "images": images, "window": int(parts[2]), "build": True}


def check_existing_map(name: str, images: Path, needed: tuple) -> None:
    """Stop if the map that would be used is not complete, or was built from another folder of images."""
    from vamr.maps import map_dir, resolve_map

    try:
        the_map = resolve_map(name, need=(*needed, "map_frames", "images"))
        model = the_map.folder / "sfm" / "images.bin"
        if not model.is_file() or not (the_map.sfm_aligned / "images.bin").is_file():
            raise FileNotFoundError(f"map {name!r}: the 3D model is missing.")
    except FileNotFoundError as error:
        raise ValueError(f"{error}\nThe map in {map_dir(name)} is not complete: write map.overwrite: true in "
                         f"{SETTINGS} to build it again. Nothing was changed.") from error
    used = the_map.config["map"].get("images_dir")
    if used and (REPO / used).resolve() != images.resolve():
        raise ValueError(f"the map {name} was built from {used}, not from {images}: change map.name in {SETTINGS}, or "
                         f"write map.overwrite: true to build it again. Nothing was changed.")


def check_map_inputs(event_map: dict) -> None:
    """Stop if something that the E2VID images or the map need is missing. Called before anything is made."""
    from vamr.eds_io import DATA_ROOT, DEFAULT_CALIB
    from vamr.maps import resolve_map
    from vamr.wp2.load_e2vid import read_config

    if not event_map["build"]:
        return
    folder = DATA_ROOT / event_map["sequence"]
    check_files((folder / "stamped_groundtruth.txt", DEFAULT_CALIB), "2 (Data)", SETTINGS)
    if event_map["window"] is None:
        return
    check_files((folder / "events.h5",), "2 (Data)", SETTINGS)
    with map_needed():
        cfg = read_config()
        resolve_map(cfg["paths"]["map"])
    check_files((REPO / "third_party" / "rpg_e2vid" / "image_reconstructor.py", REPO / cfg["paths"]["e2vid_weights"]),
                "1 (Installation)", "wp2_configs.yaml")


def read_wp2_run() -> tuple[str, str | None]:
    """Name and sequence of the WP2 run in compare.wp2_run of wp3_configs.yaml."""
    from vamr.wp3 import compare, pipeline
    from vamr.wp3.load_einexus import read_config

    name = read_config()["compare"]["wp2_run"]
    times = compare.RUNS_DIR / (name or "") / "query_times.csv"
    if not name or not times.is_file():
        raise missing_input(f"the WP2 run {name} of compare.wp2_run has no query_times.csv.", "4 (Work package 2)")
    return name, pipeline.wp2_run_sequence(times)


def read_rgb_results(event_map: dict) -> tuple[dict, dict]:
    """The settings and the results of sections 4 and 5 in the RGB map. Stops if they are missing or out of date."""
    from vamr.maps import is_rectified, read_run_config

    cfg, info = read_setup()
    if info["map3"].e2vid:
        raise ValueError(f"paths.map in wp3_configs.yaml is {info['map3'].name}, a map made from events: write the "
                         f"RGB map to compare with. Nothing was changed.")
    check_inputs(cfg, info)
    check_event_results(cfg, info)
    if is_rectified(read_run_config(info["run_dir"])):
        raise ValueError(f"the images of the WP2 run {info['wp2_run']} are rectified into the camera of the RGB map, "
                         f"so they cannot be localized in the map {event_map['name']}. Run section 4 (Work package 2) "
                         f"of main_notebook.ipynb again with rectification.where: none. Nothing was changed.")
    check_files([info["run_dir"] / name for name in RUN_FILES], "4 (Work package 2)")
    return cfg, info


def make_images(event_map: dict) -> None:
    """The E2VID images of the whole sequence.

    They are made in other folders, and get their final name only when they are complete.
    """
    from vamr.wp2.export_for_colmap import colmap_config, export_for_colmap
    from vamr.wp2.load_e2vid import read_config
    from vamr.wp2.make_queries import run

    cfg = colmap_config(read_config(), event_map["sequence"], event_map["window"], None, None, interval=IMAGE_INTERVAL)
    cfg["paths"]["output_root"] = E2VID_RUN
    cfg["run"]["overwrite"] = True
    run(cfg)

    images = event_map["images"]
    incomplete = images.with_name(f"{images.name}_incomplete")
    export_for_colmap(REPO / E2VID_RUN / cfg["run"]["name"], incomplete, overwrite=True)
    if images.is_dir():
        images.rmdir()
    incomplete.replace(images)
    shutil.rmtree(REPO / E2VID_RUN)


def build_map(send) -> None:
    """The steps of section 3, on the E2VID images. The figure is made later, also for a map that is already there."""
    def send_progress(key: str, value) -> None:
        if key != "figure":
            send(key, value)

    run_wp1.run_steps(send_progress)


def localize_e2vid(info: dict, the_map, folder: Path) -> Path:
    """The E2VID images of the WP2 run in the event map, with scripts/localize_e2vid.py. Returns the results file.

    The record is written at the end. Results with the record of another map or run are moved to old/<date and time>/.
    """
    out = folder / "e2vid"
    results = out / "results_ours.txt"
    record = {"map_sha256": map_checksum(the_map),
              "run_sha256": files_checksum([info["run_dir"] / name for name in RUN_FILES])}
    if results.is_file() and read_record(out / RECORD_NAME) == record:
        return results
    if (out / RECORD_NAME).is_file():
        old = folder / "old" / time.strftime("%Y-%m-%d_%H-%M-%S")
        old.mkdir(parents=True, exist_ok=True)
        out.replace(old / out.name)
    elif out.exists():
        shutil.rmtree(out)

    import torch
    torch.cuda.empty_cache()
    subprocess.run([sys.executable, str(REPO / "scripts" / "localize_e2vid.py"), "--run", str(info["run_dir"]),
                    "--map", the_map.name, "--out-dir", str(out), "--eval-dir", str(out), "--seq", info["sequence"]],
                   check=True, cwd=REPO)
    write_record(out / RECORD_NAME, record)
    return results


def localize_einexus(cfg: dict, info: dict, the_map, folder: Path) -> dict:
    """EI-Nexus on the same query times in the event map, with the records of section 5. Returns the setup it used.

    Only the map and the folders change. The map features are saved in outputs/event_map/<event map>/.
    """
    from vamr.maps import gt_camera
    from vamr.wp3 import compare, pipeline

    pipeline.WP3_ROOT = OUTPUT
    event_cfg = copy.deepcopy(cfg)
    event_cfg["paths"]["map"] = the_map.name
    event_info = {**info, "map3": the_map, "map_sha256": map_checksum(the_map), "cam3": gt_camera(False, the_map),
                  "wp3_dir": folder / "einexus" / (info["variant"] or "")}
    prepare_map_features(event_cfg, event_info)
    prepare_windows(event_cfg, event_info)
    compare.run_missing_wp3(event_cfg, event_info)
    return event_info


def table_row(name: str, table, summary: dict) -> dict:
    """One row of the table. In the medians of the errors, a query that was not localized has an infinite error."""
    import numpy as np

    table = table[table["has_gt"]]
    failed = ~table["success"].astype(bool)
    recall = [100 * value for value in summary["recall"].values()]
    return {"Method": name,
            "Localized queries": f"{summary['num_success']}/{summary['num_queries']}",
            "Recall 5 cm / 2 deg [%]": f"{recall[0]:.1f}",
            "Recall 10 cm / 5 deg [%]": f"{recall[1]:.1f}",
            "Recall 25 cm / 10 deg [%]": f"{recall[2]:.1f}",
            "Median position error [cm]": f"{100 * table['pos_err_m'].mask(failed, np.inf).median():.2f}",
            "Median rotation error [deg]": f"{table['rot_err_deg'].mask(failed, np.inf).median():.2f}",
            "Median inliers": f"{table['num_inliers'].median():g}"}


def make_table(info: dict, event_info: dict, e2vid_results: Path, the_map, folder: Path) -> list[dict]:
    """Every method in the RGB map and in the event map, scored like in section 7. Saved in table.csv."""
    import pandas as pd
    from vamr.evaluation import evaluate_results_file, load_query_times
    from vamr.maps import gt_camera
    from vamr.wp3.compare import MIN_INLIERS

    methods = [("E2VID in the RGB map", "e2vid_rgb_map", info["wp2_results"], info["cam2"]),
               ("E2VID in the event map", "e2vid_event_map", e2vid_results, gt_camera(False, the_map))]
    for window in info["windows_ms"]:
        name = "EI-Nexus" if len(info["windows_ms"]) == 1 else f"EI-Nexus {window} ms"
        for place, setup in (("RGB", info), ("event", event_info)):
            methods.append((f"{name} in the {place} map", f"einexus_{window}ms_{place.lower()}_map",
                            setup["wp3_dir"] / f"results_{window}ms.txt", setup["cam3"]))

    times, rows = load_query_times(info["query_times"]), []
    for name, tag, results, camera in methods:
        table, summary, text = evaluate_results_file(results, times, folder / "evaluation" / tag, seq=info["sequence"],
                                                     camera=camera, min_inliers=MIN_INLIERS, title=name)
        print(text)
        rows.append(table_row(name, table, summary))
    pd.DataFrame(rows).to_csv(folder / "table.csv", index=False)
    return rows


def run_steps(send) -> None:
    """All the steps, only what is not already there. send(key, value) reports to the notebook."""
    send("step", "Reading the settings")
    import_own_vamr()
    if not read_settings()["e2vid_map"]["enabled"]:
        line = ("This extra section is skipped. To run it, set e2vid_map.enabled: yes and e2vid_map.frames_dir in "
                "src/vamr/wp1/wp1_configs.yaml.")
        send("result", {"figure": None, "line": line, "rows": None})
        return
    event_map = read_event_map()
    wp2_run, sequence = read_wp2_run()
    same_sequence = sequence == event_map["sequence"]
    if not same_sequence:
        cfg, info = read_rgb_results(event_map)
    check_map_inputs(event_map)

    folder = OUTPUT / event_map["name"] / wp2_run
    start_log(folder / LOG_NAME, send)
    if event_map["window"] is not None:
        send("step", "E2VID images")
        make_images(event_map)
    if event_map["build"]:
        build_map(send)
        start_log(folder / LOG_NAME, send, mode="a")

    from vamr.maps import resolve_map
    the_map = resolve_map(event_map["name"])
    line, rows = None, None
    if same_sequence:
        line = (f"The WP2 run {wp2_run} is from {sequence}, like this map: it is not localized, because that would "
                f"test the map with its own images.")
    else:
        send("step", "E2VID localization")
        e2vid_results = localize_e2vid(info, the_map, folder)
        send("step", "EI-Nexus localization")
        event_info = localize_einexus(cfg, info, the_map, folder)
        send("step", "Table")
        rows = make_table(info, event_info, e2vid_results, the_map, folder)

    send("step", "3D map")
    figure = run_wp1.map_figure(the_map.folder / "sfm", OUTPUT / the_map.name / "map_3d.html")
    send("result", {"figure": figure.to_json(), "line": line, "rows": rows})


def run_event_map() -> None:
    """Run the steps in a separate process, showing only the current one, then show only the 3D map and the table.

    If the WP2 run is from the sequence of the map, one line says why there is no table. If e2vid_map.enabled is no,
    show only one line that says that the section is skipped.
    """
    import pandas as pd
    import plotly.io
    from IPython.display import display

    result = run_in_process(__file__, "Map from events")
    if result["figure"] is not None:
        plotly.io.from_json(result["figure"]).show()
    if result["rows"] is None:
        print(result["line"])
    else:
        display(pd.DataFrame(result["rows"]).set_index("Method").rename_axis(None))


if __name__ == "__main__":
    sys.exit(report_steps(run_steps))
