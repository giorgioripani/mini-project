"""Build a map from the E2VID images of a sequence instead of its RGB frames, and show the 3D map.

Used by main_notebook.ipynb, with this folder in sys.path:

    from run_event_map import run_event_map
    run_event_map(EVENT_MAP)

run_event_map() runs in the notebook and starts this file as a separate process. The map is called
<sequence>_N<window_size>, and the next sections can use it by this name, like an RGB map:
    E2VID images   colmap_config() and export_for_colmap() of src/vamr/wp2/export_for_colmap.py, in
                   data/E2VID/<map>/, only if they are missing
    map            run_steps() of run_wp1.py, in outputs/wp1/<map>/, with its log run_wp1.log
The settings of the map are the ones of src/vamr/wp1/wp1_configs.yaml, which is not changed: run_wp1.py reads a
temporary copy of it. While the images are made, the log and the temporary files are in outputs/event_map/.
"""
import json
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import yaml

import run_wp1
from run_rgb import read_yaml_keys
from run_wp2 import import_own_vamr
from run_wp3 import check_files, report_steps, run_in_process, start_log

REPO = Path(__file__).resolve().parents[1]
IMAGES_ROOT = "data/E2VID"
E2VID_RUN = "outputs/event_map/_e2vid_run"
SETTINGS = "EVENT_MAP"
KEYS = ("sequence", "window_size", "overwrite")
IMAGE_INTERVAL = 0.04
IMAGE_SIZE = (640, 480)
IMAGE_SIZE_MAP = f"image_size_{IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}"
REBUILD = "write overwrite: yes in EVENT_MAP"
RENAME = "choose another window_size"


def read_choices(text: str) -> dict:
    """The choices of the YAML text EVENT_MAP. Raises ValueError if a key or a value is wrong."""
    choices = read_yaml_keys(text, SETTINGS, KEYS)
    sequence, window, overwrite = (choices[key] for key in KEYS)
    if sequence is not None and (not isinstance(sequence, str) or not sequence):
        raise ValueError(f"EVENT_MAP: sequence must be a name, or null, not {sequence!r}.")
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        raise ValueError(f"EVENT_MAP: window_size must be a whole number of events, 1 or more, not {window!r}.")
    if not isinstance(overwrite, bool):
        raise ValueError(f"EVENT_MAP: overwrite must be yes or no, not {overwrite!r}.")
    return choices


def map_settings(choices: dict) -> dict:
    """The settings of wp1_configs.yaml, changed to build the map of the choices.

    The baseline goes in the folder of this map, and other_sequences, which are RGB frames, are left out.
    """
    from vamr.wp1.config import DEFAULT_CONFIG

    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    name = f"{choices['sequence']}_N{choices['window_size']}"
    cfg["e2vid_map"] = {"enabled": True, "frames_dir": f"{IMAGES_ROOT}/{name}"}
    cfg["map"].update(name=None, overwrite=choices["overwrite"])
    cfg["baseline"].update(output_dir=None, other_sequences=[])
    return cfg


def reuse_map(cfg: dict, choices: dict, name: str) -> dict | None:
    """The figure and the lines of a map that is already there, or None if it must be built.

    Stops if the map is not complete, or if it is another map. The E2VID images are not needed.
    """
    from vamr.wp1.config import map_dirs

    cfg = {**cfg, "map": {**cfg["map"], "name": name, "sequence": choices["sequence"], "camera": "cam1"}}
    folder, baseline_folder = map_dirs(cfg)
    if choices["overwrite"] or not run_wp1.has_map(folder):
        return None
    lines = run_wp1.check_existing_map(cfg, folder, baseline_folder, rebuild=REBUILD, rename=RENAME)
    return {"figure": run_wp1.map_figure(folder / "sfm").to_json(), "lines": lines}


def has_images(images: Path, sequence: str) -> bool:
    """True if the E2VID images are already there. Stops if they are not complete, or from another sequence."""
    from vamr.wp1.config import read_e2vid_sequence

    if not images.is_dir() or not any(images.iterdir()):
        return False
    try:
        found = read_e2vid_sequence(images)
    except (FileNotFoundError, ValueError) as error:
        raise ValueError(f"{error}\nThe E2VID images in {images} cannot be used: move this folder away, and the images "
                         f"are made again. Nothing was changed.") from error
    if found != sequence:
        raise ValueError(f"the E2VID images in {images} are from {found}, not from {sequence}: move this folder away, "
                         f"and the images are made again. Nothing was changed.")
    return True


def image_settings(choices: dict) -> dict:
    """The settings of the E2VID images: the ones of wp2_configs.yaml, changed by colmap_config().

    The WP2 code reads the image size from the map in paths.map, which is the temporary one of image_size_map().
    Stops if the E2VID code or its weights are missing.
    """
    code = REPO / "third_party" / "rpg_e2vid" / "image_reconstructor.py"
    check_files((code,), "1 (Installation)", SETTINGS)
    from vamr.wp2.export_for_colmap import colmap_config
    from vamr.wp2.load_e2vid import DEFAULT_CONFIG, resolve_automatic_values

    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg["paths"]["map"] = IMAGE_SIZE_MAP
    cfg = colmap_config(cfg, choices["sequence"], choices["window_size"], None, None, interval=IMAGE_INTERVAL)
    cfg["paths"]["output_root"] = E2VID_RUN
    cfg["run"]["overwrite"] = True
    check_files((REPO / cfg["paths"]["e2vid_weights"],), "1 (Installation)", "wp2_configs.yaml")
    return resolve_automatic_values(cfg)


def check_data(sequence: str, needs_events: bool) -> None:
    """Stop if a file of the sequence is missing. The events are only needed to make the images."""
    from vamr.eds_io import DATA_ROOT, DEFAULT_CALIB

    names = ("stamped_groundtruth.txt", "events.h5") if needs_events else ("stamped_groundtruth.txt",)
    check_files((*(DATA_ROOT / sequence / name for name in names), DEFAULT_CALIB), "2 (Data)", SETTINGS)


@contextmanager
def image_size_map():
    from vamr import maps

    width, height = IMAGE_SIZE
    real_root = maps.MAPS_ROOT
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary) / IMAGE_SIZE_MAP
        folder.mkdir()
        (folder / "config_used.yaml").write_text("{}\n", encoding="utf-8")
        (folder / "map_camera.txt").write_text(f"PINHOLE {width} {height} 1 1 {width / 2} {height / 2}\n",
                                               encoding="utf-8")
        maps.MAPS_ROOT = Path(temporary)
        try:
            yield
        finally:
            maps.MAPS_ROOT = real_root


def make_images(cfg: dict, images: Path) -> None:
    """The E2VID images of the whole sequence.

    They are made in other folders, and get their final name only when they are complete.
    """
    import torch
    from vamr.wp2.export_for_colmap import export_for_colmap
    from vamr.wp2.make_queries import run

    with image_size_map():
        run(cfg)
    incomplete = images.with_name(f"{images.name}_incomplete")
    export_for_colmap(REPO / E2VID_RUN / cfg["run"]["name"], incomplete, overwrite=True)
    if images.is_dir():
        images.rmdir()
    incomplete.replace(images)
    shutil.rmtree(REPO / E2VID_RUN)
    torch.cuda.empty_cache()


def build_map(cfg: dict, send) -> str:
    """The steps of section 3 with these settings. Returns the figure, which is sent at the end with the result."""
    figures = []

    def send_progress(key: str, value) -> None:
        if key == "figure":
            figures.append(value)
        else:
            send(key, value)

    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "wp1_configs.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        run_wp1.run_steps(send_progress, path)
    return figures[0]


def run_steps(send) -> None:
    """All the steps, only what is not already there. send(key, value) reports to the notebook."""
    send("step", "Reading the choices")
    choices = json.loads(sys.argv[1])
    import_own_vamr()
    cfg = map_settings(choices)
    images = REPO / cfg["e2vid_map"]["frames_dir"]

    result = reuse_map(cfg, choices, images.name)
    if result is None:
        images_ready = has_images(images, choices["sequence"])
        check_data(choices["sequence"], needs_events=not images_ready)
        if not images_ready:
            image_cfg = image_settings(choices)
            start_log(REPO / "outputs" / "event_map" / f"{images.name}.log", send)
            send("step", "E2VID images")
            make_images(image_cfg, images)
        result = {"figure": build_map(cfg, send), "lines": []}
    send("result", {**result, "name": images.name})


def run_event_map(text: str) -> None:
    """Build the map in a separate process, showing only the current step, then show only the 3D map and its name.

    text: the YAML text EVENT_MAP. If its sequence is null, show only one line that says that the section is skipped.
    """
    import plotly.io

    choices = read_choices(text)
    if choices["sequence"] is None:
        print("This section is skipped. To build a map from events, write a sequence in EVENT_MAP, for example "
              "sequence: 01_peanuts_light, and run this cell again.")
        return
    result = run_in_process(__file__, "Map from events", json.dumps(choices))
    for line in result["lines"]:
        print(line)
    print(f"The name of this map is {result['name']}. To use it in the next sections, write it in paths.map of "
          f"wp2_configs.yaml, with a new run.name, then in paths.map of wp3_configs.yaml, with that run.name in "
          f"compare.wp2_run, and in map of RGB_FRAMES.")
    plotly.io.from_json(result["figure"]).show()


if __name__ == "__main__":
    sys.exit(report_steps(run_steps))
