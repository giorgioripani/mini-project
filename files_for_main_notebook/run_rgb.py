"""Localize the RGB frames chosen in main_notebook.ipynb in a WP1 map, to compare them with the events.

Used by main_notebook.ipynb, with this folder in sys.path:

    from run_rgb import run_rgb
    run_rgb(RGB_FRAMES)

run_rgb() runs in the notebook and starts this file as a separate process. The results are in
outputs/rgb/<map>/<sequence>/, with query_times.csv (the frames and their times) and choices.yaml, written at the end:
    another sequence than the one of the map   run_baseline_sequence() of src/vamr/wp1/baseline.py, results in this
                                               folder
    the sequence of the map                    the held-out frames that WP1 already localized, results in the baseline
                                               folder of the map, which is only read
    any sequence, in a map built from events   the steps of run_baseline_sequence() one by one, with the camera of the
                                               RGB frames (cam0) instead of the one of the map, results in this folder
"""
import json
import shutil
import sys
from pathlib import Path

import yaml

from run_wp2 import import_own_vamr, map_checksum
from run_wp3 import check_files, missing_input, report_steps, run_in_process, start_log

REPO = Path(__file__).resolve().parents[1]
LOG_NAME = "run_rgb.log"
CHOICES_NAME = "choices.yaml"
TIMES_NAME = "query_times.csv"
RESULTS_NAME = "results_query_frames.txt"
SETTINGS = "RGB_FRAMES"
KEYS = ("sequence", "map", "t_start", "t_end", "stride")
OFFSET = 5
NUM_MATCHED = 10


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def read_yaml_keys(text: str, name: str, keys: tuple) -> dict:
    """The YAML text called name, which must have exactly these keys. Raises ValueError if it does not."""
    try:
        choices = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ValueError(f"{name} is not valid YAML: {error}") from None
    if not isinstance(choices, dict):
        raise ValueError(f'{name} must have one "key: value" per line, with the keys {", ".join(keys)}.')
    for key in choices:
        if key not in keys:
            raise ValueError(f'{name}: unknown key "{key}". The keys are: {", ".join(keys)}.')
    for key in keys:
        if key not in choices:
            raise ValueError(f'{name}: the key "{key}" is missing.')
    return choices


def read_choices(text: str) -> dict:
    """The choices of the YAML text RGB_FRAMES. Raises ValueError if a key or a value is wrong."""
    choices = read_yaml_keys(text, SETTINGS, KEYS)

    for key in ("sequence", "map"):
        if not isinstance(choices[key], str) or not choices[key]:
            raise ValueError(f"RGB_FRAMES: {key} must be a name, not {choices[key]!r}.")
    t_start, t_end, stride = choices["t_start"], choices["t_end"], choices["stride"]
    if not is_number(t_start) or not t_start >= 0:
        raise ValueError(f"RGB_FRAMES: t_start must be a number of seconds, 0 or more, not {t_start!r}.")
    if t_end is not None and (not is_number(t_end) or not t_end > t_start):
        raise ValueError(f"RGB_FRAMES: t_end must be a number of seconds after t_start, or null, not {t_end!r}.")
    if not isinstance(stride, int) or isinstance(stride, bool) or stride < 1:
        raise ValueError(f"RGB_FRAMES: stride must be a whole number, 1 or more, not {stride!r}.")
    return {"sequence": choices["sequence"], "map": choices["map"], "t_start": float(t_start),
            "t_end": None if t_end is None else float(t_end), "stride": stride}


def find_map(choices: dict):
    """The chosen map. Stops if a file is missing."""
    from vamr.maps import LOCALIZATION_FILES, resolve_map

    try:
        return resolve_map(choices["map"], need=(*LOCALIZATION_FILES, "map_frames"))
    except FileNotFoundError as error:
        raise missing_input(str(error), "3 (Work package 1)", SETTINGS) from error


def results_folder(choices: dict) -> Path:
    return REPO / "outputs" / "rgb" / choices["map"] / choices["sequence"]


def uses_held_out_frames(choices: dict, the_map) -> bool:
    """True for the sequence of an RGB map. The held-out frames of a map built from events are not RGB frames."""
    return choices["sequence"] == the_map.sequence and not the_map.e2vid


def results_path(choices: dict, the_map) -> Path:
    """The results file: the one of the WP1 baseline for the held-out frames, else the one of results_folder()."""
    return (the_map.baseline if uses_held_out_frames(choices, the_map) else results_folder(choices)) / RESULTS_NAME


def record_of(choices: dict, the_map) -> dict:
    """The content of choices.yaml: the choices that were used and a checksum, which changes if the map is rebuilt."""
    stride = None if uses_held_out_frames(choices, the_map) else choices["stride"]
    return {**choices, "stride": stride, "map_sha256": map_checksum(the_map)}


def is_done(choices: dict, the_map) -> bool:
    """True if the results of the same choices, in the same map, are already there."""
    record, results = results_folder(choices) / CHOICES_NAME, results_path(choices, the_map)
    files = (record, results_folder(choices) / TIMES_NAME, results, Path(f"{results}_logs.pkl"))
    return (all(path.is_file() for path in files)
            and yaml.safe_load(record.read_text(encoding="utf-8")) == record_of(choices, the_map))


def frames_in_range(choices: dict, the_map) -> dict[str, float]:
    """{name: time} of the frames of the choices, between t_start and t_end seconds after the first ground-truth time.

    Sequence of an RGB map: the held-out frames. Otherwise: one frame every stride. Stops if an input is missing or if
    there are no frames.
    """
    from vamr.eds_io import DATA_ROOT, DEFAULT_CALIB, frame_name, load_frame_times, load_groundtruth
    from vamr.evaluation import load_frame_times_csv

    folder = DATA_ROOT / choices["sequence"]
    check_files((folder / "images_timestamps.txt", folder / "stamped_groundtruth.txt", DEFAULT_CALIB), "2 (Data)",
                SETTINGS)
    if uses_held_out_frames(choices, the_map):
        results = results_path(choices, the_map)
        check_files((results, Path(f"{results}_logs.pkl")), "3 (Work package 1)", SETTINGS)
        times = load_frame_times_csv(the_map.map_frames)
    else:
        if not any((folder / "images").glob("frame_*.png")):
            raise missing_input(f"no images in {folder / 'images'}.", "2 (Data)", SETTINGS)
        all_times = load_frame_times(choices["sequence"])
        times = {frame_name(i): float(all_times[i]) for i in range(OFFSET, len(all_times), choices["stride"])}

    gt_times = load_groundtruth(choices["sequence"])["t"]
    first = gt_times[0] + choices["t_start"]
    last = gt_times[-1] if choices["t_end"] is None else min(gt_times[-1], gt_times[0] + choices["t_end"])
    times = {name: t for name, t in times.items() if first <= t <= last}
    if not times:
        raise ValueError(f"there are no RGB frames between t_start and t_end: the ground truth of "
                         f"{choices['sequence']} is {gt_times[-1] - gt_times[0]:.1f} s long. Change "
                         f"RGB_FRAMES. Nothing was changed.")
    return times


def localize_in_event_map(choices: dict, the_map, folder: Path):
    """The steps of run_baseline_sequence() in a map built from events. Returns the table with one row per frame.

    The RGB frames keep their own undistorted camera and ground truth (cam0): only the map is from the event camera.
    """
    from vamr.wp1 import baseline

    camera = folder / "map_camera.txt"
    times = baseline.select_sequence_frames(choices["sequence"], folder, choices["stride"], OFFSET, choices["t_start"],
                                            choices["t_end"], map_camera_txt=camera)
    names = baseline.query_frame_names(folder / "images")
    query_local, query_global = baseline.extract_query_features(names, folder / "images", folder)
    queries = baseline.write_queries_list(names, camera, folder / "queries_with_intrinsics.txt")
    pairs = baseline.retrieve_pairs(query_global, the_map.global_feats,
                                    folder / f"pairs-query_frames-netvlad{NUM_MATCHED}.txt", NUM_MATCHED)
    matches = baseline.match_queries(pairs, query_local, the_map.local_feats,
                                     folder / "matches-query_frames-lightglue.h5")
    results = baseline.localize(the_map.sfm_aligned, queries, pairs, query_local, matches, folder / RESULTS_NAME)
    return baseline.evaluate(results, folder / "summary_query_frames.txt", folder / "errors_query_frames.png",
                             seq=choices["sequence"], query_times=times, camera="cam0")


def localize_frames(choices: dict, the_map) -> dict[str, float]:
    """Localize the frames of the choices, without the features and matches of an older run.

    The undistorted images are kept only if the older run was complete. Returns {name: time} of the frames.
    """
    from vamr.wp1.baseline import run_baseline_sequence

    folder = results_folder(choices)
    if not (folder / CHOICES_NAME).is_file():
        shutil.rmtree(folder / "undistorted", ignore_errors=True)
    (folder / CHOICES_NAME).unlink(missing_ok=True)
    for path in folder.glob("*.h5"):
        path.unlink()
    if the_map.e2vid:
        table = localize_in_event_map(choices, the_map, folder)
        return dict(zip(table["name"], table["t"]))
    table = run_baseline_sequence(
        seq=choices["sequence"],
        out_dir=folder,
        map_dir=the_map.folder,
        sfm_dir=the_map.sfm_aligned,
        stride=choices["stride"],
        offset=OFFSET,
        t_start=choices["t_start"],
        t_end=choices["t_end"],
    )
    return dict(zip(table["name"], table["t"]))


def count_localized(choices: dict, the_map) -> tuple[int, int]:
    """How many frames were localized, with the minimum number of inliers of compare.py, and how many there were."""
    from vamr.evaluation import load_hloc_num_inliers, load_query_times
    from vamr.wp3.compare import MIN_INLIERS

    names = load_query_times(results_folder(choices) / TIMES_NAME)
    inliers = load_hloc_num_inliers(f"{results_path(choices, the_map)}_logs.pkl")
    return sum(inliers.get(name, 0) >= MIN_INLIERS for name in names), len(names)


def run_steps(send) -> None:
    """Localize the frames, only if the same choices were not already run. send(key, value) reports to the notebook."""
    send("step", "Reading the choices")
    choices = json.loads(sys.argv[1])
    import_own_vamr()
    the_map = find_map(choices)

    if not is_done(choices, the_map):
        import pandas as pd

        times = frames_in_range(choices, the_map)
        folder = results_folder(choices)
        start_log(folder / LOG_NAME, send)
        if uses_held_out_frames(choices, the_map):
            print(f"{len(times)} held-out frames, already localized by WP1: {results_path(choices, the_map)}")
        else:
            send("step", "Localization of the RGB frames")
            times = localize_frames(choices, the_map)
        pd.DataFrame({"name": times.keys(), "t_end": times.values()}).to_csv(folder / TIMES_NAME, index=False)
        record = yaml.safe_dump(record_of(choices, the_map), sort_keys=False)
        (folder / CHOICES_NAME).write_text(record, encoding="utf-8")

    send("step", "Counting the localized frames")
    send("result", count_localized(choices, the_map))


def run_rgb(text: str) -> None:
    """Localize the RGB frames in a separate process, showing only the current step.

    text: the YAML text RGB_FRAMES. At the end, print only how many frames were localized and how many there were.
    """
    localized, total = run_in_process(__file__, "RGB relocalization", json.dumps(read_choices(text)))
    print(f"{localized} of {total} RGB frames localized.")


if __name__ == "__main__":
    sys.exit(report_steps(run_steps))
