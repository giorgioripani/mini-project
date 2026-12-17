import shutil
import time
import numpy as np
from pathlib import Path
import torch
import cv2
import pandas as pd

from vamr.wp2.load_e2vid import events_to_voxel_grid_pytorch, load_e2vid_model, make_e2vid_options, new_reconstructor

from vamr.wp2.write_outputs import write_config_used, write_queries_list, write_query_times, write_e2vid_settings
from vamr.wp2.rectify import load_map_camera, rectification_from_config

from vamr.wp2.event_windows import iter_windows, resolve_span

from vamr.eds_io import load_calib
from vamr.maps import resolve_map

# All necessary paths

REPO_ROOT = Path(__file__).resolve().parents[3]  # mini-project/


def run(configs: dict):
    """
    function that runs the whole image conversion and decides if it should be a query image given the configs.
    reconstruction.mode:
        continuous = one recurrent E2VID run over the whole span; queries are picked as the windows go by
        per_query  = for every planned query time, a fresh reconstructor fed only the warmup.pre_roll seconds before it
    """

    t0 = time.time()  # start the clock (runtime in the stats)

    setup = setup_run(configs)  # model, reconstructor, rectification, run_dir, W/H, device; write_config_used

    # other parameters necessary
    warm_up_windows = configs["warmup"]["num_windows"]
    max_queries = configs["queries"]["max_queries"]
    name_format = configs["queries"]["name_format"]
    query_mode = configs["queries"]["mode"]
    reconstruction_mode = configs["reconstruction"]["mode"]

    t_start, t_end = resolve_span(configs)  # absolute span, clamped to the ground truth
    query_times = planned_query_times(configs, t_start, t_end)  # None in mode every_k (picked by window count)

    window_idx, query_idx = 0, 0
    rows = []
    query_names = []

    # begin loop over the chunks which are divided into windows. First we extract data from setup
    rectification = setup["rectification"]
    num_bins = setup["num_bins"]
    width = setup["width"]
    height = setup["height"]
    device = setup["device"]
    run_dir = setup["run_dir"]

    def save_query(window, image):
        """enhance + save the image, remember its csv row; returns the new query count"""
        name = save_query_image(enhance_image(image, configs), run_dir, query_idx, name_format)
        rows.append(query_row(name, window))
        query_names.append(name)
        return query_idx + 1

    if reconstruction_mode == "continuous":
        reconstructor = setup["reconstructor"]
        next_q = 0  # index of the next planned query time

        # We execute the for loop and then iter_windows yields next window (span starts warmup.pre_roll s early)
        for window in iter_windows(configs, rectification):
            t_end_window = window["t"][-1]
            event_voxel = compute_event_voxel(window, num_bins, width, height, device)  # compute event voxel
            reconstructed_image = construct_e2vid_image(event_voxel, reconstructor, window_idx, t_end_window)
            # reconstruct image with neural net (every window, also warm-up ones: the memory needs them)

            allowed = window_idx >= warm_up_windows and t_end_window >= t_start and (max_queries is None or query_idx < max_queries)

            if allowed and query_mode == "every_k":
                if (window_idx - warm_up_windows) % configs["queries"]["every_k"] == 0:
                    query_idx = save_query(window, reconstructed_image)

            elif allowed and next_q < len(query_times) and is_query(query_times[next_q], t_end_window):
                too_late = query_mode == "near_frames" and t_end_window - query_times[next_q] > configs["queries"]["near_frames_max_dt"]
                if not too_late:
                    query_idx = save_query(window, reconstructed_image)
                while next_q < len(query_times) and query_times[next_q] <= t_end_window:
                    next_q += 1  # skip every planned time this window has passed

            window_idx += 1

    elif reconstruction_mode == "per_query":
        pre_roll = configs["warmup"]["pre_roll"]
        if query_times is None or pre_roll <= 0:
            raise ValueError("per_query needs queries.mode fixed_interval or near_frames, and warmup.pre_roll > 0")

        for query_time in query_times[:max_queries]:
            reconstructor = new_reconstructor(setup["model"], height, width, num_bins, setup["options"])  # fresh memory
            # feed from pre_roll before the query time; stop at the first window ending at/after it (0.2 s margin to load)
            for window in iter_windows(configs, rectification, t_from=query_time - pre_roll, t_to=query_time + 0.2):
                t_end_window = window["t"][-1]
                reconstructed_image = construct_e2vid_image(
                    compute_event_voxel(window, num_bins, width, height, device), reconstructor, window_idx, t_end_window
                )
                window_idx += 1
                if is_query(query_time, t_end_window):
                    query_idx = save_query(window, reconstructed_image)
                    break

    else:
        raise ValueError(f"unknown reconstruction.mode {reconstruction_mode!r}: use continuous or per_query")

    runtime = time.time() - t0
    stats = {
        "n_windows": window_idx,
        "n_queries": query_idx,
        "runtime_s": round(runtime, 1),
        "s_per_window": round(runtime / max(window_idx, 1), 3),
    }

    finish_run(configs, setup, rows, query_names, stats)  # query_times.csv, queries_with_intrinsics.txt, e2vid_settings.txt

    return rows, query_names, stats


def setup_run(configs: dict) -> dict:
    """
    Function that extracts any information or data necessary for the run
    Builds everything ONCE before the loop and returns the built objects in a dict; plain settings (interval,
    name_format, warm-up, ...) are read from configs directly where run() uses them.
    """

    _, W, H = load_map_camera(resolve_map(configs["paths"]["map"]).map_camera)

    rectification = rectification_from_config(configs)  # {"map_x", "map_y", "valid"}

    model, num_bins = load_e2vid_model(configs, REPO_ROOT / configs["paths"]["e2vid_weights"])
    options = make_e2vid_options(configs)
    reconstructor = new_reconstructor(model, H, W, num_bins, options)  # fresh memory for this run

    run_dir = prepare_run_dir(configs)  # stops if the folder already has results, unless run.overwrite is true
    write_config_used(configs, run_dir, num_bins)  # config_used.yaml: written first, so even a crashed run has a record

    return {
        "rectification": rectification,
        "reconstructor": reconstructor,
        "model": model,  # kept so per_query mode can create a fresh reconstructor for every query
        "options": options,
        "num_bins": num_bins,
        "width": W,
        "height": H,
        "device": torch.device(configs["run"]["device"]),  # torch.device, as E2VID's voxel grid needs
        "run_dir": run_dir,
    }


def compute_event_voxel(event_window: dict[str, np.ndarray], num_bins, width, height, device):
    """
    Function computes an event voxel grid (B, H, W) given a rectified event window.
    The (N, 4) array [t, x, y, p] is built fresh here: E2VID overwrites its time column.
    """

    timestamps = event_window["t"].reshape(-1, 1)
    x = event_window["x"].reshape(-1, 1)
    y = event_window["y"].reshape(-1, 1)
    polarity = event_window["p"].reshape(-1, 1)

    events = np.hstack((timestamps, x, y, polarity))

    return events_to_voxel_grid_pytorch(events, num_bins, width, height, torch.device(device))  # device: "cpu", "cuda" or a torch.device


def construct_e2vid_image(event_voxel, reconstructor, window_idx, t_end_window):
    """
    given the event voxel, returns the image generated by e2vid
    """

    reconstructor.update_reconstruction(
        event_voxel, event_tensor_id=window_idx, stamp=t_end_window
    )  # memory updated in instance of class so we don't return it
    reconstructed_image = reconstructor.image_writer.image  # (480, 640) uint8, the reconstructed image

    return reconstructed_image


def is_query(query_time: float, t_end_window: float):
    """
    Function that returns True if the current image constructed from event window is a query.
    Currently it is a query if the window ends at or after the next query time (mode fixed_interval).
    Warm-up, moving query_time on by the interval after a save, and max_queries are handled in run().
    """

    return t_end_window >= query_time


def save_query_image(img, run_dir: Path, query_index: int, name_format):

    name = name_format.format(query_index)  # "query_e2vid/{:06d}.png" -> "query_e2vid/000123.png"
    path = run_dir / "images" / name  # outputs/wp2/runs/<run>/images/query_e2vid/000123.png
    path.parent.mkdir(parents=True, exist_ok=True)  # create the folder if it doesn't exist yet

    if not cv2.imwrite(str(path), img):  # cv2.imwrite returns False if it failed
        raise IOError(f"could not write {path}")

    return name


def query_row(name, event_window):
    """
    Builds the row of query_times.csv for a saved query image: (name, t_start, t_end, n_events).
    The rows are collected in run() and passed to write_query_times, which writes the csv.
    """

    t_start = event_window["t"][0]
    t_end = event_window["t"][-1]
    n_events = len(event_window["t"])

    return name, t_start, t_end, n_events


def finish_run(configs: dict, setup: dict, rows: list, query_names: list[str], stats: dict) -> None:
    """
    Writes the text outputs of a run into its run folder, after the loop:
        query_times.csv              one row per query: name, t_start, t_end, n_events
        queries_with_intrinsics.txt  one line per query: name + the camera of the images (map PINHOLE, or cam1 OPENCV if unrectified)
        e2vid_settings.txt           all settings + the run statistics
    (config_used.yaml is written at the start, in setup_run; the images are saved during the loop.)
    """
    run_dir = setup["run_dir"]

    write_query_times(rows, run_dir)
    camera_line = None  # None = map camera (PINHOLE), correct for rectified queries
    if configs["rectification"]["where"] == "none":  # unrectified: the images are raw event-camera (cam1) images
        cam1 = load_calib(REPO_ROOT / configs["paths"]["calib"])["cam1"]
        fx, fy, cx, cy = cam1.K[0, 0], cam1.K[1, 1], cam1.K[0, 2] + 0.5, cam1.K[1, 2] + 0.5   # +0.5: COLMAP pixel convention
        camera_line = f"OPENCV {cam1.size[0]} {cam1.size[1]} {fx} {fy} {cx} {cy} " + " ".join(str(d) for d in cam1.D)
    write_queries_list(query_names, run_dir, resolve_map(configs["paths"]["map"]).map_camera, camera_line)
    write_e2vid_settings(configs, run_dir, setup["num_bins"], stats)

    print(f"run '{configs['run']['name']}': {stats['n_queries']} queries from {stats['n_windows']} windows "
          f"in {stats['runtime_s']} s -> {run_dir}")


def default_run_name(configs: dict) -> str:
    """
    Run name built from the main settings and the current time, used when run.name is null,
    e.g. "N30000_0.0-10.0s_20261126-1041". Two runs can then never share a folder.
    """
    run = configs["run"]
    span = f"{run['t_start'] if run['t_start'] is not None else 'start'}-{run['t_end'] if run['t_end'] is not None else 'end'}s"
    return f"N{configs['windowing']['window_size']}_{span}_{time.strftime('%Y%m%d-%H%M')}"


def prepare_run_dir(configs: dict) -> Path:
    """
    Returns an EMPTY run folder <output_root>/<run.name>/ for this run.
        - run.name null           -> a unique name is generated (default_run_name) and written back into configs
        - folder already has files -> stop with an error, unless run.overwrite is true
        - run.overwrite true       -> the old folder is deleted completely first (no stale images left behind)
    """
    if configs["run"]["name"] is None:
        configs["run"]["name"] = default_run_name(configs)

    run_dir = REPO_ROOT / configs["paths"]["output_root"] / configs["run"]["name"]

    if run_dir.exists() and any(run_dir.iterdir()):
        if not configs["run"].get("overwrite", False):
            raise FileExistsError(
                f"{run_dir} already contains results. Change run.name in wp2_configs.yaml, "
                f"set it to null for an automatic name, or set run.overwrite: true to replace them."
            )
        shutil.rmtree(run_dir)

    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def copy_query_images(query_names: list[str], run_dir: Path, dest_dir: Path) -> Path:
    """
    Copies the query images of a run (run_dir/images/<name>) to dest_dir/images/<name>, keeping the names,
    e.g. to the official outputs/wp2/ folder once a run has been chosen for delivery:
        copy_query_images(query_names, run_dir, REPO_ROOT / "outputs" / "wp2")
    Not called automatically, so test runs never overwrite the delivered images.
    """
    for name in query_names:                                   # "query_e2vid/000123.png"
        destination = dest_dir / "images" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run_dir / "images" / name, destination)  # copy2 also keeps the file's timestamps

    return dest_dir / "images"

def planned_query_times(configs: dict, t_start: float, t_end: float) -> list[float] | None:
    """
    The absolute times [s] at which queries should be taken (queries.mode):
        fixed_interval = every queries.interval seconds after t_start (same times for every window setting)
        near_frames    = the times of the reference frames in map_frames.csv (queries.near_frames_prefix), so E2VID
                         queries can be compared 1:1 with real frames at the same moments. (For reference tessting, we won't use these)
        every_k        = None: queries are picked by window count in run()
    """
    mode = configs["queries"]["mode"]
    if mode == "fixed_interval":
        interval = configs["queries"]["interval"]
        n_queries = int(np.floor((t_end - t_start) / interval - 1e-9))  # strictly inside the span (no float round-off)
        return [t_start + k * interval for k in range(1, n_queries + 1)]
    if mode == "near_frames":
        frames = pd.read_csv(resolve_map(configs["paths"]["map"], need=("map_frames",)).map_frames)
        frames = frames[frames["name"].str.startswith(configs["queries"]["near_frames_prefix"])]
        return sorted(t for t in frames["t"] if t_start < t <= t_end)
    if mode == "every_k":
        return None
    raise ValueError(f"unknown queries.mode {mode!r}: use fixed_interval, near_frames or every_k")


def enhance_image(img, configs: dict):
    """
    Optional post-processing of a query image before saving (enhancement.method):
        none    = unchanged
        clahe   = local contrast equalization (cv2.createCLAHE)
        hist_eq = global histogram equalization (cv2.equalizeHist)
    """
    method = configs["enhancement"]["method"]
    if method == "none":
        return img
    if method == "clahe":
        clahe = cv2.createCLAHE(
            clipLimit=configs["enhancement"]["clahe_clip_limit"], tileGridSize=tuple(configs["enhancement"]["clahe_tile_grid"])
        )
        return clahe.apply(img)
    if method == "hist_eq":
        return cv2.equalizeHist(img)
    raise ValueError(f"unknown enhancement.method {method!r}: use none, clahe or hist_eq")
