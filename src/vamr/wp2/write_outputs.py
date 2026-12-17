import csv
from pathlib import Path
import yaml

from vamr.maps import resolve_map

def write_config_used(configs, run_dir, num_bins):
    """
    at the start of the run simply registers which settings are chosen, that way they are available even if the run fails.
    """
    # config_used.yaml: the config as it was really used
    used = dict(configs)  # copy, so the original isn't changed
    used["e2vid_num_bins"] = num_bins  # add what only the run knows
    used["map_used"] = resolve_map(configs["paths"]["map"]).record()
    with open(run_dir / "config_used.yaml", "w") as f:
        yaml.safe_dump(used, f, sort_keys=False)  # sort_keys=False keeps the sections in the file's order

    return used

def write_queries_list(query_names, run_dir, map_camera_path, camera_line=None):
    """
    given the query frame names saved and the times, map_camera parameters
    outputs the queries_with_intrinsics.txt file
    """
    # queries_with_intrinsics.txt: name + the camera line copied from map_camera.txt
    if camera_line is None:  # default: the map camera (rectified queries); unrectified runs pass the cam1 line
        camera_line = Path(map_camera_path).read_text().strip()  # "PINHOLE 640 480 714.96 739.21 289.32 227.99"
    path = run_dir / "queries_with_intrinsics.txt"
    with open(path, "w") as f:
        for name in query_names:
            f.write(f"{name} {camera_line}\n")

    return path

def write_query_times(rows, run_dir):
    """
    writes the query times (or at least adds a row to the csv file for every query image)
    rows and run_dir
    outputs the query_times.csv file
    """
    path = run_dir / "query_times.csv"
    with open(path, "w", newline="") as f:  # newline="" avoids blank lines between rows on Windows
        writer = csv.writer(f)
        writer.writerow(["name", "t_start", "t_end", "n_events"])  # header (README_roles.md format)
        for name, t_start, t_end, n_events in rows:
            writer.writerow([name, f"{t_start:.6f}", f"{t_end:.6f}", n_events])  # times with microsecond precision

    return path


def write_e2vid_settings(configs, run_dir, num_bins, stats=None):
    """
    Creates .txt file summarizing the parameters used to obtain the results (README deliverable e2vid_settings.txt).
    stats (optional): dict with what happened in the run, e.g. {"n_windows": 320, "n_queries": 9, "runtime_s": 162.4};
    any keys given are listed at the end. Without stats, only the settings are written.
    """

    run, w, q = configs["run"], configs["windowing"], configs["queries"]
    the_map = resolve_map(configs["paths"]["map"])
    camera_line = the_map.camera_line()

    lines = [
        "# E2VID query generation settings (WP2)",
        "",
        "[run]",
        f"name:                 {run['name']}",
        f"sequence:             {run['sequence']}",
        f"time span:            {run['t_start']} - {run['t_end']} s after the first ground-truth time (None = start / end of GT)",
        f"device:               {run['device']}",
        f"chunk duration:       {configs['loading']['chunk_duration']} s (memory only, does not change results)",
        "",
        "[inputs]",
        f"calibration:          {configs['paths']['calib']}",
        f"map:                  {the_map.name} ({'E2VID map, cam1' if the_map.e2vid else 'RGB map, cam0'}, outputs/wp1/{the_map.name}/)",
        f"map camera:           {camera_line}",
        f"e2vid weights:        {configs['paths']['e2vid_weights']}",
        "",
        "[rectification]",
        f"where:                {configs['rectification']['where']}",
        f"coordinates:          {configs['rectification']['coordinates']}",
        "",
        "[windowing]",
        f"mode:                 {w['mode']}",
        f"events per window N:  {w['window_size']}",
        f"events per pixel:     {w['num_events_per_pixel']} (only used when window_size is null)",
        f"window duration:      {w['window_duration']} s (only used in mode fixed_duration)",
        f"stride:               {w['stride']} (None = consecutive windows, no overlap)",
        "",
        "[e2vid]",
        f"voxel bins B:         {num_bins} (from the checkpoint)",
        *[f"{key + ':':<30}{value}" for key, value in configs["e2vid"].items()],
        "",
        "[warm-up]",
        f"windows skipped:      {configs['warmup']['num_windows']}",
        f"pre-roll:             {configs['warmup']['pre_roll']} s",
        "",
        "[reconstruction]",
        f"mode:                 {configs.get('reconstruction', {}).get('mode', 'continuous')}",
        "",
        "[query selection]",
        f"mode:                 {q['mode']}",
        f"interval:             {q['interval']} s",
        f"near frames:          {q['near_frames_prefix']} (max dt {q['near_frames_max_dt']} s, mode near_frames)",
        f"every k:              {q['every_k']} (mode every_k)",
        f"max queries:          {q['max_queries']}",
        f"name format:          {q['name_format']}",
        "",
        "[image post-processing]",
        f"enhancement:          {configs['enhancement']['method']}",
        f"clahe:                clip {configs['enhancement']['clahe_clip_limit']}, tiles {configs['enhancement']['clahe_tile_grid']} (method clahe)",
        "",
        "[features]",
        f"local / global:       {configs['features']['local']} / {configs['features']['global']} (same as the map)",
    ]

    if stats:
        lines += ["", "[run statistics]"] + [f"{key + ':':<30}{value}" for key, value in stats.items()]

    path = run_dir / "e2vid_settings.txt"
    path.write_text("\n".join(lines) + "\n")

    return path