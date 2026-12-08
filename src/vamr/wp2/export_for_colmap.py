"""
E2VID images of a whole sequence, exported for COLMAP (event map, Person 2).

A normal WP2 run (make_queries.run) writes its images as images/query_e2vid/000000.png plus query_times.csv.
The map pipeline expects an EDS-like folder instead:

    data/E2VID/<name>/                    e.g. data/E2VID/06_ziggy_and_fuzz_N30000/
    ├── images/frame_0000000000.png ...   10 digits, from 0, +1 per image, in time order
    ├── images_timestamps.txt             one line per image, same order: end time of its event window,
    │                                     in MICROSECONDS, integer (e.g. 1645117460797724)
    └── config_used.yaml                  the WP2 settings of the run (sequence, window size, ...)

colmap_config() turns the WP2 settings into the ones for this export; export_for_colmap() copies a finished run
into that layout.
"""

import copy
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]  # mini-project/


def colmap_name(sequence: str, window_size: int, t_start: float | None, t_end: float | None) -> str:
    """
    Folder name, e.g. "06_ziggy_and_fuzz_N30000" for the whole sequence, "06_ziggy_and_fuzz_N30000_test0-10s" for a part.
    """
    name = f"{sequence}_N{window_size}"
    if t_start is not None or t_end is not None:
        name += f"_test{t_start if t_start is not None else 'start'}-{t_end if t_end is not None else 'end'}s"
    return name


def colmap_config(configs: dict, sequence: str, window_size: int, t_start: float | None, t_end: float | None,
                  interval: float = 0.04) -> dict:
    """
    Copy of the WP2 settings, changed for the COLMAP export (wp2_configs.yaml itself is not modified):
        - unrectified (rectification.where: none): raw event-camera images; Person 2 undistorts them
        - one continuous recurrent run over the span: E2VID sees EVERY window (each image depends on the previous
          ones), only one image every `interval` seconds is saved (0.04 s = 25 Hz); 0.5 s of events before the
          span warm up its memory (if the sequence has events there)
        - t_start / t_end: seconds after the first ground-truth time; None / None = the whole sequence
        - no enhancement, no query cap, no sweep
        - E2VID post-processing fixed to the best settings of image_quality_test.ipynb (01_peanuts_light, mini SfM):
          unsharp 0.3, automatic contrast, bilateral filter sigma 1.0 (wp2_configs.yaml is not changed)
    """
    cfg = copy.deepcopy(configs)
    name = colmap_name(sequence, window_size, t_start, t_end)

    cfg["run"].update(name=f"colmap_{name}", sequence=sequence, t_start=t_start, t_end=t_end)
    cfg["rectification"]["where"] = "none"
    cfg["windowing"].update(mode="fixed_events", window_size=window_size, stride=None)
    assert cfg["windowing"]["mode"] == "fixed_events" and cfg["windowing"]["stride"] is None
    cfg["reconstruction"]["mode"] = "continuous"
    cfg["warmup"]["pre_roll"] = 0.5          # E2VID's memory settles on events before the span, so the first images are usable
    cfg["queries"].update(mode="fixed_interval", interval=interval, max_queries=None)
    cfg["enhancement"]["method"] = "none"
    cfg["e2vid"].update(unsharp_mask_amount=0.3, auto_hdr=True, bilateral_filter_sigma=1.0)
    cfg["sweep"]["parameter"] = None
    cfg["colmap_export"] = {"name": name, "interval_s": interval}  # recorded in config_used.yaml
    return cfg


def export_for_colmap(run_dir: str | Path, dest_dir: str | Path, overwrite: bool = False) -> Path:
    """
    Copies the images of a finished WP2 run (run_dir) into dest_dir in the COLMAP layout (module docstring).
    The image order and the timestamps come from the run's query_times.csv (t_end = end of the event window).
    Returns dest_dir.
    """
    run_dir, dest_dir = Path(run_dir), Path(dest_dir)

    if dest_dir.exists() and any(dest_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{dest_dir} already has files: delete it or pass overwrite=True")
        shutil.rmtree(dest_dir)
    (dest_dir / "images").mkdir(parents=True)

    times = pd.read_csv(run_dir / "query_times.csv").sort_values("t_end", kind="stable")
    t_us = np.round(times["t_end"].to_numpy() * 1e6).astype(np.int64)  # seconds -> integer microseconds
    if np.any(np.diff(t_us) <= 0):
        raise ValueError("timestamps are not strictly increasing: two images share the same window end time")

    for i, name in enumerate(times["name"]):  # name = "query_e2vid/000123.png"
        shutil.copy2(run_dir / "images" / name, dest_dir / "images" / f"frame_{i:010d}.png")

    (dest_dir / "images_timestamps.txt").write_text("".join(f"{t}\n" for t in t_us))
    shutil.copy2(run_dir / "config_used.yaml", dest_dir / "config_used.yaml")

    print(f"{len(t_us)} images -> {dest_dir}")
    return dest_dir
