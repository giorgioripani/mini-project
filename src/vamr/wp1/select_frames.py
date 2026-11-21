import shutil
from pathlib import Path
import numpy as np
from vamr.eds_io import load_frame_times, frame_name
import math
import shutil


def select_frames(und_dir: str | Path, out_dir: str | Path, stride: int = 10, query_offset: int = 5, seq: str = "01_peanuts_light") -> list[int]:
    """
    und_dir: directory of the undistorted images
    out_dir: output directory (outputs/wp1). Following README_roles.md (Person 1) it writes:
        images/map/*.png           map frames (one every `stride` frames)
        images/query_frames/*.png  held-out frames (offset `query_offset`), for the baseline
        map_frames.csv             name,t [s] for every map and held-out frame,
                                   names relative to images/ (e.g. map/frame_0000000040.png)
    stride: one frame every x frames
    query_offset: frames for the baseline
    seq: EDS sequence the frames come from
    """

    und_dir, out_dir = Path(und_dir), Path(out_dir)

    if not (0 < query_offset < stride):
        raise ValueError(f"query_offset not in [0, stride]")

    frame_times = load_frame_times(seq)                          # (F,) seconds
    times = {frame_name(i): float(t) for i, t in enumerate(frame_times)}

    files = sorted(times)               # ['frame_0000000000.png', 'frame_0000000001.png', ...]

    clean = remove_bad_timestamp(timestamps = times)

    map_files   = files[::stride]
    query_files = [f for f in files[query_offset::stride] if f in clean]


    images_dir = out_dir / "images"
    rows = []

    for sub, files_set in [("map", map_files), ("query_frames", query_files)]:

        sub_dir = images_dir / sub
        sub_dir.mkdir(parents = True, exist_ok = True)

        for file in files_set:
            shutil.copy2(und_dir / file, sub_dir / file)
            rows.append((f"{sub}/{file}", times[file]))     # name relative to images/

    # One csv for map and held-out frames, sorted by time
    rows.sort(key=lambda r: r[1])
    with open(out_dir / "map_frames.csv", "w") as fh:
        fh.write("name,t\n")
        for (name, t) in rows:
            fh.write(f"{name},{t:.6f}\n")

    return [len(files), len(clean), len(map_files), len(query_files)]

def remove_bad_timestamp(timestamps: dict[str, float]) -> dict[str, float]:
    """
    Removes frames which distance from the previous or the next one is < MIN_DT
    """
    MIN_DT = 0.005
    files = sorted(timestamps)
    n = len(files)
    clean = {}
    for i, f in enumerate(files):
        t = timestamps[f]
        gap_before = t - timestamps[files[i - 1]] if i > 0 else float("inf")
        gap_after  = timestamps[files[i + 1]] - t if i < n - 1 else float("inf")
        if gap_before >= MIN_DT and gap_after >= MIN_DT:
            clean[f] = t
    return clean
    