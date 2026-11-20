import shutil
from pathlib import Path
import numpy as np
from loaders import load_timestamps
import math
import shutil


def select_frames(und_dir: str | Path, out_dir: str | Path, stride: int = 10, query_offset: int = 5) -> list[int]:
    """
    _dir: directories of undistorted images, timestaps and destination
    stride: one frame every x frames
    query_offset: frames for the baseline
    """

    und_dir, out_dir = Path(und_dir), Path(out_dir)

    if not (0 < query_offset < stride):
        raise ValueError(f"query_offset not in [0, stride]")

    times = load_timestamps("all")

    files = sorted(times)               # ['frame_0000000000.png', 'frame_0000000001.png', ...]

    clean = remove_bad_timestamp(timestamps = times)

    map_files   = files[::stride]
    query_files = [f for f in files[query_offset::stride] if f in clean]


    for sub, files_set, csv  in [("map", map_files, "map_files.csv"), ("query", query_files, "query_files.csv")]:
        
        rows = []
        sub_dir = out_dir / sub
        sub_dir.mkdir(parents = True, exist_ok = True)

        for file in files_set:
            shutil.copy2(und_dir / file, sub_dir / file)
            rows.append((f"{file}", times[file]))

        rows.sort(key=lambda r: r[1])
        with open(sub_dir / csv, "w") as fh:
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
    