import shutil
from pathlib import Path
from vamr.eds_io import load_frame_times, frame_name
import cv2

"""Constants for motion blur removal"""
DEFAULT_PADDING = 3 # Beware, it's applied to both start and end
DEFAULT_THRESHOLD = 0.8


def select_frames(src_dir: str | Path, out_dir: str | Path, stride: int = 10, seq: str = "01_peanuts_light", blur_correction: bool = False, padding: int = DEFAULT_PADDING, threshold: float = DEFAULT_THRESHOLD) -> list[int]:
    """
    src_dir:            directory of the undistorted images
    out_dir:            output directory
    stride:             one frame every x frames
    seq:                EDS sequence the frames come from

    blur_correction :   trade-off between positino and motion blur
    padding:            margin in taking frames too close to each other
    threshold:          rejection threshold for blurred frames
    """

    src_dir, out_dir = Path(src_dir), Path(out_dir)

    frame_times = load_frame_times(seq)                          # (F,) seconds
    times = {frame_name(i): float(t) for i, t in enumerate(frame_times)}

    files = sorted(times)               # ['frame_0000000000.png', 'frame_0000000001.png', ...]

    clean = remove_bad_timestamp(timestamps = times)

    if blur_correction:
        """Pick frames according to stride and offset, but avoiding blurred ones for the MAP"""
        map_files = []
        for start in range(0, len(files), stride):
            frame_group = [f for f in files[start : start + stride] if f in clean]
            if frame_group:
                map_files.append(pick_sharp_frame(src_dir, frame_group, padding = padding, threshold = threshold))
        map_set = set(map_files)
    else:
        map_files   = [f for f in files[::stride] if f in clean]

    """Held-out frames are one in the middle of every map frame"""
    position = {f: i for i, f in enumerate(files)}
    query_files = []
    prev = None
    for f in map_files:
        if prev is not None:
            mid = files[(position[prev] + position[f]) // 2]
            if mid in clean and mid not in map_set:
                query_files.append(mid)
        prev = f


    images_dir = out_dir / "images"
    rows = []

    for sub, files_set in [("map", map_files), ("query_frames", query_files)]:

        sub_dir = images_dir / sub
        shutil.rmtree(sub_dir, ignore_errors=True)        # remove frames of a previous selection
        sub_dir.mkdir(parents = True, exist_ok = True)

        for file in files_set:
            shutil.copy2(src_dir / file, sub_dir / file)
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




def pick_sharp_frame(img_dir: str | Path, frames: list[str], padding: int, threshold: float) -> str:
    """
    Measures the gradient and picks the best trade-off between blur and position.
    img_dir:        path of the images
    frames:     list of images among which pick
    padding:    margin from ends of the list -> cannot pick from there
    threshold:  frame accepted if >= than threshold * max_score
    """
    frames = list(frames)
    if len(frames) > 2 * padding:
        frames = frames[padding : len(frames) - padding] # Remove padding

    dir = Path(img_dir)
    laplacian_scores = []
    for f in frames:
        img_gray = cv2.imread(str(img_dir / f), cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            raise IOError(f"cannot read {img_dir / f}")
        laplacian_scores.append(cv2.Laplacian(img_gray, cv2.CV_64F).var())

    max_score = max(laplacian_scores)

    while frames:
        central_index = len(frames) // 2

        if laplacian_scores[central_index] >= max_score * threshold:
            return frames[central_index]

        frames.pop(central_index)
        laplacian_scores.pop(central_index)

    
    