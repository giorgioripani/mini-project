import shutil
from pathlib import Path
from vamr.eds_io import DATA_ROOT, load_frame_times, frame_name
import cv2
from lightglue import SuperPoint, LightGlue
from lightglue.utils import load_image, rbd
import pycolmap
from vamr.wp1.undistortion import read_map_intrinsics
import torch
import numpy as np

"""Constants for motion blur removal"""
DEFAULT_BLUR_THRESHOLD = 0.8
DEFAULT_BLUR_WINDOW = 10
DEFAULT_BASELINE_THRESHOLD = 4.0        # Degrees of rotation
DEFAULT_BASELINE_MATCH_THRESHOLD = 30
DEFAULT_BASELINE_SEARCH_LIMIT = 6

def select_frames(src_dir: str | Path, out_dir: str | Path, frae_time_path: str = "01_peanuts_light", blur_threshold: float = DEFAULT_BLUR_THRESHOLD, blur_window: int = DEFAULT_BLUR_WINDOW, baseline_threshold: float = DEFAULT_BASELINE_THRESHOLD, baseline_search_limit: int = DEFAULT_BASELINE_SEARCH_LIMIT, baseline_match_threshold: int = DEFAULT_BASELINE_MATCH_THRESHOLD, device: str = "cuda", camera_txt: str | Path | None = None, data_root: str | Path = DATA_ROOT) -> list[int]:
    """
    src_dir:                directory of the undistorted images
    out_dir:                output directory
    frae_time_path:         EDS sequence the frames come from

    blur_threshold:         threshold with respect to least blurred frame in the window
    blur_window:            window of frame to be compared for blur avoidance
    baseline_threshold:     threshold (degrees) for point ray to the two cameras
    baseline_search_limit:  after this limit we assume no more imgs will match the last one
    baseline_match_threshold: minimum inliers to trust the baseline angle of a pair
    device:                 where SuperPoint and LightGlue run ("cuda" or "cpu")
    camera_txt:             map_camera.txt of the undistorted images (None = out_dir/map_camera.txt)
    data_root:              folder that contains frae_time_path/images_timestamps.txt (data/EDS, or data/E2VID)
    """

    src_dir, out_dir = Path(src_dir), Path(out_dir)
    camera_txt = out_dir / "map_camera.txt" if camera_txt is None else Path(camera_txt)

    frame_times = load_frame_times(frae_time_path, data_root)                          # (F,) seconds
    times = {frame_name(i): float(t) for i, t in enumerate(frame_times)}

    files = sorted(times)               # ['frame_0000000000.png', 'frame_0000000001.png', ...]

    clean = remove_bad_timestamp(timestamps = times) # Dictionary
    clean_list = [f for f in files if f in clean]


    map_files= []
    map_files.append(pick_sharp_frame(src_dir, clean_list[:blur_window], threshold = blur_threshold))
    

    def baseline_function(last_frame: str| Path, new_frame: str | Path):
        return relative_baseline_angle(src_dir / last_frame, src_dir / new_frame, match_threshold = baseline_match_threshold, device = device, camera_txt = camera_txt)

    last_keyframe = map_files[-1]
    last_index = clean_list.index(last_keyframe)
    i = last_index + 1

    while(i < len(clean_list) - 1):
        next = clean_list[i]
        baseline, _ = baseline_function(last_keyframe, next)
        if ( baseline >= baseline_threshold ):
            candidates = [next]
            for cand in clean_list[i+1 : i + blur_window]:
                b, _ = baseline_function(last_keyframe, cand)
                if b >= baseline_threshold:
                    candidates.append(cand)

            last_keyframe = pick_sharp_frame(src_dir, candidates, threshold = blur_threshold)
            map_files.append(last_keyframe)
            last_index = clean_list.index(last_keyframe)
            i = last_index + 1
            continue

        if i - last_index > baseline_search_limit:
            start = last_index + baseline_search_limit // 2
            last_keyframe = pick_sharp_frame(src_dir, clean_list[start: last_index + baseline_search_limit + 1], threshold = blur_threshold)
            map_files.append(last_keyframe)
            last_index = clean_list.index(last_keyframe)
            i = last_index + 1
            continue

        i += 1   


    """Held-out frames are one in the middle of every map frame"""
    map_set = set(map_files)
    position = {f: i for i, f in enumerate(files)}
    query_files = []
    prev = None
    for f in map_files:
        if prev is not None:
            mid = files[(position[prev] + position[f]) // 2]
            if mid in clean and mid not in map_set:
                query_files.append(mid)
        prev = f



    """Writing into files"""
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




def pick_sharp_frame(img_dir: str | Path, frames: list[str], threshold: float) -> str:
    """
    Measures the gradient and picks the best trade-off between blur and position.
    img_dir:        path of the images
    frames:     list of images among which pick
    padding:    margin from ends of the list -> cannot pick from there
    threshold:  frame accepted if >= than threshold * max_score
    """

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


"""/////////////////////////////////////////////////////////////"""

_BASELINE_MODELS = {}

def baseline_models(device: str = "cuda", camera_txt: str | Path | None = None) -> tuple:
    """
    SuperPoint, LightGlue and the map camera, built once per (device, camera file) and then reused.
    """
    key = (str(device), str(camera_txt))
    if key not in _BASELINE_MODELS:
        W, H, cam_intrinsics = read_map_intrinsics() if camera_txt is None else read_map_intrinsics(camera_txt)
        extractor = SuperPoint(max_num_keypoints = 2048).eval().to(device)
        matcher = LightGlue(features = "superpoint").eval().to(device)
        camera = pycolmap.Camera(model = "PINHOLE", width = W, height = H, params = cam_intrinsics)
        _BASELINE_MODELS[key] = (extractor, matcher, camera)
    return _BASELINE_MODELS[key]

def relative_baseline_angle(path_a: str | Path, path_b: str | Path, match_threshold: int = 30, device: str = "cuda", camera_txt: str | Path | None = None) -> tuple[float, int]:
    """
    path_a     :    path of image A
    path_b     :    path of image B
    returns    :    tuple(angle, n_inliers)
    """

    path_a, path_b = Path(path_a), Path(path_b)
    EXTRACTOR, MATCHER, CAMERA = baseline_models(device, camera_txt)

    img_a, img_b = load_image(path_a).to(device), load_image(path_b).to(device)
    feats_a, feats_b = EXTRACTOR.extract(img_a), EXTRACTOR.extract(img_b) # Dictionaries with "keypoints", "keypoint_scores", "descriptors", "image_size"

    with torch.no_grad():                                               # We don't need gradients in our NN run -> save GPU memory
        out_matches = MATCHER({"image0": feats_a, "image1": feats_b}) # Dictionary of matches -> links feats_a to feats_b => feats_a[matches[i, 0]] <-> feats_b[matches[i, 1]]

    
    feats_a, feats_b, out_matches = rbd(feats_a), rbd(feats_b), rbd(out_matches)    # Remove additinal dimension from LightGlue

    f_coord_a, f_coord_b, matches = feats_a["keypoints"], feats_b["keypoints"], out_matches["matches"]

    f_coord_a = f_coord_a.cpu().numpy() + 0.5        # These data are still in the VRAM, bring them back to the RAM
    f_coord_b = f_coord_b.cpu().numpy() + 0.5
    matches = matches.cpu().numpy()

    geom = pycolmap.estimate_calibrated_two_view_geometry(CAMERA, f_coord_a, CAMERA, f_coord_b, matches)
    ok = pycolmap.estimate_two_view_geometry_pose(CAMERA, f_coord_a, CAMERA, f_coord_b, geom)
    
    n_inliers = len(geom.inlier_matches)
    
    if not ok or n_inliers < match_threshold:
        return 0.0, n_inliers

    baseline_deg = np.degrees(geom.tri_angle)         # Degrees of rotation
    return baseline_deg, n_inliers

    """ Cam A ●                ● Cam B
               \              /
                \            /
                 \  angle   /
                  \   ↓    /
                   \  ∠   /
                    \    /
                     \  /
                      ●
                   3D point
    """


    