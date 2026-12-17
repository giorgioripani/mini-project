"""
Baseline (README_roles.md, Person 2): the held-out real frames of WP1 localized in the aligned map
with hloc, the same way the event queries are localized in WP2.

Steps: SuperPoint + NetVLAD on the held-out frames (same configs as the map), NetVLAD retrieval of
the most similar map frames, LightGlue matching, PnP + RANSAC (localize_sfm), evaluation against
the ground truth of the frame camera (cam0) with Person 4's evaluation.py.
"""

import csv
from pathlib import Path

import numpy as np
import shutil
from hloc import extract_features, localize_sfm, match_features, pairs_from_retrieval
from vamr.wp1.undistortion import undistort_dataset

from vamr.eds_io import PoseInterpolator, frame_name, load_calib, load_frame_times, load_groundtruth
from vamr.maps import DEFAULT_MAP, map_dir

REPO_ROOT = Path(__file__).resolve().parents[3]
WP1_DIR = map_dir(DEFAULT_MAP)
WP4_DIR = WP1_DIR / "baseline"
DATA_ROOT = REPO_ROOT / "data" / "EDS"

LOCAL_CONF = extract_features.confs["superpoint_aachen"]
GLOBAL_CONF = extract_features.confs["netvlad"]
MATCHER_CONF = match_features.confs["superpoint+lightglue"]


def query_frame_names(images_dir: str | Path = WP1_DIR / "images") -> list[str]:
    """
    Reads the names of the held-out frames relative to images_dir, e.g. 'query_frames/frame_0000000005.png'.
    """
    return sorted(f"query_frames/{p.name}" for p in (Path(images_dir) / "query_frames").glob("*.png"))# it reads all the frames in the query frames folder and puts them in a list


def extract_query_features(names: list[str], images_dir: str | Path, out_dir: str | Path) -> tuple[Path, Path]:
    """
    SuperPoint (local) and NetVLAD (global) features of the queries, with the same configs as the map.
    """
    images_dir, out_dir = Path(images_dir), Path(out_dir)
    #superpoint descriptors extraction
    local_path = extract_features.main(
        LOCAL_CONF, images_dir, image_list=names, feature_path=out_dir / f"{LOCAL_CONF['output']}.h5"
    )#this extracts the features and puts them in the path with the name output
    #NetVLAD features extraction
    global_path = extract_features.main(
        GLOBAL_CONF, images_dir, image_list=names, feature_path=out_dir / f"{GLOBAL_CONF['output']}.h5"
    )
    return local_path, global_path# it returns the path in which i can find the features files


def write_queries_list(names: list[str], camera_txt: str | Path, path: str | Path) -> Path:
    """
    queries_with_intrinsics.txt: one line per query, 'name PINHOLE W H fx fy cx cy' from map_camera.txt.
    """
    camera = Path(camera_txt).read_text().strip()# camera txt is the path we have to pass it
    Path(path).write_text("".join(f"{name} {camera}\n" for name in names))# writes in it
    return Path(path)


def retrieve_pairs(query_global: str | Path, map_global: str | Path, path: str | Path, num_matched: int = 10) -> Path:
    """
    For every query, the num_matched map frames with the most similar NetVLAD descriptor.
    """
    #this is an hloc module tha calling the main method looks for the best 10(num_matched) images
    pairs_from_retrieval.main(
        Path(query_global),# where are all the descriptors of the queries are (built by GRIP)
        Path(path),#where to write the pairs( the images that are similar, every query image has 10 pairs)
        num_matched,#how many map images per query
        query_prefix="query_frames/",#use as queries only the names that start with query_frames/
        db_prefix="map/",#use as the database only the names that start with map/
        db_descriptors=Path(map_global),#the map's NetVLAD descriptors( built by Fedals)
    )
    return Path(path)


def match_queries(pairs: str | Path, query_local: str | Path, map_local: str | Path, path: str | Path) -> Path:
    """
    LightGlue matches between the SuperPoint keypoints of each query and of its retrieved map frames.
    """
    #this is a module of Hloc that can be called with the method main
    match_features.main(
        MATCHER_CONF,#here superpoint+lightglue, which matcher to use, the same as the map
        Path(pairs), #which pairs of images to match
        features=Path(query_local),# the queries' keypoints, a file with all the keypoint of all the queries
        matches=Path(path),# the map's keypoints
        features_ref=Path(map_local)#where to write the matches
    )
    return Path(path)


def localize(
    sfm_dir: str | Path, queries: str | Path, pairs: str | Path, query_local: str | Path, matches: str | Path, results: str | Path
) -> Path:
    """
    PnP + RANSAC for every query with hloc's localize_sfm: query keypoints matched to map keypoints
    that have a 3D point give 2D-3D pairs. Writes 'basename qw qx qy qz tx ty tz' (world to camera)
    and <results>_logs.pkl.
    """
    #this is a moduel of hloc which runs the Pnp+Ransac
    localize_sfm.main(
        Path(sfm_dir), #the aligned map: 3D points in metres, GT frame
        Path(queries), #names and camera of the queries
        Path(pairs), # which map images each query is matched with
        Path(query_local), #the query keypoints
        Path(matches), #the LightGlue matches
        Path(results),#where the poses go
        covisibility_clustering=False,
    )
    return Path(results)


def load_query_frame_times(frames_csv: str | Path = WP1_DIR / "map_frames.csv") -> dict[str, float]:
    """
    It reads map_frames.csv and returns the time of every held-out frame, as a dictionary
    {basename: time in seconds} of the held-out frames, from map_frames.csv.
    """
    with open(frames_csv, newline="") as file:#This opens the CSV file and closes it automatically at the end
        return {
            Path(row["name"]).name: float(row["t"]) for row in csv.DictReader(file) if row["name"].startswith("query_frames/")
        }


def evaluate(
    results: str | Path,
    summary_path: str | Path,
    plot_path: str | Path | None = None,
    frames_csv: str | Path = WP1_DIR / "map_frames.csv",
    seq: str = "01_peanuts_light",
    query_times: dict[str, float] | None = None,
    camera: str = "cam0",
):
    """
    Errors of every query against the ground truth of the camera that took the queries (cam0 = RGB frames,
    cam1 = E2VID images), with Person 4's evaluation.py. Writes the summary (medians, recall) and the error plot; returns the per-query table.
    """
    from vamr.evaluation import (
        format_summary,
        load_hloc_num_inliers,
        plot_errors_over_time,
        pose_errors,
        read_results,
        summarize,
    )

    from vamr.evaluation import ground_truth

    gt = ground_truth(seq, camera)
    if query_times is None:
        query_times = load_query_frame_times(frames_csv)
    df = pose_errors(
        read_results(results),
        query_times,
        gt,
        num_inliers=load_hloc_num_inliers(f"{results}_logs.pkl"),
    )

    summary = format_summary(summarize(df), title="Baseline: held-out real frames localized in the aligned map")
    Path(summary_path).write_text(summary + "\n")
    print(summary)
    if plot_path is not None:
        import matplotlib.pyplot as plt

        plt.close(plot_errors_over_time(df, plot_path, title="Baseline: held-out real frames"))
    return df


def select_sequence_frames(seq: str, out_dir: str | Path, stride: int = 10, offset: int = 5,
                           t_start: float = 0.0, t_end: float | None = None, min_dt: float = 0.005,
                           map_camera_txt: str | Path = WP1_DIR / "map_camera.txt") -> dict[str, float]:
    """
    Undistorts all frames of an EDS sequence into out_dir/undistorted and copies one every `stride` frames,
    inside [t_start, t_end] seconds after the first GT time, into out_dir/images/query_frames.
    Returns {basename: time in seconds} of the copied frames.
    """
    out_dir = Path(out_dir)
    undistort_dataset(src_dir=DATA_ROOT / seq / "images", dst_dir=out_dir)
    if (out_dir / "map_camera.txt").read_text() != Path(map_camera_txt).read_text():
        raise ValueError(f"the undistorted camera differs from the map camera in {map_camera_txt}")

    times = load_frame_times(seq)
    gt_times = load_groundtruth(seq)["t"]
    first = gt_times[0] + t_start
    last = gt_times[-1] if t_end is None else min(gt_times[-1], gt_times[0] + t_end)
    gaps = np.diff(times)

    query_dir = out_dir / "images" / "query_frames"
    shutil.rmtree(query_dir, ignore_errors=True)
    query_dir.mkdir(parents=True)

    selected = {}
    for i in range(offset, len(times), stride):
        before = gaps[i - 1] if i > 0 else np.inf
        after = gaps[i] if i < len(gaps) else np.inf
        if first <= times[i] <= last and before >= min_dt and after >= min_dt:
            name = frame_name(i)
            shutil.copy2(out_dir / "undistorted" / name, query_dir / name)
            selected[name] = float(times[i])
    return selected


def run_baseline_sequence(
    seq: str,
    out_dir: str | Path,
    map_dir: str | Path = WP1_DIR,
    sfm_dir: str | Path = WP1_DIR / "sfm_aligned",
    stride: int = 10,
    offset: int = 5,
    t_start: float = 0.0,
    t_end: float | None = None,
    num_matched: int = 10,
):
    """
    Baseline on the real frames of any EDS sequence of the same scene (e.g. 00_peanuts_dark), localized in the
    WP1 map and evaluated against that sequence's ground truth (cam0).
    """
    map_dir, out_dir = Path(map_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    times = select_sequence_frames(seq, out_dir, stride, offset, t_start, t_end, map_camera_txt=map_dir / "map_camera.txt")
    images_dir = out_dir / "images"
    names = query_frame_names(images_dir)

    query_local, query_global = extract_query_features(names, images_dir, out_dir)
    queries = write_queries_list(names, map_dir / "map_camera.txt", out_dir / "queries_with_intrinsics.txt")
    pairs = retrieve_pairs(
        query_global, map_dir / f"{GLOBAL_CONF['output']}.h5", out_dir / f"pairs-query_frames-netvlad{num_matched}.txt", num_matched
    )
    matches = match_queries(
        pairs, query_local, map_dir / f"{LOCAL_CONF['output']}.h5", out_dir / "matches-query_frames-lightglue.h5"
    )
    results = localize(sfm_dir, queries, pairs, query_local, matches, out_dir / "results_query_frames.txt")
    return evaluate(results, out_dir / "summary_query_frames.txt", out_dir / "errors_query_frames.png",
                    seq=seq, query_times=times)

def run_baseline(
    images_dir: str | Path = WP1_DIR / "images",
    map_dir: str | Path = WP1_DIR,
    sfm_dir: str | Path = WP1_DIR / "sfm_aligned",
    out_dir: str | Path = WP4_DIR,
    num_matched: int = 10,
    seq: str = "01_peanuts_light",
    camera: str = "cam0",
    relocalize: bool = False,
):
    """
    All the steps in order; every file goes to out_dir (default: <map folder>/baseline/). seq = the sequence of the map (for its GT),
    camera = camera of the map images ("cam0" RGB frames, "cam1" E2VID images).
    relocalize = False: if out_dir already has results_query_frames.txt, the localization is skipped and only the
    evaluation is recomputed; True: everything is computed again.
    """
    map_dir, out_dir = Path(map_dir), Path(out_dir)# it gets the paths
    out_dir.mkdir(parents=True, exist_ok=True)# makes the folder for the output 

    results = out_dir / "results_query_frames.txt"
    if relocalize or not results.exists():

        names = query_frame_names(images_dir)#The list of the 183 held-out frames, as query_frames/frame_….png

        query_local, query_global = extract_query_features(names, images_dir, out_dir)#SuperPoint and NetVLAD on those frames. It returns the two feature files in outputs/wp4

        queries = write_queries_list(names, map_dir / "map_camera.txt", out_dir / "queries_with_intrinsics.txt")#Writes the query list with the camera from outputs/wp1/map_camera.txt

        pairs = retrieve_pairs(
            query_global, map_dir / f"{GLOBAL_CONF['output']}.h5", out_dir / f"pairs-query_frames-netvlad{num_matched}.txt", num_matched
        )# does the retrieval and and writes the 10 best map images per query to pairs-query_frames-netvlad10.txt

        matches = match_queries(
            pairs, query_local, map_dir / f"{LOCAL_CONF['output']}.h5", out_dir / "matches-query_frames-lightglue.h5"
        )#LightGlue on those pairs, between the queries' keypoints (query_local) and the map's keypoints

        results = localize(sfm_dir, queries, pairs, query_local, matches, out_dir / "results_query_frames.txt")#PnP + RANSAC on the aligned map, writing the 183 poses (world→camera) plus the logs.

    else:
        print(f"{results} already exists: only the evaluation is recomputed (relocalize=True to localize again)")

    return evaluate(results, out_dir / "summary_query_frames.txt", out_dir / "errors_query_frames.png", frames_csv=map_dir / "map_frames.csv", seq=seq, camera=camera)#Compares the poses with the cam0 GT, writes the summary and the plot, and returns the per-query table


if __name__ == "__main__":
    run_baseline()
