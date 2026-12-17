"""Evaluate a results file against the EDS ground truth: summary, error plot and per-query table.

Examples (from the repo root, in the vamr environment):

  # E2VID queries of a WP2 run (localized by hloc: its _logs.pkl is picked up automatically)
  python scripts/evaluate_queries.py \
      --results outputs/wp2/runs/relocalization_0-10s/results.txt \
      --query-times outputs/wp2/runs/relocalization_0-10s/query_times.csv \
      --title "E2VID + hloc, 0-10 s" --out outputs/wp4/e2vid_hloc_0-10s

  # Baseline: held-out real frames of a map (times from map_frames.csv instead of query_times.csv)
  python scripts/evaluate_queries.py \
      --results outputs/wp1/01_peanuts_light/baseline/results_query_frames.txt \
      --frames-csv outputs/wp1/01_peanuts_light/map_frames.csv \
      --title "Baseline: held-out real frames" --out outputs/wp4/baseline

Writes <out>_summary.txt, <out>_errors.png and <out>_per_query.csv.
"""
import argparse
from pathlib import Path

from vamr.evaluation import (DEFAULT_MIN_INLIERS, evaluate_results_file, load_frame_times_csv,
                             load_query_times)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, type=Path,
                        help="results file: 'basename qw qx qy qz tx ty tz' per line (world->camera)")
    times = parser.add_mutually_exclusive_group(required=True)
    times.add_argument("--query-times", type=Path, help="Person 3's query_times.csv (uses t_end)")
    times.add_argument("--frames-csv", type=Path, help="Person 1's map_frames.csv (held-out frames)")
    parser.add_argument("--logs", type=Path, default=None,
                        help="PnP inliers in hloc's _logs.pkl format (default: <results>_logs.pkl if it "
                             "exists). Needed for hloc results: hloc writes a fallback pose for failed queries")
    parser.add_argument("--min-inliers", type=int, default=DEFAULT_MIN_INLIERS,
                        help=f"fewer PnP inliers = failed (default {DEFAULT_MIN_INLIERS}; needs logs)")
    parser.add_argument("--seq", default="01_peanuts_light", help="EDS sequence in data/EDS/")
    parser.add_argument("--camera", default="cam0", choices=["cam0", "cam1"],
                        help="GT camera: cam0 for real frames AND E2VID queries (rectified into cam0)")
    parser.add_argument("--title", default=None, help="title of the summary and the plot")
    parser.add_argument("--out", type=Path, default=None,
                        help="output prefix (default: the results path without extension)")
    args = parser.parse_args()

    times_path = args.query_times or args.frames_csv
    query_times = (load_query_times(args.query_times) if args.query_times
                   else load_frame_times_csv(args.frames_csv))
    out = args.out or args.results.with_suffix("")
    _, _, text = evaluate_results_file(args.results, query_times, out, seq=args.seq, camera=args.camera,
                                       logs_path=args.logs, min_inliers=args.min_inliers,
                                       title=args.title, times_source=str(times_path))
    print(text)
    print(f"written: {out}_summary.txt, {out}_errors.png, {out}_per_query.csv")


if __name__ == "__main__":
    main()
