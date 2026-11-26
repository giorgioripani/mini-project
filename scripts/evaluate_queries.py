"""Evaluate a results file against the EDS ground truth: summary, error plot and per-query table.

Examples (from the repo root, in the vamr environment):

  # E2VID queries of a WP2 run (localized by hloc: its _logs.pkl is picked up automatically)
  python scripts/evaluate_queries.py \
      --results outputs/wp2/runs/relocalization_0-10s/results.txt \
      --query-times outputs/wp2/runs/relocalization_0-10s/query_times.csv \
      --title "E2VID + hloc, 0-10 s" --out outputs/wp4/e2vid_hloc_0-10s

  # Baseline: held-out real frames (times from map_frames.csv instead of query_times.csv)
  python scripts/evaluate_queries.py \
      --results outputs/wp4/results_query_frames.txt --frames-csv outputs/wp1/map_frames.csv \
      --title "Baseline: held-out real frames" --out outputs/wp4/baseline

Writes <out>_summary.txt, <out>_errors.png and <out>_per_query.csv.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed
import matplotlib.pyplot as plt  # noqa: E402

from vamr.evaluation import (DEFAULT_MIN_INLIERS, format_summary, ground_truth,  # noqa: E402
                             load_frame_times_csv, load_hloc_num_inliers, load_query_times,
                             plot_errors_over_time, pose_errors, read_results, summarize)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, type=Path,
                        help="results file: 'basename qw qx qy qz tx ty tz' per line (world->camera)")
    times = parser.add_mutually_exclusive_group(required=True)
    times.add_argument("--query-times", type=Path, help="Person 3's query_times.csv (uses t_end)")
    times.add_argument("--frames-csv", type=Path, help="Person 1's map_frames.csv (held-out frames)")
    parser.add_argument("--logs", type=Path, default=None,
                        help="hloc logs with the PnP inliers (default: <results>_logs.pkl if it exists). "
                             "Needed for hloc results: hloc writes a fallback pose for failed queries")
    parser.add_argument("--min-inliers", type=int, default=DEFAULT_MIN_INLIERS,
                        help=f"fewer PnP inliers = failed (default {DEFAULT_MIN_INLIERS}; needs logs)")
    parser.add_argument("--seq", default="01_peanuts_light", help="EDS sequence in data/EDS/")
    parser.add_argument("--camera", default="cam0", choices=["cam0", "cam1"],
                        help="GT camera: cam0 for real frames AND E2VID queries (rectified into cam0)")
    parser.add_argument("--title", default=None, help="title of the summary and the plot")
    parser.add_argument("--out", type=Path, default=None,
                        help="output prefix (default: the results path without extension)")
    args = parser.parse_args()

    query_times = (load_query_times(args.query_times) if args.query_times
                   else load_frame_times_csv(args.frames_csv))
    logs = args.logs or Path(f"{args.results}_logs.pkl")
    num_inliers = load_hloc_num_inliers(logs) if logs.exists() else None
    if num_inliers is None:
        print(f"no logs found ({logs}): every query in the results file counts as localized, "
              "--min-inliers is not applied")

    df = pose_errors(read_results(args.results), query_times, ground_truth(args.seq, args.camera),
                     num_inliers=num_inliers, min_inliers=args.min_inliers if num_inliers else 0)
    summary = summarize(df)

    title = args.title or args.results.stem
    details = [f"results:      {args.results}",
               f"query times:  {args.query_times or args.frames_csv}",
               f"ground truth: {args.seq}, {args.camera}",
               f"inliers:      {logs if num_inliers is not None else 'no logs'}"
               + (f", min_inliers = {args.min_inliers}" if num_inliers is not None else "")]
    text = format_summary(summary, title=title) + "\n\n" + "\n".join(details) + "\n"

    out = args.out or args.results.with_suffix("")
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{out}_summary.txt").write_text(text)
    df.to_csv(f"{out}_per_query.csv", index=False)
    plt.close(plot_errors_over_time(df, f"{out}_errors.png", title=title))

    print(text)
    print(f"written: {out}_summary.txt, {out}_errors.png, {out}_per_query.csv")


if __name__ == "__main__":
    main()
