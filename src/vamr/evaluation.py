"""Person 4: evaluate estimated query poses against ground truth.

Typical use (after integration):

    results = read_results("outputs/wp2/results.txt")
    query_times = load_query_times("outputs/wp2/query_times.csv")
    num_inliers = load_hloc_num_inliers("outputs/wp2/results.txt_logs.pkl")  # hloc results only
    df = pose_errors(results, query_times, gt_pose=PoseInterpolator(...), num_inliers=num_inliers)
    print(format_summary(summarize(df)))
    plot_errors_over_time(df, "outputs/wp4/errors_e2vid.png")

Conventions (README_roles.md):
- Results files are world->camera, `basename qw qx qy qz tx ty tz`.
- The ground-truth callable returns camera-in-world (R_world_cam, c), like Person 2's PoseInterpolator.
- Errors: position ||c_est - c_gt|| [m], rotation arccos((tr(R_est R_gt^T) - 1) / 2) [deg].
- A query is a failure if it has no pose, or fewer inliers than `min_inliers`.
  Failures count against recall (the denominator is ALL queries).
"""
from __future__ import annotations

import pathlib
import pickle
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from vamr.pose import camera_center, qvec_to_rotmat

# (position [m], rotation [deg]) thresholds for recall, as in README_roles.md
DEFAULT_THRESHOLDS = ((0.05, 2.0), (0.10, 5.0), (0.25, 10.0))

# Suggested minimum number of PnP inliers for a pose to count as localized (used by
# scripts/evaluate_queries.py). On the 01_peanuts_light baseline, poses with 5-7 inliers were off
# by metres, while every pose with >= 100 inliers was within 2 cm. pose_errors() itself keeps
# min_inliers=0 by default, so existing callers are unchanged.
DEFAULT_MIN_INLIERS = 20

GtPoseFn = Callable[[float], "tuple[np.ndarray, np.ndarray]"]  # t -> (R_world_cam (3,3), c (3,))


# ---------------------------------------------------------------------------------------------
# Reading inputs
# ---------------------------------------------------------------------------------------------

def read_results(path: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Read a results file -> {basename: (R, t)}, world->camera."""
    results = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, *values = line.split()
        values = np.array(values, dtype=np.float64)
        results[name] = (qvec_to_rotmat(values[:4]), values[4:7])
    return results


def load_query_times(path: str | Path) -> dict[str, float]:
    """Read Person 3's query_times.csv (`name,t_start,t_end,n_events`) -> {basename: t_end [s]}.
    The pose of a query is evaluated at t_end."""
    df = pd.read_csv(path)
    return {str(name).split("/")[-1]: float(t) for name, t in zip(df["name"], df["t_end"])}


def load_frame_times_csv(path: str | Path, prefix: str = "query_frames/") -> dict[str, float]:
    """Read Person 1's map_frames.csv (`name,t`) -> {basename: t [s]} for the names starting with
    `prefix` (default: the held-out real frames used by the baseline)."""
    df = pd.read_csv(path)
    df = df[df["name"].astype(str).str.startswith(prefix)]
    return {str(name).split("/")[-1]: float(t) for name, t in zip(df["name"], df["t"])}


class _PortableUnpickler(pickle.Unpickler):
    """Unpickler that loads pathlib paths pickled on any OS: WindowsPath -> PureWindowsPath, PosixPath ->
    PurePosixPath, Path -> PurePath (a concrete path of the other OS cannot be created here)."""

    PURE = {"WindowsPath": pathlib.PureWindowsPath, "PosixPath": pathlib.PurePosixPath, "Path": pathlib.PurePath}

    def find_class(self, module: str, name: str):
        if module.split(".")[0] == "pathlib" and name in self.PURE:
            return self.PURE[name]
        return super().find_class(module, name)


def load_pickle(path: str | Path):
    """pickle.load that works on Windows, macOS and Linux for files made on any of them: pathlib paths inside
    (e.g. in hloc's _logs.pkl) come back as pure paths (_PortableUnpickler); everything else as pickle.load."""
    with open(path, "rb") as f:
        return _PortableUnpickler(f).load()


def load_hloc_num_inliers(logs_path: str | Path) -> dict[str, int]:
    """Number of PnP inliers per query from hloc's `<results>_logs.pkl`; 0 if PnP failed.

    Needed because hloc's results file also contains FAILED queries: for those it writes the pose
    of the closest retrieved map frame instead. Only the logs (`PnP_ret is None`) reveal them.
    """
    logs = load_pickle(logs_path)

    num_inliers = {}
    for qname, log in logs["loc"].items():
        if log.get("covisibility_clustering"):
            best = log["best_cluster"]
            ret = None if best is None else log["log_clusters"][best]["PnP_ret"]
        else:
            ret = log["PnP_ret"]
        num_inliers[qname.split("/")[-1]] = 0 if ret is None else int(ret["num_inliers"])
    return num_inliers


# ---------------------------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------------------------

def ground_truth(seq: str = "01_peanuts_light", camera: str = "cam0") -> GtPoseFn:
    """Ground-truth callable t -> (R_world_cam, c) for one camera of an EDS sequence.

    The EDS ground truth is the pose of the event camera (cam1). Use camera="cam0" (default) for
    BOTH real frames and E2VID queries: the queries are rectified into cam0's orientation, and the
    two cameras are rotated by ~1.6 deg (their centres are ~4 mm apart). With "cam1", every
    rotation error of an E2VID query would include that 1.6 deg.
    """
    from vamr.eds_io import PoseInterpolator, load_calib, load_groundtruth

    gt = load_groundtruth(seq)
    if camera == "cam1":
        return PoseInterpolator(gt)
    if camera == "cam0":
        return PoseInterpolator(gt, np.linalg.inv(load_calib()["T_cam1_cam0"]))
    raise ValueError(f"camera must be 'cam0' or 'cam1', got {camera!r}")


def rotation_error_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    """Angle of the rotation between two rotation matrices, in degrees.

    Same quantity as the README formula arccos((tr(R_est R_gt^T) - 1) / 2), computed via the
    rotation vector instead: arccos loses precision near 0 (a floor of ~1e-6 deg)."""
    return float(np.degrees(Rotation.from_matrix(R_est @ R_gt.T).magnitude()))


def pose_errors(
    results: dict[str, tuple[np.ndarray, np.ndarray]],
    query_times: dict[str, float],
    gt_pose: GtPoseFn,
    num_inliers: dict[str, int] | None = None,
    min_inliers: int = 0,
) -> pd.DataFrame:
    """Per-query errors against ground truth.

    Args:
        results: {basename: (R, t)} world->camera, from read_results.
        query_times: {basename: t [s]} for ALL queries (from load_query_times). Queries that are
            missing from `results` count as failed.
        gt_pose: t -> (R_world_cam, c), camera-in-world ground truth (Person 2's PoseInterpolator).
        num_inliers: optional {basename: inliers}. For hloc results pass load_hloc_num_inliers(...),
            otherwise hloc's fallback poses of failed queries would count as successes.
        min_inliers: a query with fewer inliers than this is a failure.

    Returns:
        DataFrame sorted by time, one row per query, columns:
        name, t, has_gt, has_pose, num_inliers, success, pos_err_m, rot_err_deg.
        Errors are computed whenever a pose exists (also for failures, for inspection);
        they are NaN if there is no pose. Use `success` to decide what counts.
        has_gt is False if `gt_pose` raises ValueError for the query's time (PoseInterpolator does
        this outside the ground-truth time range): such a query cannot be scored, so it is
        never a success and summarize() leaves it out of every statistic.
    """
    rows = []
    for name, t in query_times.items():
        try:
            R_world_cam, c_gt = gt_pose(t)
            has_gt = True
        except ValueError:
            has_gt = False

        has_pose = name in results
        inliers = num_inliers.get(name, 0) if num_inliers is not None else np.nan
        pos_err = rot_err = np.nan
        if has_pose and has_gt:
            R_est, t_est = results[name]
            R_gt = np.asarray(R_world_cam).T  # camera-in-world -> world->camera
            pos_err = float(np.linalg.norm(camera_center(R_est, t_est) - np.asarray(c_gt)))
            rot_err = rotation_error_deg(R_est, R_gt)

        success = has_gt and has_pose
        if num_inliers is not None:
            success = success and inliers > 0 and inliers >= min_inliers
        rows.append({
            "name": name, "t": t, "has_gt": has_gt, "has_pose": has_pose, "num_inliers": inliers,
            "success": success, "pos_err_m": pos_err, "rot_err_deg": rot_err,
        })
    columns = ["name", "t", "has_gt", "has_pose", "num_inliers", "success", "pos_err_m", "rot_err_deg"]
    return pd.DataFrame(rows, columns=columns).sort_values("t", ignore_index=True)


# ---------------------------------------------------------------------------------------------
# Summary and plots
# ---------------------------------------------------------------------------------------------

def summarize(df: pd.DataFrame, thresholds=DEFAULT_THRESHOLDS) -> dict:
    """Medians (over successful queries) and recall (over ALL queries that have ground truth) at
    each threshold. Queries without ground truth (has_gt False) are left out and only counted."""
    num_no_gt = int((~df["has_gt"]).sum()) if "has_gt" in df else 0
    if "has_gt" in df:
        df = df[df["has_gt"]]
    ok = df[df["success"]]
    n = len(df)
    summary = {
        "num_queries": n,
        "num_no_gt": num_no_gt,
        "num_success": len(ok),
        "success_rate": len(ok) / n if n else np.nan,
        "median_pos_err_m": float(ok["pos_err_m"].median()) if len(ok) else np.nan,
        "median_rot_err_deg": float(ok["rot_err_deg"].median()) if len(ok) else np.nan,
        "recall": {},
    }
    for max_pos, max_rot in thresholds:
        hit = ok["pos_err_m"].le(max_pos) & ok["rot_err_deg"].le(max_rot)
        summary["recall"][(max_pos, max_rot)] = hit.sum() / n if n else np.nan
    return summary


def format_summary(summary: dict, title: str | None = None) -> str:
    """Human-readable summary, e.g. to print or save next to a results file."""
    lines = [title] if title else []
    lines += [
        f"queries:            {summary['num_queries']}",
        f"localized:          {summary['num_success']} ({100 * summary['success_rate']:.1f}%)",
        f"median pos. error:  {100 * summary['median_pos_err_m']:.2f} cm",
        f"median rot. error:  {summary['median_rot_err_deg']:.3f} deg",
    ]
    for (max_pos, max_rot), recall in summary["recall"].items():
        lines.append(f"recall @ {100 * max_pos:g} cm, {max_rot:g} deg: {100 * recall:.1f}%")
    if summary.get("num_no_gt"):
        lines.append(f"not evaluated (no ground truth at their time): {summary['num_no_gt']}")
    return "\n".join(lines)


def evaluate_results_file(
    results_path: str | Path,
    query_times: dict[str, float],
    out_prefix: str | Path,
    seq: str = "01_peanuts_light",
    camera: str = "cam0",
    logs_path: str | Path | None = None,
    min_inliers: int = DEFAULT_MIN_INLIERS,
    title: str | None = None,
    times_source: str = "",
) -> tuple[pd.DataFrame, dict, str]:
    """Score one results file against the EDS ground truth and write
    <out_prefix>_summary.txt, <out_prefix>_errors.png and <out_prefix>_per_query.csv.

    logs_path: PnP inliers in hloc's _logs.pkl format; default <results>_logs.pkl if it exists.
    Without logs, every query in the results file counts as localized and min_inliers is ignored.
    Returns (per-query table, summary dict, summary text).
    """
    import matplotlib
    if "inline" not in matplotlib.get_backend():  # scripts: no window needed; notebooks: keep inline plotting working
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results_path = Path(results_path)
    logs = Path(logs_path) if logs_path else Path(f"{results_path}_logs.pkl")
    num_inliers = load_hloc_num_inliers(logs) if logs.exists() else None

    df = pose_errors(read_results(results_path), query_times, ground_truth(seq, camera),
                     num_inliers=num_inliers, min_inliers=min_inliers if num_inliers else 0)
    summary = summarize(df)

    title = title or results_path.stem
    details = [f"results:      {results_path}",
               f"query times:  {times_source}",
               f"ground truth: {seq}, {camera}",
               f"inliers:      " + (f"{logs}, min_inliers = {min_inliers}" if num_inliers is not None
                                    else "no logs: every pose in the file counts as localized")]
    text = format_summary(summary, title=title) + "\n\n" + "\n".join(details) + "\n"

    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{out_prefix}_summary.txt").write_text(text)
    df.to_csv(f"{out_prefix}_per_query.csv", index=False)
    plt.close(plot_errors_over_time(df, f"{out_prefix}_errors.png", title=title))
    return df, summary, text


def plot_errors_over_time(df: pd.DataFrame, out_path: str | Path | None = None,
                          title: str | None = None, thresholds=DEFAULT_THRESHOLDS):
    """Position and rotation error over time (log scale); failed queries marked at the bottom.
    Returns the matplotlib figure; also saves it if out_path is given."""
    import matplotlib.pyplot as plt

    fig, (ax_pos, ax_rot) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    if "has_gt" in df:
        df = df[df["has_gt"]]  # queries without ground truth cannot be placed on an error axis
    ok, failed = df[df["success"]], df[~df["success"]]
    t0 = df["t"].min() if len(df) else 0.0

    panels = [(ax_pos, 100 * ok["pos_err_m"], "position error [cm]", [100 * p for p, _ in thresholds]),
              (ax_rot, ok["rot_err_deg"], "rotation error [deg]", [r for _, r in thresholds])]
    for ax, values, label, lines in panels:
        ax.plot(ok["t"] - t0, values, ".", ms=4, label="localized")
        for y in lines:
            ax.axhline(y, color="gray", lw=0.8, ls="--")
        if len(failed):
            ax.plot(failed["t"] - t0, np.zeros(len(failed)), "|", color="tab:red", ms=12,
                    transform=ax.get_xaxis_transform(), clip_on=False, label="failed")
        ax.set_yscale("log")
        ax.set_ylabel(label)
        ax.grid(True, which="major", alpha=0.3)
    ax_pos.legend(loc="upper right")
    ax_rot.set_xlabel("time since first query [s]")
    if title:
        ax_pos.set_title(title)
    fig.tight_layout()
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
    return fig
