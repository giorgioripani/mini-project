"""
One unattended night: EDS download -> WP1 maps of every sequence -> WP2 parameter experiments.

    conda activate vamr
    cd ~/mini-project
    python scripts/run_night.py --check          # what is there, what is missing, disk space, GPU: changes nothing
    python -u scripts/run_night.py               # the whole night (run it inside tmux, see the end of this text)

Phase 1, one sequence at a time (tuning set first, then test set; README of src/vamr/wp2/experiments/):
    1. download   data/EDS/<seq>/ from the EDS page (the .tgz archive), only if something needed is missing;
                  the archive is deleted right after extracting it
    2. WP1 map    outputs/wp1/<seq>/ with the settings of src/vamr/wp1/wp1_configs.yaml (only map.sequence changed):
                  undistortion, frame selection, features, pairs + matching, SfM, alignment, real-frame baseline.
                  A map that already exists (sfm_aligned/ + features + map_camera.txt) is NOT rebuilt.
    3. clean up   once the map exists: data/EDS/<seq>/images/ (the RGB frames) and outputs/wp1/<seq>/undistorted/
                  are deleted. Kept: events.h5, stamped_groundtruth.txt, images_timestamps.txt (WP2/WP3 need them)
                  and the map's own images/ (map + held-out frames, used by the baseline).
Phase 2: pilot (A on 01_peanuts_light, 5-15 s), then the experiments A P D E C B with run_experiment_file, results
         where the experiments README says (outputs/wp2/experiments/, src/vamr/wp2/experiments/results/).

Every map and every experiment runs in its own Python process: a crash (even a segfault in COLMAP) is logged and the
night goes on. Restart = same command: finished maps and values are skipped. Report at the end in
outputs/wp2/experiments/night_report_<date>.txt.

Not done here on purpose: base.yaml is not updated between sweeps (chosen by hand), V_validation is not run (only
after base.yaml holds the winners: --experiments V), nothing is committed.

    tmux new -s notte
    conda activate vamr && cd ~/mini-project && mkdir -p outputs
    python -u scripts/run_night.py 2>&1 | tee outputs/night_$(date +%Y%m%d).log
    (Ctrl+b then d to detach; tomorrow: tmux attach -t notte)
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")      # no display in WSL / over ssh: figures are only saved to file

REPO_ROOT = Path(__file__).resolve().parents[1]  # mini-project/
DATA = REPO_ROOT / "data" / "EDS"
WP1_OUT = REPO_ROOT / "outputs" / "wp1"
NIGHT_DIR = REPO_ROOT / "outputs" / "wp2" / "experiments"
WP1_CONFIG = REPO_ROOT / "src" / "vamr" / "wp1" / "wp1_configs.yaml"

URL = "https://download.ifi.uzh.ch/rpg/eds/dataset/{seq}/{seq}.tgz"
# sequence: size of the .tgz on the EDS page [GB]. Tuning set (sweeps A-E) first, then test set (V_validation, later)
SEQUENCES = {
    "01_peanuts_light": 1.7, "00_peanuts_dark": 0.98, "08_peanuts_running": 4.8,
    "02_rocket_earth_light": 2.5, "03_rocket_earth_dark": 2.8, "06_ziggy_and_fuzz": 2.6,
}

EXPERIMENTS = {"A": "A_window_size", "P": "P_pose_prior", "D": "D_bilateral", "E": "E_memory",
               "C": "C_enhancement_dark", "B": "B_window_duration", "V": "V_validation"}
DEFAULT_ORDER = ["A", "P", "D", "E", "C", "B"]   # README order; P right after A (reuses A's run); B last (costliest)
PILOT = dict(name="A_window_size", sequences=["01_peanuts_light"], t_start=5, t_end=15)


def log(message: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return path.stat().st_size / 1e9
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9


def free_gb() -> float:
    return shutil.disk_usage(REPO_ROOT).free / 1e9


# ---------------------------------------------------------------------------------------------------------------------
# What a sequence has
# ---------------------------------------------------------------------------------------------------------------------

def map_ok(seq: str) -> bool:
    m = WP1_OUT / seq
    return all((m / f).exists() for f in ("sfm_aligned", "map_camera.txt", "map_frames.csv", "config_used.yaml",
                                          "feats-superpoint-n4096-r1024.h5", "global-feats-netvlad.h5"))


def events_ok(seq: str) -> bool:
    d = DATA / seq
    return all((d / f).exists() for f in ("events.h5", "stamped_groundtruth.txt", "images_timestamps.txt"))


def frames_ok(seq: str) -> bool:
    images = DATA / seq / "images"
    return images.is_dir() and any(images.glob("frame_*.png"))


def status_line(seq: str) -> str:
    return (f"{seq:24s} map {'yes' if map_ok(seq) else 'NO '} | events+GT {'yes' if events_ok(seq) else 'NO '} | "
            f"RGB frames {'yes' if frames_ok(seq) else 'no '} | data {size_gb(DATA / seq):5.1f} GB")


# ---------------------------------------------------------------------------------------------------------------------
# Phase 1: download, map, clean up
# ---------------------------------------------------------------------------------------------------------------------

def download(seq: str) -> None:
    """data/EDS/<seq>/ from the EDS .tgz (resumable with wget -c); the archive is deleted after extracting it."""
    need = 2.6 * SEQUENCES[seq] + 2                  # archive + extracted copy + margin
    if free_gb() < need:
        raise RuntimeError(f"only {free_gb():.0f} GB free, {need:.0f} GB needed to download and extract {seq}")
    tmp = DATA / "_download"
    tmp.mkdir(parents=True, exist_ok=True)
    archive, extract_dir = tmp / f"{seq}.tgz", tmp / seq

    log(f"  download {URL.format(seq=seq)} ({SEQUENCES[seq]} GB)")
    for attempt in range(1, 6):
        if subprocess.run(["wget", "-c", "-q", "--show-progress", "--progress=dot:giga", "-O", str(archive),
                           URL.format(seq=seq)]).returncode == 0:
            break
        log(f"  download failed (attempt {attempt}/5), retrying in 60 s")
        time.sleep(60)
    else:
        raise RuntimeError(f"could not download {seq}")

    log("  extract")
    shutil.rmtree(extract_dir, ignore_errors=True)
    extract_dir.mkdir()
    subprocess.run(["tar", "-xzf", str(archive), "-C", str(extract_dir)], check=True)
    found = sorted(extract_dir.rglob("events.h5"))
    if not found:
        raise RuntimeError(f"no events.h5 in {archive.name}: the archive layout is not the expected one, "
                           f"look at {extract_dir}")
    source = found[0].parent                         # the folder with events.h5, images/, timestamps, GT
    target = DATA / seq
    target.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        dest = target / item.name
        if dest.is_dir():
            shutil.rmtree(dest)
        elif dest.exists():
            dest.unlink()
        shutil.move(str(item), dest)
    archive.unlink()
    shutil.rmtree(extract_dir, ignore_errors=True)
    log(f"  data/EDS/{seq}/: {size_gb(target):.1f} GB, {sorted(p.name for p in target.iterdir())}")


def clean_up(seq: str) -> None:
    freed = 0.0
    for folder in (DATA / seq / "images", WP1_OUT / seq / "undistorted"):
        if folder.exists():
            freed += size_gb(folder)
            shutil.rmtree(folder)
    if freed:
        log(f"  clean up: RGB frames and undistorted copies deleted, {freed:.1f} GB freed")


def build_map(seq: str) -> None:
    """The WP1 notebook, cell by cell, for one sequence (runs in its own process: --_build-map)."""
    import yaml
    import torch  # noqa: F401  (before pycolmap)

    cfg = yaml.safe_load(WP1_CONFIG.read_text())
    cfg["map"].update(sequence=seq, name=None, overwrite=True)
    cfg.setdefault("e2vid_map", {})["enabled"] = False
    cfg["baseline"].update(output_dir=None, other_sequences=[], relocalize=True)
    night_cfg = WP1_OUT / "_night_configs" / f"{seq}.yaml"
    night_cfg.parent.mkdir(parents=True, exist_ok=True)
    night_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))

    from vamr.wp1.config import map_dirs, prepare_map_dirs, read_config
    cfg = read_config(night_cfg)
    images, cam = REPO_ROOT / cfg["map"]["images_dir"], cfg["map"]["camera"]
    wp1, baseline_dir = map_dirs(cfg)
    log(f"  map {cfg['map']['name']} ({cam}, device {cfg['map']['device']}) -> {wp1.relative_to(REPO_ROOT)}")

    from vamr.wp1.undistortion import undistort_dataset
    prepare_map_dirs(cfg)
    undistort_dataset(src_dir=images / "images", dst_dir=wp1, alpha=cfg["undistortion"]["alpha"], camera=cam)

    from vamr.wp1.select_frames import select_frames
    fs = cfg["frame_selection"]
    counts = select_frames(src_dir=wp1 / "undistorted", out_dir=wp1, frae_time_path=images.name, data_root=images.parent,
                           blur_threshold=fs["blur_threshold"], blur_window=fs["blur_window"],
                           baseline_threshold=fs["baseline_threshold_deg"],
                           baseline_match_threshold=fs["baseline_match_threshold"],
                           baseline_search_limit=fs["baseline_search_limit"], device=cfg["map"]["device"])
    log(f"  frames: total {counts[0]}, clean {counts[1]}, map {counts[2]}, held-out {counts[3]}")

    from vamr.wp1.extract_features import extract_features_local_global
    local_feats, _ = extract_features_local_global(images_dir=wp1 / "images", out_dir=wp1)

    from vamr.wp1.match_features import make_sfm_pairs, match_pairs
    pairs = make_sfm_pairs(method=cfg["pairs"]["method"], global_feats=wp1 / "global-feats-netvlad.h5", out_dir=wp1,
                           top_k=cfg["pairs"]["top_k"], window=cfg["pairs"]["window"])
    matches = match_pairs(pairs_path=pairs, local_feats=wp1 / "feats-superpoint-n4096-r1024.h5", out_dir=wp1)

    from vamr.wp1.build_sfm import build_sfm, write_map_report
    seed = cfg["sfm"]["random_seed"]
    model = build_sfm(sfm_dir=wp1 / "sfm", img_dir=wp1 / "images", pairs=pairs, local_feats=local_feats,
                      matches=matches, intr_txt=wp1 / "map_camera.txt",
                      mapper={**cfg["sfm"]["mapper"], "random_seed": seed},
                      mapper_options={"min_num_matches": cfg["sfm"]["min_num_matches"], "random_seed": seed})
    print(write_map_report(model, local_feats=local_feats, report_path=wp1 / "map_report.txt"), flush=True)

    from vamr.wp1.alignment import align_map
    al = cfg["alignment"]
    alignment = align_map(sfm_dir=wp1 / "sfm", out_dir=wp1 / "sfm_aligned", frames_csv=wp1 / "map_frames.csv",
                          report_path=wp1 / "alignment.txt", seq=cfg["map"]["sequence"], rot_weight=al["rot_weight"],
                          outlier_factor=al["outlier_factor"], min_outlier_error=al["min_outlier_error_m"], camera=cam)
    plot_alignment(alignment, wp1 / "figures" / "alignment_errors.png")

    try:                                             # the map is usable even if the baseline fails
        from vamr.wp1.baseline import run_baseline
        run_baseline(images_dir=wp1 / "images", map_dir=wp1, sfm_dir=wp1 / "sfm_aligned", out_dir=baseline_dir,
                     num_matched=cfg["baseline"]["num_matched"], seq=cfg["map"]["sequence"], camera=cam,
                     relocalize=True)
        print((baseline_dir / "summary_query_frames.txt").read_text(), flush=True)
    except Exception:
        traceback.print_exc()
        log("  baseline FAILED (the map itself is fine)")


def plot_alignment(alignment: dict, path: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    frame = np.array([int(Path(n).stem.split("_")[1]) for n in alignment["names"]])
    order = np.argsort(frame)
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax[0].plot(frame[order], 100 * alignment["pos_err"][order], ".-")
    ax[0].set_ylabel("position error [cm]")
    ax[1].plot(frame[order], alignment["rot_err"][order], ".-")
    ax[1].set_ylabel("rotation error [deg]")
    ax[1].set_xlabel("frame index")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def phase_maps(sequences: list[str], keep_frames: bool, rebuild: bool) -> dict[str, str]:
    result = {}
    for seq in sequences:
        log(f"=== WP1 {seq}")
        t0 = time.monotonic()
        try:
            need_frames = rebuild or not map_ok(seq)
            if (need_frames and not frames_ok(seq)) or not events_ok(seq):
                download(seq)
            if need_frames:
                code = subprocess.run([sys.executable, "-u", __file__, "--_build-map", seq], cwd=REPO_ROOT).returncode
                if code != 0 or not map_ok(seq):
                    result[seq] = f"map FAILED (exit code {code}): RGB frames kept for debugging"
                    log(f"  {result[seq]}")
                    continue
                result[seq] = "map built"
            else:
                result[seq] = "map already there"
            if not keep_frames:
                clean_up(seq)
        except Exception as error:
            traceback.print_exc()
            result[seq] = f"FAILED: {error}"
        log(f"  {seq}: {result[seq]} ({(time.monotonic() - t0) / 60:.0f} min, {free_gb():.0f} GB free)")
    return result


# ---------------------------------------------------------------------------------------------------------------------
# Phase 2: WP2 experiments
# ---------------------------------------------------------------------------------------------------------------------

def run_pilot_in_process() -> None:
    """--_pilot: A on 01_peanuts_light, 5-15 s; exit code 0 only if at least one value ran the whole chain."""
    import pandas as pd
    from vamr.wp2.experiment_configs import RESULTS_DIR, combined_results, run_experiment_file

    table_path = RESULTS_DIR / "A_window_size__01_peanuts_light_5-15s.csv"
    run_experiment_file(**PILOT)
    if not table_path.exists():
        sys.exit(1)
    table = pd.read_csv(table_path)
    print(table.to_string(), flush=True)
    pilot_dir = NIGHT_DIR / "_pilot"                 # quick tests are not committed nor mixed into A's figure
    pilot_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(table_path), pilot_dir / table_path.name)
    if combined_results("A_window_size").empty:
        for stale in (RESULTS_DIR / "A_window_size.png", RESULTS_DIR / "A_window_size_summary.csv"):
            stale.unlink(missing_ok=True)
    sys.exit(0 if (table["status"] == "ok").any() else 1)


def phase_experiments(letters: list[str], skip_pilot: bool) -> dict[str, float] | None:
    if not skip_pilot:
        log("=== WP2 pilot: A_window_size on 01_peanuts_light, 5-15 s")
        if subprocess.run([sys.executable, "-u", __file__, "--_pilot"], cwd=REPO_ROOT).returncode != 0:
            log("PILOT FAILED: the WP2 chain is broken, experiments not started (see above)")
            return None
        log("pilot OK")
    hours = {}
    for letter in letters:
        log(f"=== WP2 {letter} = {EXPERIMENTS[letter]}")
        t0 = time.monotonic()
        code = subprocess.run([sys.executable, "-u", __file__, "--_experiment", letter], cwd=REPO_ROOT).returncode
        hours[letter] = (time.monotonic() - t0) / 3600
        log(f"    {EXPERIMENTS[letter]} ended (exit code {code}) after {hours[letter]:.2f} h")
    return hours


def report(map_status: dict[str, str], letters: list[str], hours: dict[str, float] | None) -> str:
    import pandas as pd
    import yaml
    from vamr.wp2.experiment_configs import RESULTS_DIR, experiment_path

    lines = [f"Night run, finished {datetime.now():%Y-%m-%d %H:%M} ({free_gb():.0f} GB free)", "", "WP1 maps"]
    lines += [f"    {seq:24s} {state}" for seq, state in map_status.items()] or ["    (skipped)"]
    lines += [""]
    for seq, state in map_status.items():
        rep = WP1_OUT / seq / "map_report.txt"
        if rep.exists():
            lines.append(f"    {seq}: {rep.read_text().splitlines()[0]}")
    lines += ["", "WP2 experiments" + ("" if hours is not None else ": NOT RUN (pilot failed or --skip-wp2)")]
    for letter in letters if hours is not None else []:
        name = EXPERIMENTS[letter]
        lines.append(f"  {letter} {name} ({hours.get(letter, 0):.2f} h)")
        for seq in yaml.safe_load(experiment_path(name).read_text())["experiment"]["sequences"]:
            table_path = RESULTS_DIR / f"{name}__{seq}.csv"
            if not table_path.exists():
                lines.append(f"    {seq:24s} NOT RUN (missing inputs or crash: see the log)")
                continue
            status = pd.read_csv(table_path)["status"].astype(str)
            failed = status[status != "ok"]
            lines.append(f"    {seq:24s} {len(status) - len(failed)}/{len(status)} values ok"
                         + (f" | failed: {'; '.join(failed.unique())[:200]}" if len(failed) else ""))
    lines += ["", "To commit (on a branch): src/vamr/wp2/experiments/results/  (outputs/ and data/ stay out of git)"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="show what is there / missing, change nothing")
    parser.add_argument("--sequences", nargs="+", default=list(SEQUENCES), choices=list(SEQUENCES))
    parser.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS), default=DEFAULT_ORDER)
    parser.add_argument("--skip-wp1", action="store_true", help="no downloads and no maps")
    parser.add_argument("--skip-wp2", action="store_true", help="only downloads and maps")
    parser.add_argument("--skip-pilot", action="store_true")
    parser.add_argument("--keep-frames", action="store_true", help="do not delete the RGB frames after the map")
    parser.add_argument("--rebuild-maps", action="store_true", help="rebuild maps that already exist")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--_build-map", dest="build_map", help=argparse.SUPPRESS)
    parser.add_argument("--_experiment", dest="experiment", help=argparse.SUPPRESS)
    parser.add_argument("--_pilot", dest="pilot", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(REPO_ROOT)

    # worker processes
    if args.build_map:
        build_map(args.build_map)
        return
    if args.pilot:
        run_pilot_in_process()
    if args.experiment:
        import torch  # noqa: F401
        from vamr.wp2.experiment_configs import run_experiment_file
        run_experiment_file(EXPERIMENTS[args.experiment])
        return

    # main process
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    log(f"repo {REPO_ROOT} | GPU {gpu or 'NONE'} | {free_gb():.0f} GB free")
    for seq in args.sequences:
        print("    " + status_line(seq), flush=True)
    if (WP1_OUT / "sfm_aligned").exists():
        sys.exit("outputs/wp1/ still has the old layout (sfm_aligned/ loose in it): run "
                 "`python scripts/migrate_maps.py` and then `--apply` first.")
    if not (DATA / "calib.yaml").exists():
        DATA.mkdir(parents=True, exist_ok=True)
        if not args.check:
            shutil.copy2(REPO_ROOT / "calib.yaml", DATA / "calib.yaml")
        log("data/EDS/calib.yaml missing: " + ("would be copied" if args.check else "copied") + " from calib.yaml")
    to_download = [s for s in args.sequences if not args.skip_wp1 and
                   (((args.rebuild_maps or not map_ok(s)) and not frames_ok(s)) or not events_ok(s))]
    log(f"to download: {to_download or 'nothing'} ({sum(SEQUENCES[s] for s in to_download):.1f} GB of archives, "
        f"one at a time; largest needs ~{max([2.6 * SEQUENCES[s] + 2 for s in to_download] or [0]):.0f} GB free)")
    if not gpu and not args.allow_cpu and not args.check:
        sys.exit("no GPU visible to torch: maps and E2VID on CPU would take days (--allow-cpu to force)")
    if shutil.which("wget") is None and to_download:
        sys.exit("wget is missing: sudo apt install wget")
    if args.check:
        log("WP2 experiments (dry run; sequences still to download show up as missing):")
        from vamr.wp2.experiment_configs import run_experiment_file
        for letter in args.experiments:
            run_experiment_file(EXPERIMENTS[letter], dry_run=True)
        return

    t0 = time.monotonic()
    map_status = {} if args.skip_wp1 else phase_maps(args.sequences, args.keep_frames, args.rebuild_maps)
    hours = None if args.skip_wp2 else phase_experiments(args.experiments, args.skip_pilot)
    text = report(map_status, args.experiments, hours)
    NIGHT_DIR.mkdir(parents=True, exist_ok=True)
    path = NIGHT_DIR / f"night_report_{datetime.now():%Y%m%d_%H%M}.txt"
    path.write_text(text)
    print("\n" + text, flush=True)
    log(f"done in {(time.monotonic() - t0) / 3600:.1f} h, report: {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
