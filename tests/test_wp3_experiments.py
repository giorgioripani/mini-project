"""Tests for the WP3 experiment runner (vamr.wp3.experiments): test list, query subsets, variants, moving WP2 results.
Needs no data, no maps and no EI-Nexus weights.

Run with:  python tests/test_wp3_experiments.py   (or `pytest tests/` if pytest is installed)
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from vamr.wp3 import experiments as ex
from vamr.wp3.load_einexus import read_config

TMP = Path(__file__).resolve().parents[1] / "outputs" / "tests" / "wp3_experiments"


def fresh_dir() -> Path:
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    return TMP


def test_the_repo_test_list_is_valid():
    exp = ex.read_experiments()
    assert exp["windows_ms"] and all(isinstance(w, int) for w in exp["windows_ms"])
    for t in exp["tests"]:
        assert {"name", "map", "wp2_run"} <= set(t)


def test_duplicate_names_are_refused():
    path = fresh_dir() / "exp.yaml"
    path.write_text(yaml.safe_dump({"windows_ms": [20], "tests": [{"name": "A", "map": "m", "wp2_run": "r"}] * 2}))
    try:
        ex.read_experiments(path)
    except ValueError:
        return
    raise AssertionError("duplicate test names accepted")


def test_subset_keeps_one_query_per_step():
    t = np.array([0.00, 0.04, 0.09, 0.10, 0.13, 0.21, 0.24, 0.30, 0.55])
    assert ex.subset_indices(t, 0.1) == [0, 3, 5, 7, 8]  # 0.0, then the first at/after 0.1, 0.2, 0.3, then 0.55
    assert ex.subset_indices(t, 1.0) == [0]


def test_variant_names():
    cfg = read_config()
    cfg["matching"].update(matcher="mnn", top_k_frames=10, map_frames="all", rank_by="inliers", verify_frames="all")
    assert ex.variant_name(cfg) is None  # the default results folder
    cfg["matching"].update(matcher="lightglue")
    cfg["matching"]["lightglue_frames"] = 20
    assert ex.variant_name(cfg) == "lightglue_top10_from20"
    cfg["matching"]["rank_by"] = "matches"
    assert ex.variant_name(cfg) == "lightglue_top10_from20_matches"
    cfg["matching"]["rank_by"] = "inliers"
    cfg["matching"].update(matcher="mnn", top_k_frames=20, map_frames=4)
    assert ex.variant_name(cfg) == "mnn_top20_stride4"
    cfg["matching"].update(matcher="mnn", top_k_frames=10, map_frames="all", rank_by="inliers", verify_frames="all")
    assert ex.variant_name(cfg) is None
    cfg["matching"]["rank_by"] = "matches"
    assert ex.variant_name(cfg) == "mnn_top10_matches"
    cfg["matching"].update(rank_by="inliers", verify_frames=50)
    assert ex.variant_name(cfg) == "mnn_top10_inliers50"


def test_frame_ranking_settings():
    from vamr.wp3.prototype import frame_ranking, lightglue_shortlist
    cfg = read_config()
    cfg["matching"].update(rank_by="matches", verify_frames="all")
    assert frame_ranking(cfg) == {"rank_by": "matches", "verify_frames": None}
    cfg["matching"].update(rank_by="inliers", verify_frames=50)
    assert frame_ranking(cfg) == {"rank_by": "inliers", "verify_frames": 50}
    for bad in ({"rank_by": "score"}, {"rank_by": "inliers", "verify_frames": 0}):
        cfg["matching"].update(bad)
        try:
            frame_ranking(cfg)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
    cfg["matching"].update(matcher="mnn", lightglue_frames=20)
    assert lightglue_shortlist(cfg) is None
    cfg["matching"]["matcher"] = "lightglue"
    assert lightglue_shortlist(cfg) == 20


def make_run(root: Path, name: str, n: int, t0: float = 100.0) -> Path:
    run = root / name
    (run / "images" / "query_e2vid").mkdir(parents=True)
    names = [f"query_e2vid/{i:06d}.png" for i in range(n)]
    for q in names:
        (run / "images" / q).write_bytes(b"png")
    pd.DataFrame({"name": names, "t_start": t0 + np.arange(n) * 0.04 - 0.01, "t_end": t0 + np.arange(n) * 0.04,
                  "n_events": 1000}).to_csv(run / "query_times.csv", index=False)
    (run / "queries_with_intrinsics.txt").write_text("".join(f"{q} OPENCV 640 480 1 1 1 1 0 0 0 0\n" for q in names))
    (run / "config_used.yaml").write_text(yaml.safe_dump({"run": {"name": name, "sequence": "some_seq"},
                                                         "rectification": {"where": "none"}}))
    return run


def test_prepare_run_makes_a_subset_once():
    root = fresh_dir()
    make_run(root, "source", 26)  # 26 queries, 0.04 s apart = 1.0 s
    test = {"name": "T", "map": "m", "wp2_run": "sub", "subset_of": {"run": "source", "every_s": 0.2}}
    run = ex.prepare_run(test, runs_dir=root)
    q = pd.read_csv(run / "query_times.csv")
    assert len(q) == 6 and len(list((run / "images" / "query_e2vid").glob("*.png"))) == 6
    assert len((run / "queries_with_intrinsics.txt").read_text().splitlines()) == 6
    cfg = yaml.safe_load((run / "config_used.yaml").read_text())
    assert cfg["subset_of"] == {"run": "source", "one_query_every_s": 0.2, "queries": 6, "of": 26}
    assert cfg["run"] == {"name": "sub", "sequence": "some_seq"}
    (run / "marker").touch()
    assert ex.prepare_run(test, runs_dir=root) == run and (run / "marker").exists()  # not made again


def test_results_localized_in_another_map_are_moved():
    root = fresh_dir()
    run = make_run(root, "run", 3)
    for name in ("results_ours.txt", "results_ours.txt_logs.pkl", "pairs-loc-netvlad10.txt"):
        (run / name).write_text("x")
    (run / "localization_used.yaml").write_text(yaml.safe_dump({"map": {"name": "old_map"}}))
    assert ex.wp2_map(run) == "old_map"
    target = ex.archive_wp2_results(run)
    assert target == run / "localization_old_map" and ex.wp2_results(run) is None
    assert sorted(p.name for p in target.iterdir()) == ["localization_used.yaml", "pairs-loc-netvlad10.txt",
                                                        "results_ours.txt", "results_ours.txt_logs.pkl"]
    assert (run / "query_times.csv").exists()  # the run itself stays


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
