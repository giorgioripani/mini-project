"""Tests for what WP3 records about its results (config_used.yaml, vamr.wp3.prototype). Needs no EI-Nexus and no data.

Run with:  python tests/test_wp3_config_used.py   (or `pytest tests/` if pytest is installed)
"""
import shutil
from pathlib import Path

import yaml

from vamr.maps import Map
from vamr.wp3 import prototype
from vamr.wp3.load_einexus import read_config

TMP = Path(__file__).resolve().parents[1] / "outputs" / "tests" / "wp3_config_used"
MAP = Map(name="some_map", folder=TMP / "some_map", camera="cam0", config={})


def fresh_dir() -> Path:
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    return TMP


def read(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def write(out: Path, windows_ms: list, top_k: int) -> dict:
    """What run_on_query_times records for a run of these windows, then pretend the windows finished."""
    cfg = read_config()
    windows = prototype.window_records(out, windows_ms, {"top_k": top_k, "matching": cfg["matching"]})
    prototype.write_config_used(out / "config_used.yaml", cfg, MAP, windows_ms=list(windows), top_k=top_k,
                                windows=windows)
    for w in windows_ms:
        (out / f"results_{w}ms.txt").touch()
    return read(out / "config_used.yaml")["settings"]


def test_later_windows_keep_the_earlier_ones():
    out = fresh_dir()
    write(out, [50, 20], top_k=10)
    s = write(out, [5], top_k=3)
    assert s["windows_ms"] == [5, 20, 50]
    assert {w: r["top_k"] for w, r in s["windows"].items()} == {5: 3, 20: 10, 50: 10}
    s = write(out, [20], top_k=7)  # a window that is run again gets the new settings
    assert {w: r["top_k"] for w, r in s["windows"].items()} == {5: 3, 20: 7, 50: 10}


def test_windows_without_results_are_dropped():
    out = fresh_dir()
    write(out, [20, 50], top_k=10)
    (out / "results_50ms.txt").unlink()
    assert write(out, [5], top_k=10)["windows_ms"] == [5, 20]


def test_files_without_window_records_are_understood():
    out = fresh_dir()
    cfg = read_config()
    prototype.write_config_used(out / "config_used.yaml", cfg, MAP, windows_ms=[20], top_k=4, seed=1)
    (out / "results_20ms.txt").touch()
    s = write(out, [50], top_k=10)
    assert s["windows"][20] == {"top_k": 4, "seed": 1, "matching": cfg["matching"], "keypoints": cfg["keypoints"]}


def test_records_the_sequence_really_used():
    out = fresh_dir()
    cfg = read_config()
    default = cfg["run"]["sequence"]
    prototype.write_config_used(out / "c.yaml", cfg, MAP, seq="some_sequence")
    assert read(out / "c.yaml")["config"]["run"]["sequence"] == "some_sequence"
    assert cfg["run"]["sequence"] == default  # the caller's config is not changed


def test_code_version():
    assert set(prototype.code_version()) == {"git_commit", "uncommitted_changes"}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
