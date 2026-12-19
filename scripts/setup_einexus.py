"""Set up EI-Nexus for WP3 on any OS (macOS, Linux, Windows): src/vamr/wp3/README.md, section 4.1.

    python scripts/setup_einexus.py

Safe to re-run: every step skips what is already there and correct.
  1. code         git clone of github.com/ZhonghuaYi/EI-Nexus_official into third_party/EI-Nexus, at the commit
                  WP3 was checked against (292d8fd). An existing clone is left as it is (a warning if it is on
                  another commit).
  2. checkpoints  the two MVSEC SuperPoint checkpoints into third_party/EI-Nexus/ckpts/, verified by SHA-256.
  3. SuperPoint   EI-Nexus's SuperPoint downloads superpoint_v1.pth through torch.hub the first time it is built.
                  hloc already ships the same file (byte-identical, WP3_notebook E2), so it is copied into
                  torch.hub's cache, and the first run works offline, e.g. on a cluster node.

Needs: git on the PATH and the `vamr` environment (torch, hloc). Pure Python otherwise (no curl, wget or bash).
"""
import hashlib
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EINEXUS = REPO / "third_party" / "EI-Nexus"
GIT_URL = "https://github.com/ZhonghuaYi/EI-Nexus_official.git"
COMMIT = "292d8fd2b98d86065b4fb5760ffd2f2389522b38"  # "update configs": the commit WP3 was checked against
RELEASE = "https://github.com/ZhonghuaYi/EI-Nexus_official/releases/download/v1.0%2C0/"  # tag "v1.0,0"
CHECKPOINTS = {  # file -> SHA-256 (release v1.0.0)
    "MVSEC_EI_SP_MNN_Stage1.pth": "9c846e8c01d0daeba366c10a8b4fb49447d28de7c44fc7ab304d572cda257959",
    "MVSEC_EI_SP_LG_ft_Stage2.pth": "e9896adcc2e3e5342a2fa2c8505edcd6dab1edbe6240612a5589a4c855d15e98",
}
SUPERPOINT_SHA256 = "52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def setup_code() -> None:
    if (EINEXUS / ".git").exists():
        head = subprocess.run(["git", "-C", str(EINEXUS), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        note = "" if head == COMMIT else f"  WARNING: on commit {head[:7]}, WP3 was checked against {COMMIT[:7]}"
        print(f"[code] {EINEXUS} already exists{note}")
        return
    if shutil.which("git") is None:
        sys.exit("[code] git is not installed or not on the PATH (https://git-scm.com/downloads)")
    print(f"[code] cloning {GIT_URL} -> {EINEXUS}", flush=True)
    subprocess.run(["git", "clone", GIT_URL, str(EINEXUS)], check=True)
    subprocess.run(["git", "-C", str(EINEXUS), "checkout", "--quiet", COMMIT], check=True)
    print(f"[code] checked out {COMMIT[:7]}")


def setup_checkpoints() -> None:
    ckpts = EINEXUS / "ckpts"
    ckpts.mkdir(parents=True, exist_ok=True)
    for name, expected in CHECKPOINTS.items():
        path = ckpts / name
        if path.exists() and sha256(path) == expected:
            print(f"[ckpt] {name} ok")
            continue
        part = path.with_name(name + ".part")
        print(f"[ckpt] downloading {name} ...", flush=True)
        with urllib.request.urlopen(RELEASE + name) as response, open(part, "wb") as f:
            shutil.copyfileobj(response, f)
        if sha256(part) != expected:
            part.unlink()
            sys.exit(f"[ckpt] {name}: SHA-256 mismatch after download (expected {expected[:12]}...)")
        part.replace(path)  # replace() also overwrites on Windows, unlike rename()
        print(f"[ckpt] {name} ok ({path.stat().st_size / 1e6:.1f} MB)")


def setup_superpoint_cache() -> None:
    import torch  # noqa: F401  (vamr environment)
    target = Path(torch.hub.get_dir()) / "checkpoints" / "superpoint_v1.pth"
    if target.exists():
        print(f"[superpoint] {target} ok")
        return
    try:
        import hloc
        source = (Path(hloc.__file__).resolve().parents[1] / "third_party" / "SuperGluePretrainedNetwork"
                  / "models" / "weights" / "superpoint_v1.pth")
    except ImportError:
        source = None
    if source is None or not source.exists() or sha256(source) != SUPERPOINT_SHA256:
        print("[superpoint] hloc's copy not found: torch.hub downloads it on first use (needs internet once)")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    print(f"[superpoint] copied hloc's superpoint_v1.pth -> {target}")


if __name__ == "__main__":
    setup_code()
    setup_checkpoints()
    setup_superpoint_cache()
    print("done. Check with: python tests/test_wp3_load.py")
