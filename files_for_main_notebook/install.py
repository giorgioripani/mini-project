"""Install everything the code needs, except the EDS dataset, on Windows, Linux and macOS.

    python files_for_main_notebook/install.py

Every item is checked first and installed only if it is missing, so it is safe to run again:
  1. packages    requirements.txt of this folder, into the Python that runs this script (no environment is created)
  2. E2VID       code and weights in third_party/rpg_e2vid
  3. EI-Nexus    code, checkpoints and SuperPoint cache, with the functions of scripts/setup_einexus.py
"""
import sys

if sys.version_info < (3, 10):
    sys.exit("install.py needs Python 3.10 or newer, but this is Python " + sys.version.split()[0])

import importlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from importlib import metadata
from pathlib import Path
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO / "scripts"))

import setup_einexus as einexus

REQUIREMENTS = Path(__file__).resolve().parent / "requirements.txt"
PIP_INSTALL = [sys.executable, "-m", "pip", "install", "--no-input", "--disable-pip-version-check"]
CHILD_ENV = dict(os.environ, PYTHONIOENCODING="utf-8", GIT_TERMINAL_PROMPT="0")

E2VID = REPO / "third_party" / "rpg_e2vid"
E2VID_GIT_URL = "https://github.com/uzh-rpg/rpg_e2vid.git"
E2VID_COMMIT = "d0a7c005f460f2422f2a4bf605f70820ea7a1e5f"
E2VID_WEIGHTS = E2VID / "pretrained" / "E2VID_lightweight.pth.tar"
E2VID_WEIGHTS_URL = "http://rpg.ifi.uzh.ch/data/E2VID/models/E2VID_lightweight.pth.tar"
E2VID_WEIGHTS_SHA256 = "4cfeb2c850bf48fc9fa907e969cb8a04e3c51314da2d65bdb81145ac96574128"


def run(command: list) -> None:
    """Run a command and show its output live. Raises RuntimeError with its last error line if it fails."""
    print("> " + " ".join(str(part) for part in command), flush=True)
    process = subprocess.Popen(command, cwd=REPO, env=CHILD_ENV, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    lines = []
    for line in process.stdout:
        print(line, end="", flush=True)
        if line.strip():
            lines.append(line.strip())
    if process.wait() != 0:
        errors = [line for line in lines if line.lower().startswith(("error", "fatal"))]
        raise RuntimeError((errors or lines or [f"exit code {process.returncode}"])[-1])


def read_output(command: list) -> str | None:
    """Output of a command, or None if it fails."""
    result = subprocess.run(command, cwd=REPO, env=CHILD_ENV, stdin=subprocess.DEVNULL, capture_output=True,
                            text=True, encoding="utf-8", errors="replace")
    return result.stdout if result.returncode == 0 else None


def process_item(results: list, name: str, find_problem, install) -> None:
    """Check one item, install it if find_problem() reports a problem, check it again and record the result."""
    try:
        if find_problem() is None:
            results.append((name, "already there", ""))
            return
        print(f"\n== {name}", flush=True)
        install()
        problem = find_problem()
        results.append((name, "failed", problem) if problem else (name, "installed", ""))
    except (Exception, SystemExit) as error:
        results.append((name, "failed", " ".join(str(error).split()) or type(error).__name__))


def commit_problem(folder: Path, commit: str) -> str | None:
    """What is wrong with a git clone that must be on a given commit, or None."""
    if not (folder / ".git").exists():
        return "code not found"
    head = (read_output(["git", "-C", str(folder), "rev-parse", "HEAD"]) or "unknown").strip()
    if head != commit:
        return f'on commit {head[:7]} instead of {commit[:7]}, run: git -C "{folder}" checkout {commit}'
    return None


def file_problem(path: Path, sha256: str) -> str | None:
    """What is wrong with a downloaded file, or None."""
    if not path.exists():
        return "file not found"
    return None if einexus.sha256(path) == sha256 else "wrong SHA-256"


def require_code(folder: Path) -> None:
    """Weights go inside the clone: without it, their folder would make the next git clone fail."""
    if not (folder / ".git").exists():
        raise RuntimeError(f"skipped, because the code is not in {folder}")


def download(url: str, path: Path, sha256: str) -> None:
    """Download to a .part file, verify it, then rename it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    print(f"downloading {url}", flush=True)
    with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as file:
        shutil.copyfileobj(response, file)
    if einexus.sha256(part) != sha256:
        part.unlink()
        raise RuntimeError("wrong SHA-256 after the download")
    part.replace(path)


def read_requirements() -> tuple[list, dict]:
    """The pip options of requirements.txt, and its packages as {name: line}."""
    options, packages = [], {}
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("--"):
            options += line.split()
        elif line == "-e .":
            packages["vamr"] = line
        elif "#egg=" in line:
            packages[line.split("#egg=")[1]] = line
        else:
            packages[re.split(r"==| @ ", line)[0]] = line
    return options, packages


def package_problem(name: str, line: str) -> str | None:
    """How the installed package differs from its line in requirements.txt, or None."""
    importlib.invalidate_caches()
    try:
        package = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return "not installed"

    if "==" in line:
        expected = line.split("==")[1]
        installed = package.version if "+" in expected else package.version.split("+")[0]
        return None if installed == expected else f"version {package.version} instead of {expected}"

    source = json.loads(package.read_text("direct_url.json") or "{}")
    if not line.startswith("-e "):
        commit = line.rsplit("@", 1)[1]
        installed = source.get("vcs_info", {}).get("commit_id", "unknown")
        return None if installed == commit else f"commit {installed[:7]} instead of {commit[:7]}"

    if not source.get("dir_info", {}).get("editable"):
        return "not an editable install"
    folder = Path(urllib.request.url2pathname(urlparse(source["url"]).path))
    if not folder.is_dir():
        return f"its folder {folder} does not exist"
    if line == "-e .":
        return None if folder.samefile(REPO) else f"installed from another folder: {folder}"
    problem = commit_problem(folder, line.split("#egg=")[0].rsplit("@", 1)[1])
    if problem:
        return problem
    submodules = read_output(["git", "-C", str(folder), "submodule", "status"])
    if submodules is None or any(status.startswith("-") for status in submodules.splitlines()):
        return "git submodules are missing"
    return None


def install_pinned(options: list, pinned: dict) -> dict:
    """Install the missing name==version packages, together if possible, otherwise one by one.

    All the pinned versions are passed to pip as constraints. Returns {name: pip error} for the ones that failed.
    """
    missing = [name for name, line in pinned.items() if package_problem(name, line)]
    errors = {}
    if not missing:
        return errors
    print("\n== packages: " + ", ".join(missing) + "\nPyTorch is large: this can take several minutes.", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        constraints = Path(folder) / "constraints.txt"
        constraints.write_text("\n".join(pinned.values()) + "\n", encoding="utf-8")
        pip = [*PIP_INSTALL, *options, "-c", str(constraints)]
        try:
            run([*pip, *(pinned[name] for name in missing)])
        except RuntimeError:
            print("\nInstalling them together failed, trying one by one.", flush=True)
            for name in missing:
                if package_problem(name, pinned[name]):
                    try:
                        run([*pip, pinned[name]])
                    except RuntimeError as error:
                        errors[name] = str(error)
    return errors


def install_from_source(name: str, line: str) -> None:
    """Install hloc, LightGlue or our own code. Their dependencies are already listed in requirements.txt."""
    if not line.startswith("-e "):
        run([*PIP_INSTALL, "--no-deps", "--force-reinstall", line])
        return
    run([*PIP_INSTALL, "--no-deps", "--use-pep517", "--src", str(REPO / "src"), *line.split(" ", 1)])
    if line != "-e .":
        run(["git", "-C", str(REPO / "src" / name), "submodule", "update", "--init", "--recursive"])


def install_packages(results: list) -> None:
    options, packages = read_requirements()
    pinned = {name: line for name, line in packages.items() if "==" in line}
    before = {name: package_problem(name, line) for name, line in pinned.items()}
    errors = install_pinned(options, pinned)
    for name, line in packages.items():
        if name not in pinned:
            process_item(results, name, lambda: package_problem(name, line),
                         lambda: install_from_source(name, line))
            continue
        problem = package_problem(name, line)
        if problem:
            results.append((name, "failed", errors.get(name, problem)))
        else:
            results.append((name, "installed" if before[name] else "already there", ""))


def install_e2vid(results: list) -> None:
    def install_code() -> None:
        if not (E2VID / ".git").exists():
            run(["git", "clone", E2VID_GIT_URL, str(E2VID)])
            run(["git", "-C", str(E2VID), "checkout", "--quiet", E2VID_COMMIT])

    def install_weights() -> None:
        require_code(E2VID)
        download(E2VID_WEIGHTS_URL, E2VID_WEIGHTS, E2VID_WEIGHTS_SHA256)

    process_item(results, "E2VID code", lambda: commit_problem(E2VID, E2VID_COMMIT), install_code)
    process_item(results, "E2VID weights", lambda: file_problem(E2VID_WEIGHTS, E2VID_WEIGHTS_SHA256), install_weights)


def install_checkpoint(name: str) -> None:
    """Run setup_checkpoints() of scripts/setup_einexus.py for one file, so that one failure does not stop the other."""
    require_code(einexus.EINEXUS)
    checkpoints = einexus.CHECKPOINTS
    einexus.CHECKPOINTS = {name: checkpoints[name]}
    try:
        einexus.setup_checkpoints()
    finally:
        einexus.CHECKPOINTS = checkpoints


def superpoint_path() -> Path:
    """Where torch.hub keeps SuperPoint. Asked in a new process, which sees the packages installed just now."""
    output = read_output([sys.executable, "-c", "import torch; print(torch.hub.get_dir())"])
    if output is None:
        raise RuntimeError("torch cannot be imported")
    return Path(output.strip().splitlines()[-1]) / "checkpoints" / "superpoint_v1.pth"


def install_superpoint() -> None:
    superpoint_path().unlink(missing_ok=True)
    run([sys.executable, "-c", "import sys; sys.path.append('scripts'); import setup_einexus; "
                               "setup_einexus.setup_superpoint_cache()"])


def install_einexus(results: list) -> None:
    process_item(results, "EI-Nexus code", lambda: commit_problem(einexus.EINEXUS, einexus.COMMIT),
                 einexus.setup_code)
    for name, sha256 in einexus.CHECKPOINTS.items():
        path = einexus.EINEXUS / "ckpts" / name
        process_item(results, f"EI-Nexus {name}", lambda: file_problem(path, sha256),
                     lambda: install_checkpoint(name))
    process_item(results, "SuperPoint cache", lambda: file_problem(superpoint_path(), einexus.SUPERPOINT_SHA256),
                 install_superpoint)


def print_table(results: list) -> None:
    width = max(len(name) for name, _, _ in results)
    print("\n" + "Item".ljust(width) + "  Result")
    print("-" * (width + 15))
    for name, status, reason in results:
        print(name.ljust(width) + "  " + status + (f": {reason}" if reason else ""))


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    if shutil.which("git") is None:
        sys.exit("git is not installed or not on the PATH: https://git-scm.com/downloads")
    if sys.prefix == sys.base_prefix and not (Path(sys.prefix) / "conda-meta").is_dir():
        print("WARNING: this Python is not in a virtual or conda environment, the packages go into " + sys.prefix)
    print(f"Python {sys.version.split()[0]}: {sys.executable}", flush=True)

    results = []
    install_packages(results)
    install_e2vid(results)
    install_einexus(results)
    print_table(results)
    return 1 if any(status == "failed" for _, status, _ in results) else 0


if __name__ == "__main__":
    sys.exit(main())
