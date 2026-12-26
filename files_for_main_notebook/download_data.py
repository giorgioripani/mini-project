"""Download the chosen EDS sequences into data/EDS/, on Windows, Linux and macOS.

Used by main_notebook.ipynb, with this folder in sys.path:

    from download_data import download_sequences
    download_sequences("01_peanuts_light: yes")

A sequence that is already there is skipped, so it is safe to run again. The archives are downloaded and extracted in
data/EDS/_download/, and an interrupted download continues from there the next time.
"""
import gzip
import http.client
import shutil
import ssl
import tarfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "EDS"
TEMPORARY = DATA / "_download"
URL = "https://download.ifi.uzh.ch/rpg/eds/dataset/{name}/{name}.tgz"
SEQUENCES = ("00_peanuts_dark", "01_peanuts_light", "06_ziggy_and_fuzz", "07_ziggy_and_fuzz_hdr", "08_peanuts_running")
REQUIRED_FILES = ("events.h5", "images_timestamps.txt", "stamped_groundtruth.txt")

GB = 1e9
CHUNK = 1024 * 1024
EXTRACTED_RATIO = 1.4
SPACE_MARGIN = 1 * GB
MAX_FAILURES = 3
RETRY_SECONDS = 5
NETWORK_ERRORS = (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError, ssl.SSLError)
ARCHIVE_ERRORS = (tarfile.TarError, gzip.BadGzipFile, zlib.error, EOFError)


def read_choices(text: str) -> list[str]:
    """The sequences set to yes in a YAML text such as "01_peanuts_light: yes". Raises ValueError if it is wrong."""
    try:
        choices = yaml.load(text, Loader=yaml.BaseLoader)
    except yaml.YAMLError as error:
        raise ValueError(f"The list of sequences is not valid YAML: {error}") from None
    if not isinstance(choices, dict):
        raise ValueError('The list of sequences must have one "name: yes" or "name: no" per line.')
    for name, value in choices.items():
        if name not in SEQUENCES:
            raise ValueError(f'Unknown sequence "{name}". The sequences are: {", ".join(SEQUENCES)}.')
        if value not in ("yes", "no"):
            raise ValueError(f'{name}: write yes or no, not "{value}".')
    return [name for name, value in choices.items() if value == "yes"]


def missing_items(folder: Path) -> list[str]:
    """The files and folders that the code needs and that are not in a sequence folder."""
    missing = [name for name in REQUIRED_FILES if not (folder / name).is_file()]
    if not any((folder / "images").glob("*.png")):
        missing.append("images")
    return missing


def file_size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def check_space(needed: float) -> None:
    free = shutil.disk_usage(DATA).free
    if free < needed + SPACE_MARGIN:
        raise RuntimeError(f"not enough disk space: {(needed + SPACE_MARGIN) / GB:.1f} GB needed, "
                           f"{free / GB:.1f} GB free")


def show_progress(label: str, done: int, total: int, last_percent: int) -> int:
    """Rewrite the progress line when the percentage changes. Returns the percentage shown."""
    percent = 100 * done // total
    if percent != last_percent:
        print(f"\r  {label}: {done / GB:.2f} / {total / GB:.2f} GB ({percent}%)", end="", flush=True)
    return percent


def fetch(url: str, part: Path) -> bool:
    """Open one connection and continue the .part file from its end. Returns True if the file is complete."""
    done = file_size(part)
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as error:
        if error.code != 416:
            raise RuntimeError(f"the server answered {error.code} {error.reason} for {url}") from None
        if error.headers.get("Content-Range") == f"bytes */{done}":
            return True
        part.unlink()
        return False

    with response:
        if response.status != 206:
            done = 0
        total = done + int(response.headers["Content-Length"])
        check_space(total - done + EXTRACTED_RATIO * total)
        percent = -1
        with open(part, "ab" if done else "wb") as file:
            while chunk := response.read(CHUNK):
                file.write(chunk)
                done += len(chunk)
                percent = show_progress("download", done, total, percent)
    print()
    return done == total


def download(url: str, archive: Path) -> None:
    """Download to a .part file, reconnecting if the connection drops, then rename it."""
    part = archive.with_name(archive.name + ".part")
    failures = 0
    while True:
        before = file_size(part)
        reason = "the connection was closed"
        try:
            if fetch(url, part):
                part.replace(archive)
                return
        except NETWORK_ERRORS as error:
            reason = str(getattr(error, "reason", error)) or type(error).__name__
        failures = 0 if file_size(part) > before else failures + 1
        if failures == MAX_FAILURES:
            raise RuntimeError(f"download stopped at {file_size(part) / GB:.2f} GB, run again to continue: {reason}")
        print(f"\n  {reason}, trying again in {RETRY_SECONDS} s", flush=True)
        time.sleep(RETRY_SECONDS)


def extract(archive: Path, folder: Path) -> None:
    """Extract the regular files of a .tgz and verify its checksum. Links such as times.txt are skipped."""
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir()
    size = file_size(archive)
    check_space(EXTRACTED_RATIO * size)
    percent = -1
    with open(archive, "rb") as raw, gzip.GzipFile(fileobj=raw) as unzipped:
        with tarfile.open(fileobj=unzipped, mode="r|") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                path = folder / member.name
                if not path.resolve().is_relative_to(folder.resolve()):
                    raise RuntimeError(f"unsafe path in the archive: {member.name}")
                path.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, open(path, "wb") as file:
                    while chunk := source.read(CHUNK):
                        file.write(chunk)
                        percent = show_progress("extract", raw.tell(), size, percent)
        while unzipped.read(CHUNK):
            pass
    print()


def move_sequence(source: Path, target: Path) -> None:
    """Move the extracted files to the sequence folder.

    The items missing in the target are moved last, so an interrupted move never looks like a complete sequence.
    """
    target.mkdir(exist_ok=True)
    missing = missing_items(target)
    for item in sorted(source.iterdir(), key=lambda item: item.name in missing):
        destination = target / item.name
        if destination.is_dir():
            shutil.rmtree(destination)
        item.replace(destination)


def install_sequence(name: str) -> None:
    """Download, extract and move one sequence, then delete its temporary files."""
    TEMPORARY.mkdir(exist_ok=True)
    archive, folder = TEMPORARY / f"{name}.tgz", TEMPORARY / name
    if not archive.exists():
        download(URL.format(name=name), archive)
    try:
        extract(archive, folder)
    except ARCHIVE_ERRORS as error:
        archive.unlink()
        shutil.rmtree(folder)
        raise RuntimeError(f"the archive was damaged and has been deleted, run again: {error}") from None

    events = next(folder.rglob("events.h5"), None)
    missing = missing_items(events.parent) if events else ["events.h5"]
    if missing:
        raise RuntimeError(f"not in the archive: {', '.join(missing)} (see {folder})")
    move_sequence(events.parent, DATA / name)
    shutil.rmtree(folder)
    archive.unlink()
    if not any(TEMPORARY.iterdir()):
        TEMPORARY.rmdir()


def print_table(results: list[tuple[str, str]]) -> None:
    width = max(len(name) for name in SEQUENCES)
    print("\n" + "Sequence".ljust(width) + "  Result")
    print("-" * (width + 15))
    for name, result in results:
        print(name.ljust(width) + "  " + result)


def download_sequences(text: str) -> None:
    """Make sure that every sequence set to yes in the YAML text is in data/EDS/, together with calib.yaml.

    Sequences set to no are not touched. If one fails the others continue, and RuntimeError is raised at the end.
    """
    names = read_choices(text)
    DATA.mkdir(parents=True, exist_ok=True)
    if not (DATA / "calib.yaml").exists():
        shutil.copyfile(REPO / "calib.yaml", DATA / "calib.yaml")
    if not names:
        print("No sequence is set to yes.")
        return

    results, failed = [], []
    for name in names:
        if not missing_items(DATA / name):
            results.append((name, "already there"))
            continue
        print(f"\n{name}", flush=True)
        try:
            install_sequence(name)
            results.append((name, "downloaded"))
        except Exception as error:
            failed.append(name)
            results.append((name, "failed: " + (" ".join(str(error).split()) or type(error).__name__)))
    print_table(results)
    if failed:
        raise RuntimeError(f"Not downloaded: {', '.join(failed)}. See the table above.")
