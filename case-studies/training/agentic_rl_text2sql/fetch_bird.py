"""Prepare the pinned public BIRD dev inputs used by the notebook."""

import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"
_SHA256 = "cdd6d19faeb45a23970b98d3ef6c40a87987c95459c2cf12076897a60cf5a630"
_PREFIX = "dev_20240627"


# Database IDs in the pinned dev archive, independent of cached notebook rows.
_DATABASE_IDS = (
    "california_schools",
    "card_games",
    "codebase_community",
    "debit_card_specializing",
    "european_football_2",
    "financial",
    "formula_1",
    "student_club",
    "superhero",
    "thrombosis_prediction",
    "toxicology",
)


def fetch_bird_dev(
    directory: Path, *, questions_needed: bool = True, databases_needed: bool = True
) -> None:
    """Download and restore missing pinned inputs without replacing existing data."""
    questions = directory / "dev.json"
    missing_questions = questions_needed and _needs_restore(questions)
    missing_databases = []
    if databases_needed:
        for db_id in _DATABASE_IDS:
            path = Path("dev_databases") / db_id / f"{db_id}.sqlite"
            if _needs_restore(directory / path):
                missing_databases.append(path)
    if not missing_questions and not missing_databases:
        return

    with tempfile.TemporaryDirectory(dir=directory, prefix=".bird-dev-") as temp:
        root = Path(temp)
        downloaded = root / "dev.zip"
        with urllib.request.urlopen(_URL, timeout=60) as response, downloaded.open("wb") as output:
            shutil.copyfileobj(response, output)
        with downloaded.open("rb") as archive:
            if hashlib.file_digest(archive, "sha256").hexdigest() != _SHA256:
                raise ValueError("BIRD dev archive checksum mismatch")

        with zipfile.ZipFile(downloaded) as archive:
            if missing_questions:
                _restore_missing(archive, f"{_PREFIX}/dev.json", questions)
            if missing_databases:
                nested_path = archive.extract(f"{_PREFIX}/dev_databases.zip", root)
                with zipfile.ZipFile(nested_path) as nested:
                    for path in missing_databases:
                        _restore_missing(nested, path.as_posix(), directory / path)


def _needs_restore(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    if not path.is_file():
        raise FileNotFoundError(f"BIRD input exists but does not resolve to a regular file: {path}")
    return False


def _restore_missing(archive: zipfile.ZipFile, member: str, destination: Path) -> None:
    if not _needs_restore(destination):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Stage beside the destination so publication also works across mounts
    # and on filesystems without hard links.
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".bird-restore-") as staging:
        staged = Path(staging) / destination.name
        with archive.open(member) as source, staged.open("wb") as output:
            shutil.copyfileobj(source, output)
        if _needs_restore(destination):
            staged.replace(destination)
