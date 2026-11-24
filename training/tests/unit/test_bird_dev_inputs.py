"""Verify recovery of the BIRD inputs used by the text-to-SQL notebook."""

import hashlib
import importlib.util
import io
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile

import pytest


@pytest.fixture
def bird_downloader(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    source = Path(__file__).resolve().parents[2] / "case-studies/agentic_rl_text2sql/fetch_bird_dev.py"
    spec = importlib.util.spec_from_file_location("fetch_bird_dev", source)
    assert spec is not None and spec.loader is not None
    downloader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(downloader)

    nested = io.BytesIO()
    with ZipFile(nested, "w") as archive:
        archive.writestr("dev_databases/existing/existing.sqlite", b"archive copy")
        archive.writestr("dev_databases/missing/missing.sqlite", b"restored copy")
    bundle = io.BytesIO()
    with ZipFile(bundle, "w") as archive:
        archive.writestr(f"{downloader._PREFIX}/dev.json", b'[{"question": "Example"}]')
        archive.writestr(f"{downloader._PREFIX}/dev_databases.zip", nested.getvalue())
    payload = bundle.getvalue()
    monkeypatch.setattr(downloader, "_DATABASE_IDS", ("existing", "missing"))
    monkeypatch.setattr(downloader, "_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(downloader.urllib.request, "urlopen", lambda url, *, timeout: io.BytesIO(payload))
    return downloader


def test_partial_bird_recovery_without_hardlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bird_downloader: ModuleType) -> None:
    def reject_hardlink(self: Path, target: Path) -> None:
        raise OSError("filesystem does not support hard links")

    monkeypatch.setattr(Path, "hardlink_to", reject_hardlink)
    existing = tmp_path / "dev_databases/existing/existing.sqlite"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"local copy")
    bird_downloader.fetch_bird_dev(tmp_path)

    assert (tmp_path / "dev.json").read_bytes() == b'[{"question": "Example"}]'
    assert existing.read_bytes() == b"local copy"
    assert (tmp_path / "dev_databases/missing/missing.sqlite").read_bytes() == b"restored copy"
    assert not list(tmp_path.rglob(".bird-restore-*"))


def test_bird_recovery_preserves_dangling_link(tmp_path: Path, bird_downloader: ModuleType) -> None:
    questions = tmp_path / "dev.json"
    target = tmp_path / "external" / "questions.json"
    questions.symlink_to(target)

    with pytest.raises(FileNotFoundError, match="does not resolve to a regular file"):
        bird_downloader.fetch_bird_dev(tmp_path)

    assert questions.is_symlink()
    assert questions.readlink() == target
    assert not target.exists()


def test_cached_bird_rows_recover_databases_with_unavailable_questions(
    tmp_path: Path, bird_downloader: ModuleType
) -> None:
    questions = tmp_path / "dev.json"
    target = tmp_path / "external" / "questions.json"
    questions.symlink_to(target)

    bird_downloader.fetch_bird_dev(tmp_path, questions_needed=False)

    assert questions.is_symlink()
    assert questions.readlink() == target
    assert not target.exists()
    assert (tmp_path / "dev_databases/missing/missing.sqlite").read_bytes() == b"restored copy"
