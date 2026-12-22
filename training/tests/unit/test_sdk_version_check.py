"""An old Training SDK fails with an upgrade command, shown on the run page too."""

import json
import tomllib
from contextlib import ExitStack
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from training.recipes.experiment import async_rl_loop_serverless
from training.utils import progress as progress_module
from training.utils import serverless as serverless_utils
from training.utils.errors import DatasetError, SdkVersionError
from training.utils.run_page import render_run_page

_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def _installed(monkeypatch: pytest.MonkeyPatch, version: str | None) -> None:
    def fake_version(name: str) -> str:
        assert name == "fireworks-ai"
        if version is None:
            raise metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setattr(serverless_utils.metadata, "version", fake_version)


def test_minimum_matches_the_pyproject_floor() -> None:
    deps = tomllib.loads(_PYPROJECT.read_text())["project"]["dependencies"]
    floor = next(d for d in deps if d.startswith("fireworks-ai>="))
    assert floor.split(">=", 1)[1].split(",", 1)[0] == serverless_utils.MIN_TRAINING_SDK_VERSION


def test_an_older_sdk_names_the_versions_and_the_training_pythons_upgrade_command(monkeypatch) -> None:
    _installed(monkeypatch, "1.2.47")
    monkeypatch.setattr(serverless_utils.sys, "platform", "linux")
    monkeypatch.setattr(serverless_utils.sys, "executable", "/work/my train/.venv/bin/python")
    with pytest.raises(SdkVersionError) as raised:
        serverless_utils.require_training_sdk()
    assert str(raised.value).splitlines() == [
        "fireworks-ai 1.2.47 is installed; this cookbook needs 1.2.48 or later. "
        "Upgrade it for the Python that runs training, then rerun:",
        "  '/work/my train/.venv/bin/python' -m pip install -U 'fireworks-ai>=1.2.48,<2'",
        "  With uv: uv pip install --python '/work/my train/.venv/bin/python' -U 'fireworks-ai>=1.2.48,<2'",
    ]


def test_on_windows_each_shell_gets_a_labeled_command_on_its_own_line(monkeypatch) -> None:
    _installed(monkeypatch, "1.2.47")
    monkeypatch.setattr(serverless_utils.sys, "platform", "win32")
    monkeypatch.setattr(serverless_utils.sys, "executable", r"C:\Users\o'neil\.venv\Scripts\python.exe")
    with pytest.raises(SdkVersionError) as raised:
        serverless_utils.require_training_sdk()
    lines = str(raised.value).splitlines()
    assert lines[1:] == [
        r"  PowerShell: & 'C:\Users\o''neil\.venv\Scripts\python.exe' -m pip install -U 'fireworks-ai>=1.2.48,<2'",
        r'  Command Prompt or Git Bash: "C:\Users\o'
        + "'"
        + r'neil\.venv\Scripts\python.exe" -m pip install -U "fireworks-ai>=1.2.48,<2"',
        r'  With uv: uv pip install --python "C:\Users\o'
        + "'"
        + r'neil\.venv\Scripts\python.exe" -U "fireworks-ai>=1.2.48,<2"',
    ]


@pytest.mark.parametrize("version", ["1.2.48", "1.2.49", "1.3.0a1", None, "not-a-version"])
def test_a_new_enough_or_unknown_sdk_passes(monkeypatch, version) -> None:
    _installed(monkeypatch, version)
    serverless_utils.require_training_sdk()


def test_a_prerelease_of_the_minimum_is_too_old(monkeypatch) -> None:
    _installed(monkeypatch, "1.2.48a1")
    with pytest.raises(SdkVersionError):
        serverless_utils.require_training_sdk()


def test_serverless_setup_checks_before_creating_a_session(monkeypatch) -> None:
    _installed(monkeypatch, "1.2.47")
    service_cls = MagicMock()
    monkeypatch.setattr(serverless_utils, "FiretitanServiceClient", service_cls)
    cfg = SimpleNamespace(lora_rank=8, max_seq_len=512, base_model="accounts/fireworks/models/m")
    with pytest.raises(SdkVersionError), ExitStack() as stack:
        serverless_utils.setup_serverless_training(
            cfg, api_key="unused", base_url="https://api.example.test", additional_headers=None, stack=stack
        )
    service_cls.assert_not_called()


def test_serverless_rl_checks_before_creating_a_service(monkeypatch) -> None:
    _installed(monkeypatch, "1.2.47")
    service_cls = MagicMock()
    monkeypatch.setattr(async_rl_loop_serverless, "FiretitanServiceClient", service_cls)
    with pytest.raises(SdkVersionError):
        async_rl_loop_serverless._make_service("unused", "https://api.example.test")
    service_cls.assert_not_called()


@pytest.mark.parametrize("error", [SdkVersionError("fireworks-ai 1.2.42 is installed."), DatasetError("bad row 3")])
def test_a_config_error_puts_its_own_message_on_the_page(tmp_path, error) -> None:
    def train(config, *, progress_fn):
        raise error

    with pytest.raises(type(error)):
        progress_module.run_with_progress(train, object(), run_dir=tmp_path, method="sft", title="SFT")
    events = [json.loads(line) for line in (tmp_path / "progress.jsonl").read_text().splitlines()]
    assert events[-2] == {**events[-2], "event": "error", "kind": "config", "message": str(error)}
    assert "hint" not in events[-2]
    assert events[-1]["reason"] == "error"


def test_other_errors_show_their_text_and_the_page_points_to_the_terminal_for_the_traceback(tmp_path) -> None:
    def train(config, *, progress_fn):
        raise TypeError("create_lora_training_client() got an unexpected keyword argument 'training_tier'")

    with pytest.raises(TypeError):
        progress_module.run_with_progress(train, object(), run_dir=tmp_path, method="sft", title="SFT")
    events = [json.loads(line) for line in (tmp_path / "progress.jsonl").read_text().splitlines()]
    error = events[-2]
    assert error["message"] == "The run failed (TypeError)."
    assert error["detail"] == "create_lora_training_client() got an unexpected keyword argument 'training_tier'"
    page = render_run_page([], title="t")
    assert "The full traceback is in the terminal where the run started." in page


def test_long_error_text_is_capped_and_empty_text_is_left_out(tmp_path) -> None:
    for name, error in (("long", RuntimeError("x" * 5000)), ("empty", RuntimeError())):
        def train(config, *, progress_fn, error=error):
            raise error

        with pytest.raises(RuntimeError):
            progress_module.run_with_progress(train, object(), run_dir=tmp_path / name, method="sft", title="SFT")
    long_error = [json.loads(line) for line in (tmp_path / "long" / "progress.jsonl").read_text().splitlines()][-2]
    assert len(long_error["detail"]) == 2000 and long_error["detail"].endswith("…")
    empty_error = [json.loads(line) for line in (tmp_path / "empty" / "progress.jsonl").read_text().splitlines()][-2]
    assert "detail" not in empty_error


def test_the_page_keeps_line_breaks_in_an_error_message() -> None:
    page = render_run_page([], title="t")
    notice_css = page.split(".notice{", 1)[1].split("}", 1)[0]
    assert "white-space:pre-wrap" in notice_css
    assert '<div class="notice"><b>${esc(err.message)}</b>' in page
