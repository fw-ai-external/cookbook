from __future__ import annotations

import pytest

from training.utils.progress import progress_stop
from training.utils.termination import TerminatedBySignal


class _Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def __call__(self, event: str, /, **fields) -> None:
        self.events.append((event, fields))


@pytest.mark.parametrize(
    ("exc", "reason"),
    [
        (KeyboardInterrupt(), "ctrl_c"),
        (TerminatedBySignal("SIGINT"), "ctrl_c"),
        (TerminatedBySignal("SIGTERM"), "signal"),
        (RuntimeError("boom"), "error"),
    ],
)
def test_a_stop_is_only_a_failure_when_the_run_failed(exc: BaseException, reason: str) -> None:
    progress = _Recorder()
    progress_stop(progress, exc)
    assert progress.events[-1][0] == "stopped" and progress.events[-1][1]["reason"] == reason
    assert any(event == "error" for event, _ in progress.events) == (reason == "error")
