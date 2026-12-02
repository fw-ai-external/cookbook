"""Exercise the actual shell wrapper used by installed Harbor harnesses."""

import subprocess
from pathlib import Path

import pytest

from training.examples.harbor_rl.harnesses.exec import harness_command


@pytest.mark.parametrize("driver_status", [0, 7])
def test_harness_keepalive_preserves_exit_status(
    tmp_path: Path, driver_status: int,
) -> None:
    command = harness_command(
        f"exit {driver_status}",
        status_path=str(tmp_path / "status"),
        log_path=str(tmp_path / "agent.log"),
    )
    result = subprocess.run(["/bin/bash", "-c", command], capture_output=True, timeout=10)
    assert result.returncode == driver_status
    assert (tmp_path / "status").read_text() == f"{driver_status}\n"
