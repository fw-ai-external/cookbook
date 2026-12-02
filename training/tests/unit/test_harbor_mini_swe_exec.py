"""Run the real upstream command builder through the detached adapter seam."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("harbor")
from harbor.agents.installed.base import BaseInstalledAgent
from training.examples.harbor_rl.harnesses.mini_swe import agent as mini


def test_mini_swe_metadata_is_available_before_tito_opens(tmp_path: Path) -> None:
    agent = mini.ConfigurableMiniSweAgent(
        logs_dir=tmp_path,
        context_limit=4096,
        output_limit=128,
        tool_timeout_seconds=60,
    )

    info = agent.to_agent_info()
    assert info.model_info.name == "policy"
    assert info.model_info.provider == "openai"
    with pytest.raises(RuntimeError, match="authenticated TITO endpoint"):
        _ = agent.model_connection


def test_upstream_mini_swe_detaches_only_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    controller_env = {
        "OPENAI_API_KEY": "fixture-controller-openai-key",
        "OPENAI_BASE_URL": "https://fixture-controller.invalid/v1",
        "ANTHROPIC_API_KEY": "fixture-controller-anthropic-key",
    }
    for name, value in controller_env.items():
        monkeypatch.setenv(name, value)
    agent = mini.ConfigurableMiniSweAgent(
        logs_dir=tmp_path,
        context_limit=4096,
        output_limit=128,
        tool_timeout_seconds=60,
    )
    agent._policy_base_url = "http://127.0.0.1:1/v1"
    agent._policy_api_key = "test-scoped-token"
    info = agent.to_agent_info()
    assert info.model_info.name == "policy"
    assert info.model_info.provider == "openai"
    detached, direct = [], []

    async def execute(_self, environment, *, command, **kwargs):
        direct.append(command)
        return SimpleNamespace(return_code=0, stdout="", stderr="")

    async def detach(executor, environment, **kwargs):
        detached.append(kwargs)

    async def context_exhausted(_environment):
        return False

    async def terminalize(_environment, **_kwargs):
        pass

    agent._bind_policy_runtime(SimpleNamespace(
        context_exhausted=context_exhausted, terminalize=terminalize,
    ))

    monkeypatch.setattr(BaseInstalledAgent, "exec_as_agent", execute)
    monkeypatch.setattr(mini, "exec_harness", detach)
    asyncio.run(agent.run("solve the task", object(), object()))
    assert len(detached) == 1
    assert detached[0]["command"].startswith("set -o pipefail;")
    assert "mini-swe-agent --yolo" in detached[0]["command"]
    assert detached[0]["env"]["OPENAI_API_KEY"] == "test-scoped-token"
    assert detached[0]["env"]["OPENAI_BASE_URL"] == "http://127.0.0.1:1/v1"
    assert all(value not in repr(detached[0]) for value in controller_env.values())
    assert all("mini-swe-agent --yolo" not in command for command in direct)
    assert direct, "upstream config writes retain their short executor"
