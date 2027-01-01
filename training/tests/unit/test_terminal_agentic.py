import json
from unittest.mock import AsyncMock

import pytest

from training.examples.rl.agentic import terminal


def test_terminal_reference(tmp_path):
    cfg = terminal.config(tmp_path, True)
    assert cfg.base_model == "accounts/fireworks/models/deepseek-v4p1-flash-1214"
    assert cfg.deployment.tokenizer_model == "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    assert cfg.trainer.training_shape_id == terminal.SHAPE
    assert terminal.SHAPE.endswith("deepseek-v4p1-flash-1214-524k-b300-lora/versions/j8lvcr8x")
    assert cfg.deployment.replica_count == 4 and cfg.lora_rank == 128
    assert cfg.completions_per_prompt == cfg.prompt_groups_per_step == 16
    assert cfg.sampling_steps_ahead == 4
    assert cfg.max_concurrency_rollout_sample == 256
    assert cfg.dppo_tv_threshold == 0.1
    assert terminal.center([1, 0, 0, 0]) == [0.75, -0.25, -0.25, -0.25]
    assert terminal.center([1, 1]) == [0, 0]
    assert cfg.adam_eps == 1e-10


def test_plan_does_not_provision(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["terminal", "--run-dir", str(tmp_path / "out")])
    monkeypatch.setattr(terminal, "launch", lambda *args: pytest.fail("provisioned"))
    terminal.main()
    assert not (tmp_path / "out").exists()


def test_versioned_task_tree(tmp_path):
    version = tmp_path / "case" / "v1"
    for name in (
        "environment/Dockerfile",
        "task.toml",
        "instruction.md",
        "tests/test.sh",
    ):
        file = version / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("task")
    assert terminal.load_tasks(tmp_path) == [
        {"id": "case", "path": str(version.resolve()), "instruction": "task"}
    ]
    (tmp_path / "case/v2").mkdir()
    (tmp_path / "case/v2/task.toml").touch()
    with pytest.raises(ValueError, match="one Harbor version"):
        terminal.load_tasks(tmp_path)


@pytest.mark.asyncio
async def test_judge_is_audit_only(monkeypatch):
    from unittest.mock import Mock

    judge = AsyncMock(return_value="FAIL")
    monkeypatch.setattr(terminal, "judge", judge)
    files = {
        terminal.TRAJECTORY: json.dumps(
            {"info": {"exit_status": "Submitted"}, "messages": []}
        ),
        "reward": "1.0",
    }
    score = await terminal.verify({}, files, Mock())
    assert score.reward == 1 and score.flags == ("possible_cheating",)
    files["reward"] = "0"
    assert (await terminal.verify({}, files, Mock())).reward == 0
    files["reward"] = ""
    assert await terminal.verify({}, files, Mock()) is None
    judge.assert_awaited_once()
