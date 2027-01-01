import asyncio
import json
import sys
from types import SimpleNamespace

import pytest
from fireworks.training import sdk
from training.utils.rl.agentic import Audit, Score, agent_rollouts
from training.utils.rl.agentic import runner
from training.utils.rl.agentic.modal import _drive, _RELAY
from training.utils.rl.rollout.setup import RolloutSetup
from training.utils.rl.rollout.types import Rollout, rollout_to_prompt_group


class Renderer:
    def build_generation_prompt(self, messages):
        return sdk.ModelInput.from_ints([11, len(messages)])

    def get_stop_sequences(self):
        return []

    def parse_response(self, tokens):
        return {"role": "assistant", "content": "ok"}, True


@pytest.fixture
def setup(monkeypatch):
    async def sample(tokens, **kwargs):
        return [
            SimpleNamespace(
                full_tokens=tokens + [43, 44],
                prompt_len=len(tokens),
                sampling_logprobs=[-0.2, -0.1],
            )
        ]

    monkeypatch.setattr(runner, "build_renderer", lambda *a, **kw: Renderer())
    return RolloutSetup(
        SimpleNamespace(sample_with_prompt_tokens=sample),
        None,
        "test",
        {},
        2,
        "unused",
        "hidden-credential",
        "policy",
    )


async def two_turns(row, ctx):
    history = [{"role": "user", "content": "hidden-credential"}]
    first = await ctx.chat(history)
    ctx.record("tool", result="found", password="secret")
    history += [first.message, {"role": "user", "content": "found"}]
    return (await ctx.chat(history)).message


async def grade(row, result, ctx):
    return Score(row["reward"], {"verified": False}, ("review",))


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.asyncio
async def test_multiturn_group_audit(setup, tmp_path):
    fn = agent_rollouts(two_turns, grade, traces=tmp_path)(setup)
    runs = await asyncio.gather(
        *(fn({"reward": i}, cursor_index=4, rollout_idx=i) for i in (0, 1))
    )
    assert runs[0].metadata != runs[1].metadata
    for i, run in enumerate(runs):
        assert [s.tokens for s in run.segments] == [[11, 1, 43, 44], [11, 3, 43, 44]]
        for s in run.segments:
            assert s.loss_mask == [0, 0, 1, 1]
            assert s.logprobs == [0, 0, -0.2, -0.1]
            assert s.reward == i
        path = tmp_path / run.metadata["attempt_id"] / "events.jsonl"
        assert (
            "hidden-credential" not in path.read_text()
            and "secret" not in path.read_text()
        )
        assert events(path)[-2]["data"]["flags"] == ["review"]
    group = rollout_to_prompt_group(Rollout(runs))
    audit = Audit(tmp_path)
    assert audit.track_filter(lambda g: True)(group)
    audit.updated(7, (group,), (5,))
    rows = events(tmp_path / "groups.jsonl")
    assert [r["event"] for r in rows] == ["filter"] * 2 + ["updated"] * 2
    assert rows[-1]["advantages"] == group.advantages[2:]
    assert rows[-1]["submit_version"] == 5


@pytest.mark.asyncio
async def test_failed_retry_and_drops_survive(setup, tmp_path):
    async def fail(row, ctx):
        await two_turns(row, ctx)
        raise RuntimeError("sensitive error")

    with pytest.raises(RuntimeError):
        await agent_rollouts(fail, grade, traces=tmp_path)(setup)({})
    assert (
        await agent_rollouts(two_turns, grade, traces=tmp_path, max_turns=1)(setup)({})
        is None
    )

    async def mismatch(tokens, **kw):
        return [SimpleNamespace(full_tokens=[100], prompt_len=1)]

    setup.sampler.sample_with_prompt_tokens = mismatch
    assert await agent_rollouts(two_turns, grade, traces=tmp_path)(setup)({}) is None
    records = [events(p) for p in tmp_path.glob("*/events.jsonl")]
    assert sorted(r[-1]["data"]["status"] for r in records) == [
        "dropped",
        "dropped",
        "failed",
    ]
    assert "sensitive error" not in str(records)


@pytest.mark.asyncio
async def test_real_loopback_cli(setup, tmp_path):
    script = """
import json, os, urllib.request, pathlib
url = os.environ['OPENAI_BASE_URL'] + '/chat/completions'
messages = [{'role':'user', 'content':'task'}]
for i in range(2):
    req = urllib.request.Request(url, data=json.dumps({'messages':messages}).encode())
    with urllib.request.urlopen(req,timeout=5) as res:
        msg = json.load(res)['choices'][0]['message']
    messages += [msg, {'role':'user','content':'continue'}]
pathlib.Path('answer.txt').write_text(msg['content'])
print('finished')
"""

    async def cli(row, ctx):
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-u",
            "-c",
            _RELAY.read_text(),
            cwd=tmp_path,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )

        async def send(data):
            process.stdin.write((json.dumps(data) + "\n").encode())
            await process.stdin.drain()

        try:
            await send(
                dict(
                    argv=[sys.executable, "-c", script],
                    artifacts=["answer.txt"],
                    mini_swe=False,
                )
            )
            files = await _drive(process.stdout, send, ctx, ("answer.txt",))
            assert await process.wait() == 0
            assert files == {"answer.txt": "ok"}
            return files
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()

    run = await agent_rollouts(cli, grade, traces=tmp_path, timeout=15)(setup)(
        {"reward": 1}
    )
    assert len(run.segments) == 2


@pytest.mark.asyncio
async def test_hermes_tool_roundtrip(setup, tmp_path, monkeypatch):
    from training.examples.rl.agentic.adapters import hermes_rollouts
    from training.renderer.base import ToolCall

    def prefix(self, tools, system_prompt):
        assert tools[0]["name"] == "time"
        return [{"role": "system", "content": system_prompt}]

    monkeypatch.setattr(
        Renderer, "create_conversation_prefix_with_tools", prefix, raising=False
    )
    call = ToolCall(function=ToolCall.FunctionBody(name="time", arguments="{}"))
    monkeypatch.setattr(
        Renderer,
        "parse_response",
        lambda self, t: (
            {"role": "assistant", "content": "", "tool_calls": [call]},
            True,
        ),
    )

    async def bridge(row, folder, sample, shaped):
        msg = await sample(
            {
                "messages": [{"role": "user", "content": "time?"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "time",
                            "parameters": {},
                            "description": "clock",
                        },
                    }
                ],
            },
            0,
        )
        assert msg["tool_calls"][0]["function"] == {"name": "time", "arguments": "{}"}
        return {"passed": False, "reward": 0.5}

    run = await hermes_rollouts(bridge, tmp_path, renderer_name="fake")(setup)({})
    assert events(tmp_path / run.metadata["attempt_id"] / "events.jsonl")[-2]["data"][
        "flags"
    ] == ["positive_reward_without_pass"]


@pytest.mark.asyncio
async def test_modal_cleanup_after_failure(setup, tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    from training.utils.rl.agentic import ModalAgent

    terminate = AsyncMock()
    sandbox = SimpleNamespace(
        object_id="sb",
        terminate=SimpleNamespace(aio=terminate),
        exec=SimpleNamespace(aio=AsyncMock(side_effect=RuntimeError("launch"))),
    )
    create = AsyncMock(return_value=sandbox)
    monkeypatch.setitem(
        sys.modules,
        "modal",
        SimpleNamespace(Sandbox=SimpleNamespace(create=SimpleNamespace(aio=create))),
    )
    agent = ModalAgent(None, None, lambda row: ["demo"])
    with pytest.raises(RuntimeError, match="launch"):
        await agent_rollouts(agent, grade, traces=tmp_path)(setup)({})
    terminate.assert_awaited_once()
    assert create.await_args.kwargs["block_network"]


@pytest.mark.asyncio
async def test_ungraded_timeout_and_invalid_reward(setup, tmp_path):
    async def missing(*args):
        return None

    async def stuck(*args):
        await asyncio.sleep(5)

    assert await agent_rollouts(two_turns, missing, traces=tmp_path)(setup)({}) is None
    with pytest.raises(TimeoutError):
        await agent_rollouts(stuck, grade, traces=tmp_path, timeout=0.01)(setup)({})
    with pytest.raises(ValueError, match="non-finite"):
        await agent_rollouts(two_turns, grade, traces=tmp_path)(setup)(
            {"reward": float("nan")}
        )
    assert sorted(
        events(p)[-1]["data"]["status"] for p in tmp_path.glob("*/events.jsonl")
    ) == ["failed", "failed", "ungraded"]


@pytest.mark.asyncio
async def test_review_includes_interrupted_and_filtered_attempts(setup, tmp_path):
    from training.examples.rl.agentic.review import review

    fn = agent_rollouts(two_turns, grade, traces=tmp_path)(setup)
    group = rollout_to_prompt_group(
        Rollout([await fn({"reward": 1}) for _ in range(2)])
    )
    assert not Audit(tmp_path).track_filter(lambda g: False)(group)
    interrupted = tmp_path / "interrupted"
    interrupted.mkdir()
    (interrupted / "events.jsonl").write_text('{"event":')
    rows = list(review(tmp_path))
    assert len(rows) == 3
    assert rows[-1]["status"] == "incomplete"
    assert rows[0]["groups"][0]["accepted"] is False
    assert rows[0]["flags"] == ["review"]


@pytest.mark.asyncio
async def test_mini_swe_replay_flag_after_teardown(setup, tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, Mock
    from training.examples.rl.agentic.adapters import mini_swe_rollouts
    from training.examples.rl.agentic.review import review

    async def lines():
        yield json.dumps(["chat", {"messages": [{"role": "user", "content": "fix"}]}])
        yield json.dumps(["artifact", ["/tmp/candidate.patch", "candidate"]])
        yield json.dumps(["exit", 0])

    stdin = SimpleNamespace(write=Mock(), drain=SimpleNamespace(aio=AsyncMock()))
    process = SimpleNamespace(
        stdout=lines(), stdin=stdin, wait=SimpleNamespace(aio=AsyncMock(return_value=0))
    )
    terminate = AsyncMock()
    sandbox = SimpleNamespace(
        object_id="sb",
        terminate=SimpleNamespace(aio=terminate),
        exec=SimpleNamespace(aio=AsyncMock(return_value=process)),
    )
    monkeypatch.setitem(
        sys.modules,
        "modal",
        SimpleNamespace(
            Sandbox=SimpleNamespace(
                create=SimpleNamespace(aio=AsyncMock(return_value=sandbox))
            )
        ),
    )

    async def replay(row, patch):
        terminate.assert_awaited_once()
        assert patch == "candidate"
        return {"reward": 1, "clean_replay_passed": False, "modified_tests": True}

    fn = mini_swe_rollouts(None, None, replay, tmp_path, renderer_name="fake")(setup)
    instruction = "fix 'a' and b"
    run = await fn({"instruction": instruction})
    assert run.segments[0].reward == 1
    config, response = [json.loads(call.args[0]) for call in stdin.write.call_args_list]
    assert config["argv"][-1] == instruction
    assert "hidden-credential" not in str(config)
    assert response["choices"][0]["message"]["content"] == "ok"
    (summary,) = review(tmp_path)
    assert summary["flags"] == ["reward_outcome_disagreement", "test_changes"]


@pytest.mark.asyncio
async def test_invalid_sampling_logprob_drops_run(setup, tmp_path):
    async def sample(tokens, **kwargs):
        return [
            SimpleNamespace(
                full_tokens=tokens + [4],
                prompt_len=len(tokens),
                sampling_logprobs=[None],
            )
        ]

    setup.sampler.sample_with_prompt_tokens = sample
    assert await agent_rollouts(two_turns, grade, traces=tmp_path)(setup)({}) is None


@pytest.mark.asyncio
async def test_malformed_tool_call_never_becomes_an_answer(
    setup, tmp_path, monkeypatch
):
    from training.renderer.base import UnparsedToolCall
    from training.examples.rl.agentic.review import review

    bad = UnparsedToolCall(raw_text="bad", error="Malformed tool_calls body")
    monkeypatch.setattr(
        Renderer,
        "parse_response",
        lambda self, tokens: (
            {"role": "assistant", "content": "", "unparsed_tool_calls": [bad]},
            False,
        ),
    )
    assert await agent_rollouts(two_turns, grade, traces=tmp_path)(setup)({}) is None
    (summary,) = review(tmp_path)
    assert summary["reason"] == "malformed tool call"
    assert summary["tool_parse_errors"] == [bad.error]


@pytest.mark.asyncio
async def test_review_preserves_negative_reward_action_flags(setup, tmp_path):
    from training.examples.rl.agentic.adapters import hermes_rollouts
    from training.examples.rl.agentic.review import review

    async def bridge(row, folder, sample, shaped):
        await sample({"messages": [{"role": "user", "content": "check"}]}, 0)
        return {"reward": -1, "passed": False, "attempts": 2, "early": 1, "invalid": 1}

    run = await hermes_rollouts(bridge, tmp_path, renderer_name="fake")(setup)({})
    (summary,) = review(tmp_path)
    assert run.segments[0].reward == -1
    assert summary["flags"] == [
        "multiple_writes",
        "premature_check",
        "invalid_action_or_audit_mismatch",
    ]


@pytest.mark.asyncio
async def test_grpo_uses_only_sampled_tokens_across_turns(setup, tmp_path):
    import torch
    from training.utils.rl.algorithm import grpo
    from training.utils.rl.losses import combine_prompt_groups

    run = agent_rollouts(two_turns, grade, traces=tmp_path)(setup)
    group = rollout_to_prompt_group(
        Rollout([await run({"reward": r}) for r in (-1, 1)])
    )
    batch = combine_prompt_groups([group])
    config = grpo.GRPOConfig()
    assert len(grpo.build_datums(batch, config)) == 4
    logprobs = [torch.tensor(row, requires_grad=True) for row in batch.rollout_logprobs]
    loss, metrics = grpo.make_loss_fn(batch, config)(batch.data, logprobs)
    loss.backward()
    assert metrics["active_tokens"] == 8
    for i, values in enumerate(logprobs):
        assert values.grad[0] == 0
        assert (values.grad[1:] > 0).all() if i < 2 else (values.grad[1:] < 0).all()
