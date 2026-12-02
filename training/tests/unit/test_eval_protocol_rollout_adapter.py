import asyncio
from types import SimpleNamespace

import pytest
from eval_protocol.models import EvaluationRow, InputMetadata, Message
from eval_protocol.pytest import evaluation_test

from training.utils.rl.rollout import (
    RolloutRun,
    RolloutSample,
    default_completion_params_factory,
    get_eval_protocol_params,
    load_eval_protocol_input_rows,
    make_eval_protocol_rollout_fn_factory,
)
from training.utils.rl.rollout.turn_traces import turn_traces_to_sample


def _run(coro):
    return asyncio.run(coro)


def _only_segment(run: RolloutRun | None) -> RolloutSample:
    assert run is not None
    assert len(run.segments) == 1
    return run.segments[0]


def _sample_from_row(row: EvaluationRow) -> RolloutSample:
    reward = float((row.execution_metadata.extra or {}).get("reward", 0.0))
    return RolloutSample(
        tokens=[1, 2, 3],
        logprobs=[0.0, -0.1, -0.2],
        loss_mask=[0, 1, 1],
        reward=reward,
    )


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(char) for char in text]


def test_load_eval_protocol_input_rows_from_decorated_evaluator():
    rows = [
        EvaluationRow(input_metadata=InputMetadata(row_id="keep")),
        EvaluationRow(input_metadata=InputMetadata(row_id="drop")),
    ]

    @evaluation_test(input_rows=[rows], filtered_row_ids=["keep"])
    def evaluator(row: EvaluationRow) -> EvaluationRow:
        return row

    loaded = load_eval_protocol_input_rows(evaluator)

    assert [row.input_metadata.row_id for row in loaded] == ["keep"]
    assert loaded[0] is not rows[0]


def test_eval_protocol_adapter_invokes_processor_one_row_and_scores():
    calls: list[dict] = []

    class FakeProcessor:
        def setup(self):
            calls.append({"setup": True})

        def __call__(self, rows, config):
            calls.append({
                "row_ids": [row.input_metadata.row_id for row in rows],
                "completion_params": config.completion_params,
                "steps": config.steps,
                "semaphore_value": config.semaphore._value,
                "kwargs": config.kwargs,
            })

            async def finish():
                row = rows[0]
                row.execution_metadata.extra = {"reward": 0.25}
                return row

            return [finish()]

    input_row = EvaluationRow(input_metadata=InputMetadata(row_id="row-1"))

    @evaluation_test(
        input_rows=[[input_row]],
        completion_params=[{"model": "decorator-model", "temperature": 0.7}],
        rollout_processor=FakeProcessor(),
        rollout_processor_kwargs={"custom": "value"},
        steps=7,
    )
    def evaluator(row: EvaluationRow) -> EvaluationRow:
        row.execution_metadata.extra["reward"] = 1.0
        return row

    rollout_fn = make_eval_protocol_rollout_fn_factory(
        evaluator,
        sample_converter=_sample_from_row,
    )(
        SimpleNamespace(
            model="runtime-model",
            sample_kwargs={
                "top_p": 0.9,
                "http_timeout": 30,
                "max_seq_len": 2048,
            },
            inference_base_url="https://inference.unit.test",
        )
    )

    sample = _only_segment(_run(rollout_fn(input_row)))

    assert sample.reward == 1.0
    assert calls == [
        {"setup": True},
        {
            "row_ids": ["row-1"],
            "completion_params": {
                "model": "runtime-model",
                "temperature": 0.7,
                "top_p": 0.9,
                "api_base": "https://inference.unit.test/inference/v1",
            },
            "steps": 7,
            "semaphore_value": 1,
            "kwargs": {"custom": "value"},
        },
    ]


def test_eval_protocol_adapter_preserves_direct_route_api_base():
    @evaluation_test(
        input_rows=[[EvaluationRow(input_metadata=InputMetadata(row_id="row-1"))]],
        completion_params=[{}],
        rollout_processor=object(),
    )
    def evaluator(row: EvaluationRow) -> EvaluationRow:
        return row

    params = default_completion_params_factory(
        SimpleNamespace(
            model="runtime-model",
            inference_base_url="https://deployment.us-east-1.direct.fireworks.ai",
        ),
        get_eval_protocol_params(evaluator),
    )

    assert params["api_base"] == "https://deployment.us-east-1.direct.fireworks.ai/v1"


@pytest.mark.parametrize("evidence", ["text_only", "missing_logprob", "exact"])
def test_eval_protocol_adapter_only_converts_supplied_token_evidence(evidence):
    trace = {"prompt_ids": [11], "completion_ids": [22], "completion_logprobs": [-0.7]}

    class FakeProcessor:
        def __call__(self, rows, _config):
            row = rows[0]
            row.messages = [
                Message(role="user", content="hi"),
                Message(role="assistant", content="ok"),
            ]
            row.execution_metadata.extra = {"reward": 0.5}
            if evidence == "missing_logprob":
                row.execution_metadata.extra["token_turn_traces"] = [
                    {"prompt_ids": [11], "completion_ids": [22]}
                ]
            elif evidence == "exact":
                row.execution_metadata.extra["token_turn_traces"] = [trace]
            return [row]

    def convert(row):
        traces = row.execution_metadata.extra.get("token_turn_traces")
        if evidence == "text_only":
            assert traces is None
            return None
        return turn_traces_to_sample(traces, reward=row.execution_metadata.extra["reward"])

    input_row = EvaluationRow(input_metadata=InputMetadata(row_id="row-1"))

    @evaluation_test(input_rows=[[input_row]], rollout_processor=FakeProcessor())
    def evaluator(row: EvaluationRow) -> EvaluationRow:
        return row

    rollout_fn = make_eval_protocol_rollout_fn_factory(
        evaluator,
        sample_converter=convert,
        swallow_exceptions=False,
    )(SimpleNamespace(model="runtime-model", tokenizer=_FakeTokenizer()))

    if evidence == "missing_logprob":
        with pytest.raises(ValueError, match="output_logprobs length"):
            _run(rollout_fn(input_row))
    elif evidence == "exact":
        sample = _only_segment(_run(rollout_fn(input_row)))
        assert sample.reward == 0.5
        assert sample.tokens == [11, 22]
        assert sample.logprobs == [0.0, -0.7]
        assert sample.loss_mask == [0, 1]
    else:
        assert _run(rollout_fn(input_row)) is None


def test_eval_protocol_adapter_accepts_custom_row_factory():
    class FakeProcessor:
        def setup(self):
            pass

        def __call__(self, rows, _config):
            async def finish():
                row = rows[0]
                row.execution_metadata.extra = {"reward": 0.5}
                return row

            return [finish()]

    @evaluation_test(
        input_rows=[[EvaluationRow(input_metadata=InputMetadata(row_id="placeholder"))]],
        rollout_processor=FakeProcessor(),
    )
    def evaluator(row: EvaluationRow) -> EvaluationRow:
        return row

    def row_factory(row: dict) -> EvaluationRow:
        return EvaluationRow(input_metadata=InputMetadata(row_id=row["id"]))

    rollout_fn = make_eval_protocol_rollout_fn_factory(
        evaluator,
        row_factory=row_factory,
        sample_converter=_sample_from_row,
    )(None)

    sample = _only_segment(_run(rollout_fn({"id": "custom-row"})))

    assert sample.reward == 0.5
