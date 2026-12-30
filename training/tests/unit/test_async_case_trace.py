"""Exercise the real serverless scheduler and publisher using the cookbook's fake transport."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from pathlib import Path

import pytest

from training.recipes.experiment import async_rl_loop_serverless as loop
from training.tests.unit.test_async_rl_loop_serverless import _Service, _patch_runtime
from training.utils.rl.async_rl.case_trace import CaseTrace
from training.utils.rl.losses import has_reward_variance
from training.utils.rl.rollout import RolloutRun, RolloutSample


@pytest.fixture(autouse=True)
def local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def read(path="trace.jsonl"):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


class Trial:
    """An independent ID is encoded in fake trainer tokens, never read from the trace."""

    def __init__(self, monkeypatch):
        self.service = _Service()
        _patch_runtime(monkeypatch, self.service)
        self.metrics = []
        monkeypatch.setattr(loop, "log_metrics", lambda metrics, **kw: self.metrics.append(dict(metrics)))
        self.calls = Counter()
        self.reverse = asyncio.Event()
        self.oracle = {}
        self.batches = []
        self.evaluated = []
        self.meta = []
        trainer = self.service.training_client
        optim = trainer.optim_step
        self.seen = 0

        def capture(*args, **kwargs):
            requests = trainer.forward_backward_calls
            self.batches.append(
                [datum.model_input.to_ints()[0] - 100 for data, _, _ in requests[self.seen :] for datum in data]
            )
            self.seen = len(requests)
            return optim(*args, **kwargs)

        monkeypatch.setattr(trainer, "optim_step", capture)

    async def rollout(self, row, *, sample_index, epoch=0, cursor_index=-1, evaluation=False, **kw):
        key = (cursor_index, sample_index)
        if evaluation:
            self.evaluated.append(row["id"])
            token = 99
        else:
            self.calls[key] += 1
            token = len(self.oracle)
            self.oracle[token] = (row["id"], cursor_index, epoch, sample_index)
        mode = row.get("mode")
        if mode == "retry" and sample_index == 1 and self.calls[key] == 1:
            return None
        if mode == "missing" or (mode == "partial" and sample_index == 2):
            return None
        if mode == "retry" and self.calls[key] == 2 and sample_index == 0:
            await asyncio.wait_for(self.reverse.wait(), 5.0)
        reward = {"positive": 1.0, "negative": 0.0}.get(mode, float(sample_index % 2))
        if "hits" in row:
            reward = float(sample_index < row["hits"][epoch])
        if mode == "invalid" and sample_index == 2:
            from training.utils.rl.router_replay import reference_gaps

            routes = reference_gaps(1)  # wrong length; rejected by the real producer
        else:
            routes = None
        metadata = {"private": "NEVER_COPY"}
        self.meta.append(metadata)
        return RolloutRun(
            segments=[
                RolloutSample(
                    tokens=[100 + token, 10, 11],
                    logprobs=[0.0, -0.1, -0.2],
                    loss_mask=[0, 1, 1],
                    reward=reward,
                    routing_matrices=routes,
                )
                for _ in range(2 if mode == "multi" else 1)
            ],
            metadata=metadata,
            run_id="reused",
        )

    def run(self, rows, *, path="trace.jsonl", evaluate=False, **config):
        async def evaluation(step, fn):
            await fn({"id": "holdout"}, sample_index=0)
            return {"eval/score": 1.0}

        options = dict(
            completions_per_prompt=2,
            min_group_size=2,
            prompt_groups_per_step=2,
            max_incomplete_group_retries=0,
            save_final_checkpoint=False,
        )
        return loop.main(
            loop.Config(**(options | config)),
            rows=rows,
            rollout_fn_factory=lambda _: self.rollout,
            dynamic_filter_fn=has_reward_variance,
            evaluation_fn=evaluation if evaluate else None,
            **({"case_trace_path": path} if path is not None else {}),
        )

    def check(self, path="trace.jsonl"):
        events = read(path)
        assert all(e["event"] != "unresolved" for e in events)
        assert "NEVER_COPY" not in Path(path).read_text()
        assert all(m == {"private": "NEVER_COPY"} for m in self.meta)
        published = [e for e in events if e["event"] == "published"]
        metrics = [m for m in self.metrics if "rollout/filtered_samples" in m]
        attempts = {}
        for e in events:
            if e["event"] == "pending":
                continue
            for row in e["rows"] if "rows" in e else [e["row"]]:
                for d in row["draws"]:
                    assert d["attempt"] not in attempts
                    attempts[d["attempt"]] = d
                    assert self.oracle[d["attempt"]] == (
                        row["case_id"],
                        row["cursor"],
                        row["epoch"],
                        d["sample"],
                    )
        assert set(attempts) == set(self.oracle)
        for step, (e, tokens, m) in enumerate(zip(published, self.batches, metrics, strict=True), 1):
            assert e["step"] == m["rollout/step"] == step
            assert e["trained_against_version"] == step - 1
            members = [a for row in e["rows"] for a in row["members"]]
            assert members == [
                a
                for p in events
                if p["event"] == "pending" and p["step"] == step
                for row in p["rows"]
                for a in row["members"]
            ]
            assert tokens == [a for a in members for _ in range(attempts[a]["segments"])]
            assert len(members) == m["rollout/filtered_samples"]
            assert sum(attempts[a]["reward"] for a in members) / len(members) == pytest.approx(
                m["rollout/filtered_reward"]
            )
        return published


def test_reordered_epochs_repeated_ids_and_eval(monkeypatch):
    t = Trial(monkeypatch)
    rows = [{"id": k} for k in (0, "B", "C", "B", "E", "F", "G")]
    t.run(
        rows,
        epochs=2,
        shuffle=True,
        seed=0,
        random_rollout_buffer=True,
        sampling_steps_ahead=2,
        prompt_groups_per_step=3,
        evaluate=True,
    )
    published = t.check()
    seen = [r for e in published for r in e["rows"]]
    assert [r["cursor"] for r in seen] != list(range(14))
    exclusions = [e for e in read() if e["event"] == "excluded"]
    assert exclusions and all(e["reason"] == "stale" for e in exclusions)
    excluded = [e["row"] for e in exclusions]
    evaluated_rows = seen + excluded
    assert sorted(r["cursor"] for r in evaluated_rows) == list(range(14))
    assert {r["cursor"] for r in excluded}.isdisjoint(r["cursor"] for r in seen)
    assert Counter((r["epoch"], r["case_id"]) for r in evaluated_rows) == Counter(
        (epoch, r["id"]) for epoch in (0, 1) for r in rows
    )
    assert t.evaluated and set(t.evaluated) == {"holdout"}


def test_retry_same_reward_reversed_completion_and_exclusions(monkeypatch):
    from training.utils.rl.rollout.group_assembler import GroupAssembler

    t = Trial(monkeypatch)
    add_run = GroupAssembler.add_run

    def release_after_assembly(self, row_id, run):
        result = add_run(self, row_id, run)
        case, _, _, sample = t.oracle[run.segments[0].tokens[0] - 100]
        if case == "retry" and sample == 1:
            t.reverse.set()
        return result

    monkeypatch.setattr(GroupAssembler, "add_run", release_after_assembly)
    t.run(
        [{"id": k, "mode": k} for k in ("retry", "positive", "negative", "multi", "missing")],
        max_incomplete_group_retries=1,
    )
    published = t.check()
    assert {e["row"]["case_id"]: e["reason"] for e in read() if e["event"] == "excluded"} == {
        "positive": "filter",
        "negative": "filter",
        "missing": "none",
    }
    retry = next(r for e in published for r in e["rows"] if r["case_id"] == "retry")
    assert len(retry["draws"]) == 4
    assert [t.oracle[a][-1] for a in retry["members"]] == [1, 0]
    assert all(d["attempt"] not in retry["members"] for d in retry["draws"] if d.get("superseded"))
    assert sum(map(len, t.batches)) == 6  # four logical draws, six actual segments


@pytest.mark.parametrize("mode,reason", [("partial", "dropped"), ("invalid", "invalid_routing")])
def test_partial_group(monkeypatch, mode, reason):
    t = Trial(monkeypatch)
    t.run([{"id": 0, "mode": mode}], completions_per_prompt=3)
    row = t.check()[0]["rows"][0]
    assert len(row["members"]) == 2 and len(row["draws"]) == 3
    assert [d["result"] for d in row["draws"] if d["attempt"] not in row["members"]] == [reason]


def test_disabled_is_identical(monkeypatch):
    rows = [{"id": 0}, {"id": 1}]
    plain = Trial(monkeypatch)
    plain.run(rows, path=None)
    assert not Path("trace.jsonl").exists()
    tracked = Trial(monkeypatch)
    tracked.run(rows)
    tracked.check()
    assert tracked.batches == plain.batches

    # The SDK's TensorData uses identity equality. Compare the submitted values and their shapes.
    def inputs(trial):
        return [
            (
                [
                    (
                        d.model_input,
                        {k: (v.dtype, v.shape, v.to_numpy().tobytes()) for k, v in d.loss_fn_inputs.items()},
                    )
                    for d in data
                ],
                loss,
                cfg,
            )
            for data, loss, cfg in trial.service.training_client.forward_backward_calls
        ]

    assert inputs(tracked) == inputs(plain)
    assert tracked.service.training_client.optim_calls == plain.service.training_client.optim_calls


@pytest.mark.parametrize("where", ["optimizer", "snapshot", "publish", "write"])
def test_no_false_publication(monkeypatch, where):
    t = Trial(monkeypatch)
    trainer = t.service.training_client

    def fail(*a, **kw):
        raise RuntimeError("injected " + where)

    if where == "optimizer":
        from types import SimpleNamespace

        monkeypatch.setattr(trainer, "optim_step", lambda *a, **kw: SimpleNamespace(result=fail))
    elif where == "snapshot":
        save = trainer.save_weights_for_sampler
        monkeypatch.setattr(
            trainer, "save_weights_for_sampler", lambda name: fail() if trainer.saved else save(name)
        )
    elif where == "publish":
        monkeypatch.setattr(loop.AsyncRLCoordinator, "publish", fail)
    else:
        write = CaseTrace._write
        monkeypatch.setattr(
            CaseTrace, "_write", lambda self, e: fail() if e["event"] == "published" else write(self, e)
        )
    with pytest.raises(RuntimeError, match="injected " + where):
        t.run([{"id": 1}, {"id": 2}])
    events = read()
    assert {e["event"] for e in events} == {"pending", "unresolved"}
    assert t.service.closed


@pytest.mark.parametrize("kind", ["cross_case", "within_case", "row_id", "missing", "duplicate", "cursor"])
def test_wrong_identity_fails_even_with_unchanged_means(monkeypatch, kind):
    t = Trial(monkeypatch)
    stage = CaseTrace.stage

    def swap(self, step, submissions):
        a, b = [g for s in submissions for g in s.batch.groups]
        if kind == "cross_case":
            a.run_metadata, b.run_metadata = b.run_metadata, a.run_metadata
        elif kind == "within_case":
            a.run_metadata.reverse()
            a.rewards.reverse()
        elif kind == "missing":
            a.run_metadata[0].pop("_fireworks_case_attempt")
        elif kind == "duplicate":
            a.run_metadata[1] = a.run_metadata[0]
            a.rewards[1] = a.rewards[0]
        elif kind == "cursor":
            submissions[0].context["rows"][0] = 777
        else:
            a.row_meta, b.row_meta = b.row_meta, a.row_meta
        return stage(self, step, submissions)

    monkeypatch.setattr(CaseTrace, "stage", swap)
    with pytest.raises(ValueError, match="case trace"):
        t.run([{"id": 1}, {"id": 2}])
    assert not t.batches
    assert not any(e["event"] == "published" for e in read())


def test_refuses_overwrite_or_missing_id(monkeypatch):
    t = Trial(monkeypatch)
    with pytest.raises(ValueError, match="id"):
        t.run([{"prompt": "no id"}])
    Path("trace.jsonl").write_text("keep")
    with pytest.raises(FileExistsError):
        t.run([{"id": 1}])
    assert Path("trace.jsonl").read_text() == "keep"
    assert not t.service.lora_creation_calls


def test_two_epoch_example(monkeypatch):
    """Deliberately give the two cases that go stale low rewards in both passes."""
    t = Trial(monkeypatch)
    rows = [{"id": k, "hits": (1, 1) if k in (3, 5) else (3, 2 if k == 0 else 3)} for k in range(7)]
    result = t.run(
        rows,
        epochs=2,
        completions_per_prompt=4,
        min_group_size=4,
        shuffle=True,
        seed=0,
        random_rollout_buffer=True,
        sampling_steps_ahead=2,
        prompt_groups_per_step=3,
    )
    published = t.check()
    assert result["steps"] == 4 and result["accepted_groups"] == 12
    assert {e["row"]["case_id"] for e in read() if e["event"] == "excluded" and e["reason"] == "stale"} == {
        3,
        5,
    }
    counts = [{}, {}]
    for e in published:
        for r in e["rows"]:
            counts[r["epoch"]][r["case_id"]] = sum(
                d["reward"] for d in r["draws"] if d["attempt"] in r["members"]
            )
    assert [sum(c.values()) for c in counts] == [17, 14]
    assert sum(counts[0][k] for k in counts[1]) == 15
    # Independent, synthetic evidence for the offline report. No prompts or model outputs.
    Path("oracle.json").write_text(
        json.dumps(
            {
                "expected": t.oracle,
                "trainer_tokens_minus_100": t.batches,
                "metrics": [
                    {k: m[k] for k in ("rollout/step", "rollout/filtered_samples", "rollout/filtered_reward")}
                    for m in t.metrics
                    if "rollout/filtered_samples" in m
                ],
            },
            indent=2,
        )
        + "\n"
    )


def test_failure_preserves_prior_success(monkeypatch):
    t = Trial(monkeypatch)
    trainer = t.service.training_client
    save = trainer.save_weights_for_sampler

    def fail_second(name):
        if len(trainer.saved) == 2:
            raise RuntimeError("second publication failed")
        return save(name)

    monkeypatch.setattr(trainer, "save_weights_for_sampler", fail_second)
    with pytest.raises(RuntimeError, match="second publication failed"):
        t.run([{"id": k} for k in (0, 1)], prompt_groups_per_step=1)
    assert len(t.batches) == 2
    assert [e["step"] for e in read() if e["event"] == "published"] == [1]
    assert [e["step"] for e in read() if e["event"] == "pending"] == [1, 2]
    assert [e["row"]["case_id"] for e in read() if e["event"] == "unresolved"] == [1]


def test_failed_second_streamed_submission(monkeypatch):
    t = Trial(monkeypatch)
    first_sent = asyncio.Event()
    rollout = t.rollout
    retain = loop.retain_submission
    trainer = t.service.training_client
    submit = trainer.forward_backward

    async def delayed(row, **kw):
        if row["id"] == "later":
            await asyncio.wait_for(first_sent.wait(), 5)
        return await rollout(row, **kw)

    async def signal(*args, **kw):
        out = await retain(*args, **kw)
        first_sent.set()
        return out

    def fail_later(*args, **kw):
        if trainer.forward_backward_calls:
            raise RuntimeError("second stream failed")
        return submit(*args, **kw)

    t.rollout = delayed
    monkeypatch.setattr(loop, "retain_submission", signal)
    monkeypatch.setattr(trainer, "forward_backward", fail_later)
    with pytest.raises(RuntimeError, match="second stream failed"):
        t.run([{"id": "first"}, {"id": "later"}])
    assert len(trainer.forward_backward_calls) == 1 and not trainer.optim_calls
    assert Counter(e["event"] for e in read()) == {"pending": 2, "unresolved": 2}


def test_only_exclusions(monkeypatch):
    t = Trial(monkeypatch)
    result = t.run([{"id": n, "mode": mode} for n, mode in enumerate(["negative", "positive", "missing"])])
    assert result["steps"] == 0 and not t.check()
    assert Counter(e["reason"] for e in read()) == {"filter": 2, "none": 1}
