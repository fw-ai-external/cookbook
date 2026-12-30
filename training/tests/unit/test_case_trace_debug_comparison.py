"""Offline comparison of the documented DEBUG record and the optional per-case trace."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from training.tests.unit.test_async_case_trace import Trial
from training.utils.rl import streaming


@pytest.mark.parametrize("fail_second_snapshot", [False, True])
@pytest.mark.parametrize("trace_on", [False, True])
def test_debug_and_publication(tmp_path, monkeypatch, caplog, fail_second_snapshot, trace_on):
    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.DEBUG, logger=streaming.__name__)
    t = Trial(monkeypatch)
    trainer = t.service.training_client
    path = Path("case.jsonl")
    rows = [{"id": "maple"}, {"id": "oak"}]

    def exercise():
        return t.run(rows, path=str(path) if trace_on else None, prompt_groups_per_step=1)

    if fail_second_snapshot:
        save = trainer.save_weights_for_sampler

        def inject(name):
            if len(trainer.saved) == 2:  # initial snapshot and update 1 have completed
                raise RuntimeError("injected snapshot failure at update 2")
            return save(name)

        monkeypatch.setattr(trainer, "save_weights_for_sampler", inject)
        with pytest.raises(RuntimeError, match="injected snapshot failure"):
            exercise()
    else:
        assert exercise()["steps"] == 2

    debug = [json.loads(rec.getMessage().removeprefix("RL group training "))
             for rec in caplog.records if rec.getMessage().startswith("RL group training ")]
    requests = [(r["step"], r["rows"], r["status"]) for r in debug]
    assert requests == [(1, [0], "success"), (2, [1], "success")]
    assert len(t.batches) == 2
    expected = [1] if fail_second_snapshot else [1, 2]
    native = [m["train/step"] for m in t.metrics if "train/step" in m]
    assert native == expected
    accepted, unresolved = [], []
    assert path.exists() == trace_on
    if trace_on:
        records = [json.loads(line) for line in path.read_text().splitlines()]
        accepted = [(r["step"], r["rows"][0]["case_id"]) for r in records if r["event"] == "published"]
        unresolved = [r["row"]["case_id"] for r in records if r["event"] == "unresolved"]
        assert accepted == [(n, rows[n-1]["id"]) for n in expected]
        assert unresolved == (["oak"] if fail_second_snapshot else [])
    print(json.dumps(dict(trace=trace_on, fault=fail_second_snapshot, debug=requests,
                          native_steps=native, accepted=accepted, unresolved=unresolved)))
