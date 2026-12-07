"""Local tests for the MATH level 5 RL data prep."""

from __future__ import annotations

import json
from unittest.mock import patch

from training.examples.rl.deepmath import prepare_math


def test_last_boxed_balances_nested_braces():
    assert prepare_math.last_boxed("so \\boxed{\\frac{1}{2}} and \\boxed{3}") == "3"
    assert prepare_math.last_boxed("x = \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert prepare_math.last_boxed("no answer") is None
    assert prepare_math.last_boxed("\\boxed{unclosed") is None


def test_rows_skip_long_or_missing_answers():
    assert prepare_math.to_row("p", "\\boxed{" + "x" * 41 + "}") is None
    assert prepare_math.to_row("p", "none") is None
    row = prepare_math.to_row("What is 1+1?", "It is \\boxed{2}.")
    assert row["ground_truth"] == "2"
    assert [m["role"] for m in row["messages"]] == ["system", "user"]


def test_writes_eval_rows_first_from_test_split(tmp_path):
    def fake_split(split):
        return [
            {"level": "Level 5", "problem": f"{split}-{i}", "solution": f"\\boxed{{{i}}}"} for i in range(10)
        ] + [{"level": "Level 1", "problem": f"{split}-easy", "solution": "\\boxed{0}"}]

    out = tmp_path / "math.jsonl"
    with patch.object(prepare_math, "load_split", side_effect=fake_split):
        prepare_math.main(["--output", str(out), "--eval-rows", "3", "--train-rows", "4"])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    problems = [r["messages"][1]["content"] for r in rows]
    assert len(rows) == 7
    assert all(p.startswith("test-") for p in problems[:3]) and all(p.startswith("train-") for p in problems[3:])
    assert "test-easy" not in problems and "train-easy" not in problems
