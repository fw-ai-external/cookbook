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



# Shortened from real MATH level 5 reference solutions.
ALTERNATIVE = "we find $d=\\boxed{-3}$.  Note: $\\boxed{3}$ is also accepted as an answer."
SPLIT = "the points of intersection to be $\\boxed{(-2, 23)}$ and $\\boxed{(0, 1)}$."
STEP = "so any $\\boxed{j-i \\equiv 0 \\pmod{6}}$ will work. ... $= \\boxed{784}$."
SAME_TWICE = "the maximum $y$ value is $\\boxed{49}$. --OR-- ... the maximum value of $y$ is $\\boxed{49}$."
SAME_FRACTION = "so $x=\\boxed{\\dfrac{1}{6}}$.  Alternatively, ... $\\frac{600}{3600}=\\boxed{\\frac{1}{6}}$"


def test_boxed_answers_lists_every_box():
    assert prepare_math.boxed_answers(SPLIT) == ["(-2, 23)", "(0, 1)"]
    assert prepare_math.boxed_answers("\\boxed{\\frac{1}{2}} \\boxed{unclosed") == ["\\frac{1}{2}"]
    assert prepare_math.boxed_answers("none") == []


def test_keeps_only_solutions_whose_boxes_agree():
    examples = [
        {"level": "Level 5", "problem": name, "solution": solution}
        for name, solution in [
            ("alternative", ALTERNATIVE),
            ("split", SPLIT),
            ("step", STEP),
            ("same twice", SAME_TWICE),
            ("same fraction", SAME_FRACTION),
            ("one", "\\boxed{7}"),
        ]
    ]
    rows = prepare_math.select_rows(examples, "Level 5", 3, seed=0)
    keys = {r["messages"][1]["content"]: r["ground_truth"] for r in rows}
    assert keys == {"same twice": "49", "same fraction": "\\frac{1}{6}", "one": "7"}
