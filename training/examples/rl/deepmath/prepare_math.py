#!/usr/bin/env python3
"""Write a small MATH level 5 RL file: held-out eval rows first, then train rows.

Uses the MIT-licensed MATH dataset (``EleutherAI/hendrycks_math``): eval rows come
from its test split and train rows from its train split, so the two never
overlap. The ground truth is the ``\\boxed{}`` answer in each reference solution;
solutions whose boxed answers differ, or answers longer than 40 characters, are
skipped.

Output rows match the DeepMath example's format, so ``train_deepmath_serverless``
reads them with its usual grader::

    python -m examples.rl.deepmath.prepare_math --output math_level5.jsonl
    python -m examples.rl.deepmath.train_deepmath_serverless --dataset math_level5.jsonl \\
        --eval-rows 32 --max-rows 192 ...
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

REPO = "EleutherAI/hendrycks_math"
SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)
SYSTEM_PROMPT = "Solve the problem step by step. Put your final answer inside \\boxed{}."
MAX_ANSWER_CHARS = 40


def last_boxed(solution: str) -> str | None:
    """Return the contents of the last ``\\boxed{...}`` in ``solution``, braces balanced."""
    start = solution.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    depth = 1
    for j in range(i, len(solution)):
        depth += {"{": 1, "}": -1}.get(solution[j], 0)
        if depth == 0:
            return solution[i:j].strip()
    return None


def to_row(problem: str, solution: str) -> dict | None:
    answer = last_boxed(solution)
    if not answer or len(answer) > MAX_ANSWER_CHARS:
        return None
    return {
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": problem}],
        "ground_truth": answer,
    }


def boxed_answers(solution: str) -> list[str]:
    """Return the contents of every ``\\boxed{...}`` in ``solution``, in order, braces balanced."""
    answers, start = [], solution.find("\\boxed{")
    while start >= 0:
        i = start + len("\\boxed{")
        depth = 1
        for j in range(i, len(solution)):
            depth += {"{": 1, "}": -1}.get(solution[j], 0)
            if depth == 0:
                answers.append(solution[i:j].strip())
                break
        start = solution.find("\\boxed{", i)
    return answers


def boxes_agree(solution: str) -> bool:
    """True when every boxed answer is the same, ignoring spaces and ``\\dfrac``.

    Boxes that differ usually mean a problem with several answers (keeping the last
    box drops the others), an alternative the authors also accept, or a boxed step.
    """
    return len({"".join(a.split()).replace("\\dfrac", "\\frac") for a in boxed_answers(solution)}) <= 1


def select_rows(examples: list[dict], level: str, count: int, seed: int) -> list[dict]:
    usable = [e for e in examples if e["level"] == level and to_row(e["problem"], e["solution"])]
    random.Random(seed).shuffle(usable)
    # Filter after the shuffle, so a seed keeps picking the same other rows.
    rows = [to_row(e["problem"], e["solution"]) for e in usable if boxes_agree(e["solution"])]
    if len(rows) < count:
        raise ValueError(f"only {len(rows)} usable {level} rows; asked for {count}")
    return rows[:count]


def load_split(split: str) -> list[dict]:
    # lazy: `datasets` is slow to import, and the unit tests use the pure helpers only.
    from datasets import load_dataset

    out: list[dict] = []
    for subject in SUBJECTS:
        out.extend(load_dataset(REPO, subject, split=split))
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("math_level5.jsonl"))
    parser.add_argument("--level", default="Level 5")
    parser.add_argument("--eval-rows", type=int, default=32, help="Rows from the test split, written first.")
    parser.add_argument("--train-rows", type=int, default=192, help="Rows from the train split, written after.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    eval_rows = select_rows(load_split("test"), args.level, args.eval_rows, args.seed)
    train_rows = select_rows(load_split("train"), args.level, args.train_rows, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in eval_rows + train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"Wrote {len(eval_rows)} eval + {len(train_rows)} train rows to {args.output}; "
        f"pass --eval-rows {len(eval_rows)} --max-rows {len(train_rows)} to train_deepmath_serverless"
    )


if __name__ == "__main__":
    main()
