"""Cases, skill loading, sampling, judging, and pass curves."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from tqdm.auto import tqdm

COMPLETION_BUDGET_FLOOR = 10_000
MAX_TOKENS = 10_000
assert MAX_TOKENS >= COMPLETION_BUDGET_FLOOR
EMPTY_RATE_LIMIT = 0.05
K_VALUES = [1, 2, 3, 4]
MIN_SKILL_CHARS = 500
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


class EmptyModelOutput(RuntimeError):
    """Too many completions came back with no visible text."""


class EmptyJudgeOutput(RuntimeError):
    """The judge returned no content. That is not a score."""


class JudgeGateError(RuntimeError):
    """The judge did not separate the hand-built cases."""


class SkillStubError(ValueError):
    """The skill file is too short to be the prompt we meant to train."""


@dataclass(frozen=True)
class Skill:
    name: str
    body: str
    source: Path

    @property
    def n_chars(self) -> int:
        return len(self.body)


@dataclass(frozen=True)
class Check:
    name: str
    question: str


@dataclass(frozen=True)
class Rubric:
    instructions: str
    checks: list[Check]
    code_checks: dict[str, Callable[[dict, str], bool]] = field(default_factory=dict)
    include_skill: bool = True

    def __post_init__(self) -> None:
        if not self.checks and not self.code_checks:
            raise ValueError("a rubric needs at least one judge check or code check")
        names = [check.name for check in self.checks] + list(self.code_checks)
        bad = [name for name in names if not _NAME.match(name)]
        if bad:
            raise ValueError(f"check names must be snake_case identifiers: {bad}")
        if len(names) != len(set(names)):
            raise ValueError("check names must be unique across judge and code checks")

    @property
    def check_names(self) -> list[str]:
        return [check.name for check in self.checks] + list(self.code_checks)

    @property
    def needs_judge(self) -> bool:
        return bool(self.checks)


@dataclass(frozen=True)
class KnownAnswer:
    name: str
    prompt: str
    answer: str
    expect_pass: bool
    labels: dict = field(default_factory=dict)


def split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    stripped = text.lstrip("\ufeff")
    if not stripped.startswith("---"):
        return {}, stripped
    end = stripped.find("\n---", 3)
    if end == -1:
        return {}, stripped
    raw = stripped[3:end]
    body = stripped[end + 4 :].lstrip("\n")
    meta: dict[str, str] = {}
    for line in raw.splitlines():
        if ":" not in line or line.startswith(" "):
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip().strip("\"'")
    return meta, body


def load_skill(path: Path, *, min_chars: int = MIN_SKILL_CHARS) -> Skill:
    path = Path(path)
    meta, body = split_frontmatter(path.read_text())
    body = body.strip()
    if len(body) < min_chars:
        raise SkillStubError(
            f"{path} body is {len(body)} characters, under the {min_chars} floor. "
            "That is a stub, not a skill."
        )
    return Skill(name=meta.get("name") or path.parent.name, body=body, source=path)


def load_cases(path: Path) -> list[dict]:
    path = Path(path)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        row.setdefault("labels", {})
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate case id")
    if any(row["split"] not in {"train", "test"} for row in rows):
        raise ValueError(f"{path}: split must be train or test")
    return rows


def by_split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    return [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "test"]


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def student_messages(prompt: str, skill_body: str | None, *, neutral_system: str) -> list[dict]:
    system = skill_body if skill_body else neutral_system
    messages = [{"role": "system", "content": system}] if system else []
    return messages + [{"role": "user", "content": prompt}]


def where(rows: list[dict], *, split: str | None = None, condition: str | None = None) -> list[dict]:
    return [
        row
        for row in rows
        if (split is None or row.get("split") == split) and (condition is None or row.get("condition") == condition)
    ]


def abort_if_errors(rows: list[dict], label: str, limit: float = 0.10) -> None:
    if not rows:
        raise RuntimeError(f"{label}: no rows came back")
    n_err = sum(1 for row in rows if row.get("error"))
    if n_err / len(rows) > limit:
        raise RuntimeError(f"{label}: {n_err}/{len(rows)} calls errored")


def sample_cases(
    client,
    model: str,
    cases: list[dict],
    *,
    skill_body: str | None,
    neutral_system: str,
    condition: str,
    n_draws: int,
    path: Path,
    concurrency: int = 8,
    temperature: float = 1.0,
    reasoning_effort: str | None = None,
    max_tokens: int = MAX_TOKENS,
) -> list[dict]:
    if max_tokens < COMPLETION_BUDGET_FLOOR:
        raise ValueError(f"max_tokens={max_tokens} is below the {COMPLETION_BUDGET_FLOOR} floor")
    done = {
        (row["case_id"], row["condition"], row["draw"])
        for row in load_jsonl(path)
        if not row.get("error")
    }
    jobs = [
        (case, draw)
        for case in cases
        for draw in range(n_draws)
        if (case["id"], condition, draw) not in done
    ]
    path.parent.mkdir(parents=True, exist_ok=True)

    def one(case: dict, draw: int) -> dict:
        messages = student_messages(case["prompt"], skill_body, neutral_system=neutral_system)
        request: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if reasoning_effort:
            request["extra_body"] = {"reasoning_effort": reasoning_effort}
        try:
            response = client.chat.completions.create(**request)
        except Exception as exc:  # noqa: BLE001
            return {
                "case_id": case["id"],
                "split": case["split"],
                "category": case["category"],
                "condition": condition,
                "draw": draw,
                "text": "",
                "empty": False,
                "error": f"{type(exc).__name__}: {exc}"[:400],
            }
        choice = response.choices[0]
        text = (choice.message.content or "").strip()
        return {
            "case_id": case["id"],
            "split": case["split"],
            "category": case["category"],
            "condition": condition,
            "draw": draw,
            "text": text,
            "empty": not text,
            "finish_reason": choice.finish_reason,
            "error": "",
        }

    if jobs:
        with path.open("a") as sink, ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(one, case, draw) for case, draw in jobs]
            bar = tqdm(as_completed(futures), total=len(futures), desc=f"sample {condition}", unit="draw")
            for future in bar:
                row = future.result()
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                empties = sum(1 for item in load_jsonl(path) if item.get("empty"))
                bar.set_postfix(empty=empties)

    rows = [row for row in load_jsonl(path) if row["condition"] == condition]
    attempted = [row for row in rows if not row.get("error")]
    empties = [row for row in attempted if row.get("empty")]
    if attempted and len(empties) / len(attempted) > EMPTY_RATE_LIMIT:
        raise EmptyModelOutput(
            f"{condition}: {len(empties)}/{len(attempted)} completions were empty"
        )
    return rows


def _example(rubric: Rubric) -> dict:
    return {
        "reasoning": "One or two sentences per check.",
        "checks": {check.name: index % 2 == 0 for index, check in enumerate(rubric.checks)},
    }


def judge_messages(rubric: Rubric, skill_body: str, case: dict, answer: str) -> list[dict]:
    checks = "\n".join(f"- {check.name}: {check.question}" for check in rubric.checks)
    skill = f"The skill the writer was meant to follow:\n{skill_body}\n\n" if rubric.include_skill else ""
    system = (
        "You grade one assistant reply against a checklist. Think step by step, "
        "then return one JSON object and nothing else.\n\n"
        f"{skill}{rubric.instructions}\n\n"
        "Answer every check with true or false. True means the reply satisfies it.\n"
        f"{checks}\n\n"
        "Example of the shape only. Do not copy these values.\n"
        f"{json.dumps(_example(rubric))}"
    )
    labels = json.dumps(case.get("labels") or {}, indent=2)
    user = (
        f"Request the writer received:\n{case['prompt']}\n\n"
        f"Grading labels (the writer never saw these):\n{labels}\n\n"
        f"Assistant reply:\n{answer}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_judge_output(text: str, rubric: Rubric) -> dict[str, bool]:
    if not text or not text.strip():
        raise EmptyJudgeOutput("judge content is empty")
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"judge did not return JSON: {text[:240]!r}")
    parsed = json.loads(match.group(0))
    answers = parsed.get("checks")
    if not isinstance(answers, dict):
        raise ValueError("judge JSON has no checks object")
    expected = [check.name for check in rubric.checks]
    missing = [name for name in expected if name not in answers]
    if missing:
        raise ValueError(f"judge JSON missing checks {missing}")
    not_bool = [name for name in expected if not isinstance(answers[name], bool)]
    if not_bool:
        raise ValueError(f"judge checks must be true or false: {not_bool}")
    return {name: answers[name] for name in expected}


def grade(rubric: Rubric, case: dict, answer: str, judge_answers: dict[str, bool]) -> dict:
    results = dict(judge_answers)
    for name, fn in rubric.code_checks.items():
        results[name] = bool(fn(case, answer))
    failed = [name for name in rubric.check_names if not results[name]]
    return {"checks": results, "failed": failed, "passed": not failed}


def judge_one(client, model: str, rubric: Rubric, skill_body: str, case: dict, answer: str, *, reasoning_effort: str | None) -> dict:
    if not answer.strip():
        raise EmptyJudgeOutput(f"refusing to judge empty answer for {case['id']}")
    if not rubric.needs_judge:
        return grade(rubric, case, answer, {})
    request = {
        "model": model,
        "messages": judge_messages(rubric, skill_body, case, answer),
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
    }
    if reasoning_effort:
        request["extra_body"] = {"reasoning_effort": reasoning_effort}
    response = client.chat.completions.create(**request)
    content = response.choices[0].message.content
    if not (content or "").strip():
        raise EmptyJudgeOutput(
            f"judge returned empty content for {case['id']} "
            f"(finish_reason={response.choices[0].finish_reason})"
        )
    return grade(rubric, case, answer, parse_judge_output(content, rubric))


def score_samples(
    client,
    model: str | None,
    rubric: Rubric,
    skill_body: str,
    cases: list[dict],
    samples: list[dict],
    path: Path,
    *,
    concurrency: int = 8,
    reasoning_effort: str | None = None,
) -> list[dict]:
    by_id = {case["id"]: case for case in cases}
    done = {(row["case_id"], row["condition"], row["draw"]) for row in load_jsonl(path) if not row.get("error")}
    pending = [
        sample
        for sample in samples
        if (sample["case_id"], sample["condition"], sample["draw"]) not in done
        and sample.get("text")
        and not sample.get("error")
    ]
    path.parent.mkdir(parents=True, exist_ok=True)

    def one(sample: dict) -> dict:
        row = {
            "case_id": sample["case_id"],
            "split": sample["split"],
            "category": sample["category"],
            "condition": sample["condition"],
            "draw": sample["draw"],
        }
        try:
            graded = judge_one(
                client,
                model or "",
                rubric,
                skill_body,
                by_id[sample["case_id"]],
                sample["text"],
                reasoning_effort=reasoning_effort,
            )
        except EmptyJudgeOutput:
            raise
        except Exception as exc:  # noqa: BLE001
            return {**row, "error": f"{type(exc).__name__}: {exc}"[:400]}
        return {**row, **graded, "error": ""}

    if pending:
        with path.open("a") as sink, ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(one, sample) for sample in pending]
            bar = tqdm(as_completed(futures), total=len(futures), desc="judge", unit="draw")
            passes = 0
            for future in bar:
                row = future.result()
                passes += bool(row.get("passed"))
                bar.set_postfix(passed=passes)
                sink.write(json.dumps(row) + "\n")
                sink.flush()
    return load_jsonl(path)


def run_known_answer_gate(
    client,
    model: str | None,
    rubric: Rubric,
    skill_body: str,
    known: list[KnownAnswer],
    *,
    reasoning_effort: str | None,
) -> list[dict]:
    if not any(spec.expect_pass for spec in known) or all(spec.expect_pass for spec in known):
        raise ValueError("known answers need at least one expected pass and one expected fail")
    results = []
    for spec in known:
        case = {"id": spec.name, "prompt": spec.prompt, "labels": spec.labels}
        graded = judge_one(client, model or "", rubric, skill_body, case, spec.answer, reasoning_effort=reasoning_effort)
        results.append({"name": spec.name, **graded})
        failed = ", ".join(graded["failed"]) or "none"
        print(f"  gate {spec.name}: pass={graded['passed']} (want {spec.expect_pass})  failed: {failed}", flush=True)
        if bool(graded["passed"]) != spec.expect_pass:
            raise JudgeGateError(
                f"{spec.name}: expected pass={spec.expect_pass}, got {graded['passed']} (failed {graded['failed']})"
            )
    print("judge gate passed", flush=True)
    return results


def pass_at_k(n: int, c: int, k: int) -> float:
    return 1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_pow_k(n: int, c: int, k: int) -> float:
    return 0.0 if c < k else math.comb(c, k) / math.comb(n, k)


def curve_for(rows: list[dict], *, condition: str | None = None, k_values: list[int] | None = None) -> dict:
    k_values = k_values or K_VALUES
    grouped: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        if row.get("error") or "passed" not in row:
            continue
        if condition is not None and row["condition"] != condition:
            continue
        grouped[row["case_id"]].append(bool(row["passed"]))
    at_k: list[float] = []
    pow_k: list[float] = []
    for k in k_values:
        usable = [flags for flags in grouped.values() if len(flags) >= k]
        if not usable:
            at_k.append(float("nan"))
            pow_k.append(float("nan"))
            continue
        at_k.append(sum(pass_at_k(len(flags), sum(flags), k) for flags in usable) / len(usable))
        pow_k.append(sum(pass_pow_k(len(flags), sum(flags), k) for flags in usable) / len(usable))
    judged = [
        row
        for row in rows
        if not row.get("error") and "passed" in row and (condition is None or row["condition"] == condition)
    ]
    mean_pass = sum(bool(row["passed"]) for row in judged) / len(judged) if judged else float("nan")
    return {"k": k_values, "pass_at": at_k, "pass_pow": pow_k, "mean_pass": mean_pass, "n_judged": len(judged)}


def print_failures(series: dict[str, list[dict]], check_names: list[str]) -> None:
    for label, rows in series.items():
        judged = [row for row in rows if not row.get("error") and "passed" in row]
        passes = sum(bool(row["passed"]) for row in judged)
        counts: Counter = Counter()
        for row in judged:
            counts.update(row.get("failed") or [])
        detail = "  ".join(f"{name} {counts.get(name, 0)}" for name in check_names)
        print(f"{label:24} pass {passes}/{len(judged)}  failed: {detail}")


def plot_curves(series: dict[str, list[dict]], path: Path, *, title: str) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, rows in series.items():
        curve = curve_for(rows)
        axes[0].plot(K_VALUES, curve["pass_at"], "o-", label=f"{name}  pass@1 {curve['pass_at'][0]:.0%}")
        axes[1].plot(K_VALUES, curve["pass_pow"], "s--", label=name)
    for ax, heading in zip(axes, ["pass@k  (any of k succeeds)", "pass^k  (all k succeed)"]):
        ax.set_xticks(K_VALUES)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("k")
        ax.set_title(heading)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.yaxis.set_major_formatter(lambda value, _pos: f"{value:.0%}")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
