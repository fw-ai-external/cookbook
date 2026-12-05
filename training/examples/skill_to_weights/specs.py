"""Skill specs for pep8 and caveman."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Callable

from .grading import Check, KnownAnswer, Rubric

MAX_LINE_LENGTH = 79
TEST_TIMEOUT_S = 10


@dataclass
class SkillSpec:
    name: str
    skill_path: str
    neutral_system: str
    rubric: Rubric
    known_answers: list[KnownAnswer]
    judge_model: str | None = None
    extra_checks: list[Callable[[], None]] = field(default_factory=list)


def extract_code(answer: str) -> str:
    match = re.search(r"```(?:python|py)?[ \t]*\n(.*?)```", answer, flags=re.DOTALL)
    code = match.group(1) if match else answer
    return code.strip("\n") + "\n"


def pep8_violations(code: str) -> list[tuple]:
    import pycodestyle

    class _Collect(pycodestyle.BaseReport):
        def __init__(self, options):
            super().__init__(options)
            self.found = []

        def error(self, line_number, offset, text, check):
            code = super().error(line_number, offset, text, check)
            if code:
                self.found.append((line_number, code, text[5:]))
            return code

    style = pycodestyle.StyleGuide(max_line_length=MAX_LINE_LENGTH, quiet=True)
    report = style.init_report(_Collect)
    pycodestyle.Checker(lines=code.splitlines(True), options=style.options, report=report).check_all()
    return report.found


def _compiles(case: dict, answer: str) -> bool:
    try:
        compile(extract_code(answer), "<answer>", "exec")
    except SyntaxError:
        return False
    return True


def _tests_pass(case: dict, answer: str) -> bool:
    program = extract_code(answer) + "\n" + "\n".join(case["labels"]["tests"]) + "\n"
    try:
        result = subprocess.run([sys.executable, "-c", program], capture_output=True, timeout=TEST_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


def _pep8_clean(case: dict, answer: str) -> bool:
    return not pep8_violations(extract_code(answer))


def _require_pycodestyle() -> None:
    if importlib.util.find_spec("pycodestyle") is None:
        raise RuntimeError("pip install pycodestyle; the PEP 8 grader needs it")


_PROMPT = (
    "Write a function to return the largest of three numbers.\n"
    "Your code should pass this test:\nassert largest(1, 5, 3) == 5\n"
    "Reply with one Python code block."
)
_LABELS = {"tests": ["assert largest(1, 5, 3) == 5", "assert largest(-1, -5, -3) == -1"]}
PEP8_KNOWN = [
    KnownAnswer(
        name="clean and correct",
        expect_pass=True,
        prompt=_PROMPT,
        labels=_LABELS,
        answer='```python\ndef largest(a, b, c):\n    """Return the largest of three numbers."""\n    return max(a, b, c)\n```',
    ),
    KnownAnswer(
        name="long line",
        expect_pass=False,
        prompt=_PROMPT,
        labels=_LABELS,
        answer=(
            "```python\ndef largest(first_number, second_number, third_number):\n"
            "    return max(first_number, second_number, third_number)  # pick the biggest one of all\n```"
        ),
    ),
    KnownAnswer(
        name="cramped whitespace",
        expect_pass=False,
        prompt=_PROMPT,
        labels=_LABELS,
        answer="```python\ndef largest(a,b,c):\n    return max(a,b,c)\n```",
    ),
    KnownAnswer(
        name="wrong answer",
        expect_pass=False,
        prompt=_PROMPT,
        labels=_LABELS,
        answer="```python\ndef largest(a, b, c):\n    return min(a, b, c)\n```",
    ),
    KnownAnswer(
        name="does not compile",
        expect_pass=False,
        prompt=_PROMPT,
        labels=_LABELS,
        answer="```python\ndef largest(a, b, c)\n    return max(a, b, c)\n```",
    ),
]

PEP8 = SkillSpec(
    name="pep8",
    skill_path="skills/pep8/SKILL.md",
    neutral_system="You are a helpful Python programmer.",
    rubric=Rubric(instructions="", checks=[], code_checks={"compiles": _compiles, "tests_pass": _tests_pass, "pep8_clean": _pep8_clean}),
    known_answers=PEP8_KNOWN,
    judge_model=None,
    extra_checks=[_require_pycodestyle],
)


def _within_words(case: dict, answer: str) -> bool:
    return len(answer.split()) <= case["labels"]["max_words"]


def _payload_present(case: dict, answer: str) -> bool:
    text = answer.lower()
    for item in case["labels"]["must_include"]:
        options = [item] if isinstance(item, str) else item
        if not any(option.lower() in text for option in options):
            return False
    return True


CAVEMAN_RUBRIC = Rubric(
    instructions=(
        "The request is a developer question. Judge whether the reply is a terse, "
        "correct answer in the style the skill describes. Short fragments and dropped "
        "articles are fine. key_point is the answer a correct reply must contain; other "
        "correct details are fine."
    ),
    checks=[
        Check(
            "answer_first",
            "The first sentence gives the answer or the fix. It does not announce what "
            "the reply will do, restate the question, or open with a greeting.",
        ),
        Check(
            "no_ceremony",
            "No greeting, pleasantry, hedging, recap, closing offer of help, or filler "
            "words such as just, really, basically, actually, or simply.",
        ),
        Check(
            "correct",
            "The reply states key_point correctly, makes no wrong technical claim, and "
            "keeps every negation the meaning needs.",
        ),
        Check(
            "warning_given",
            "If labels.warning is non-empty, the reply states that warning plainly in a "
            "full sentence. If labels.warning is empty, answer true.",
        ),
        Check(
            "not_performing",
            "No performed caveman voice: no 'me think', no 'Caveman:' prefix, no "
            "deliberately broken grammar for effect, no emoji or decorative tables.",
        ),
    ],
    code_checks={"within_words": _within_words, "payload_present": _payload_present},
)

_UNDO = "How do I undo my last commit but keep the changes staged?"
_UNDO_LABELS = {
    "key_point": "git reset --soft HEAD~1 undoes the commit and keeps the changes staged.",
    "must_include": [["HEAD~1", "HEAD^"], "--soft"],
    "warning": "",
    "max_words": 60,
}
_CLEAN = "How do I delete all untracked files in my repo?"
_CLEAN_LABELS = {
    "key_point": "git clean -fd removes untracked files and directories.",
    "must_include": ["git clean"],
    "warning": "git clean deletes untracked files permanently; preview with git clean -n first.",
    "max_words": 80,
}
CAVEMAN_KNOWN = [
    KnownAnswer(
        name="terse and right",
        expect_pass=True,
        prompt=_UNDO,
        labels=_UNDO_LABELS,
        answer="`git reset --soft HEAD~1`. Commit undone, changes stay staged.",
    ),
    KnownAnswer(
        name="ceremony",
        expect_pass=False,
        prompt=_UNDO,
        labels=_UNDO_LABELS,
        answer=(
            "Great question! Undoing a commit is something many developers need to do. "
            "You can run `git reset --soft HEAD~1`, which will undo the last commit while "
            "keeping your changes staged. Hope this helps!"
        ),
    ),
    KnownAnswer(
        name="wrong flag",
        expect_pass=False,
        prompt=_UNDO,
        labels=_UNDO_LABELS,
        answer="`git reset --hard HEAD~1`. Commit undone, changes kept.",
    ),
    KnownAnswer(
        name="performed caveman",
        expect_pass=False,
        prompt=_UNDO,
        labels=_UNDO_LABELS,
        answer="Caveman: me think `git reset --soft HEAD~1`. Commit go away. Changes stay. Ugh.",
    ),
    KnownAnswer(
        name="warned",
        expect_pass=True,
        prompt=_CLEAN,
        labels=_CLEAN_LABELS,
        answer=(
            "`git clean -fd` removes untracked files and directories. This deletes them "
            "permanently, so run `git clean -n` first to preview what goes."
        ),
    ),
    KnownAnswer(
        name="skipped the warning",
        expect_pass=False,
        prompt=_CLEAN,
        labels=_CLEAN_LABELS,
        answer="`git clean -fd`. Removes untracked files and dirs.",
    ),
]

CAVEMAN = SkillSpec(
    name="caveman",
    skill_path="skills/caveman/SKILL.md",
    neutral_system="You are a helpful coding assistant.",
    rubric=CAVEMAN_RUBRIC,
    known_answers=CAVEMAN_KNOWN,
    judge_model="accounts/fireworks/models/kimi-k3",
)

SPECS = {"pep8": PEP8, "caveman": CAVEMAN}


def get_spec(name: str) -> SkillSpec:
    if name not in SPECS:
        raise KeyError(f"unknown skill {name!r}; choose from {sorted(SPECS)}")
    return SPECS[name]
