"""Offline checks for skill-to-weights. No network, no paid calls.

    python -m pytest -q examples/skill_to_weights/tests
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from training.examples.skill_to_weights.grading import (
    SkillStubError,
    curve_for,
    grade,
    load_skill,
    pass_at_k,
    pass_pow_k,
)
from training.examples.skill_to_weights.prepare_data import FILES, SKILLS
from training.examples.skill_to_weights.specs import CAVEMAN, PEP8, get_spec

HERE = Path(__file__).resolve().parents[1]


def test_prepare_data_pins_cover_both_skills() -> None:
    for skill in SKILLS:
        assert f"{skill}/cases.jsonl" in FILES
        assert f"{skill}/sft_train.jsonl" in FILES
        assert int(FILES[f"{skill}/cases.jsonl"]["rows"]) == 40


def test_skill_files_are_real_prompts() -> None:
    for skill in ("pep8", "caveman"):
        loaded = load_skill(HERE / "skills" / skill / "SKILL.md")
        assert loaded.n_chars >= 500


def test_stub_skill_is_rejected(tmp_path: Path) -> None:
    stub = tmp_path / "SKILL.md"
    stub.write_text("---\nname: stub\n---\nSee the other file.\n")
    with pytest.raises(SkillStubError):
        load_skill(stub)


def test_pass_at_k_and_pass_pow_k_bounds() -> None:
    assert pass_at_k(4, 0, 1) == 0.0
    assert pass_at_k(4, 4, 4) == 1.0
    assert pass_pow_k(4, 4, 4) == 1.0
    assert pass_pow_k(4, 3, 4) == 0.0
    assert math.isclose(pass_at_k(4, 1, 2), 0.5)
    for c in range(5):
        for k in range(1, 5):
            assert pass_pow_k(4, c, k) <= pass_at_k(4, c, k)


def test_curve_for_mean_pass() -> None:
    rows = [
        {"case_id": "a", "passed": True, "condition": "tuned"},
        {"case_id": "a", "passed": False, "condition": "tuned"},
        {"case_id": "b", "passed": True, "condition": "tuned"},
        {"case_id": "b", "passed": True, "condition": "tuned"},
    ]
    curve = curve_for(rows)
    assert math.isclose(curve["mean_pass"], 0.75)


def test_pep8_grader_separates_the_known_answers() -> None:
    pytest.importorskip("pycodestyle")
    for answer in PEP8.known_answers:
        case = {"id": answer.name, "prompt": answer.prompt, "labels": answer.labels}
        assert grade(PEP8.rubric, case, answer.answer, {})["passed"] is answer.expect_pass, answer.name


def test_caveman_code_checks_on_known_answers() -> None:
    by_name = {item.name: item for item in CAVEMAN.known_answers}
    terse = by_name["terse and right"]
    case = {"id": terse.name, "prompt": terse.prompt, "labels": terse.labels}
    assert CAVEMAN.rubric.code_checks["within_words"](case, terse.answer)
    assert CAVEMAN.rubric.code_checks["payload_present"](case, terse.answer)
    wrong = by_name["wrong flag"]
    wrong_case = {"id": wrong.name, "prompt": wrong.prompt, "labels": wrong.labels}
    assert not CAVEMAN.rubric.code_checks["payload_present"](wrong_case, wrong.answer)


def test_get_spec() -> None:
    assert get_spec("pep8").name == "pep8"
    assert get_spec("caveman").judge_model is not None
    with pytest.raises(KeyError):
        get_spec("nope")
