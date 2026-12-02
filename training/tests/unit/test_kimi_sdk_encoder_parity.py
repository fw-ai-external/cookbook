"""Verify SDK copies of the reviewed Kimi renderer encoders."""

from __future__ import annotations

from pathlib import Path

import pytest

from training.tests.generate_kimi_sdk_encoders import generate_sdk_encoder_text


TRAINING_ROOT = Path(__file__).resolve().parents[2]
PUBLIC_REPOS = TRAINING_ROOT.parents[1]
SDK_PATH = PUBLIC_REPOS / "python-sdk/src/fireworks/training/sdk"


def test_sdk_encoders_are_deterministic_lint_adaptations() -> None:
    if not SDK_PATH.is_dir():
        pytest.skip("SDK source of truth absent (standalone cookbook checkout)")
    for profile, relative in (
        ("kimi_k3", "renderer/_vendored/kimi_k3/encoding_k3.py"),
        ("kimi_k31", "renderer/tito/_vendored/kimi_k31/encoding_k3.py"),
    ):
        source = (TRAINING_ROOT / relative).read_text(encoding="utf-8")
        packaged = SDK_PATH / "_vendored" / profile / "encoding_k3.py"
        assert packaged.read_text(encoding="utf-8") == generate_sdk_encoder_text(source, profile)
