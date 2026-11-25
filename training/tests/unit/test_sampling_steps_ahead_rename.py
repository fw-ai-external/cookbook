"""Exercise the rollout headroom setting through recipe and CLI entry points."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import inspect
import sys
from typing import Any

import pytest

from training.recipes import async_rl_loop
from training.recipes.experiment import async_rl_loop_serverless

CONFIGS = {
    "dedicated": (async_rl_loop.Config, {"log_path": "/tmp/logs"}),
    "serverless": (async_rl_loop_serverless.Config, {}),
}

_MODEL = ["--base-model", "accounts/test/models/policy", "--tokenizer-model", "test/tokenizer"]
_HARBOR = [*_MODEL, "--renderer-name", "test-renderer"]
CLIS = {
    "terminal_bench": (
        "training.examples.harbor_rl.tasks.terminal_bench.train",
        [*_HARBOR, "--harbor-dataset", "/tasks", "--harbor-trials-dir", "/trials"],
        2,
    ),
    "textworld": (
        "training.examples.harbor_rl.tasks.textworld.train",
        [*_HARBOR, "--textworld-dataset", "/dataset", "--run-dir", "/run"],
        2,
    ),
    "opencode": ("training.examples.harbor_rl.train_opencode", _HARBOR, 0),
    "deepmath": ("training.examples.rl.deepmath.train_deepmath", [], 0),
    "nemo_gym": ("training.examples.rl.nemo_gym.train", [*_MODEL, "--training-shape-id", "shape"], 0),
}


def _make_config(name: str, **overrides: Any) -> async_rl_loop.Config | async_rl_loop_serverless.Config:
    config_cls, required = CONFIGS[name]
    return config_cls(**required, **overrides)


def _parse(name: str, monkeypatch: pytest.MonkeyPatch, *extra: str) -> argparse.Namespace:
    module_name, required, _ = CLIS[name]
    module = importlib.import_module(module_name)
    monkeypatch.setattr(sys, "argv", [module_name, *required, *extra])
    return module.parse_args()


@pytest.mark.parametrize("name", CONFIGS)
def test_config_default_and_canonical_name(name: str) -> None:
    assert _make_config(name).sampling_steps_ahead == 0
    assert _make_config(name, sampling_steps_ahead=3).sampling_steps_ahead == 3

    config_cls, _ = CONFIGS[name]
    assert "max_head_offpolicy_versions" not in {f.name for f in dataclasses.fields(config_cls)}
    assert "max_head_offpolicy_versions" not in inspect.signature(config_cls).parameters


@pytest.mark.parametrize("name", CLIS)
def test_cli_default_and_canonical_flag(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    default = CLIS[name][2]
    args = _parse(name, monkeypatch)
    assert args.sampling_steps_ahead == default
    assert not hasattr(args, "max_head_offpolicy_versions")

    assert _parse(name, monkeypatch, "--sampling-steps-ahead", "0").sampling_steps_ahead == 0
    assert _parse(name, monkeypatch, "--sampling-steps-ahead=5").sampling_steps_ahead == 5


@pytest.mark.parametrize("name", CLIS)
def test_cli_help_shows_only_canonical_flag(name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        _parse(name, monkeypatch, "--help")

    help_text = capsys.readouterr().out
    assert "--sampling-steps-ahead" in help_text
    assert "max-head" not in help_text
