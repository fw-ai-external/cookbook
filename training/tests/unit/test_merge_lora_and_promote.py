"""Tests for LoRA merge-and-promote export format selection."""

from __future__ import annotations

import pytest

from training.examples.tools import merge_lora_and_promote as merge_tool


@pytest.mark.parametrize(
    "precision",
    ["source", "bf16", "nvfp4", "mxfp8", "fp8_block128"],
)
def test_parse_args_accepts_final_export_precisions(monkeypatch, precision):
    monkeypatch.setattr(
        merge_tool.sys,
        "argv",
        [
            "merge_lora_and_promote.py",
            "--base-model",
            "accounts/a/models/base",
            "--adapter-model",
            "accounts/a/models/lora",
            "--lora-rank",
            "8",
            "--output-model-id",
            "merged",
            "--export-precision",
            precision,
        ],
    )

    assert merge_tool.parse_args().export_precision == precision


def test_parse_args_defaults_final_export_to_source(monkeypatch):
    monkeypatch.setattr(
        merge_tool.sys,
        "argv",
        [
            "merge_lora_and_promote.py",
            "--base-model",
            "accounts/a/models/base",
            "--adapter-model",
            "accounts/a/models/lora",
            "--lora-rank",
            "8",
            "--output-model-id",
            "merged",
        ],
    )

    cfg = merge_tool.parse_args()
    assert cfg.export_precision == "source"
    assert cfg.adapter == "accounts/a/models/lora"


def test_parse_args_rejects_adapter_gcs_alias(monkeypatch):
    monkeypatch.setattr(
        merge_tool.sys,
        "argv",
        [
            "merge_lora_and_promote.py",
            "--base-model",
            "accounts/a/models/base",
            "--adapter-gcs",
            "gs://bucket/adapter",
            "--lora-rank",
            "8",
            "--output-model-id",
            "merged",
        ],
    )

    with pytest.raises(SystemExit):
        merge_tool.parse_args()


def test_parse_args_rejects_gcs_adapter_model(monkeypatch):
    monkeypatch.setattr(
        merge_tool.sys,
        "argv",
        [
            "merge_lora_and_promote.py",
            "--base-model",
            "accounts/a/models/base",
            "--adapter-model",
            "gs://bucket/adapter",
            "--lora-rank",
            "8",
            "--output-model-id",
            "merged",
        ],
    )

    with pytest.raises(SystemExit):
        merge_tool.parse_args()


@pytest.mark.parametrize(
    ("overrides", "expected", "lookup"),
    [
        ([], ("accounts/a/models/base", 8), True),
        (["--lora-rank", "16"], ("accounts/a/models/base", 16), True),
        (
            ["--base-model", "accounts/a/models/override", "--lora-rank", "16"],
            ("accounts/a/models/override", 16),
            False,
        ),
    ],
)
def test_resolve_base_and_rank(
    monkeypatch: pytest.MonkeyPatch, overrides: list[str], expected: tuple[str, int], lookup: bool
) -> None:
    adapter = "accounts/a/models/lora"
    monkeypatch.setattr(
        merge_tool.sys,
        "argv",
        [
            "merge_lora_and_promote.py",
            "--adapter-model",
            adapter,
            "--output-model-id",
            "merged",
            *overrides,
        ],
    )
    seen = []

    def get_model(base_url: str, api_key: str, name: str, *, read_mask: str) -> dict:
        assert read_mask == "peftDetails.baseModel,peftDetails.r,public"
        seen.append(name)
        return {"peftDetails": {"baseModel": "accounts/a/models/base", "r": 8}}

    monkeypatch.setattr(merge_tool, "_get_model", get_model)
    cfg = merge_tool.parse_args()
    assert (
        merge_tool._resolve_base_and_rank(cfg, "https://example.invalid", "")
        == expected
    )
    assert seen == ([adapter] if lookup else [])
