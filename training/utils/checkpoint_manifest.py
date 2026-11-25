"""Cookbook-owned checkpoint cursor formats and legacy decoding."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from training.utils.dataloader import CursorState
from training.utils.errors import UserConfigError

DATALOADER_SCHEMA_VERSION = 1
SPARSE_DATALOADER_SCHEMA_VERSION = 2

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CheckpointClientState:
    """Cookbook-owned state committed for one resumable DCP checkpoint."""

    step: int
    data_consumed: int
    cursor_state: CursorState | None = None

    def to_json(self) -> dict[str, Any]:
        result: dict[str, Any] = {"step": self.step, "data_consumed": self.data_consumed}
        if self.cursor_state is not None:
            result["cursor_state"] = self.cursor_state.to_json()
        return result


def decode_dataloader_manifest(raw: str, path: str) -> tuple[dict[str, CheckpointClientState], bool]:
    """Decode cursor entries and report whether the commit envelope is present."""
    if not raw:
        return {}, False
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise UserConfigError(f"Cannot read client recovery state from corrupt {path}: {error}") from error
    if not isinstance(payload, dict):
        raise UserConfigError(f"Client recovery state in {path} must be a JSON object.")

    versioned = "schema_version" in payload
    if versioned and (
        payload["schema_version"] not in (DATALOADER_SCHEMA_VERSION, SPARSE_DATALOADER_SCHEMA_VERSION)
        or not isinstance(payload.get("checkpoints"), dict)
    ):
        raise UserConfigError(f"Unsupported or malformed client recovery state in {path}.")

    entries = payload["checkpoints"] if versioned else payload
    legacy_scalars = not versioned or payload["schema_version"] == DATALOADER_SCHEMA_VERSION
    if not versioned or (legacy_scalars and any(not isinstance(value, dict) for value in entries.values())):
        logger.warning(
            "Deprecated cursor format in %s. A successful resumable save upgrades it to the versioned "
            "format. Support is scheduled for removal after a Cookbook release with this warning.",
            path,
        )

    states: dict[str, CheckpointClientState] = {}
    for name, value in entries.items():
        try:
            states[name] = _decode_entry(name, value, legacy_scalars=legacy_scalars)
        except (KeyError, TypeError, ValueError):
            logger.warning("Ignoring invalid client recovery state for checkpoint %r in %s.", name, path)
    return states, versioned


def _decode_entry(name: str, value: Any, *, legacy_scalars: bool) -> CheckpointClientState:
    if not isinstance(value, dict):
        if legacy_scalars:
            return _decode_legacy_scalar(name, value)
        raise ValueError("version 2 requires checkpoint state objects")
    cursor = CursorState.from_json(value["cursor_state"]) if "cursor_state" in value else None
    data_consumed = int(value["data_consumed"])
    if cursor is not None and cursor.data_consumed != data_consumed:
        raise ValueError("checkpoint cursors disagree")
    return CheckpointClientState(int(value["step"]), data_consumed, cursor)


def _decode_legacy_scalar(name: str, value: Any) -> CheckpointClientState:
    """Deprecated reader for the old scalar cursor, including v1 transitional files."""
    return CheckpointClientState(step_from_name(name), int(value))


def encode_dataloader_manifest(states: dict[str, CheckpointClientState]) -> dict[str, Any]:
    """Keep v1 for prefix-only state so older Cookbook readers can still resume it."""
    return {
        "schema_version": (
            SPARSE_DATALOADER_SCHEMA_VERSION
            if any(state.cursor_state is not None for state in states.values())
            else DATALOADER_SCHEMA_VERSION
        ),
        "checkpoints": {name: state.to_json() for name, state in states.items()},
    }


def step_from_name(name: str) -> int:
    """Parse an integer step from a ``"step-N"`` checkpoint name."""
    if name.startswith("step-"):
        try:
            return int(name.removeprefix("step-"))
        except ValueError:
            pass
    return 0
