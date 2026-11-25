"""Cookbook-owned checkpoint cursor formats and legacy decoding."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from training.utils import fileio
from training.utils.checkpoint_legacy import LegacyCheckpoint, decode_legacy
from training.utils.dataloader import CursorState
from training.utils.errors import UserConfigError

DATALOADER_SCHEMA_VERSION = 3
DATALOADER_BASE_NAME = "dataloader.json"
DATALOADER_HISTORY_KEEP = 20


@dataclass(frozen=True)
class CheckpointClientState:
    """Cookbook-owned state committed for one resumable DCP checkpoint."""

    step: int
    cursor_state: CursorState

    @property
    def data_consumed(self) -> int:
        return self.cursor_state.data_consumed


SavedCursor = CheckpointClientState | LegacyCheckpoint


def decode_dataloader_manifest(raw: str, path: str) -> tuple[dict[str, SavedCursor], int]:
    """Decode cursor entries and return their on-disk schema version (0 for unversioned)."""
    if not raw:
        return {}, 0
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise UserConfigError(f"Cannot read client recovery state from corrupt {path}: {error}") from error
    if not isinstance(payload, dict):
        raise UserConfigError(f"Client recovery state in {path} must be a JSON object.")

    version = payload.get("schema_version")
    if "schema_version" not in payload or type(version) is int and version in (1, 2):
        if "schema_version" in payload and not isinstance(payload.get("checkpoints"), dict):
            raise UserConfigError(f"Malformed client recovery state in {path}.")
        return decode_legacy(payload, path), payload.get("schema_version", 0)
    if (
        type(version) is not int
        or version != DATALOADER_SCHEMA_VERSION
        or not isinstance(payload.get("checkpoints"), dict)
    ):
        raise UserConfigError(f"Unsupported or malformed client recovery state in {path}.")

    states = {}
    try:
        for name, entry in payload["checkpoints"].items():
            step = entry["step"]
            if type(step) is not int or step < 0:
                raise ValueError("step must be a nonnegative integer")
            cursor = CursorState.from_json(entry["cursor_state"])
            states[name] = CheckpointClientState(step, cursor)
    except (KeyError, TypeError, ValueError) as exc:
        raise UserConfigError(f"Invalid committed cursor for {name!r} in {path}: {exc}") from exc
    if "deprecated_checkpoints" in payload:
        legacy = payload["deprecated_checkpoints"]
        if not isinstance(legacy, dict) or states.keys() & legacy.keys():
            raise UserConfigError(f"Ambiguous legacy recovery state in {path}.")
        states = {**decode_legacy({"schema_version": 2, "checkpoints": legacy}, path, archived=True), **states}
    return states, DATALOADER_SCHEMA_VERSION


def encode_dataloader_manifest(states: dict[str, SavedCursor]) -> dict[str, Any]:
    current = {}
    legacy = {}
    for name, state in states.items():
        if isinstance(state, LegacyCheckpoint):
            legacy[name] = state.to_json()
        else:
            current[name] = {"step": state.step, "cursor_state": state.cursor_state.to_json()}
    result = {"schema_version": DATALOADER_SCHEMA_VERSION, "checkpoints": current}
    if legacy:
        result["deprecated_checkpoints"] = legacy
    return result


def read_manifest(path: str) -> tuple[dict[str, SavedCursor], int]:
    return decode_dataloader_manifest(fileio.read_text(path), path)


def commit_cursor(path: str, reference: str, state: CheckpointClientState) -> None:
    """Atomically publish the cursor after the trainer acknowledges the save."""
    states, _ = read_manifest(path)
    states.pop(reference, None)
    states[reference] = state
    states = dict(list(states.items())[-DATALOADER_HISTORY_KEEP:])
    fileio.write_json(path, encode_dataloader_manifest(states))
