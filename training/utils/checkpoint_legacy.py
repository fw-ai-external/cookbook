"""Deprecated recovery for pre-v3 Cookbook checkpoints and manual offsets."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from training.utils.dataloader import CursorState

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LegacyCheckpoint:
    step: int
    data_consumed: int
    cursor_state: CursorState | None = None

    def to_json(self):
        data = {"step": self.step, "data_consumed": self.data_consumed}
        if self.cursor_state is not None:
            data["cursor_state"] = self.cursor_state.to_json()
        return data


def decode_legacy(payload: dict, path: str, *, archived: bool = False) -> dict[str, LegacyCheckpoint]:
    versioned = "schema_version" in payload
    entries = payload["checkpoints"] if versioned else payload
    legacy_scalars = not versioned or payload["schema_version"] == 1
    if entries and not archived:
        logger.warning(
            "Deprecated cursor format in %s. A successful resumable save upgrades it to the versioned "
            "format. Support is scheduled for removal after a Cookbook release with this warning.",
            path,
        )

    states: dict[str, LegacyCheckpoint] = {}
    for name, value in entries.items():
        try:
            states[name] = _decode_entry(name, value, legacy_scalars=legacy_scalars)
        except (KeyError, TypeError, ValueError):
            logger.warning("Ignoring invalid client recovery state for checkpoint %r in %s.", name, path)
    return states


def _decode_entry(name: str, value: Any, *, legacy_scalars: bool) -> LegacyCheckpoint:
    if not isinstance(value, dict):
        if legacy_scalars:
            return _decode_legacy_scalar(name, value)
        raise ValueError("version 2 requires checkpoint state objects")
    cursor = CursorState.from_json(value["cursor_state"]) if "cursor_state" in value else None
    data_consumed = int(value["data_consumed"])
    if cursor is not None and cursor.data_consumed != data_consumed:
        raise ValueError("checkpoint cursors disagree")
    return LegacyCheckpoint(int(value["step"]), data_consumed, cursor)


def _decode_legacy_scalar(name: str, value: Any) -> LegacyCheckpoint:
    """Deprecated reader for the old scalar cursor, including v1 transitional files."""
    return LegacyCheckpoint(step_from_name(name), int(value))


def step_from_name(name: str) -> int:
    """Parse an integer step from a ``"step-N"`` checkpoint name."""
    if name.startswith("step-"):
        try:
            return int(name.removeprefix("step-"))
        except ValueError:
            pass
    return 0


def legacy_resume_batches(
    name: str, state: LegacyCheckpoint, *, explicit: bool, trainer_id: str, serverless: bool, path: str
) -> int:
    legacy_batches = 0
    if state.step and not state.data_consumed and state.cursor_state is None:
        # The optimizer step locates the next batch only if the checkpoint
        # came from this dataset and batching. A trainer reattached with a
        # fresh log_path cannot show that, so only an explicit reference
        # to this trainer's checkpoint opts in.
        if explicit:
            legacy_batches = state.step
            logger.warning(
                "Checkpoint %r has no row cursor. Recovering the data position from "
                "optimizer step %d; this requires the original dataset order and batching.",
                name,
                state.step,
            )
        else:
            ref = name if serverless else f"{trainer_id}:{name}"
            logger.warning(
                "Checkpoint %r has no row cursor in %s. Training continues from optimizer "
                "step %d with data from row 0. If this checkpoint came from an earlier run "
                "of this trainer with the same dataset and batching, rerun with "
                "init_from_checkpoint=%r to skip the batches it already trained.",
                name,
                path,
                state.step,
                ref,
            )
    return legacy_batches


def legacy_by_name(states: dict, name: str) -> LegacyCheckpoint | None:
    """Old manifests used unscoped logical names."""
    state = states.get(name)
    return state if isinstance(state, LegacyCheckpoint) else None


def validate_manual_offsets(reference: str | None, step: int, row: int | None) -> None:
    if step < 0:
        raise ValueError("step_offset must be >= 0")
    if row is None:
        if step:
            raise ValueError(
                f"step_offset={step} requires resolved_rows_offset from the same "
                "checkpoint log; pass 0 explicitly if that log recorded 0"
            )
    elif row < 0:
        raise ValueError("resolved_rows_offset must be >= 0")
    if (step or row) and not reference:
        raise ValueError("serverless resume offsets require init_from_checkpoint")


def manual_serverless_cursor(reference: str, step: int, row: int | None, *, versioned: bool) -> LegacyCheckpoint:
    if versioned or row is None:
        raise ValueError(f"No committed cursor for {reference!r}. Resume with its original log_path.")
    logger.warning("Deprecated manual serverless offsets for %s. The next save records a full cursor.", reference)
    return LegacyCheckpoint(step, row)
