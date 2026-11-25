"""Deterministic row iteration with checkpointable completion progress."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Any, Generic, TypeVar, cast

from pydantic import BaseModel
from training.utils.data import iter_jsonl_records

T = TypeVar("T")


class JsonlPromptRows(Sequence[dict[str, Any]]):
    """Keep one immutable JSONL snapshot and decode each dispatched row afresh."""

    def __init__(self, path_or_url: str, max_rows: int | None) -> None:
        self._records = tuple(iter_jsonl_records(path_or_url, max_rows))

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return [json.loads(record) for record in self._records[index]]
        return json.loads(self._records[index])


def _encode_dataset_value(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    raise TypeError("dataset value is not JSON serializable")


def dataset_signature(
    rows: Sequence[dict[str, Any]], *, shuffle: bool, seed: int, prefix_length: int | None = None
) -> str:
    """Bind saved positions to the ordered source and epoch shuffle."""

    length = len(rows) if prefix_length is None else prefix_length
    digest = hashlib.sha256(f"1:{length}:{seed if shuffle else None}\n".encode())
    for row in islice(rows, length):
        try:
            encoded = json.dumps(row, sort_keys=True, default=_encode_dataset_value)
        except (TypeError, ValueError):
            # Custom Python rows may embed live objects. Use their source key
            # when supplied and otherwise use positional identity.
            key = row.get("id")
            encoded = json.dumps(["custom_row", key if isinstance(key, (str, int)) else None])
        digest.update(encoded.encode())
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass(frozen=True)
class CursorItem(Generic[T]):
    index: int
    value: T


@dataclass(frozen=True)
class CursorState:
    """Resolved prefix and disjoint half-open ranges beyond it."""

    data_consumed: int
    resolved_ranges: tuple[tuple[int, int], ...] = ()
    source_signature: str | None = None
    appendable_source_rows: int | None = None

    def __post_init__(self) -> None:
        if type(self.data_consumed) is not int or self.data_consumed < 0:
            raise ValueError("data_consumed must be a nonnegative integer")
        if not isinstance(self.resolved_ranges, tuple) or any(
            not isinstance(span, tuple) for span in self.resolved_ranges
        ):
            raise ValueError("resolved_ranges must be immutable")
        previous_end = self.data_consumed
        for start, end in self.resolved_ranges:
            if type(start) is not int or type(end) is not int or not previous_end < start < end:
                raise ValueError("resolved_ranges must be ordered, disjoint ranges beyond the cursor")
            previous_end = end
        if self.source_signature is not None and not isinstance(self.source_signature, str):
            raise ValueError("source_signature must be a string")

        if self.appendable_source_rows is not None and (
            type(self.appendable_source_rows) is not int
            or self.appendable_source_rows < max(self.data_consumed, previous_end)
            or self.source_signature is None
        ):
            raise ValueError("appendable source length must cover all resolved rows and have a signature")

    def require_contiguous(self) -> None:
        if self.resolved_ranges:
            from training.utils.errors import UserConfigError
            raise UserConfigError("Resume a checkpoint with sparse row progress using async_rl_loop.")

    def to_json(self) -> dict[str, Any]:
        result = {
            "data_consumed": self.data_consumed,
            "resolved_ranges": self.resolved_ranges,
            "source_signature": self.source_signature,
        }
        if self.appendable_source_rows is not None:
            result["appendable_source_rows"] = self.appendable_source_rows
        return result

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> CursorState:
        if not isinstance(raw, dict):
            raise ValueError("cursor state must be an object")
        ranges = raw["resolved_ranges"]
        if not isinstance(ranges, list) or any(not isinstance(span, list) for span in ranges):
            raise ValueError("resolved_ranges must be an array of ranges")
        return cls(
            data_consumed=raw["data_consumed"],
            resolved_ranges=tuple(tuple(span) for span in ranges),
            source_signature=raw.get("source_signature"),
            appendable_source_rows=raw.get("appendable_source_rows"),
        )


class CursorDataLoader(Generic[T]):
    def __init__(
        self,
        items: Sequence[T],
        start_cursor: int = 0,
        *,
        epochs: int = 1,
        shuffle: bool = False,
        seed: int = 0,
        resume_state: CursorState | None = None,
        source_signature: str | None = None,
    ) -> None:
        if start_cursor < 0:
            raise ValueError("start_cursor must be >= 0")
        if epochs < 0:
            raise ValueError("epochs must be >= 0")
        if resume_state is not None:
            if start_cursor:
                raise ValueError("pass either start_cursor or resume_state")
            if resume_state.source_signature != source_signature:
                old_length = resume_state.appendable_source_rows
                if (
                    shuffle or epochs != 1 or source_signature is None
                    or old_length is None or old_length >= len(items)
                    or dataset_signature(
                        cast(Sequence[dict[str, Any]], items),
                        shuffle=False, seed=seed, prefix_length=old_length,
                    ) != resume_state.source_signature
                ):
                    raise ValueError("dataset order changed since the checkpoint was saved")
            start_cursor = resume_state.data_consumed
        self.items = items
        self._read_row = items.__getitem__ if isinstance(items, JsonlPromptRows) else self._copy_row
        self.epochs = epochs
        self.shuffle = shuffle
        self.seed = seed
        self.cursor = start_cursor
        self.next_index = start_cursor
        self._source_signature = source_signature
        self._resolved_ranges = list(resume_state.resolved_ranges) if resume_state is not None else []
        self._permutation_epoch = -1
        self._permutation: list[int] = []
        if resume_state is not None and (
            start_cursor > self.total_items
            or (self._resolved_ranges and self._resolved_ranges[-1][1] > self.total_items)
        ):
            raise ValueError("checkpoint contains resolved rows outside the dataset")

    def __iter__(self) -> CursorDataLoader[T]:
        return self

    def __next__(self) -> CursorItem[T]:
        index = self.next_index
        if index < self.cursor:
            index = self.cursor
        if self._resolved_ranges and index < self._resolved_ranges[-1][1]:
            position = self._range_after(index)
            if position:
                index = max(index, self._resolved_ranges[position - 1][1])
        if index >= self.total_items:
            raise StopIteration
        self.next_index = index + 1
        return CursorItem(index=index, value=self._read_row(self._row_index(index)))

    def _copy_row(self, index: int) -> T:
        return copy.deepcopy(self.items[index])

    @property
    def data_consumed(self) -> int:
        return self.cursor

    @property
    def total_items(self) -> int:
        return len(self.items) * self.epochs

    @property
    def remaining_items(self) -> int:
        resolved_out_of_order = sum(end - start for start, end in self._resolved_ranges)
        return max(0, self.total_items - self.cursor - resolved_out_of_order)

    @property
    def epoch_id(self) -> int:
        return self.cursor // len(self.items) if self.items else 0

    @property
    def sample_offset(self) -> int:
        return self.cursor % len(self.items) if self.items else 0

    def snapshot(self) -> CursorState:
        appendable_rows = len(self.items) if self._source_signature is not None and not self.shuffle and self.epochs == 1 else None
        return CursorState(self.cursor, tuple(self._resolved_ranges), self._source_signature, appendable_rows)

    def mark_resolved(self, index: int) -> None:
        if index < self.cursor:
            return
        if index >= self.total_items:
            raise ValueError("resolved index out of range")
        ranges = self._resolved_ranges
        if index == self.cursor:
            self.cursor += 1
            if ranges and ranges[0][0] == self.cursor:
                _, self.cursor = ranges.pop(0)
            return

        if ranges and ranges[-1][1] == index:
            ranges[-1] = (ranges[-1][0], index + 1)
            return

        left = right = self._range_after(index)
        start, end = index, index + 1
        if left:
            previous_start, previous_end = ranges[left - 1]
            if index < previous_end:
                return
            if index == previous_end:
                left -= 1
                start = previous_start
        if right < len(ranges) and ranges[right][0] == end:
            end = ranges[right][1]
            right += 1
        ranges[left:right] = [(start, end)]

    def _range_after(self, index: int) -> int:
        return bisect_right(self._resolved_ranges, index, key=lambda span: span[0])

    def _row_index(self, index: int) -> int:
        epoch, offset = divmod(index, len(self.items))
        if not self.shuffle:
            return offset
        if epoch != self._permutation_epoch:
            permutation = list(range(len(self.items)))
            random.Random(self.seed + epoch).shuffle(permutation)
            self._permutation = permutation
            self._permutation_epoch = epoch
        return self._permutation[offset]
