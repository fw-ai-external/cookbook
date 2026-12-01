"""Selection policies for completed asynchronous rollout groups."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from inspect import iscoroutinefunction


@dataclass(frozen=True, slots=True)
class RolloutBufferCandidate:
    """Read-only group metadata, in buffer arrival order."""

    submit_version: int
    completion_lens: tuple[int, ...]
    """Number of trainable completion tokens per sample."""
    training_tokens: int
    """Sum of the training datums' model-input lengths, including prompt tokens."""
    ready_at: float
    """Runner monotonic timestamp when the group became ready."""


@dataclass(frozen=True, slots=True)
class RolloutSelectionContext:
    """Batch size and policy version at selection time."""

    count: int
    current_version: int
    rng: random.Random


RolloutBufferSelector = Callable[
    [Sequence[RolloutBufferCandidate], RolloutSelectionContext], Sequence[int]
]


def _random_indices(size: int, context: RolloutSelectionContext) -> list[int]:
    """Draw without replacement and keep the selected groups in arrival order."""
    return sorted(context.rng.sample(range(size), context.count))


def _validate_indices(
    selected: Sequence[int], *, size: int, count: int
) -> tuple[int, ...]:
    if not isinstance(selected, Sequence) or isinstance(
        selected, (str, bytes, bytearray)
    ):
        raise TypeError("rollout_buffer_selector must return a sequence of indices")
    indices = tuple(selected)
    if len(indices) != count:
        raise ValueError(f"rollout_buffer_selector must return exactly {count} indices")
    if any(type(index) is not int or not 0 <= index < size for index in indices):
        raise ValueError(
            f"rollout_buffer_selector indices must be integers in [0, {size})"
        )
    if len(set(indices)) != count:
        raise ValueError("rollout_buffer_selector must return distinct indices")
    return indices


def _validate_selector(
    selector: RolloutBufferSelector | None, sampling_steps_ahead: int
) -> None:
    if selector is not None:
        if (
            not callable(selector)
            or iscoroutinefunction(selector)
            or iscoroutinefunction(type(selector).__call__)
        ):
            raise TypeError("rollout_buffer_selector must be a synchronous callable")
        if sampling_steps_ahead <= 0:
            raise ValueError(
                "rollout_buffer_selector requires sampling_steps_ahead > 0"
            )
