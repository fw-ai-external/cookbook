"""Completion-driven rollout production and off-policy admission."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import Any, TypeAlias, cast

from training.utils.rl.async_rl.batch import OptimizerBatch
from training.utils.rl.async_rl.errors import (
    CircuitBreakerConfig,
    CircuitBreakerTripped,
    ErrorDisposition,
    RecoverableCircuitBreaker,
    RolloutErrorClassifier,
)
from training.utils.rl.async_rl.selection import (
    RolloutBufferCandidate,
    RolloutBufferSelector,
    RolloutSelectionContext,
    _random_indices,
    _validate_indices,
    _validate_selector,
)
from training.utils.rl.losses import PromptGroup
from training.utils.rl.rollout.group_assembler import (
    AdvantageFn,
    GroupAssembler,
    RowResolution,
)
from training.utils.rl.rollout.setup import DynamicFilterFn
from training.utils.rl.rollout.types import (
    RolloutRun,
    validate_rollout_run_routing,
)

logger = logging.getLogger(__name__)

RunFactory: TypeAlias = Callable[[int], Awaitable[RolloutRun | None]]


@dataclass(slots=True)
class RolloutRow:
    """Scheduler envelope for one row admitted and resolved atomically.

    This is not the user rollout-function contract. ``run_factory`` is the
    recipe-owned closure that binds a dataset row to one rollout call.
    """

    row_id: Hashable
    run_factory: RunFactory
    row_meta: dict[str, Any] | None = None
    on_resolved: Callable[[str], None] | None = None
    # Called immediately at commitment, even if an earlier row is pending.
    on_committed: Callable[[str], None] | None = None

    def __post_init__(self) -> None:
        try:
            hash(self.row_id)
        except TypeError as error:
            raise TypeError("row_id must be hashable") from error
        if not callable(self.run_factory):
            raise TypeError("run_factory must be callable")
        if self.row_meta is not None and not isinstance(self.row_meta, dict):
            raise TypeError("row_meta must be a dict or None")
        if self.on_resolved is not None and not callable(self.on_resolved):
            raise TypeError("on_resolved must be callable or None")
        if self.on_committed is not None and not callable(self.on_committed):
            raise TypeError("on_committed must be callable or None")


@dataclass(frozen=True, slots=True)
class _ProducerFailed:
    error: BaseException
    affects_batch_id: int


class _ProducerFinished:
    pass


_PRODUCER_FINISHED = _ProducerFinished()


@dataclass(slots=True)
class _CursorEntry:
    request: RolloutRow
    batch_id: int | None = None
    incomplete_retries: int = 0


@dataclass(frozen=True, slots=True)
class _Draw:
    sequence: int
    sub_index: int
    submission_index: int


@dataclass(frozen=True, slots=True)
class _BufferedGroup:
    sequence: int
    group: PromptGroup
    submit_version: int
    ready_at: float
    ready_utc: float
    selection_metadata: RolloutBufferCandidate | None = None


@dataclass(slots=True)
class _ProducerStats:
    rows_submitted: int = 0
    rows_accepted: int = 0
    rows_rejected: int = 0
    completion_refill_attempts: int = 0
    completion_refill_rows_submitted: int = 0
    sample_fails: int = 0
    filter_drops: int = 0
    stale_group_drops: int = 0
    recoverable_errors: int = 0
    discard_errors: int = 0
    trajectory_drops: int = 0
    incomplete_group_retries: int = 0


class RolloutProducer:
    """Completion-driven prompt-group producer with exact version admission."""

    def __init__(
        self,
        *,
        rows: Iterable[RolloutRow],
        completions_per_prompt: int,
        prompt_groups_per_step: int,
        sampling_steps_ahead: int,
        max_concurrent_rollouts: int | None,
        advantage_fn: AdvantageFn,
        router_replay_completion_only: bool,
        min_group_size: int,
        max_incomplete_group_retries: int,
        dynamic_filter_fn: DynamicFilterFn | None,
        initial_version: int,
        resolved_rows_offset: int,
        resolved_rows_fn: Callable[[], int] | None,
        error_classifier: RolloutErrorClassifier,
        circuit_breaker: CircuitBreakerConfig | None,
        random_rollout_buffer: bool,
        rollout_seed: int,
        rollout_buffer_selector: RolloutBufferSelector | None = None,
        mask_truncated_segments: bool = False,
    ) -> None:
        _validate_producer_args(
            completions_per_prompt=completions_per_prompt,
            prompt_groups_per_step=prompt_groups_per_step,
            sampling_steps_ahead=sampling_steps_ahead,
            max_concurrent_rollouts=max_concurrent_rollouts,
            min_group_size=min_group_size,
            max_incomplete_group_retries=max_incomplete_group_retries,
            initial_version=initial_version,
        )
        _validate_selector(rollout_buffer_selector, sampling_steps_ahead)
        self._rows = iter(rows)
        self._output: asyncio.Queue[OptimizerBatch | _ProducerFailed | _ProducerFinished] = asyncio.Queue()
        self._cpp = completions_per_prompt
        self._groups_per_batch = prompt_groups_per_step
        self._samples_per_batch = completions_per_prompt * prompt_groups_per_step
        self._max_staleness = sampling_steps_ahead
        # Keep buffer selection independent of the dataloader shuffle stream.
        self._buffer_selector = rollout_buffer_selector
        self._buffer_rng = (
            random.Random(f"rollout-buffer:{rollout_seed}")
            if self._max_staleness > 0 and (random_rollout_buffer or rollout_buffer_selector is not None)
            else None
        )
        self._buffer: list[_BufferedGroup] = []
        self._buffer_changed = asyncio.Event()
        self._max_concurrent = max_concurrent_rollouts
        self._dynamic_filter_fn = dynamic_filter_fn
        self._max_incomplete_group_retries = max_incomplete_group_retries
        self._published_version = initial_version
        self._accepted_samples_offset = initial_version * self._samples_per_batch
        self._resolved_rows_offset = resolved_rows_offset
        self._resolved_rows_fn = resolved_rows_fn
        self._error_classifier = error_classifier
        self._breaker = RecoverableCircuitBreaker(circuit_breaker)
        self._assembler = GroupAssembler(
            completions_per_prompt=completions_per_prompt,
            advantage_fn=advantage_fn,
            router_replay_completion_only=router_replay_completion_only,
            min_group_size=min_group_size,
            mask_truncated_segments=mask_truncated_segments,
        )

        self._in_flight: dict[asyncio.Task[RolloutRun | None], _Draw] = {}
        self._retry_rows: deque[int] = deque()
        self._pending_rows: OrderedDict[int, _CursorEntry] = OrderedDict()
        self._ordered_callbacks: dict[int, tuple[Callable[[str], None], str]] = {}
        self._batches: dict[int, OptimizerBatch] = {}
        self._fill_batch: OptimizerBatch | None = None
        self._prefetched: RolloutRow | None = None
        self._next_sequence = 0
        self._cursor_flushed = 0
        self._next_submission_index = 0
        self._next_batch_id = initial_version + 1
        self._next_publish_batch_id = initial_version + 1
        self._accepted_samples = 0
        self._reserved_samples = 0
        self._pending_completed_rewards: list[float] = []
        self._source_exhausted = False
        self._finished = False
        self._closing = False
        self._failure: _ProducerFailed | None = None
        self._driver_wake = asyncio.Event()
        self._driver_task: asyncio.Task[None] | None = None
        self._stats = _ProducerStats()

    @property
    def published_version(self) -> int:
        return self._published_version

    @property
    def failure(self) -> _ProducerFailed | None:
        return self._failure

    @property
    def resolved_rows(self) -> int:
        if self._resolved_rows_fn is not None:
            return int(self._resolved_rows_fn())
        return self._resolved_rows_offset + self._cursor_flushed

    def start(self) -> None:
        if self._driver_task is not None:
            raise RuntimeError("rollout producer already started")
        self._driver_task = asyncio.create_task(
            self._drive(),
            name="async-rl-rollout-producer",
        )

    async def aclose(self) -> None:
        if self._closing:
            if self._driver_task is not None:
                await asyncio.gather(self._driver_task, return_exceptions=True)
            return
        self._closing = True
        self._driver_wake.set()
        self._buffer_changed.set()
        if self._driver_task is not None and not self._driver_task.done():
            self._driver_task.cancel()
        if self._driver_task is not None:
            await asyncio.gather(self._driver_task, return_exceptions=True)

    async def next_batch(self) -> OptimizerBatch | None:
        if self._buffer_rng is not None:
            return await self._take_buffered_batch(self._buffer_rng)
        item = await self._output.get()
        if item is _PRODUCER_FINISHED:
            return None
        if isinstance(item, _ProducerFailed):
            raise item.error
        return item

    async def _take_buffered_batch(self, rng: random.Random) -> OptimizerBatch | None:
        while True:
            self._buffer_changed.clear()
            if self._failure is not None:
                raise self._failure.error
            if self._closing:
                return None
            if len(self._buffer) >= self._groups_per_batch or self._finished:
                break
            await self._buffer_changed.wait()

        if not self._buffer:
            return None
        count = min(self._groups_per_batch, len(self._buffer))
        context = RolloutSelectionContext(count, self._published_version, rng)
        if self._buffer_selector is None:
            indices = _random_indices(len(self._buffer), context)
        else:
            # This path populates metadata when each group becomes ready.
            candidates = cast(
                tuple[RolloutBufferCandidate, ...],
                tuple(ready.selection_metadata for ready in self._buffer),
            )
            indices = _validate_indices(self._buffer_selector(candidates, context), size=len(candidates), count=count)
        selected = set(indices)
        batch = self._batch_for_next_group()
        for index in indices:
            ready = self._buffer[index]
            self._accept_group(
                batch,
                sequence=ready.sequence,
                group=ready.group,
                submit_version=ready.submit_version,
                ready_at=ready.ready_at,
                ready_utc=ready.ready_utc,
            )
        self._buffer = [ready for index, ready in enumerate(self._buffer) if index not in selected]
        self._seal_fill_batch()
        return batch

    def publish(self, batch: OptimizerBatch) -> int:
        """Publish one hotloaded batch and make its accepted rows durable."""

        if batch.batch_id != self._next_publish_batch_id:
            raise RuntimeError(
                "batch publication must be ordered: " f"expected {self._next_publish_batch_id}, got {batch.batch_id}"
            )
        if self._batches.get(batch.batch_id) is not batch:
            raise RuntimeError(f"batch {batch.batch_id} is not owned by this producer")
        if not batch.sealed or not batch._consumed:
            raise RuntimeError(f"batch {batch.batch_id} must be fully consumed before publication")
        for sequence in batch._accepted_sequences:
            entry = self._pending_rows.get(sequence)
            if entry is None or entry.batch_id != batch.batch_id:
                raise RuntimeError(f"accepted row {sequence} is not assigned to batch {batch.batch_id}")
            self._commit_row(sequence, reason="accepted")
        self._flush_cursor()
        self._published_version = batch.batch_id
        self._next_publish_batch_id += 1
        del self._batches[batch.batch_id]
        if self._buffer:
            self._drop_stale_buffered_groups()
        self._driver_wake.set()
        return self.resolved_rows

    def snapshot(self) -> dict[str, int | float | bool | None]:
        concurrency = self._concurrency_capacity()
        snapshot: dict[str, int | float | bool | None] = {
            "published_version": self._published_version,
            "accepted_samples": self._accepted_samples,
            "reserved_samples": self._reserved_samples,
            "buffered_groups": len(self._buffer),
            "in_flight_samples": len(self._in_flight),
            "admission_capacity": self._admission_capacity(),
            "staleness_capacity": max(0, self._staleness_capacity()),
            "concurrency_capacity": (None if concurrency is None else max(0, concurrency)),
            "source_exhausted": self._source_exhausted,
            "resolved_rows": self.resolved_rows,
            "fatal": self._failure is not None,
            "rows_submitted": self._stats.rows_submitted,
            "rows_accepted": self._stats.rows_accepted,
            "rows_rejected": self._stats.rows_rejected,
            "completion_refill_attempts": (self._stats.completion_refill_attempts),
            "completion_refill_rows_submitted": (self._stats.completion_refill_rows_submitted),
            "sample_fails": self._stats.sample_fails,
            "filter_drops": self._stats.filter_drops,
            "stale_group_drops": self._stats.stale_group_drops,
            "recoverable_errors": self._stats.recoverable_errors,
            "discard_errors": self._stats.discard_errors,
            "trajectory_drops": self._stats.trajectory_drops,
            "incomplete_group_retries": self._stats.incomplete_group_retries,
        }
        breaker = self._breaker.snapshot
        snapshot.update(
            {
                "breaker/consecutive_failures": breaker.consecutive_failures,
                "breaker/failures_in_window": breaker.failures_in_window,
                "breaker/observations_in_window": breaker.observations_in_window,
                "breaker/failure_rate": breaker.failure_rate,
                "breaker/tripped": breaker.tripped,
            }
        )
        return snapshot

    async def _drive(self) -> None:
        try:
            self._refill()
            while not self._closing and self._failure is None:
                self._finish_source_if_drained()
                if self._finished:
                    return
                if self._in_flight:
                    self._driver_wake.clear()
                    self._refill()
                    wake_task = asyncio.create_task(self._driver_wake.wait())
                    try:
                        done, _ = await asyncio.wait(
                            (*self._in_flight, wake_task),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    finally:
                        if not wake_task.done():
                            wake_task.cancel()
                        await asyncio.gather(wake_task, return_exceptions=True)
                    draws = [task for task in done if task is not wake_task]
                    for task in sorted(
                        draws,
                        key=lambda current: self._in_flight[current].submission_index,
                    ):
                        self._retire(task)
                        if self._failure is not None:
                            break
                        submitted = self._refill()
                        if submitted is not None:
                            self._stats.completion_refill_attempts += 1
                            self._stats.completion_refill_rows_submitted += submitted
                    continue

                self._refill()
                self._finish_source_if_drained()
                if self._finished or self._failure is not None:
                    return
                if self._in_flight:
                    continue
                if self._waiting_for_publish():
                    self._driver_wake.clear()
                    if self._admission_capacity() >= self._cpp:
                        continue
                    await self._driver_wake.wait()
                    continue
                raise RuntimeError(self._stall_message())
        except asyncio.CancelledError:
            if not self._closing:
                self._fail(RuntimeError("rollout producer was unexpectedly cancelled"))
            raise
        except Exception as error:
            self._fail(error)
        finally:
            await self._cancel_and_join_draws()

    async def _invoke(self, request: RolloutRow, sub_index: int) -> RolloutRun | None:
        run = await request.run_factory(sub_index)
        if isinstance(run, RolloutRun):
            try:
                validate_rollout_run_routing(run)
            except ValueError as error:
                logger.warning("Dropping rollout with invalid R3 data: %s", error)
                return None
        return run

    def _refill(self) -> int | None:
        if self._closing or self._failure is not None:
            return None
        # A retry retains its original staleness reservation, but other rows
        # may have reused its finished draws. Reacquire a whole row of slots.
        while self._retry_rows:
            free = self._concurrency_capacity()
            if free is not None and free < self._cpp:
                return 0
            sequence = self._retry_rows.popleft()
            self._submit_attempt(sequence, self._pending_rows[sequence].request)
        if self._source_exhausted:
            return None
        submitted = 0
        while self._ensure_prefetched():
            if self._admission_capacity() < self._cpp:
                break
            request = self._prefetched
            if request is None:
                raise RuntimeError("prefetched row disappeared")
            self._prefetched = None
            self._submit_row(request)
            submitted += 1
        self._record_refill_stop()
        return submitted

    def _record_refill_stop(self) -> None:
        if self._prefetched is None:
            return
        if self._staleness_capacity() < self._cpp:
            return
        concurrency = self._concurrency_capacity()
        if concurrency is not None and concurrency < self._cpp:
            return
        raise RuntimeError("rollout refill stopped without a limiting budget")

    def _ensure_prefetched(self) -> bool:
        if self._prefetched is not None:
            return True
        if self._source_exhausted:
            return False
        try:
            request = next(self._rows)
        except StopIteration:
            self._source_exhausted = True
            return False
        if not isinstance(request, RolloutRow):
            raise TypeError("rollout row source must yield RolloutRow instances, got " f"{type(request).__name__}")
        self._prefetched = request
        return True

    def _submit_row(self, request: RolloutRow) -> None:
        if self._admission_capacity() < self._cpp:
            raise RuntimeError("rollout row submitted without whole-row capacity")
        sequence = self._next_sequence
        self._next_sequence += 1
        self._pending_rows[sequence] = _CursorEntry(request=request)
        self._stats.rows_submitted += 1
        self._reserved_samples += self._cpp
        self._submit_attempt(sequence, request)

    def _submit_attempt(self, sequence: int, request: RolloutRow) -> None:
        for sub_index in range(self._cpp):
            self._assembler.note_started(
                sequence,
                submit_version=self._published_version,
                row_meta=request.row_meta if sub_index == 0 else None,
            )
            task = asyncio.create_task(
                self._invoke(request, sub_index),
                name=f"async-rl-rollout-{sequence}-{sub_index}",
            )
            self._in_flight[task] = _Draw(
                sequence=sequence,
                sub_index=sub_index,
                submission_index=self._next_submission_index,
            )
            self._next_submission_index += 1

    def _retire(self, task: asyncio.Task[RolloutRun | None]) -> None:
        draw = self._in_flight.pop(task)
        if task.cancelled():
            self._fail(RuntimeError("rollout task was unexpectedly cancelled"))
            return
        error = task.exception()
        if error is not None:
            classification = self._error_classifier(error)
            error_record = classification.as_log_record()
            if classification.disposition is ErrorDisposition.FATAL:
                logger.error(
                    "Async RL fatal rollout failure row=%s diagnostics=%s",
                    draw.sequence,
                    error_record,
                    extra={"rollout_error": error_record},
                )
                self._fail(error)
                return
            if classification.disposition is ErrorDisposition.DISCARD:
                self._stats.discard_errors += 1
                logger.error(
                    "Discarding trajectory row=%s code=%s trace_path=%s diagnostics=%s",
                    draw.sequence,
                    classification.reason,
                    classification.trace_path,
                    error_record,
                    extra={"rollout_error": error_record},
                )
            else:
                self._stats.recoverable_errors += 1
                try:
                    self._breaker.record_failure(error, classification)
                except CircuitBreakerTripped as breaker_error:
                    logger.error(
                        "Async RL rollout circuit breaker tripped diagnostics=%s",
                        error_record,
                        extra={"rollout_error": error_record},
                    )
                    self._fail(breaker_error)
                    return
                if self._stats.recoverable_errors == 1 or self._stats.recoverable_errors % 10 == 0:
                    logger.warning(
                        "Async RL recoverable rollout errors: total=%d reason=%s diagnostics=%s",
                        self._stats.recoverable_errors,
                        classification.reason,
                        error_record,
                        extra={"rollout_error": error_record},
                    )
            resolution = self._note_trajectory_dropped(draw.sequence)
        else:
            run = task.result()
            if run is None:
                resolution = self._note_trajectory_dropped(draw.sequence)
            elif isinstance(run, RolloutRun):
                self._breaker.record_success()
                resolution = self._assembler.add_run(draw.sequence, run)
            else:
                error = TypeError("rollout function must return RolloutRun or None, got " f"{type(run).__name__}")
                self._fail(error)
                return
        if resolution is not None:
            self._resolve_row(draw.sequence, resolution)

    def _note_trajectory_dropped(self, sequence: int) -> RowResolution | None:
        """Record an explicit per-trajectory discard without touching the breaker."""
        self._stats.trajectory_drops += 1
        return self._assembler.note_dropped(sequence)

    def _resolve_row(self, sequence: int, resolution: RowResolution) -> None:
        entry = self._pending_rows.get(sequence)
        if entry is None:
            raise RuntimeError(f"row sequence {sequence} is missing")
        if resolution.pg is None and entry.incomplete_retries < self._max_incomplete_group_retries:
            entry.incomplete_retries += 1
            self._stats.incomplete_group_retries += 1
            self._retry_rows.append(sequence)
            return
        self._reserved_samples -= self._cpp
        if resolution.pg is None:
            self._reject_row(sequence, reason="none")
            return
        if self._dynamic_filter_fn is not None and not self._dynamic_filter_fn(resolution.pg):
            self._reject_row(
                sequence,
                reason="filter",
                completed_rewards=tuple(resolution.pg.rewards),
            )
            return

        if self._buffer_rng is not None:
            if self._is_stale(resolution.min_submit_version):
                self._reject_row(sequence, reason="stale", completed_rewards=tuple(resolution.pg.rewards))
                return
            ready_at = time.monotonic()
            ready_utc = time.time()
            selection_metadata = None
            if self._buffer_selector is not None:
                selection_metadata = RolloutBufferCandidate(
                    submit_version=resolution.min_submit_version,
                    completion_lens=tuple(resolution.pg.completion_lens),
                    training_tokens=sum(datum.model_input.length for datum in resolution.pg.data),
                    ready_at=ready_at,
                )
            self._buffer.append(
                _BufferedGroup(
                    sequence=sequence,
                    group=resolution.pg,
                    submit_version=resolution.min_submit_version,
                    ready_at=ready_at,
                    ready_utc=ready_utc,
                    selection_metadata=selection_metadata,
                )
            )
            if len(self._buffer) == self._groups_per_batch:
                self._buffer_changed.set()
            return

        batch = self._batch_for_next_group()
        self._accept_group(batch, sequence=sequence, group=resolution.pg, submit_version=resolution.min_submit_version)
        if not batch._exposed:
            batch._exposed = True
            self._output.put_nowait(batch)
        if batch.realized_groups == batch.target_groups:
            self._seal_fill_batch()

    def _accept_group(
        self,
        batch: OptimizerBatch,
        *,
        sequence: int,
        group: PromptGroup,
        submit_version: int,
        ready_at: float | None = None,
        ready_utc: float | None = None,
    ) -> None:
        self._accepted_samples += self._cpp
        self._stats.rows_accepted += 1
        entry = self._pending_rows[sequence]
        entry.batch_id = batch.batch_id
        batch._append_group(
            sequence=sequence,
            group=group,
            submit_version=submit_version,
            source_token=entry.request.row_id,
            ready_at=ready_at,
            ready_utc=ready_utc,
        )

    def _is_stale(self, submit_version: int) -> bool:
        return self._published_version - submit_version > self._max_staleness

    def _drop_stale_buffered_groups(self) -> None:
        fresh: list[_BufferedGroup] = []
        for ready in self._buffer:
            if self._is_stale(ready.submit_version):
                self._reject_row(
                    ready.sequence,
                    reason="stale",
                    completed_rewards=tuple(ready.group.rewards),
                )
            else:
                fresh.append(ready)
        self._buffer = fresh

    def _reject_row(
        self,
        sequence: int,
        *,
        reason: str,
        completed_rewards: tuple[float, ...] = (),
    ) -> None:
        if reason == "none":
            self._stats.sample_fails += 1
        elif reason == "filter":
            self._stats.filter_drops += 1
        elif reason == "stale":
            self._stats.stale_group_drops += 1
        else:
            raise ValueError(f"unknown rollout rejection reason: {reason}")
        if self._fill_batch is None:
            self._pending_completed_rewards.extend(completed_rewards)
        elif completed_rewards:
            self._fill_batch._record_filtered_rewards(completed_rewards)
        self._commit_row(sequence, reason=reason)
        self._stats.rows_rejected += 1
        self._flush_cursor()

    def _batch_for_next_group(self) -> OptimizerBatch:
        if self._fill_batch is None:
            batch = OptimizerBatch(
                batch_id=self._next_batch_id,
                target_groups=self._groups_per_batch,
            )
            self._next_batch_id += 1
            self._fill_batch = batch
            self._batches[batch.batch_id] = batch
            if self._pending_completed_rewards:
                batch._record_filtered_rewards(tuple(self._pending_completed_rewards))
                self._pending_completed_rewards.clear()
        return self._fill_batch

    def _seal_fill_batch(self) -> None:
        batch = self._fill_batch
        if batch is None:
            return
        batch._seal()
        self._fill_batch = None

    def _finish_source_if_drained(self) -> None:
        if not self._source_exhausted or self._in_flight or self._retry_rows or self._finished:
            return
        self._seal_fill_batch()
        self._finished = True
        if self._buffer_rng is None:
            self._output.put_nowait(_PRODUCER_FINISHED)
        else:
            self._buffer_changed.set()

    def _commit_row(self, sequence: int, *, reason: str) -> None:
        request = self._pending_rows[sequence].request
        if request.on_committed is not None:
            request.on_committed(reason)
        del self._pending_rows[sequence]
        if request.on_resolved is not None:
            self._ordered_callbacks[sequence] = (request.on_resolved, reason)

    def _flush_cursor(self) -> None:
        # All submitted rows before the oldest pending row are resolved.
        # Legacy ordered callbacks retain only their function and reason.
        first_pending = next(iter(self._pending_rows), self._next_sequence)
        if self._ordered_callbacks:
            for sequence in range(self._cursor_flushed, first_pending):
                notification = self._ordered_callbacks.get(sequence)
                if notification is not None:
                    self._cursor_flushed = sequence
                    callback, reason = notification
                    callback(reason)
                    del self._ordered_callbacks[sequence]
        self._cursor_flushed = first_pending

    def _fail(self, error: BaseException) -> None:
        if self._failure is not None or self._closing:
            return
        affects_batch_id = self._fill_batch.batch_id if self._fill_batch is not None else self._next_batch_id
        self._failure = _ProducerFailed(error, affects_batch_id)
        if self._fill_batch is not None and self._fill_batch._exposed:
            self._fill_batch._fail(error)
        if self._buffer_rng is None:
            self._output.put_nowait(self._failure)
        else:
            self._buffer_changed.set()
        logger.error(
            "Async RL rollout producer failed: batch=%d error_type=%s",
            affects_batch_id,
            type(error).__name__,
        )
        self._driver_wake.set()

    async def _cancel_and_join_draws(self) -> None:
        pending = tuple(self._in_flight)
        self._in_flight.clear()
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    def _staleness_capacity(self) -> int:
        accounted = (
            self._accepted_samples_offset
            + self._accepted_samples
            + self._reserved_samples
            + len(self._buffer) * self._cpp
        )
        return (self._published_version + self._max_staleness + 1) * self._samples_per_batch - accounted

    def _concurrency_capacity(self) -> int | None:
        if self._max_concurrent is None:
            return None
        return self._max_concurrent - len(self._in_flight)

    def _admission_capacity(self) -> int:
        staleness = self._staleness_capacity()
        concurrency = self._concurrency_capacity()
        return max(0, staleness if concurrency is None else min(staleness, concurrency))

    def _waiting_for_publish(self) -> bool:
        return len(self._buffer) >= self._groups_per_batch or any(batch.sealed for batch in self._batches.values())

    def _stall_message(self) -> str:
        return (
            "Async rollout producer stalled with source remaining and no in-flight "
            f"work: accepted={self._accepted_samples}, reserved={self._reserved_samples}, "
            f"staleness_capacity={self._staleness_capacity()}, "
            f"concurrency_capacity={self._concurrency_capacity()}, "
            f"published_version={self._published_version}, "
            f"source_prefetched={self._prefetched is not None}"
        )


def _validate_producer_args(
    *,
    completions_per_prompt: int,
    prompt_groups_per_step: int,
    sampling_steps_ahead: int,
    max_concurrent_rollouts: int | None,
    min_group_size: int,
    max_incomplete_group_retries: int,
    initial_version: int,
) -> None:
    _require_positive_int("completions_per_prompt", completions_per_prompt)
    _require_positive_int("prompt_groups_per_step", prompt_groups_per_step)
    _require_nonnegative_int(
        "sampling_steps_ahead",
        sampling_steps_ahead,
    )
    _require_nonnegative_int("global_step", initial_version)
    if max_concurrent_rollouts is not None:
        _require_positive_int(
            "max_concurrent_rollouts",
            max_concurrent_rollouts,
        )
    if max_concurrent_rollouts is not None and (max_concurrent_rollouts < completions_per_prompt):
        raise ValueError(
            "max_concurrent_rollouts must fit one whole row: " f"{max_concurrent_rollouts} < {completions_per_prompt}"
        )
    _require_positive_int("min_group_size", min_group_size)
    _require_nonnegative_int(
        "max_incomplete_group_retries",
        max_incomplete_group_retries,
    )
    if min_group_size > completions_per_prompt:
        raise ValueError("min_group_size must be <= completions_per_prompt")


def _require_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value <= 0:
        raise ValueError(f"{name} must be > 0")


def _require_nonnegative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be >= 0")


__all__ = [
    "RolloutProducer",
    "RolloutRow",
]
