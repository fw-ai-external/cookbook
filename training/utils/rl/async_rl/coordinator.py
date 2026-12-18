"""Public coordinator joining rollout production and serialized training."""

from __future__ import annotations

import asyncio
import functools
import time
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, TypeVar

from training.utils.rl.rollout.setup import DynamicFilterFn
from training.utils.data import compute_advantages
from training.utils.termination import wait_until_done
from training.utils.logging import bind_metric_capture
from training.utils.phase_tracing import bind_phase_trace_context, phase_span
from training.utils.rl.async_rl.batch import OptimizerBatch
from training.utils.rl.async_rl.errors import (
    CircuitBreakerConfig,
    RolloutErrorClassifier,
    classify_rollout_error,
)
from training.utils.rl.async_rl.producer import (
    RolloutProducer,
    RolloutRow,
)
from training.utils.rl.async_rl.selection import RolloutBufferSelector
from training.utils.rl.rollout.group_assembler import AdvantageFn

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class PublishResult:
    """Domain result of publishing one trained optimizer batch."""

    resolved_rows: int
    trained_against_version: int
    step_time: float


class AsyncRLCoordinator:
    """Small coordinator joining the producer, batch queue, and trainer thread."""

    def __init__(
        self,
        *,
        rows: Iterable[RolloutRow],
        completions_per_prompt: int,
        prompt_groups_per_step: int,
        sampling_steps_ahead: int,
        max_concurrent_rollouts: int | None = None,
        advantage_fn: AdvantageFn = compute_advantages,
        router_replay_completion_only: bool = True,
        min_group_size: int = 1,
        max_incomplete_group_retries: int = 0,
        dynamic_filter_fn: DynamicFilterFn | None = None,
        global_step: int = 0,
        resolved_rows_offset: int = 0,
        resolved_rows_fn: Callable[[], int] | None = None,
        error_classifier: RolloutErrorClassifier = classify_rollout_error,
        circuit_breaker: CircuitBreakerConfig | None = None,
        random_rollout_buffer: bool = False,
        rollout_seed: int = 0,
        rollout_buffer_selector: RolloutBufferSelector | None = None,
        mask_truncated_segments: bool = False,
    ) -> None:
        self._active_operation: str | None = None
        self._active_batch: OptimizerBatch | None = None
        self._started = False
        self._closed = False
        self._step_started_at: float | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._producer = RolloutProducer(
            rows=rows,
            completions_per_prompt=completions_per_prompt,
            prompt_groups_per_step=prompt_groups_per_step,
            sampling_steps_ahead=sampling_steps_ahead,
            max_concurrent_rollouts=max_concurrent_rollouts,
            advantage_fn=advantage_fn,
            router_replay_completion_only=router_replay_completion_only,
            min_group_size=min_group_size,
            max_incomplete_group_retries=max_incomplete_group_retries,
            dynamic_filter_fn=dynamic_filter_fn,
            initial_version=global_step,
            resolved_rows_offset=resolved_rows_offset,
            resolved_rows_fn=resolved_rows_fn,
            error_classifier=error_classifier,
            circuit_breaker=circuit_breaker,
            random_rollout_buffer=random_rollout_buffer,
            rollout_seed=rollout_seed,
            rollout_buffer_selector=rollout_buffer_selector,
            mask_truncated_segments=mask_truncated_segments,
        )

    @property
    def global_step(self) -> int:
        return self._producer.published_version

    @property
    def published_version(self) -> int:
        return self._producer.published_version

    @property
    def resolved_rows(self) -> int:
        return self._producer.resolved_rows

    def start(self) -> None:
        if self._started:
            raise RuntimeError("async RL coordinator already started")
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="async-rl-trainer",
        )
        self._step_started_at = time.monotonic()
        self._producer.start()
        self._started = True

    async def next_batch(self) -> OptimizerBatch | None:
        self._require_started()
        if self._active_batch is not None:
            raise RuntimeError(f"batch {self._active_batch.batch_id} must publish before next_batch")
        self._active_batch = await self._producer.next_batch()
        return self._active_batch

    async def run_blocking(
        self,
        operation: str,
        function: Callable[..., T],
        *args: Any,
        optimizer_batch: OptimizerBatch | None = None,
        **kwargs: Any,
    ) -> T:
        """Run one native blocking call without blocking rollout production."""

        self._require_started()
        if self._active_operation is not None:
            raise RuntimeError(f"trainer operation {self._active_operation!r} is already active")
        if optimizer_batch is not None:
            if self._active_batch is not optimizer_batch:
                raise RuntimeError(f"batch {optimizer_batch.batch_id} is not the active trainer batch")
        tracks_training = optimizer_batch is not None and operation in {
            "train_group",
            "optimizer",
        }
        if tracks_training and optimizer_batch is not None:
            optimizer_batch.start_training()
        executor = self._executor
        if executor is None:
            raise RuntimeError("trainer executor is unavailable")
        self._active_operation = operation
        try:
            attributes = {"batch_id": optimizer_batch.batch_id} if optimizer_batch is not None else None
            with phase_span(
                operation,
                category="async",
                attributes=attributes,
            ):
                call = functools.partial(function, *args, **kwargs)
                worker_future = executor.submit(bind_metric_capture(bind_phase_trace_context(call)))
                result = await self._await_joined(worker_future)
            if optimizer_batch is not None and operation == "optimizer":
                optimizer_batch._train_finished_at = time.monotonic()
            return result
        finally:
            self._active_operation = None

    def raise_if_failed(self, batch: OptimizerBatch | None = None) -> None:
        failure = self._producer.failure
        if failure is None:
            return
        if batch is None or failure.affects_batch_id <= batch.batch_id:
            raise failure.error

    def publish(self, batch: OptimizerBatch) -> PublishResult:
        """Publish after hotload and commit accepted rows."""

        if self._active_batch is not batch:
            raise RuntimeError(f"batch {batch.batch_id} is not active")
        trained_against_version = self.published_version
        resolved_rows = self._producer.publish(batch)
        published_at = time.monotonic()
        step_started_at = self._step_started_at
        if step_started_at is None:
            raise RuntimeError("async RL coordinator has no active step timer")
        step_time = max(0.0, published_at - step_started_at)
        self._step_started_at = published_at
        self._active_batch = None
        return PublishResult(
            resolved_rows=resolved_rows,
            trained_against_version=trained_against_version,
            step_time=step_time,
        )

    def snapshot(self) -> dict[str, int | float | bool | dict[str, int] | None]:
        """Return an observation-only coordinator snapshot."""

        return self._producer.snapshot()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await self._producer.aclose()
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)
                self._executor = None

    async def __aenter__(self) -> AsyncRLCoordinator:
        self.start()
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    async def _await_joined(self, worker_future: Future[T]) -> T:
        async_future = asyncio.wrap_future(worker_future)
        cancelled = await wait_until_done(async_future)
        if cancelled is not None:
            if not async_future.cancelled():
                async_future.exception()  # Retrieve the error while preserving owner cancellation.
            raise cancelled
        return async_future.result()

    def _require_started(self) -> None:
        if not self._started or self._closed:
            raise RuntimeError("async RL coordinator is not running")


__all__ = [
    "AsyncRLCoordinator",
    "PublishResult",
]
