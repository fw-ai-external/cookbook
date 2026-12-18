"""Exhaustive finite models for cursor recovery and async batch publication."""

import asyncio
import json
from itertools import permutations, product

import pytest

from training.utils.checkpoint_manifest import (
    CheckpointClientState,
    decode_dataloader_manifest,
    encode_dataloader_manifest,
)
from training.utils.dataloader import CursorDataLoader
from training.utils.rl.async_rl import AsyncRLCoordinator, RolloutRow
from training.utils.rl.async_rl.producer import _CursorEntry
from training.utils.rl.async_rl.selection import _validate_indices
from training.utils.rl.losses import PromptGroup


def test_all_cursor_transitions() -> None:
    rows = range(10)
    for mask in range(1 << len(rows)):
        resolved = {i for i in rows if mask & (1 << i)}
        initial = CursorDataLoader(rows)
        for index in sorted(resolved):
            initial.mark_resolved(index)
        state = initial.snapshot()
        for index in rows:
            loader = CursorDataLoader(rows, resume_state=state)
            loader.mark_resolved(index)
            saved = CheckpointClientState(7, loader.snapshot())
            raw = json.dumps(encode_dataloader_manifest({"step": saved}))
            decoded, _ = decode_dataloader_manifest(raw, "memory")
            assert decoded["step"] == saved
            resumed = CursorDataLoader(rows, resume_state=decoded["step"].cursor_state)
            missing = sorted(set(rows) - resolved - {index})
            assert resumed.data_consumed == next(iter(missing), len(rows))
            assert resumed.remaining_items == len(missing)
            assert [item.index for item in resumed] == missing


def test_all_small_selections() -> None:
    for size in range(5):
        for count in range(size + 1):
            for indices in product(range(-1, size + 1), repeat=count):
                if len(set(indices) & set(range(size))) == count:
                    assert _validate_indices(indices, size=size, count=count) == indices
                else:
                    with pytest.raises(ValueError):
                        _validate_indices(indices, size=size, count=count)


def test_publication_schedules() -> None:
    """Enumerate four admitted rows, all finish orders, outcomes and publish delays."""
    rows = range(4)

    async def run(order: tuple[int, ...], accepted: tuple[bool, ...], delays: tuple[bool, ...]) -> None:
        producer = AsyncRLCoordinator(
            rows=[], completions_per_prompt=1, prompt_groups_per_step=2, sampling_steps_ahead=1
        )._producer
        commits, callbacks, pending = [], [], []
        for i in rows:
            request = RolloutRow(
                i,
                lambda: None,
                on_committed=lambda reason, i=i: commits.append((i, reason)),
                on_resolved=lambda reason, i=i: callbacks.append(i),
            )
            producer._pending_rows[i] = _CursorEntry(request)
        producer._next_sequence = len(rows)
        expected = {}
        version = 0

        def check() -> None:
            prefix = next((i for i in rows if i not in expected), len(rows))
            assert producer.resolved_rows == prefix
            assert callbacks == list(range(prefix))
            assert len(commits) == len(expected) and dict(commits) == expected
            assert producer.published_version == version

        async def publish() -> None:
            nonlocal version
            batch, indices = pending.pop(0)
            with pytest.raises(RuntimeError):
                producer.publish(batch)
            check()
            assert [g.source_token async for g in batch.groups()] == indices
            producer.publish(batch)
            version += 1
            expected.update(dict.fromkeys(indices, "accepted"))
            with pytest.raises(RuntimeError):
                producer.publish(batch)
            check()

        filling = []
        for step, i in enumerate(order):
            if accepted[i]:
                batch = producer._batch_for_next_group()
                producer._accept_group(batch, sequence=i, group=PromptGroup([], [], 1, []), submit_version=0)
                filling.append(i)
                if len(filling) == 2:
                    producer._seal_fill_batch()
                    pending.append((batch, filling))
                    filling = []
            else:
                producer._reject_row(i, reason="filter")
                expected[i] = "filter"
            check()
            if pending and not delays[step]:
                await publish()
        if filling:
            producer._seal_fill_batch()
            pending.append((batch, filling))
        if len(pending) == 2:
            with pytest.raises(RuntimeError, match="ordered"):
                producer.publish(pending[1][0])
            check()
        while pending:
            await publish()
        assert producer.resolved_rows == len(rows)

    async def explore() -> None:
        for order in permutations(rows):
            for accepted in product((False, True), repeat=len(rows)):
                for delays in product((False, True), repeat=len(rows)):
                    await run(order, accepted, delays)

    asyncio.run(explore())
