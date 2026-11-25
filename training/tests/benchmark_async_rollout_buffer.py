"""CPU-only async RL scheduler benchmark with fake rollout and trainer calls.

Run from the Cookbook checkout with its training dependencies installed:
    python -m training.tests.benchmark_async_rollout_buffer

For a baseline, run this script by absolute path with the base checkout on
``PYTHONPATH`` and pass ``--mode completion``. Each result prints the coordinator
source file Python imported.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from inspect import getfile, signature
from pathlib import Path

from training.utils.phase_tracing import configure_phase_tracing, phase_span
from training.utils.rl.async_rl import AsyncRLCoordinator, RolloutRow
from training.utils.rl.rollout import RolloutRun, RolloutSample


async def measure(
    *, rows: int, randomize: bool, rollout_delay: float, train_delay: float
) -> dict[str, float]:
    groups_per_step = 16
    completions = 4

    def make_row(index: int) -> RolloutRow:
        async def rollout(sample: int) -> RolloutRun:
            if rollout_delay:
                delay = 4 if (index * 3 + sample) % 11 == 0 else 1
                with phase_span("fake_rollout", category="rollout"):
                    await asyncio.sleep(rollout_delay * delay)
            return RolloutRun(
                segments=[
                    RolloutSample(
                        tokens=[1, 2], logprobs=[0.0, -0.1], loss_mask=[0, 1], reward=float(sample)
                    )
                ]
            )

        return RolloutRow(row_id=index, run_factory=rollout)

    # This benchmark also runs by absolute path against a pre-rename checkout.
    headroom = "sampling_steps_ahead"
    if headroom not in signature(AsyncRLCoordinator).parameters:
        headroom = "max_head_off_policy_versions"
    options = {headroom: 4}
    if randomize:
        options.update(random_rollout_buffer=True, rollout_seed=42)
    coordinator = AsyncRLCoordinator(
        rows=(make_row(index) for index in range(rows)),
        completions_per_prompt=completions,
        prompt_groups_per_step=groups_per_step,
        max_concurrent_rollouts=groups_per_step * completions * 2,
        advantage_fn=lambda rewards: rewards,
        **options,
    )

    cpu_started = time.process_time()
    started = time.perf_counter()
    version_offsets: list[int] = []
    requests = 0
    surplus_pulls = 0
    async with coordinator:
        while True:
            snapshot = coordinator.snapshot()
            with phase_span("next_batch", category="training"):
                batch = await coordinator.next_batch()
            if batch is None:
                break
            surplus_pulls += int(snapshot.get("buffered_groups", 0) or 0) > groups_per_step
            forward_ready = time.perf_counter()
            async for groups in batch.ready_group_batches():
                submitted = await coordinator.run_blocking("train_group", time.perf_counter, optimizer_batch=batch)
                forward_ready = max(forward_ready, submitted) + train_delay * (len(groups) / groups_per_step)
                requests += 1
            if train_delay:
                with phase_span("fake_forward_backward", category="training"):
                    await asyncio.sleep(max(0.0, forward_ready - time.perf_counter()))
            await coordinator.run_blocking("optimizer", lambda: None, optimizer_batch=batch)
            await coordinator.run_blocking("weight_sync", lambda: None, optimizer_batch=batch)
            result = coordinator.publish(batch)
            version_offsets.extend(result.trained_against_version - version for version in batch.submit_versions)

    elapsed = time.perf_counter() - started
    cpu_elapsed = time.process_time() - cpu_started
    stale = int(coordinator.snapshot().get("stale_group_drops", 0) or 0)
    assert coordinator.resolved_rows == len(version_offsets) + stale == rows
    return {
        "rows_per_second": rows / elapsed,
        "trained_groups_per_second": len(version_offsets) / elapsed,
        "cpu_microseconds_per_row": cpu_elapsed * 1e6 / rows,
        "mean_version_offset": statistics.mean(version_offsets),
        "stale_percent": 100 * stale / rows,
        "submit_requests": requests,
        "surplus_pulls": surplus_pulls,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--mode", choices=("all", "completion", "random"), default="all")
    parser.add_argument("--scenario", choices=("all", "cpu", "trainer", "rollout"), default="all")
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.rows < 1 or args.repeats < 1:
        parser.error("--rows and --repeats must be positive")
    if args.trace:
        recorder = configure_phase_tracing(args.trace)
    else:
        recorder = None
    modes = ("completion", "random") if args.mode == "all" else (args.mode,)
    coordinator_source = str(Path(getfile(AsyncRLCoordinator)).resolve())
    scenarios = {"cpu": (0.0, 0.0), "trainer": (0.0003, 0.008), "rollout": (0.005, 0.001)}
    for scenario, (rollout_delay, train_delay) in scenarios.items():
        if args.scenario not in ("all", scenario):
            continue
        runs: dict[str, list[dict[str, float]]] = {mode: [] for mode in modes}
        for repeat in range(args.repeats):
            for mode in modes if repeat % 2 == 0 else reversed(modes):
                result = asyncio.run(
                    measure(
                        rows=args.rows,
                        randomize=mode == "random",
                        rollout_delay=rollout_delay,
                        train_delay=train_delay,
                    )
                )
                runs[mode].append(result)
        for mode, results in runs.items():
            medians = {key: round(statistics.median(run[key] for run in results), 3) for key in results[0]}
            print(json.dumps({"scenario": scenario, "mode": mode, "coordinator_source": coordinator_source, **medians}))
    if recorder is not None and args.trace is not None:
        args.trace.write_text(json.dumps(recorder.payload()))


if __name__ == "__main__":
    main()
