# RL: sampler timeout diagnostics

Use this reference when SDK rollout sampling raises
`DeploymentSamplerTimeoutError`, or when users report repeated timeout-like
sampler failures such as HTTP 408, HTTP 504, `ReadTimeout`,
`ConnectTimeout`, `WriteTimeout`, or `PoolTimeout`.

## When to adjust the timeout

The standard RL recipes use `DeployConfig.sample_timeout` (600 seconds by
default). For direct SDK calls, set `http_timeout` on the individual sampling
call. The timeout applies to each HTTP operation on each attempt. During
streaming it limits the wait for the next chunk. Retries can extend the total
elapsed time. Raising the client timeout cannot extend a task or service
deadline.

| Symptom | Action |
| --- | --- |
| Long inputs consistently hit a read timeout even in isolation | Try `DeployConfig(sample_timeout=900)` or pass `http_timeout=900` to the SDK call. Check whether the requests finish and compare output tokens per second. |
| Only large bursts fail or HTTP 429s increase | Reduce `max_concurrency_rollout_sample` in async RL or `prompt_groups_per_step` in synchronous RL. |
| A rollout or task ends before the sampling timeout | Check the caller's deadline. Allow enough time for every turn, tools and retries if the task can wait. |
| Failures persist at the same elapsed time after raising the timeout | Stop increasing it. Record the status, request ID and elapsed time for troubleshooting. |

The SDK retries transient failures without printing a line per retry.
Inspect `sampler.drain_metrics()` for per-attempt status and timing.
A final timeout alone does not identify the cause.

## What to read from the error

If retries are exhausted, inspect `SamplingRequestError` or its timeout
subclass `DeploymentSamplerTimeoutError`. Keep the `logical_request_id`,
`request_id`, `attempts`, `final_status` and `final_error_kind` when
reporting the failure. Use `as_error_record()` to capture the structured
details without copying prompt or response bodies.

Compare `prompt_tokens`, `max_tokens` and `http_timeout` with successful
requests. If only unusually long rows fail, shorten those inputs or reduce
`max_completion_tokens` when a shorter answer is acceptable. If queue
time and time to first token both rise with concurrency, try fewer simultaneous
rollouts. Missing metrics alone cannot identify the cause. See
[async RL metrics](async-rl-metrics.md#diagnose-the-bottleneck) for other
reasons the trainer may be waiting.

## Related

- [`rl-async.md`](rl-async.md): async RL overlap, waits, and off-policy gate.
- [`rl-concurrency.md`](rl-concurrency.md): rollout scheduling and concurrency.
- [`rl-hotload.md`](rl-hotload.md): sampler hotload and deployment readiness.
