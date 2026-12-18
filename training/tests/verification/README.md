# Training verification

Run from cookbook/training with the Training SDK installed.

Use the normal CPU test dependencies plus crosshair-tool, z3-solver and
hypothesis for the optional checks. No training service is required.

```sh
python -m pytest -q tests/unit/test_recovery_model.py tests/unit/test_async_rl_train.py tests/unit/test_rl_streaming.py tests/unit/test_termination.py
python -m pytest -q tests/verify_properties.py
python tests/verify_proofs.py
crosshair check tests/verify_contracts.py --report_all --per_condition_timeout 15
cd tests/verification
java -cp "$TLA2TOOLS_JAR" tlc2.TLC -workers 2 -config FIFO.cfg Rollout.tla
java -cp "$TLA2TOOLS_JAR" tlc2.TLC -workers 2 -config Rollout.cfg Rollout.tla
```

## What each check establishes

- TLC explores four rows, two draws per row, three slots, one retry, one
  group per optimizer step and one extra step of admission. It checks slot
  capacity, single publication, buffered freshness and eventual termination
  under weak fairness. A successful publish abstracts consumption, optimizer
  and hotload into one action. Real transport failures and task cancellation
  are outside this model. Retry ordering is nondeterministic.
- FIFO permits old completions. With one extra step, rows A and B can start
  together, A and C can publish first, and B can train two versions late.
  Only buffered selection enforces a maximum age.
- To reproduce the concurrency defect, bypass the Start slot guard for
  retries in a scratch copy. TLC reaches live counts (2,0), (1,0), (1,2),
  (0,2), (2,2). The last state exceeds three slots. The real implementation
  regression is test_incomplete_retry_waits_for_whole_row_concurrency_after_source_exhaustion.
- Z3 checks induction steps on abstract sample counts and the clipped GRPO
  surrogate over real numbers. Hypothesis checks CPU gradients and loss
  against a scalar reference away from clip boundaries, with no KL penalty,
  as well as partition equivalence, selectors and configuration.
- The recovery tests enumerate 10,240 cursor transitions including repeats,
  manifest round trips and restart. The producer tests cover 6,144 input
  combinations of four admitted rows, completion order, filtering and publish
  delays. They inject completed groups and assume callbacks succeed.
- CrossHair checks production functions. Inspect the report even when it
  exits successfully. The pair selector and configuration contracts remained
  inconclusive with a 15-second budget. The strict age predicate and four-row
  contiguous cursor step were confirmed.
