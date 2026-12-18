# Renderer verification

Run these checks from the Cookbook training directory with the development
dependencies installed.

```bash
python -m pytest -q tests/unit/test_renderer_matrix_coverage.py tests/unit/test_renderer_contract_harness.py
python -m pytest -q -rs tests/unit/test_renderer_properties.py tests/unit/test_renderer_hf_parity.py
```

For a focused rerun, pass `-k` with the registered renderer name. Check skips
for missing tokenizer assets before reporting coverage. These CPU checks
compare prompts with the upstream chat template and exercise parsing,
multi-turn rendering and loss masks. They cannot establish gateway parity.

When a token differs, inspect the first mismatch in the pytest output. Check
the tokenizer revision, system message, tool arguments, generation prefix and
stop tokens. Add a regression case to `tests/unit/renderer_scenarios.py` or a
focused renderer test. Record an intentional divergence only for its exact
renderer and scenario in `tests/unit/renderer_expected_divergences.py`.

For a training run, inspect Render Samples for the same conversation. Verify
that only the intended assistant content and stop tokens receive loss weight.
For a live deployment, compare sampled tokens and tool calls with the same
model, tokenizer and prompt before using those samples in training.
