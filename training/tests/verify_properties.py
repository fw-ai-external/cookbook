"""Optional differential checks. Run explicitly with pytest and Hypothesis."""

import math

import pytest
import torch
from hypothesis import given, settings, strategies as st

from training.tests.verify_contracts import configuration
from training.utils.rl.algorithm.grpo import GRPOConfig, make_loss_fn
from training.utils.rl.async_rl.selection import _validate_indices
from training.utils.rl.losses import PolicyBatch, PromptGroup, combine_prompt_groups
from training.utils.rl.streaming import merge_policy_batches


@settings(max_examples=500, derandomize=True)
@given(st.integers(0, 100), st.lists(st.integers(-5, 105), max_size=24))
def test_selection(size: int, indices: list[int]) -> None:
    if len(set(indices)) == len(indices) and all(0 <= i < size for i in indices):
        assert _validate_indices(indices, size=size, count=len(indices)) == tuple(indices)
    else:
        with pytest.raises(ValueError):
            _validate_indices(indices, size=size, count=len(indices))


@settings(max_examples=200, derandomize=True)
@given(st.lists(st.lists(st.integers(1, 16), min_size=1, max_size=8), min_size=1, max_size=8))
def test_partition_invariance(lengths: list[list[int]]) -> None:
    groups = [
        PromptGroup(
            data=list(range(len(lens))),
            advantages=[float(n) for n in lens],
            prompt_len=lens[0],
            prompt_lens=lens,
            rewards=[1.0] * len(lens),
            inf_logprobs=[[-1.0] * n for n in lens],
        )
        for lens in lengths
    ]
    assert merge_policy_batches([combine_prompt_groups([g]) for g in groups]) == combine_prompt_groups(groups)


@settings(max_examples=300, derandomize=True, deadline=None)
@given(st.integers(0, 8), st.integers(-8, 8), st.lists(st.integers(-20, 10), min_size=1, max_size=12))
def test_grpo_loss_and_gradient(prefix: int, advantage: int, offsets: list[int]) -> None:
    # Multiples of 0.1 avoid the nondifferentiable log(0.8) and log(1.2) boundaries.
    delta = [x / 10 for x in offsets]
    values = [-1.5] * prefix + [x - 2.0 for x in delta]
    pi = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    batch = PolicyBatch(
        data=[], advantages=[advantage], prompt_lens=[prefix + 1], rollout_logprobs=[[-2.0] * len(values)]
    )
    loss, metrics = make_loss_fn(batch, GRPOConfig())([], [pi])
    loss.backward()
    ratios = [math.exp(x) for x in delta]
    expected = [-advantage * (min(r, 1.2) if advantage >= 0 else max(r, 0.8)) for r in ratios]
    gradient = [0.0 if advantage * (r - 1) > abs(advantage) * 0.2 else -advantage * r for r in ratios]
    assert metrics["active_tokens"] == len(offsets)
    assert loss.item() == pytest.approx(sum(expected))
    assert pi.grad.tolist() == pytest.approx([0.0] * prefix + gradient)


@settings(max_examples=500, derandomize=True)
@given(st.integers(), st.integers(), st.integers(), st.integers(), st.integers())
def test_admission_arguments(copies: int, slots: int, minimum: int, retries: int, ahead: int) -> None:
    assert configuration(copies, slots, minimum, retries, ahead) == (
        1 <= minimum <= copies <= slots and retries >= 0 and ahead >= 0
    )
