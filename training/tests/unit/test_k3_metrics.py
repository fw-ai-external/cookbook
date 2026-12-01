"""k3 = r - 1 - log r stays nonnegative and accurate when the policy is near its reference."""

from types import SimpleNamespace

import pytest
import torch
from fireworks.training import sdk
from training.utils.rl.anchor import anchor_drift_metrics
from training.utils.rl.common import inference_drift_metrics
from training.utils.rl.losses import PolicyBatch
from training.utils.supervised import build_datum_from_token_mask

# Near-on-policy log ratios: about 1e-4, where exp(x) - x - 1 cancels in float32
# and comes out negative on average.
N = 4096
POLICY = torch.full((N,), -0.3, dtype=torch.float32)
DIFF = torch.randn(N, generator=torch.Generator().manual_seed(0), dtype=torch.float32) * 1e-4
REFERENCE = (POLICY - DIFF).tolist()
TRUE_K3 = ((POLICY.double() - torch.tensor(REFERENCE, dtype=torch.float64)) ** 2 / 2).mean().item()


def _batch(**logprobs):
    datum = build_datum_from_token_mask(token_ids=list(range(N + 1)), token_mask=[0] + [1] * N).datum
    return PolicyBatch(data=[datum], advantages=[1.0], prompt_lens=[1], **logprobs)


def test_inference_k3_is_nonnegative_near_on_policy():
    result = SimpleNamespace(
        loss_fn_outputs=[{"logprobs": sdk.TensorData(data=POLICY.tolist(), dtype="float32", shape=[N])}]
    )
    metrics = inference_drift_metrics(
        _batch(rollout_logprobs=[[0.0] + REFERENCE], raw_inference_logprobs=[REFERENCE]), result
    )

    assert metrics["inference_k3"] >= 0.0
    assert metrics["inference_k3"] == pytest.approx(TRUE_K3, rel=0.05)


def test_anchor_k3_is_nonnegative_near_on_policy():
    metrics = anchor_drift_metrics(
        _batch(anchor_logprobs=[[0.0] + POLICY.tolist()], rollout_logprobs=[[0.0] + REFERENCE])
    )

    assert metrics["anchor_k3"] >= 0.0
    assert metrics["anchor_k3"] == pytest.approx(TRUE_K3, rel=0.05)
