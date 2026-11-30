"""Check the dedicated example's sequencing, provisioning, and numerical guard."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from fireworks.training import sdk
from training.examples.dimuon.train import run, train_step


def result(
    scores: list[float], metrics: dict[str, float] | None = None
) -> SimpleNamespace:
    return SimpleNamespace(
        loss_fn_outputs=[{"logprobs": SimpleNamespace(data=scores)}],
        metrics=metrics,
    )


@pytest.mark.parametrize("after", [[-1.9, -0.9], [-2.0, -1.0], [float("nan"), -1.0]])
def test_update_checks_scores_and_sends_dimuon(after: list[float]) -> None:
    client = MagicMock()
    client.forward_backward.return_value.result.return_value = result([-2.0, -1.0])
    client.optim_step.return_value.result.return_value = result([], {"step": 1.0})
    client.forward.return_value.result.return_value = result(after)
    if after == [-1.9, -0.9]:
        assert train_step(client, [1, 2, 3], 0.001, "dimuon")["max_logprob_delta"] > 0
    else:
        with pytest.raises(RuntimeError):
            train_step(client, [1, 2, 3], 0.001, "dimuon")
    assert isinstance(
        client.optim_step.call_args.kwargs["optim_params"], sdk.DimuonParams
    )
    assert [call[0] for call in client.mock_calls] == [
        "forward_backward",
        "forward_backward().result",
        "optim_step",
        "optim_step().result",
        "forward",
        "forward().result",
    ]


@pytest.mark.parametrize("optimizer", ["default", "adamw", "dimuon"])
def test_example_creates_optimizer_on_managed_dedicated_shape(
    monkeypatch: pytest.MonkeyPatch,
    optimizer: str,
) -> None:
    factory = MagicMock()
    service = MagicMock(spec=sdk.FiretitanServiceClient)
    factory.return_value = service
    client = service.create_lora_training_client.return_value
    client.get_tokenizer.return_value.encode.return_value = [1, 2, 3]
    client.forward_backward.return_value.result.return_value = result([-2.0, -1.0])
    client.optim_step.return_value.result.return_value = result([], {"step": 1.0})
    client.forward.return_value.result.return_value = result([-1.9, -0.9])
    monkeypatch.setattr(sdk.FiretitanServiceClient, "from_firetitan_config", factory)
    assert (
        run(
            base_model="model",
            training_shape="shape",
            rank=32,
            **({"optimizer": optimizer} if optimizer != "default" else {}),
        )["max_logprob_delta"]
        > 0
    )
    assert factory.call_args.kwargs["max_lora_rank"] == 32
    assert factory.call_args.kwargs["training_shape_id"] == "shape"
    assert factory.call_args.kwargs["create_deployment"] is False
    assert factory.call_args.kwargs["cleanup_trainer_on_close"] is True
    assert "region" not in factory.call_args.kwargs
    if optimizer == "default":
        assert "optimizer" not in factory.call_args.kwargs
    else:
        assert factory.call_args.kwargs["optimizer"].type == optimizer
    kwargs = service.create_lora_training_client.call_args.kwargs
    assert "optimizer" not in kwargs
    assert "optimizer_config" not in kwargs
    expected_params = sdk.DimuonParams if optimizer == "dimuon" else sdk.AdamParams
    assert isinstance(
        client.optim_step.call_args.kwargs["optim_params"], expected_params
    )
    service.close.assert_called_once()
