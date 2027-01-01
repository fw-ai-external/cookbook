"""Check the sampler configuration passed through the isolated Harbor launch JSON."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from fireworks.training.sdk import DeploymentSampler
from training.examples.harbor_rl.tito import sidecar


@pytest.mark.parametrize("recipient", [None, "dedicated", "accounts/team/trainingRuns/run-" + "b" * 32])
@pytest.mark.parametrize("serverless", [False, True])
def test_sidecar_preserves_trainer_store_and_recipient(
    recipient: str | None, tmp_path: Path, serverless: bool
) -> None:
    client = DeploymentSampler("http://127.0.0.1:9", "adapter-a", api_key="fixture")
    restored = DeploymentSampler("http://127.0.0.1:9", "adapter-a", api_key="fixture")
    try:
        if recipient:
            client.negotiate_routing_matrix_format("parquet_v1", "store", replay_recipient=recipient)
        else:
            client.negotiate_routing_matrix_format("parquet_v1", "store")
        if serverless:
            # lazy: only the recipe wrapper requires the serverless training dependencies.
            from training.recipes.experiment.async_rl_loop_serverless import ServerlessSampler

            sampler = ServerlessSampler(SimpleNamespace(deployment_sampler=client))
        else:
            sampler = client
        setup = SimpleNamespace(
            sampler=sampler,
            inference_base_url=client.base_url,
            api_key="fixture",
            model="adapter-a",
            sample_kwargs={"max_seq_len": 512, "max_tokens": 64, "include_routing_matrix": True},
        )
        launch = sidecar.build_launch_spec(
            setup,
            sidecar.TITOSidecarBundle(tmp_path, "fixture"),
            sidecar.TITOSidecarSettings(renderer_name="renderer", bundle_root=tmp_path),
            call_classifier="tools_present",
            metadata={},
        )
        spec = json.loads(sidecar.launch_spec_json(launch))
        if recipient is None:
            spec.pop("replay_recipient", None)  # Existing plaintext launch specs omit this field.
        sidecar._restore_replay_binding(restored, spec)
        assert restored.model == "adapter-a"
        assert restored.r3_store_id == "store"
        if recipient:
            assert restored.negotiated_replay_store == "cmek-replay-v1:store"
            assert restored.replay_recipient == recipient
            spec.pop("replay_recipient")
            with pytest.raises(ValueError, match="bound training recipient"):
                sidecar._restore_replay_binding(restored, spec)
    finally:
        client.close()
        restored.close()
