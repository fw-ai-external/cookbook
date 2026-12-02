"""Engine and sampling configuration shared by Harbor TITO runtimes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from training.utils.rl.rollout.setup import RolloutSetup

CALL_CLASSIFIER_MODES = frozenset({"all_policy", "tools_present", "adapter_metadata"})


def sampling_defaults_from_setup(setup: RolloutSetup) -> dict[str, Any]:
    sampling_defaults = {
        key: value
        for key, value in setup.sample_kwargs.items()
        if key not in {"max_tokens", "max_seq_len", "echo"}
    }
    if setup.sample_kwargs.get("include_routing_matrix") and setup.sample_kwargs.get("echo"):
        sampling_defaults["incremental_prompt_routing"] = True
    return sampling_defaults


def resolve_max_context_tokens(setup: RolloutSetup) -> int:
    """Translate the rollout's single ``max_seq_len`` into TITO terminology."""

    max_context_tokens = int(setup.sample_kwargs.get("max_seq_len") or 0)
    if max_context_tokens < 1:
        raise ValueError("sample_kwargs['max_seq_len'] must be positive")
    return max_context_tokens


def build_call_classifier(mode: str):
    """Build one protocol-level classifier selected by a harness adapter."""

    from fireworks.training.sdk import TITOChatRequest

    if mode == "tools_present":
        return lambda request: (
            ("policy", "tools_present")
            if request.tools
            else ("auxiliary", "tools_absent")
        )
    if mode == "all_policy":
        return lambda request: ("policy", "all_policy")
    if mode == "adapter_metadata":

        def classify_metadata(request: TITOChatRequest) -> tuple[str, str]:
            kind = request.adapter_metadata.get("call_kind")
            source = request.adapter_metadata.get("classifier_source")
            if kind in {"policy", "auxiliary"}:
                return str(kind), str(source or "adapter_metadata")
            raise ValueError("request is missing a valid _tito.call_kind")

        return classify_metadata
    raise ValueError(f"unsupported TITO call classifier: {mode}")


def build_engine_options(spec: Mapping[str, Any]) -> dict[str, Any]:
    # lazy: launch-spec serialization does not require the bundled SDK runtime.
    from fireworks.training.sdk import TrajectoryDriftPolicy

    return {
        "max_context_tokens": int(spec["max_context_tokens"]),
        "max_output_tokens": int(spec["max_output_tokens"]),
        "call_classifier": build_call_classifier(str(spec["call_classifier"])),
        "sampling_defaults": dict(spec.get("sampling_defaults") or {}),
        "keepalive_seconds": float(spec.get("keepalive_seconds", 5.0)),
        "default_drift_policy": TrajectoryDriftPolicy(
            max_masked_tokens=int(spec.get("max_masked_tokens", 1024)),
            on_other_mismatch=str(spec.get("on_other_mismatch", "new_segment")),  # type: ignore[arg-type]
            lineage_mode="tree",  # Select tree on the minimum supported SDK as well.
        ),
        "prompt_mode": spec.get("prompt_mode", "full_history"),
    }
