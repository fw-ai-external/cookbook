"""Run Harbor/Mini-SWE through an environment-local TITO sidecar."""

from __future__ import annotations

from typing import TYPE_CHECKING

from training.examples.harbor_rl.harnesses.mini_swe.constants import (
    MINI_SWE_HARBOR_IMPORT_PATH,
    PINNED_MINI_SWE_VERSION,
)
from training.examples.harbor_rl.tito.rollout import (
    HarborHarness,
    HarborRollout,
    HarborSettings,
)

if TYPE_CHECKING:
    from training.utils.rl.rollout.setup import RolloutFn, RolloutSetup


def make_rollout_fn(
    setup: RolloutSetup,
    *,
    harbor: HarborSettings,
    max_turns: int | None = None,
) -> RolloutFn:
    """Create one logical Harbor/Mini-SWE rollout per call.

    Bind the settings with ``functools.partial`` to get a factory.
    """
    trial_kwargs: dict[str, object] = {}
    if max_turns is not None:
        if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
            raise ValueError(f"max_turns must be a positive integer, got {max_turns!r}")
        trial_kwargs["agent_extra_kwargs"] = {"max_turns": int(max_turns)}
    return HarborRollout(
        setup,
        HarborHarness(
            name="mini_swe",
            agent_import_path=MINI_SWE_HARBOR_IMPORT_PATH,
            agent_version=PINNED_MINI_SWE_VERSION,
            agent_provider="openai",
            call_classifier="all_policy",
            metadata={"mini_swe_version": PINNED_MINI_SWE_VERSION},
            trial_kwargs=trial_kwargs,
        ),
        harbor,
    )


__all__ = ["PINNED_MINI_SWE_VERSION", "make_rollout_fn"]
