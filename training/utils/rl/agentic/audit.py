"""Optional selection and post-update evidence, keyed by logical attempt."""

import json
from dataclasses import dataclass
from pathlib import Path

from training.utils.rl.losses import PromptGroup
from training.utils.rl.rollout.setup import DynamicFilterFn


@dataclass(frozen=True)
class Audit:
    root: Path

    def _append(self, group: PromptGroup, **event) -> None:
        start = 0
        with (self.root / "groups.jsonl").open("a", encoding="utf-8") as output:
            for meta in group.run_metadata:
                end = start + meta["num_segments"]
                row = dict(
                    event,
                    attempt_id=meta["attempt_id"],
                    trainable_tokens=meta["trainable_tokens"],
                    advantages=[float(a) for a in group.advantages[start:end]],
                )
                output.write(json.dumps(row, allow_nan=False) + "\n")
                start = end

    def track_filter(self, accept: DynamicFilterFn) -> DynamicFilterFn:
        def decide(group: PromptGroup) -> bool:
            keep = bool(accept(group))
            self._append(group, event="filter", accepted=keep)
            return keep

        return decide

    def updated(
        self, step: int, groups: tuple[PromptGroup, ...], versions: tuple[int, ...]
    ) -> None:
        """Called after a successful optimizer response, before checkpoint or publication."""
        for index, group in enumerate(groups):
            self._append(
                group,
                event="updated",
                step=step,
                group_index=index,
                submit_version=versions[index] if versions else None,
            )
