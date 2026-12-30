"""Optional local case accounting for a single invocation of serverless async RL.

Record submission intent, published membership and exclusions separately.
Attempt IDs are scoped to this file. Never serialize prompts,
model outputs, arbitrary metadata, or credentials.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from itertools import count
from typing import Any

from training.utils.rl.rollout.types import RolloutRun, validate_rollout_run_routing

_TRACE_KEY = "_fireworks_case_attempt"


class CaseTrace:
    """Track the bounded set of unresolved cursors on the recipe event loop."""

    def __init__(self, path: str, rows: list[dict[str, Any]]):
        for row in rows:
            key = row.get("id")
            if type(key) not in (str, int) or key == "":
                raise ValueError("case tracing requires a nonempty string or integer id on every row")
        # Never append to an unrelated run or replace an earlier trace.
        self._stream = os.fdopen(
            os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8"
        )
        self._next = count()
        self._rows: dict[int, dict] = {}
        self._ready: set[int] = set()
        self._pending: dict[int, list[int]] = {}

    def _write(self, record: dict) -> None:
        self._stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
        self._stream.flush()  # best effort on process termination, not a transactional checkpoint

    def close(self) -> None:
        try:
            for row in self._rows.values():
                self._write({"event": "unresolved", "row": self._plain(row)})
        finally:
            self._stream.close()

    def begin(self, case_id: str | int, cursor: int, epoch: int, sample: int) -> dict:
        if cursor not in self._rows:
            self._rows[cursor] = {"case_id": case_id, "cursor": cursor, "epoch": epoch, "draws": {}, "last": {}}
        row = self._rows[cursor]
        if row["case_id"] != case_id or row["epoch"] != epoch:
            raise ValueError("case trace cursor changed identity")
        # An incomplete group may be retried with the very same sample indices.
        previous = row["last"].get(sample)
        if previous is not None:
            row["draws"][previous]["superseded"] = True
        draw = {"attempt": next(self._next), "sample": sample, "result": "interrupted"}
        row["draws"][draw["attempt"]] = draw
        row["last"][sample] = draw["attempt"]
        return draw

    def finish(self, draw: dict, run: RolloutRun | None) -> RolloutRun | None:
        if run is None:
            draw["result"] = "dropped"
            return None
        # The producer checks routing *after* the rollout returns. Mirror its
        # pure shape check so a rejected draw is never counted as a survivor.
        if any(s.routing_matrices is not None for s in run.segments):
            try:
                validate_rollout_run_routing(run)
            except ValueError:
                draw["result"] = "invalid_routing"
                return run
        meta = dict(run.metadata or {})
        if _TRACE_KEY in meta:
            raise ValueError("reserved case trace key already in rollout metadata")
        meta[_TRACE_KEY] = draw["attempt"]
        draw.update(result="scored", reward=float(run.segments[0].reward), segments=len(run.segments))
        return replace(run, metadata=meta)

    @staticmethod
    def _plain(row: dict) -> dict:
        return {k: row[k] for k in ("case_id", "cursor", "epoch")} | {"draws": list(row["draws"].values())}

    def resolve(self, cursor: int, reason: str) -> None:
        if reason == "accepted":
            self._ready.add(cursor)
            return
        row = self._rows[cursor]
        self._write({"event": "excluded", "reason": reason, "row": self._plain(row)})
        del self._rows[cursor]

    def submitting(self, step: int, groups: list) -> None:
        """Intent is not evidence that the optimizer ran or that a step was published."""
        intent = []
        for item in groups:
            cursor = item.source_token
            members = [m[_TRACE_KEY] for m in item.group.run_metadata]
            if item.batch_id != step or cursor in self._pending:
                raise ValueError("case trace repeated or inconsistent submission")
            self._pending[cursor] = members
            row = self._rows[cursor]
            intent.append(
                {"cursor": cursor, "case_id": row["case_id"], "epoch": row["epoch"], "members": members}
            )
        self._write({"event": "pending", "step": step, "rows": intent})

    def stage(self, step: int, submissions: list) -> list[dict]:
        """Validate actual submissions before the optimizer can advance."""
        staged = []
        seen = set()
        for submission in submissions:
            ctx = submission.context
            if ctx["step"] != step:
                raise ValueError("case trace step mismatch")
            for cursor, version, group in zip(
                ctx["rows"], ctx["versions"], submission.batch.groups, strict=True
            ):
                row = self._rows.get(cursor)
                if row is None or cursor in seen or (group.row_meta or {}).get("row_id") != row["case_id"]:
                    raise ValueError("case trace row mismatch")
                seen.add(cursor)
                # The group is in completion order and may have fewer than G results.
                members = []
                for meta, reward in zip(group.run_metadata, group.rewards, strict=True):
                    attempt = meta.get(_TRACE_KEY)
                    draw = row["draws"].get(attempt)
                    if (
                        not draw
                        or attempt in members
                        or draw.get("superseded")
                        or draw.get("reward") != reward
                        or draw["segments"] != meta["num_segments"]
                    ):
                        raise ValueError("case trace draw mismatch")
                    members.append(attempt)
                expected = {
                    d["attempt"]
                    for d in row["draws"].values()
                    if d["result"] == "scored" and not d.get("superseded")
                }
                if not members or set(members) != expected or self._pending.get(cursor) != members:
                    raise ValueError("case trace incomplete membership")
                staged.append(self._plain(row) | {"min_submit_version": version, "members": members})
        if seen != self._pending.keys():
            raise ValueError("case trace missing submission")
        return staged

    def publish(self, step: int, trained_against: int, staged: list[dict]) -> None:
        """One line per published update. A failed earlier phase cannot emit it."""
        if not staged or self._ready != {r["cursor"] for r in staged}:
            raise ValueError("case trace commit mismatch")
        self._write(
            {"event": "published", "step": step, "trained_against_version": trained_against, "rows": staged}
        )
        for cursor in self._ready:
            del self._rows[cursor]
        self._ready.clear()
        self._pending.clear()

    def check_complete(self) -> None:
        if self._rows or self._ready or self._pending:
            raise ValueError("case trace has unresolved rows at normal termination")
