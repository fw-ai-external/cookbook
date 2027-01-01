"""Stream one JSON summary per attempt, including partial and untrained ones."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def _records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                break  # interrupted or concurrent write
            yield json.loads(line)


def review(root: Path):
    if not root.is_dir():
        raise NotADirectoryError(root)
    ledger = root / "groups.jsonl"
    groups = defaultdict(list)
    if ledger.exists():
        for event in _records(ledger):
            groups[event["attempt_id"]].append(event)
    for path in sorted(root.glob("*/events.jsonl")):
        uid = path.parent.name
        summary = {"attempt_id": uid, "status": "incomplete", "groups": groups[uid]}
        for event in _records(path):
            if event["event"] == "tool_parse_error":
                summary["tool_parse_errors"] = event["data"]["errors"]
            if event["event"] in {"start", "score", "end", "error", "drop"}:
                summary.update(event["data"])
        yield summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--flagged", action="store_true")
    args = parser.parse_args()
    for row in review(args.root):
        if not args.flagged or row.get("flags"):
            print(json.dumps(row))
