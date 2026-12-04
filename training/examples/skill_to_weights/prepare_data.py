#!/usr/bin/env python3
"""Download the pinned skill-to-weights datasets from Hugging Face.

Files (row counts and sha256 are pinned in FILES below):

  pep8/cases.jsonl       40  — 24 train / 16 test prompts + labels
  pep8/sft_train.jsonl   76  — chat SFT rows (neutral system, no skill text)
  caveman/cases.jsonl    40  — 24 train / 16 test
  caveman/sft_train.jsonl 57 — chat SFT rows

Usage (from ``training/``)::

    python -m training.examples.skill_to_weights.prepare_data
    python -m training.examples.skill_to_weights.prepare_data --skills pep8
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import requests

# Lives under sinan-fireworks until write access lands on the fireworks-ai org;
# byte-identical content, transfer the repo when org access is available.
HF_REPO_ID = "sinan-fireworks/skill-to-weights"
HF_REVISION = "7e2f4ba7e011cc95abbaf76df27392b7c5d8f406"
DATA_DIR = Path(__file__).resolve().parent / "data"

FILES: dict[str, dict[str, object]] = {
    "pep8/cases.jsonl": {
        "rows": 40,
        "sha256": "4e220c9754d49872d0152376a610c06b5a4b6d323d3fbb0e4f539202e1e8f219",
    },
    "pep8/sft_train.jsonl": {
        "rows": 76,
        "sha256": "eeeb70ab627994b42009c25b83bf187a5ac2e10017a1cdaf0249eb647757963b",
    },
    "caveman/cases.jsonl": {
        "rows": 40,
        "sha256": "875b162bfa25a47e10986102841661fa064ac5ac303aea39e698831e49c215e8",
    },
    "caveman/sft_train.jsonl": {
        "rows": 57,
        "sha256": "70484e3aaf209711fa41ec378321c93d9fc5613fd90ca444ac66417bc913807f",
    },
}

SKILLS = ("pep8", "caveman")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(rel: str, force: bool) -> Path:
    meta = FILES[rel]
    expect_sha = str(meta["sha256"])
    expect_rows = int(meta["rows"])
    out_path = DATA_DIR / rel

    if out_path.exists() and not force:
        got_sha = _sha256_file(out_path)
        if got_sha == expect_sha:
            print(f"{rel}: already present ({expect_rows} rows, sha256 ok)")
            return out_path
        print(f"{rel}: local file hash mismatch; re-downloading")

    url = (
        f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/"
        f"{HF_REVISION}/{rel}"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".partial")
    try:
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            with tmp_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    if chunk:
                        handle.write(chunk)

        got_sha = _sha256_file(tmp_path)
        with tmp_path.open(encoding="utf-8") as handle:
            got_rows = sum(1 for line in handle if line.strip())
        if got_sha != expect_sha:
            raise RuntimeError(f"{rel}: sha256 {got_sha} != pinned {expect_sha}")
        if got_rows != expect_rows:
            raise RuntimeError(f"{rel}: {got_rows} rows != pinned {expect_rows}")
        tmp_path.replace(out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    print(f"{rel}: downloaded {got_rows} rows -> {out_path}")
    return out_path


def files_for_skills(skills: list[str]) -> list[str]:
    wanted = []
    for skill in skills:
        for suffix in ("cases.jsonl", "sft_train.jsonl"):
            wanted.append(f"{skill}/{suffix}")
    unknown = [name for name in wanted if name not in FILES]
    if unknown:
        raise ValueError(f"unknown files: {unknown}")
    return wanted


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skills",
        default=",".join(SKILLS),
        help="Comma-separated subset of: " + ",".join(SKILLS),
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if hashes match.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    skills = [part.strip() for part in args.skills.split(",") if part.strip()]
    bad = [name for name in skills if name not in SKILLS]
    if bad:
        print(f"unknown skills: {bad}; choose from {list(SKILLS)}", file=sys.stderr)
        return 2

    for rel in files_for_skills(skills):
        download_file(rel, force=args.force)

    print(f"source: https://huggingface.co/datasets/{HF_REPO_ID}/tree/{HF_REVISION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
