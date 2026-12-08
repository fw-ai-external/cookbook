"""Copy Harbor tasks and bake the pinned Mini-SWE runtime into the images."""

from __future__ import annotations

import argparse
from pathlib import Path

from training.examples.harbor_rl.tito.prepare_tasks import (
    build_python_harness_suffix,
    prepare_with_installer,
)

from .constants import _MINI_SWE_VENV, PINNED_MINI_SWE_VERSION

_MARKER = "# Added by fireworks TITO harbor.mini_swe.prepare_tasks"


def _suffix(restore_user: str | None) -> str:
    suffix = build_python_harness_suffix(marker=_MARKER, restore_user=None)
    suffix += (
        f"RUN set -eu; python3 -m venv {_MINI_SWE_VENV}; "
        f"{_MINI_SWE_VENV}/bin/python -m pip install --no-cache-dir "
        f"'mini-swe-agent=={PINNED_MINI_SWE_VERSION}' 'litellm==1.111.1'; "
        f"ln -sf {_MINI_SWE_VENV}/bin/mini-swe-agent /usr/local/bin/mini-swe-agent; "
        "mini-swe-agent --help >/dev/null\n"
    )
    if restore_user is not None:
        suffix += f"USER {restore_user}\n"
    return suffix


def prepare(
    source: Path,
    destination: Path,
    *,
    base_image: str | None = None,
    offline_verifier_cache: bool = False,
) -> list[Path]:
    return prepare_with_installer(
        source,
        destination,
        marker=_MARKER,
        suffix_builder=_suffix,
        base_image=base_image,
        offline_verifier_cache=offline_verifier_cache,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument(
        "--base-image",
        default=None,
        help="Optional immutable image@sha256 base for a single prepared task",
    )
    parser.add_argument(
        "--offline-verifier-cache",
        action="store_true",
        help="Prewarm SWE-bench uv verifier dependencies and set offline uv/pip env vars",
    )
    args = parser.parse_args()
    prepared = prepare(
        args.source,
        args.destination,
        base_image=args.base_image,
        offline_verifier_cache=args.offline_verifier_cache,
    )
    print(
        f"prepared {len(prepared)} Harbor task image contexts in "
        f"{args.destination} with the pinned Mini-SWE runtime"
    )


if __name__ == "__main__":
    main()
