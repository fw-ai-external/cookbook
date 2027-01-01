"""Regenerate the SDK copies of the reviewed Kimi renderer encoders."""

from __future__ import annotations

import hashlib
from pathlib import Path

def generate_sdk_encoder_text(source: str, profile: str) -> str:
    """Apply only SDK lint's import order and an unused local-name rename."""
    pins = {
        "kimi_k3": "b9cb7ae100fed34b9337f80dacee5abbf7e261fe9b74bc0e76366701d46f5333",
        "kimi_k31": "367f0a7ab8800f78f7e09dc31e58544ee7fc46eea992ea05b32d53506a921cc5",
        "kimi_k32_flash": "6ff0b0613bea4afb20b3479196d86a42e300ae179300b3e24ee15765052f7a65",
    }
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != pins[profile]:
        raise ValueError(f"unreviewed {profile} encoder source")
    typing_line = (
        "from typing import Any, Dict, Iterable, Optional"
        if profile == "kimi_k32_flash"
        else "from typing import Any, Iterable, Optional"
    )
    original_imports = f"from dataclasses import dataclass\n{typing_line}"
    sdk_imports = f"{typing_line}\nfrom dataclasses import dataclass"
    assert source.count(original_imports) == 1
    source = source.replace(original_imports, sdk_imports)
    if profile == "kimi_k3":
        original_loop = "for message_index, message in enumerate(messages):"
        assert source.count(original_loop) == 1
        source = source.replace(original_loop, "for _message_index, message in enumerate(messages):")
    return source


def main() -> int:
    public_repos = Path(__file__).resolve().parents[3]
    # Packaged copies keep SDK message sampling standalone. They are reviewed
    # assets, not a third implementation. Keep the source pins and apply only
    # deterministic SDK lint adaptations; never suppress the SDK's checks.
    for profile, source_relative, encoder_filename in (
        ("kimi_k3", "cookbook/training/renderer/_vendored/kimi_k3", "encoding_k3.py"),
        ("kimi_k31", "cookbook/training/renderer/tito/_vendored/kimi_k31", "encoding_k3.py"),
        ("kimi_k32_flash", "cookbook/training/renderer/tito/_vendored/kimi_k32_flash", "encoding_k32_flash.py"),
    ):
        destination = public_repos / "python-sdk/training/sdk/_vendored" / profile
        destination.mkdir(parents=True, exist_ok=True)
        for filename in ("__init__.py", encoder_filename, "LICENSE", "PROVENANCE.md"):
            data = (public_repos / source_relative / filename).read_bytes()
            if filename == encoder_filename:
                data = generate_sdk_encoder_text(data.decode("utf-8"), profile).encode("utf-8")
            if filename == "PROVENANCE.md":
                encoder = generate_sdk_encoder_text(
                    (public_repos / source_relative / encoder_filename).read_text(encoding="utf-8"), profile
                )
                adaptation = (
                    "# SDK packaged-encoder adaptation\n\n"
                    "The manifest below describes the reviewed upstream source. The SDK copy "
                    "differs only by the existing Ruff import order and, for K3, renaming the "
                    "unused loop index to `_message_index`. No template/token semantics change "
                    "and no lint rule is disabled. Regenerate using the Cookbook Kimi SDK encoder generator.\n\n"
                    f"SDK packaged SHA-256: `{hashlib.sha256(encoder.encode('utf-8')).hexdigest()}`.\n\n"
                    "## Original source manifest\n\n"
                )
                data = adaptation.encode("utf-8") + data
            if filename == "LICENSE":
                # Preserve all legal text; normalize only trailing whitespace
                # on newly packaged copies so git diff --check remains clean.
                data = b"\n".join(line.rstrip() for line in data.split(b"\n"))
            (destination / filename).write_bytes(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
