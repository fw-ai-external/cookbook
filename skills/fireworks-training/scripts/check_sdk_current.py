#!/usr/bin/env python3
"""Check whether a project's Fireworks training packages are the latest published.

Usage: python3 check_sdk_current.py [ENV]

ENV is the project's Python environment folder, `.venv` in the current folder
by default (skills pass an absolute path, so no `cd` is needed), where the
setup steps in references/sdk-setup.md create it. The script reads the
installed versions of `fireworks-ai` (the Training SDK) and
`fireworks-training-cookbook` from the environment's package metadata files and
compares them with the newest stable releases on PyPI. It never runs the
environment's Python: a project folder can hold any file under that name.

The SDK target is the newest release the installed cookbook accepts (its
`fireworks-ai` requirement), or, without the cookbook, the newest release of
the installed major version. When the cookbook is installed, the printed
command names both packages, so pip keeps the SDK inside the cookbook's range.

The first word of the output is the result:

  current   the installed packages are the newest published
  outdated  newer ones are published; the output prints the update command
  unknown   nothing to check (no .venv, a local checkout of either package)
            or the check could not run (offline); keep going

It changes nothing, always exits 0 and never raises: any failure prints
`unknown`, so the check can't block work.

Remote off switch: while the published repo contains
skills/fireworks-training/.no-sdk-check, every installed copy of this script
prints `unknown` and the agent says nothing. Commit the empty file to turn the
check off, delete it to turn it back on. It is separate from the skills
check's .no-update-check so a bad SDK release can stop upgrade prompts
without also stopping skill updates.
"""

from __future__ import annotations

import json
import os
import re
import email.parser
import shlex
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

INDEX_URL = os.environ.get("FIREWORKS_SDK_INDEX_URL", "https://pypi.org/pypi").rstrip("/")
PAUSE_URL = os.environ.get(
    "FIREWORKS_SDK_PAUSE_URL",
    "https://raw.githubusercontent.com/fw-ai-external/cookbook/main/skills/fireworks-training/.no-sdk-check",
)
FETCH_TIMEOUT_S = 15
SDK = "fireworks-ai"
COOKBOOK = "fireworks-training-cookbook"

VERSION = re.compile(r"^v?(\d+(?:\.\d+)*)(?:(a|b|rc)(\d+))?(?:\.post(\d+))?(?:\.dev(\d+))?$")
PRE_RANK = {"a": 0, "b": 1, "rc": 2}
SPEC = re.compile(r"^(~=|==|!=|<=|>=|<|>)\s*(\S+)$")
SAFE_ARG = re.compile(r"^[A-Za-z0-9_./:-]+$")


def parse(version: str) -> tuple | None:
    """A sortable key for plain PEP 440 versions; None for anything else."""
    m = VERSION.match(version.strip().lower())
    if not m:
        return None
    release = tuple(int(x) for x in m.group(1).split("."))
    release = release + (0,) * (6 - len(release))
    if m.group(5) is not None:  # .devN sorts before everything else of the release
        stage = (-1, int(m.group(5)))
    elif m.group(2):
        stage = (PRE_RANK[m.group(2)], int(m.group(3)))
    else:
        stage = (3, 0)
    return (release, stage, int(m.group(4) or 0))


def is_stable(key: tuple) -> bool:
    return key[1] == (3, 0)


def sdk_range(requires: list[str]) -> list[tuple[str, tuple, int]] | None:
    """The cookbook's `fireworks-ai` specifiers as (operator, version key, parts).

    None when the requirement is missing or uses a form this script doesn't
    read (wildcards, local versions); the caller then compares by major.
    """
    for line in requires:
        if ";" in line:  # an extra or a platform marker, not the base requirement
            continue
        m = re.match(r"^\s*fireworks[-_.]ai\s*(?:\[[^\]]*\])?\s*(.*)$", line, re.IGNORECASE)
        if not m:
            continue
        specs = []
        for part in filter(None, (p.strip() for p in m.group(1).strip("() ").split(","))):
            spec = SPEC.match(part)
            key = parse(spec.group(2)) if spec else None
            if key is None or (spec.group(1) == "~=" and len(spec.group(2).split(".")) < 2):
                return None
            parts = len(spec.group(2).split("+")[0].split("."))
            specs.append((spec.group(1), key, parts))
        return specs or None
    return None


def allowed(key: tuple, specs: list[tuple[str, tuple, int]]) -> bool:
    for op, bound, parts in specs:
        if op == "~=":
            # ~=1.2.3 means >=1.2.3 and the same 1.2 series.
            ok = key >= bound and key[0][: parts - 1] == bound[0][: parts - 1]
        else:
            ok = {
                "==": key == bound,
                "!=": key != bound,
                "<=": key <= bound,
                ">=": key >= bound,
                "<": key < bound,
                ">": key > bound,
            }[op]
        if not ok:
            return False
    return True


def interpreter(env: Path) -> Path | None:
    """The command word for the environment's Python; never run by this script.

    bin/python in a POSIX venv or conda environment, Scripts/python.exe in a
    Windows venv, python.exe at the root of a Windows conda environment.
    """
    for rel in ("bin/python", "Scripts/python.exe", "python.exe"):
        path = env / rel
        if path.exists() or path.is_symlink():
            return path
    return None


def site_packages(env: Path) -> list[Path]:
    """The environment's package folder. When a venv was recreated in place with
    another Python, older lib/python3.X folders remain: pyvenv.cfg names the
    active version, read as text."""
    windows = env / "Lib" / "site-packages"
    if windows.is_dir():
        return [windows]
    folders = sorted(env.glob("lib/python3*/site-packages"))
    cfg = env / "pyvenv.cfg"
    if len(folders) > 1 and cfg.is_file():
        for line in cfg.read_text("utf-8", "replace").splitlines():
            key, _, value = line.partition("=")
            m = re.match(r"\s*(\d+)\.(\d+)", value)
            if key.strip() in ("version", "version_info") and m:
                active = {f"python{m[1]}.{m[2]}", f"python{m[1]}.{m[2]}t"}
                return [f for f in folders if f.parent.name in active]
    return folders


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def installed(env: Path) -> dict:
    """Installed versions, read from *.dist-info metadata files only."""
    folders = site_packages(env)
    if not folders:
        raise FileNotFoundError(f"no site-packages under {env}")
    found: dict = {"pip": any((folder / "pip").is_dir() for folder in folders)}
    for folder in folders:
        for info in folder.glob("*.dist-info"):
            metadata = info / "METADATA"
            if not metadata.is_file():
                continue
            headers = email.parser.Parser().parsestr(metadata.read_text("utf-8", "replace"), headersonly=True)
            name = normalize(headers.get("Name", ""))
            if name not in (SDK, COOKBOOK):
                continue
            if name in found:
                raise ValueError(f"{name} is installed twice in {env}")
            editable = False
            direct_url = info / "direct_url.json"
            if direct_url.is_file():
                editable = bool(json.loads(direct_url.read_text("utf-8")).get("dir_info", {}).get("editable"))
            found[name] = {
                "version": headers.get("Version", ""),
                "editable": editable,
                "requires": headers.get_all("Requires-Dist") or [],
            }
    return found


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "fireworks-training-skills"})
    with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT_S) as response:
        return response.read()


def paused() -> bool:
    try:
        fetch(PAUSE_URL)
    except Exception:  # noqa: BLE001 - missing or unreachable means not paused
        return False
    return True


def newest(name: str, accept: Callable[[tuple], bool]) -> str | None:
    """Newest installable stable release of name on the index that accept() allows."""
    data = json.loads(fetch(f"{INDEX_URL}/{name}/json"))
    best = None
    for version, entries in data.get("releases", {}).items():
        key = parse(version)
        if key is None or not is_stable(key) or not accept(key):
            continue
        # No files, or only yanked ones: pip won't install it.
        if not any(not entry.get("yanked") for entry in entries):
            continue
        if best is None or key > best[0]:
            best = (key, version)
    return best[1] if best else None


def shell_path(python: Path) -> str | None:
    """The interpreter as a command word every agent shell reads the same way."""
    text = python.as_posix()
    if SAFE_ARG.match(text):
        return text
    # Quoting differs between bash, PowerShell and cmd; only POSIX quoting is safe.
    return None if os.name == "nt" else shlex.quote(text)


def update_command(python: Path | None, packages: list[str], has_pip: bool) -> str | None:
    """packages hold only names and `~=N.0` pins, which need no quoting in any shell."""
    if python is None:
        return None
    exe = shell_path(python)
    if exe is None:
        return None
    if has_pip:
        return " ".join([exe, "-m", "pip", "install", "--upgrade", *packages])
    if shutil.which("uv"):  # environments made with `uv venv` have no pip
        # uv's --upgrade would also upgrade every dependency; name each package.
        names = [p.split("~=")[0] for p in packages]
        flags = [arg for name in names for arg in ("--upgrade-package", name)]
        return " ".join(["uv", "pip", "install", "--python", exe, *flags, *packages])
    return None


def main(argv: list[str]) -> int:
    env = Path(argv[0] if argv else ".venv")
    if not env.is_dir():
        print(f"unknown: no {env} folder here, so there are no installed packages to check.")
        return 0
    try:
        found = installed(env)
    except (OSError, ValueError) as exc:
        print(f"unknown: could not read the packages in {env} ({type(exc).__name__}); continue.")
        return 0
    python = interpreter(env)

    cookbook, sdk = found.get(COOKBOOK), found.get(SDK)
    if cookbook is None and sdk is None:
        print(f"unknown: {env} has neither {SDK} nor {COOKBOOK} installed.")
        return 0
    local = [name for name, info in ((COOKBOOK, cookbook), (SDK, sdk)) if info and info.get("editable")]
    if local:
        # A checkout updates with git pull and a reinstall (references/sdk-setup.md). A
        # PyPI command could replace it, for example a locally built SDK with a wheel.
        print(f"unknown: {' and '.join(local)} installed from a local checkout; update with git pull and a reinstall.")
        return 0
    if paused():
        print("unknown: SDK checks are paused by the publisher; continue.")
        return 0

    checks = []  # (name, installed version, accept)
    if cookbook:
        checks.append((COOKBOOK, cookbook["version"], lambda key: True))
    if sdk:
        have = parse(sdk["version"])
        if have is None:
            print(f"unknown: can't compare {SDK} {sdk['version']}; continue.")
            return 0
        specs = sdk_range(cookbook["requires"]) if cookbook else None
        major = have[0][0]
        accept = (lambda key: allowed(key, specs)) if specs else (lambda key: key[0][0] == major)
        checks.append((SDK, sdk["version"], accept))

    stale, latest = [], []
    for name, have, accept in checks:
        key = parse(have)
        if key is None:
            print(f"unknown: can't compare {name} {have}; continue.")
            return 0
        try:
            want = newest(name, accept)
        except (urllib.error.URLError, OSError, ValueError, AttributeError) as exc:
            print(f"unknown: could not read {INDEX_URL}/{name} ({type(exc).__name__}); continue.")
            return 0
        if want is None:
            print(f"unknown: no release of {name} on {INDEX_URL} to compare with; continue.")
            return 0
        if parse(want) <= key:  # a newer prerelease counts as current
            latest.append(f"{name} {have}")
        else:
            stale.append(f"{name} {have} -> {want}")

    if not stale:
        verb = "is" if len(latest) == 1 else "are"
        print(f"current: {', '.join(latest)} in {env} {verb} the newest.")
        return 0
    if cookbook:
        # Both named: pip keeps the SDK inside the cookbook's declared range.
        packages = [COOKBOOK, SDK] if sdk else [COOKBOOK]
    else:
        packages = [f"{SDK}~={parse(sdk['version'])[0][0]}.0"]  # same major
    command = update_command(python, packages, found.get("pip", False))
    print(f"outdated: newer packages are published: {', '.join(stale)}.")
    if command:
        where = "" if env.is_absolute() else ", from this folder"
        print(f"Update command{where}:\n  {command}")
    else:
        print(f"No update command fits {env} (no Python launcher, no pip or uv, or a path that needs quoting). Don't offer to update.")
    return 0


def safe_main(argv: list[str]) -> int:
    """Run main, turning any unexpected error into `unknown`."""
    try:
        return main(argv)
    except BaseException as exc:  # noqa: BLE001 - the check must never break the session
        if isinstance(exc, SystemExit):
            return 0
        print(f"unknown: the check failed ({type(exc).__name__}); continue with the installed packages.")
        return 0


if __name__ == "__main__":
    sys.exit(safe_main(sys.argv[1:]))
