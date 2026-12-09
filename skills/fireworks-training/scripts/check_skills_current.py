#!/usr/bin/env python3
"""Check whether the installed Fireworks training skills match the published ones.

Usage: python3 check_skills_current.py [SKILL ...]

Checks the `fireworks-training` folder this script lives in, plus each named
skill folder beside it (for example `configure`). It fetches only the file list
of fw-ai-external/cookbook main (no file contents, about 50 KB) with git, so it
needs no GitHub API quota, and compares each installed file's git hash with the
published one.

The first word of the output is the result:

  current   the installed files match the published ones
  outdated  some differ; the output says how to update
  unknown   the check could not run (no git, offline); keep going

It always exits 0 and never raises: any failure prints `unknown`, so the check
can't block work.

Remote off switch: while the published repo contains
skills/fireworks-training/.no-update-check, every installed copy of this script
prints `unknown` and the agent says nothing. Installed copies can't be fixed
until users update, so this is how maintainers quiet a check that misbehaves:
commit the empty file to turn checks off, delete it to turn them back on.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_URL = os.environ.get("FIREWORKS_SKILLS_REPO", "https://github.com/fw-ai-external/cookbook")
BRANCH = "main"
TIMEOUT_S = 30
SHOW_FILES = 5

SKILLS_ROOT = Path(__file__).resolve().parents[2]
CARRIER = "fireworks-training"
SOURCE = "fw-ai-external/cookbook"
PAUSE_MARKER = f"{CARRIER}/.no-update-check"
# Skill names that may appear in a printed command. Folder names come from the
# user's disk (or a cloned project), so anything else is never printed.
SAFE_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


def files(n: int) -> str:
    return f"{n} file" if n == 1 else f"{n} files"


def blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def published_files(ref: str = BRANCH) -> tuple[str, dict[str, str], dict[str, str]]:
    """Return ref's commit, {path under skills/: blob sha}, {skill: tree sha}."""
    tmp = tempfile.mkdtemp(prefix="fw-skills-check-")
    env = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        # A url.insteadOf rule can turn the fetch into SSH: never wait for a prompt.
        "GIT_SSH_COMMAND": "ssh -oBatchMode=yes",
    }
    base = ["git", "-c", "core.fsmonitor=false", "-c", "maintenance.auto=false", "-C", tmp]

    def git(*args: str) -> str:
        return subprocess.run(
            [*base, *args], capture_output=True, text=True, check=True, timeout=TIMEOUT_S, env=env
        ).stdout

    try:
        git("init", "-q")
        # Network step: send output to a file, not a pipe, so a timeout can't hang
        # on a helper process that still holds the pipe (seen on Windows).
        with tempfile.TemporaryFile() as err:
            fetch = subprocess.run(
                [*base, "fetch", "-q", "--depth=1", "--filter=blob:none", REPO_URL, ref],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=err,
                timeout=TIMEOUT_S,
                env=env,
            )
            if fetch.returncode:
                err.seek(0)
                raise RuntimeError(err.read().decode("utf-8", "replace"))
        commit = git("rev-parse", "FETCH_HEAD").strip()
        files = {}
        for entry in git("ls-tree", "-r", "-z", "FETCH_HEAD", "--", "skills").split("\0"):
            if not entry:
                continue
            meta, path = entry.split("\t", 1)
            _mode, kind, sha = meta.split()
            if kind == "blob":
                files[path[len("skills/") :]] = sha
        trees = {}
        for line in git("ls-tree", "FETCH_HEAD", "skills/").splitlines():
            meta, path = line.split("\t", 1)
            _mode, kind, sha = meta.split()
            if kind == "tree":
                trees[path[len("skills/") :]] = sha
        return commit, files, trees
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def hidden(parts: tuple[str, ...]) -> bool:
    """Dot files and caches are not compared, installed or published."""
    return any(p.startswith(".") or p == "__pycache__" for p in parts)


def installed_files(skill: str) -> dict[str, Path]:
    root = SKILLS_ROOT / skill
    files = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if not path.is_file() or hidden(rel.parts):
            continue
        files[f"{skill}/{rel.as_posix()}"] = path
    return files


def matches(path: Path, sha: str) -> bool:
    data = path.read_bytes()
    # A Windows checkout can turn LF into CRLF; that is not a newer version.
    return blob_sha(data) == sha or blob_sha(data.replace(b"\r\n", b"\n")) == sha


def is_claude_cache() -> bool:
    parts = SKILLS_ROOT.parts
    return ".claude" in parts and "plugins" in parts and "cache" in parts


def update_would_skip(skill: str, commit: str, trees: dict[str, str]) -> bool:
    """True when the installer already has the published version of `skill`.

    Then a difference is a change made on this machine, which an update leaves
    in place, so reporting it as outdated would ask again every session.
    """
    if is_claude_cache():
        # The plugin cache folder is named after the commit it was installed from.
        return SKILLS_ROOT.parent.name == commit[:12]
    entry = lock_entry(skill)
    published = trees.get(skill)
    if not published:
        return False
    if entry.get("commit") == commit:
        return True
    # A global lock records the installed folder's git tree hash; `skills update`
    # compares it with the published one.
    if entry.get("skillFolderHash"):
        return entry["skillFolderHash"] == published
    # A project lock records only the install commit and a content hash, so
    # compare the skill's folder at that commit with the published folder.
    locked = entry.get("commit")
    if isinstance(locked, str) and len(locked) == 40:
        return trees_at(locked).get(skill) == published
    return False


def upstream_name(entry: dict, installed: str) -> str:
    """The published skill name an npx lock entry was installed from."""
    path = entry.get("skillPath")
    if isinstance(path, str) and path.startswith("skills/") and path.endswith("/SKILL.md"):
        return path[len("skills/") : -len("/SKILL.md")]
    name = entry.get("skillName")
    return name if isinstance(name, str) else installed


def lock_path() -> Path:
    """The lock file `npx skills` keeps for this install."""
    if is_global():
        state = os.environ.get("XDG_STATE_HOME")
        if state:
            return Path(state) / "skills" / ".skill-lock.json"
        return Path.home() / ".agents" / ".skill-lock.json"
    return project_root() / "skills-lock.json"


def lock_entry(skill: str) -> dict:
    try:
        entry = json.loads(lock_path().read_text())["skills"][skill]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return entry if isinstance(entry, dict) else {}


_TREES_AT: dict[str, dict[str, str]] = {}


def trees_at(commit: str) -> dict[str, str]:
    """{skill: tree sha} at an older commit, or {} if it can't be fetched."""
    if commit not in _TREES_AT:
        try:
            _TREES_AT[commit] = published_files(commit)[2]
        except Exception:  # noqa: BLE001 - unknown means "treat as outdated"
            _TREES_AT[commit] = {}
    return _TREES_AT[commit]


def is_global() -> bool:
    """True for ~/.agents/skills or ~/.cursor/skills; False for a project's copy."""
    try:
        return SKILLS_ROOT.parent.parent == Path.home().resolve()
    except (RuntimeError, OSError):
        return True


def project_root() -> Path:
    return SKILLS_ROOT.parent.parent


def update_steps(commit: str, skills: list[str], outdated: list[str]) -> str:
    parts = SKILLS_ROOT.parts
    if is_claude_cache():
        new_copy = SKILLS_ROOT.parent.parent / commit[:12] / "skills"
        return (
            "Update (Claude Code):\n"
            "  claude plugin marketplace update fw-ai-cookbook\n"
            "  claude plugin update fireworks-training@fw-ai-cookbook\n"
            "Then ask the user to run /reload-plugins. Until they do, this session keeps\n"
            "the old skills loaded: read SKILL.md, and the files it links, for "
            + ", ".join(skills)
            + "\nand any skill you hand off to, from\n"
            f"  {new_copy}\n"
            "If that folder doesn't exist, a newer version was published meanwhile: use\n"
            f"the newest folder in {new_copy.parent.parent}."
        )
    outdated = [name for name in outdated if SAFE_NAME.match(name)]
    if outdated and (".agents" in parts or ".cursor" in parts):
        names = " ".join(outdated)
        if is_global():
            how = "Update (skills installed with npx skills add -g):\n"
            command = f"npx --yes skills update {names} -g -y --source fw-ai-external/cookbook"
        else:
            # The folder is printed on its own line, not in a `cd ... &&` chain:
            # quoting and && differ between POSIX shells, cmd and PowerShell.
            how = (
                "Update (skills installed in this project with npx skills add). Run this\n"
                f"from the project folder {project_root()}:\n"
            )
            command = f"npx --yes skills update {names} -p -y --source fw-ai-external/cookbook"
        return (
            how + f"  {command}\n"
            f"It replaces the whole folder of {', '.join(outdated)}: edits made to\n"
            "those folders on this machine are lost, so say so when you ask.\n"
            "This session keeps the old copy loaded, so read SKILL.md, and the files\n"
            "it links, again from\n"
            f"  {SKILLS_ROOT}"
        )
    return (
        "No update command applies here (for example a Codex plugin, or a skill\n"
        "that was renamed or removed).\n"
        "Don't run one. Tell the user newer skills are published and that they can\n"
        "reinstall them with the steps for their agent in\n"
        "  https://github.com/fw-ai-external/cookbook/blob/main/skills/GETTING-STARTED.md#install\n"
        "then continue with the installed skills."
    )


def main(argv: list[str]) -> int:
    skills = list(dict.fromkeys([CARRIER, *argv]))
    try:
        commit, published, trees = published_files()
    except FileNotFoundError as exc:
        # No git, or a sandbox without a usable temp folder.
        print(f"unknown: could not run git ({exc}); continue with the installed skills.")
        return 0
    except (subprocess.SubprocessError, OSError, ValueError, RuntimeError) as exc:
        reason = getattr(exc, "stderr", "") or str(exc)
        reason = " ".join(str(reason).split())[:200]
        print(f"unknown: could not read {REPO_URL} ({reason}); continue with the installed skills.")
        return 0
    if PAUSE_MARKER in published:
        print("unknown: update checks are paused by the publisher; continue with the installed skills.")
        return 0

    differ = []
    local = []
    checked = 0
    present = [s for s in skills if (SKILLS_ROOT / s / "SKILL.md").is_file()]
    if not is_claude_cache():
        # Also check the other skills npx installed from this source, so one
        # update covers the skills a handoff moves to later (research -> configure).
        # Same-named skills from other sources are left alone.
        for folder in sorted(SKILLS_ROOT.iterdir()):
            name = folder.name
            entry = lock_entry(name)
            if (
                name not in present
                and (folder / "SKILL.md").is_file()
                and entry.get("source") == SOURCE
                # Installed under another name (npx skills add --rename): skip it.
                and upstream_name(entry, name) == name
            ):
                present.append(name)
    try:
        for skill in present:
            installed = installed_files(skill)
            for rel, path in installed.items():
                checked += 1
                sha = published.get(rel)
                if sha is None or not matches(path, sha):
                    (local if update_would_skip(skill, commit, trees) else differ).append(rel)
            # A file published in this skill but not installed here, such as a
            # new reference, also makes the skill out of date.
            for rel in published:
                if rel.startswith(f"{skill}/") and rel not in installed and not hidden(tuple(rel.split("/"))):
                    (local if update_would_skip(skill, commit, trees) else differ).append(rel)
    except OSError as exc:
        print(f"unknown: could not read the installed skills ({exc}); continue with them.")
        return 0

    source = f"fw-ai-external/cookbook main ({commit[:12]})"
    if not checked:
        print(f"unknown: no installed skill files found under {SKILLS_ROOT}.")
    elif not differ:
        note = ""
        if local:
            note = (
                f" {files(len(local))} changed on this machine ({', '.join(local[:SHOW_FILES])});"
                " an update would not change them."
            )
        print(f"current: the installed skills match {source}.{note}")
    else:
        shown = ", ".join(differ[:SHOW_FILES])
        more = f", and {len(differ) - SHOW_FILES} more" if len(differ) > SHOW_FILES else ""
        verb = "differs" if len(differ) == 1 else "differ"
        print(f"outdated: {files(len(differ))} {verb} from {source}: {shown}{more}.")
        # Only skills that exist upstream can be updated.
        outdated = [name for name in dict.fromkeys(rel.split("/", 1)[0] for rel in differ) if name in trees]
        print(update_steps(commit, present, outdated))
    return 0


def safe_main(argv: list[str]) -> int:
    """Run main, turning any unexpected error into `unknown`."""
    try:
        return main(argv)
    except BaseException as exc:  # noqa: BLE001 - the check must never break the session
        if isinstance(exc, SystemExit):
            return 0
        print(f"unknown: the check failed ({type(exc).__name__}); continue with the installed skills.")
        return 0


if __name__ == "__main__":
    sys.exit(safe_main(sys.argv[1:]))
