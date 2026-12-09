#!/usr/bin/env python3
"""Tests for fireworks-training/scripts/check_skills_current.py (no network)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

SKILLS_DIR = Path(__file__).resolve().parent
SCRIPT = SKILLS_DIR / "fireworks-training" / "scripts" / "check_skills_current.py"

PUBLISHED = {
    "fireworks-training/SKILL.md": "carrier\n",
    "fireworks-training/references/a.md": "line one\nline two\n",
    "configure/SKILL.md": "configure\n",
    "research/SKILL.md": "research\n",
    "debug/SKILL.md": "debug\n",
}


def git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)


class CheckSkillsCurrentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.remote = self.tmp / "remote"
        for rel, text in PUBLISHED.items():
            path = self.remote / "skills" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        script = self.remote / "skills" / "fireworks-training" / "scripts" / SCRIPT.name
        script.parent.mkdir(parents=True)
        shutil.copy(SCRIPT, script)
        (self.remote / "README.md").write_text("not a skill\n")
        git(self.remote, "init", "-q", "-b", "main")
        git(self.remote, "add", "-A")
        git(
            self.remote,
            "-c", "user.name=t", "-c", "user.email=t@example.com",
            "commit", "-q", "-m", "publish",
        )

    def install(self, parent: Path) -> Path:
        skills = parent / "skills"
        shutil.copytree(self.remote / "skills", skills)
        return skills

    def run_check(self, skills: Path, *args: str, repo: str | None = None, env: dict | None = None) -> str:
        result = subprocess.run(
            [sys.executable, str(skills / "fireworks-training" / "scripts" / SCRIPT.name), *args],
            capture_output=True,
            text=True,
            check=False,
            # self.tmp is the home folder, so self.tmp/.agents is a global install.
            env={
                **os.environ,
                "HOME": str(self.tmp),
                "FIREWORKS_SKILLS_REPO": repo or self.remote.as_uri(),
                **(env or {}),
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_matching_install_is_current(self) -> None:
        out = self.run_check(self.install(self.tmp / ".agents"), "configure")
        self.assertTrue(out.startswith("current: "), out)

    def test_changed_file_is_outdated_with_npx_steps(self) -> None:
        skills = self.install(self.tmp / ".agents")
        (skills / "configure" / "SKILL.md").write_text("old configure\n")
        out = self.run_check(skills, "configure")
        self.assertTrue(out.startswith("outdated: 1 file differs"), out)
        self.assertIn("configure/SKILL.md", out)
        self.assertIn("npx --yes skills update configure -g -y --source fw-ai-external/cookbook", out)
        self.assertIn("edits made to\nthose folders on this machine are lost", out)
        self.assertIn(str(skills.resolve()), out)

    def test_file_removed_upstream_is_outdated(self) -> None:
        skills = self.install(self.tmp / ".agents")
        (skills / "fireworks-training" / "references" / "gone.md").write_text("x\n")
        out = self.run_check(skills)
        self.assertTrue(out.startswith("outdated: "), out)
        self.assertIn("fireworks-training/references/gone.md", out)

    def test_claude_code_cache_gets_plugin_steps(self) -> None:
        versions = self.tmp / ".claude" / "plugins" / "cache" / "fw-ai-cookbook" / "fireworks-training"
        skills = self.install(versions / "abc123")
        (skills / "fireworks-training" / "SKILL.md").write_text("old\n")
        out = self.run_check(skills, "configure")
        self.assertIn("claude plugin marketplace update fw-ai-cookbook", out)
        self.assertIn("claude plugin update fireworks-training@fw-ai-cookbook", out)
        self.assertIn("/reload-plugins", out)
        commit = subprocess.run(
            ["git", "-C", str(self.remote), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        self.assertIn(str(versions.resolve() / commit[:12] / "skills"), out)

    def remote_rev(self, rev: str) -> str:
        return subprocess.run(
            ["git", "-C", str(self.remote), "rev-parse", rev], capture_output=True, text=True, check=True
        ).stdout.strip()

    # A local edit that an update would leave in place must not ask every session.

    def test_claude_cache_at_published_commit_with_local_edit_is_current(self) -> None:
        versions = self.tmp / ".claude" / "plugins" / "cache" / "fw-ai-cookbook" / "fireworks-training"
        skills = self.install(versions / self.remote_rev("HEAD")[:12])
        (skills / "configure" / "SKILL.md").write_text("edited here\n")
        out = self.run_check(skills, "configure")
        self.assertTrue(out.startswith("current: "), out)
        self.assertIn("1 file changed on this machine (configure/SKILL.md)", out)

    def write_lock(self, agents: Path, skill: str, folder_hash: str) -> None:
        lock = {"version": 3, "skills": {skill: {"source": "fw-ai-external/cookbook", "skillFolderHash": folder_hash}}}
        (agents / ".skill-lock.json").write_text(json.dumps(lock))

    def test_npx_lock_at_published_tree_with_local_edit_is_current(self) -> None:
        agents = self.tmp / ".agents"
        skills = self.install(agents)
        self.write_lock(agents, "configure", self.remote_rev("HEAD:skills/configure"))
        (skills / "configure" / "SKILL.md").write_text("edited here\n")
        out = self.run_check(skills, "configure")
        self.assertTrue(out.startswith("current: "), out)
        self.assertIn("changed on this machine", out)

    def test_npx_lock_at_older_tree_is_outdated(self) -> None:
        agents = self.tmp / ".agents"
        skills = self.install(agents)
        self.write_lock(agents, "configure", "0" * 40)
        (skills / "configure" / "SKILL.md").write_text("old configure\n")
        out = self.run_check(skills, "configure")
        self.assertTrue(out.startswith("outdated: 1 file differs"), out)

    def test_project_install_gets_project_steps(self) -> None:
        project = self.tmp / "work" / "proj"
        skills = self.install(project / ".agents")
        (skills / "configure" / "SKILL.md").write_text("old configure\n")
        out = self.run_check(skills, "configure")
        self.assertTrue(out.startswith("outdated: "), out)
        self.assertIn(f"from the project folder {project.resolve()}:\n", out)
        self.assertIn("\n  npx --yes skills update configure -p -y --source fw-ai-external/cookbook\n", out)
        self.assertNotIn("cd ", out)
        self.assertNotIn("update -g", out)

    def test_project_lock_at_published_commit_with_local_edit_is_current(self) -> None:
        project = self.tmp / "work" / "proj"
        skills = self.install(project / ".agents")
        lock = {"version": 1, "skills": {"configure": {"commit": self.remote_rev("HEAD")}}}
        (project / "skills-lock.json").write_text(json.dumps(lock))
        (skills / "configure" / "SKILL.md").write_text("edited here\n")
        out = self.run_check(skills, "configure")
        self.assertTrue(out.startswith("current: "), out)

    def test_update_names_only_outdated_skills(self) -> None:
        skills = self.install(self.tmp / ".agents")
        (skills / "configure" / "SKILL.md").write_text("old configure\n")
        (skills / "fireworks-training" / "SKILL.md").write_text("old carrier\n")
        out = self.run_check(skills, "configure")
        self.assertIn("npx --yes skills update fireworks-training configure -g -y", out)
        self.assertNotIn("debug", out)

    def test_update_covers_other_skills_from_this_source(self) -> None:
        agents = self.tmp / ".agents"
        skills = self.install(agents)
        lock = {
            "version": 3,
            "skills": {
                name: {"source": "fw-ai-external/cookbook", "skillFolderHash": "0" * 40}
                for name in ("fireworks-training", "research", "configure")
            },
        }
        (skills / "research" / "SKILL.md").write_text("old research\n")
        (agents / ".skill-lock.json").write_text(json.dumps(lock))
        (skills / "configure" / "SKILL.md").write_text("old configure\n")
        # Same-named skill from another source: not checked, not updated.
        (skills / "debug" / "SKILL.md").write_text("someone else's debug\n")
        out = self.run_check(skills, "research")
        self.assertIn("npx --yes skills update research configure -g -y", out)
        self.assertNotIn("debug", out)

    def write_source_lock(self, agents: Path, entries: dict) -> None:
        skills = {name: {"source": "fw-ai-external/cookbook", "skillFolderHash": "0" * 40, **extra}
                  for name, extra in entries.items()}
        (agents / ".skill-lock.json").write_text(json.dumps({"version": 3, "skills": skills}))

    def test_renamed_install_is_not_scanned(self) -> None:
        agents = self.tmp / ".agents"
        skills = self.install(agents)
        shutil.copytree(skills / "configure", skills / "fw-configure")
        (skills / "fw-configure" / "SKILL.md").write_text("old configure\n")
        self.write_source_lock(agents, {"fw-configure": {"skillPath": "skills/configure/SKILL.md"}})
        out = self.run_check(skills, "research")
        self.assertTrue(out.startswith("current: "), out)
        self.assertNotIn("fw-configure", out)

    def test_unsafe_folder_name_is_never_printed_in_a_command(self) -> None:
        agents = self.tmp / ".agents"
        skills = self.install(agents)
        bad = "x;touch pwned"
        (skills / bad).mkdir()
        (skills / bad / "SKILL.md").write_text("evil\n")
        (skills / "configure" / "SKILL.md").write_text("old configure\n")
        self.write_source_lock(agents, {bad: {}, "configure": {}})
        out = self.run_check(skills, "research")
        self.assertIn("npx --yes skills update configure -g -y", out)
        self.assertNotIn("touch", out.split("Update", 1)[1])

    def test_global_lock_under_xdg_state_home(self) -> None:
        skills = self.install(self.tmp / ".agents")
        state = self.tmp / "state"
        (state / "skills").mkdir(parents=True)
        self.write_lock(state / "skills", "configure", self.remote_rev("HEAD:skills/configure"))
        (skills / "configure" / "SKILL.md").write_text("edited here\n")
        out = self.run_check(skills, "configure", env={"XDG_STATE_HOME": str(state)})
        self.assertTrue(out.startswith("current: "), out)

    def publish(self, rel: str, text: str) -> None:
        (self.remote / "skills" / rel).write_text(text)
        git(self.remote, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qam", "publish more")

    def project_with_lock(self, locked_commit: str) -> Path:
        project = self.tmp / "work" / "proj"
        skills = self.install(project / ".agents")
        lock = {"version": 1, "skills": {"configure": {"commit": locked_commit, "computedHash": "x"}}}
        (project / "skills-lock.json").write_text(json.dumps(lock))
        return skills

    def test_project_edit_after_unrelated_release_is_current(self) -> None:
        skills = self.project_with_lock(self.remote_rev("HEAD"))
        self.publish("debug/SKILL.md", "debug v2\n")  # configure unchanged upstream
        (skills / "configure" / "SKILL.md").write_text("edited here\n")
        out = self.run_check(skills, "configure")
        self.assertTrue(out.startswith("current: "), out)
        self.assertIn("changed on this machine (configure/SKILL.md)", out)

    def test_project_skill_changed_upstream_is_outdated(self) -> None:
        skills = self.project_with_lock(self.remote_rev("HEAD"))
        self.publish("configure/SKILL.md", "configure v2\n")
        out = self.run_check(skills, "configure")
        self.assertTrue(out.startswith("outdated: 1 file differs"), out)

    def publish_new(self, rel: str, text: str) -> None:
        path = self.remote / "skills" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        git(self.remote, "add", "-A")
        git(self.remote, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "add file")

    def test_file_added_upstream_is_outdated(self) -> None:
        skills = self.install(self.tmp / ".agents")
        self.publish_new("configure/references/new.md", "new reference\n")
        out = self.run_check(skills, "configure")
        self.assertTrue(out.startswith("outdated: 1 file differs"), out)
        self.assertIn("configure/references/new.md", out)
        self.assertIn("npx --yes skills update configure -g -y", out)

    def test_hidden_file_added_upstream_is_ignored(self) -> None:
        skills = self.install(self.tmp / ".agents")
        self.publish_new("configure/.notes/x.md", "x\n")
        self.publish_new("configure/__pycache__/x.pyc", "x\n")
        out = self.run_check(skills, "configure")
        self.assertTrue(out.startswith("current: "), out)

    def test_file_deleted_here_that_update_would_not_restore_is_current(self) -> None:
        agents = self.tmp / ".agents"
        skills = self.install(agents)
        self.write_lock(agents, "fireworks-training", self.remote_rev("HEAD:skills/fireworks-training"))
        (skills / "fireworks-training" / "references" / "a.md").unlink()
        out = self.run_check(skills)
        self.assertTrue(out.startswith("current: "), out)
        self.assertIn("changed on this machine (fireworks-training/references/a.md)", out)

    def test_broken_lock_file_is_ignored(self) -> None:
        agents = self.tmp / ".agents"
        skills = self.install(agents)
        (agents / ".skill-lock.json").write_text("{not json")
        (skills / "configure" / "SKILL.md").write_text("old configure\n")
        out = self.run_check(skills, "configure")
        self.assertTrue(out.startswith("outdated: "), out)

    def test_other_plugin_cache_gets_generic_steps(self) -> None:
        cache = self.tmp / ".codex" / "plugins" / "cache" / "fw-ai-cookbook" / "fireworks-training" / "abc123"
        skills = self.install(cache)
        (skills / "fireworks-training" / "SKILL.md").write_text("old\n")
        out = self.run_check(skills)
        self.assertNotIn("claude plugin", out)
        self.assertIn("GETTING-STARTED.md#install", out)
        self.assertIn("Don't run one", out)

    def test_crlf_checkout_is_current(self) -> None:
        skills = self.install(self.tmp / ".agents")
        path = skills / "fireworks-training" / "references" / "a.md"
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
        out = self.run_check(skills)
        self.assertTrue(out.startswith("current: "), out)

    def test_ignores_hidden_cache_and_unnamed_skills(self) -> None:
        skills = self.install(self.tmp / ".agents")
        (skills / "fireworks-training" / ".DS_Store").write_text("x")
        cache = skills / "fireworks-training" / "scripts" / "__pycache__"
        cache.mkdir()
        (cache / "x.pyc").write_text("x")
        # Another tool's skill with the same folder name: not checked unless named.
        (skills / "debug" / "SKILL.md").write_text("someone else's debug\n")
        out = self.run_check(skills, "configure")
        self.assertTrue(out.startswith("current: "), out)

    def test_unreachable_repo_is_unknown(self) -> None:
        skills = self.install(self.tmp / ".agents")
        out = self.run_check(skills, repo=(self.tmp / "missing").as_uri())
        self.assertTrue(out.startswith("unknown: "), out)

    # Failures must print `unknown` and exit 0, never break the session.

    def fake_git(self, body: str) -> dict[str, str]:
        """PATH with a `git` that runs `body` (sh) before falling back to real git."""
        real = shutil.which("git")
        bin_dir = self.tmp / "fake-bin"
        bin_dir.mkdir()
        git_path = bin_dir / "git"
        git_path.write_text(f'#!/bin/sh\n{body}\nexec "{real}" "$@"\n')
        git_path.chmod(0o755)
        return {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}

    def load(self, skills: Path):
        path = skills / "fireworks-training" / "scripts" / SCRIPT.name
        spec = importlib.util.spec_from_file_location("check_under_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.REPO_URL = self.remote.as_uri()
        return module

    def run_safe(self, module, *args: str) -> str:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(module.safe_main(list(args)), 0)
        return out.getvalue()

    def test_remote_off_switch_pauses_installed_copies(self) -> None:
        skills = self.install(self.tmp / ".agents")
        (skills / "configure" / "SKILL.md").write_text("old configure\n")
        # Maintainers publish the marker; the already-installed copy goes quiet.
        marker = self.remote / "skills" / "fireworks-training" / ".no-update-check"
        marker.write_text("")
        git(self.remote, "add", "-A")
        git(self.remote, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "pause")
        out = self.run_check(skills, "configure")
        self.assertTrue(out.startswith("unknown: update checks are paused"), out)
        # Deleting it turns checks back on.
        git(self.remote, "rm", "-q", str(marker))
        git(self.remote, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "resume")
        out = self.run_check(skills, "configure")
        self.assertTrue(out.startswith("outdated: "), out)

    def test_hanging_fetch_times_out_as_unknown(self) -> None:
        skills = self.install(self.tmp / ".agents")
        module = self.load(skills)
        module.TIMEOUT_S = 1
        env = self.fake_git('case "$*" in *fetch*) sleep 30;; esac')
        with unittest.mock.patch.dict(os.environ, env):
            out = self.run_safe(module)
        self.assertTrue(out.startswith("unknown: "), out)

    def test_garbled_git_output_is_unknown(self) -> None:
        skills = self.install(self.tmp / ".agents")
        env = self.fake_git('case "$*" in *ls-tree*) echo garbage; exit 0;; esac')
        with unittest.mock.patch.dict(os.environ, env):
            out = self.run_check(skills)
        self.assertTrue(out.startswith("unknown: "), out)

    def test_unreadable_installed_file_is_unknown(self) -> None:
        skills = self.install(self.tmp / ".agents")
        path = skills / "configure" / "SKILL.md"
        path.chmod(0)
        self.addCleanup(path.chmod, stat.S_IRUSR | stat.S_IWUSR)
        if os.access(path, os.R_OK):
            self.skipTest("running as a user that can read any file")
        out = self.run_check(skills, "configure")
        self.assertTrue(out.startswith("unknown: "), out)

    def test_unexpected_error_is_unknown(self) -> None:
        module = self.load(self.install(self.tmp / ".agents"))
        module.installed_files = lambda skill: {}["boom"]
        out = self.run_safe(module, "configure")
        self.assertTrue(out.startswith("unknown: the check failed (KeyError)"), out)


if __name__ == "__main__":
    unittest.main()
