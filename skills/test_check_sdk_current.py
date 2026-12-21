#!/usr/bin/env python3
"""Tests for fireworks-training/scripts/check_sdk_current.py (no network)."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILLS_DIR = Path(__file__).resolve().parent
SCRIPT = SKILLS_DIR / "fireworks-training" / "scripts" / "check_sdk_current.py"

RELEASES = {
    "fireworks-ai": ["1.2.40", "1.2.45", "1.3.0rc1", "2.0.0"],
    "fireworks-training-cookbook": ["2026.12.2.1", "2026.12.7.1", "2026.12.17.1"],
}
COOKBOOK_REQUIRES = ["fireworks-ai>=1.2.40,<2", "pytest; extra == 'dev'"]


def pkg(version: str, editable: bool = False, requires: list[str] | None = None) -> dict:
    return {"version": version, "editable": editable, "requires": requires or []}


class CheckSdkCurrentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.index = self.tmp / "index"
        self.publish(RELEASES)
        self.project = self.tmp / "project"
        self.project.mkdir()
        self.bin = self.tmp / "bin"  # the only folder on PATH
        self.bin.mkdir()

    def publish(self, releases: dict, files: dict | None = None) -> None:
        for name, versions in releases.items():
            path = self.index / name / "json"
            path.parent.mkdir(parents=True, exist_ok=True)
            entries = {v: (files or {}).get(v, [{"yanked": False}]) for v in versions}
            path.write_text(json.dumps({"releases": entries}))

    def executable(self, path: Path, body: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
        return path

    def venv(self, packages: dict, pip: bool = True, env: Path | None = None) -> Path:
        """A stand-in environment holding only the package metadata files."""
        env = env or self.project / ".venv"
        site = env / "lib" / "python3.12" / "site-packages"
        site.mkdir(parents=True, exist_ok=True)
        if pip:
            (site / "pip").mkdir(exist_ok=True)
        for name, info in packages.items():
            dist = site / f"{name.replace('-', '_')}-{info['version']}.dist-info"
            dist.mkdir()
            lines = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {info['version']}"]
            lines += [f"Requires-Dist: {r}" for r in info["requires"]]
            (dist / "METADATA").write_text("\n".join(lines) + "\n")
            if info["editable"]:
                (dist / "direct_url.json").write_text(json.dumps({"url": "file:///src", "dir_info": {"editable": True}}))
        # Never run: the check must not execute anything from the project.
        self.executable(env / "bin" / "python", f"#!/bin/sh\ntouch {self.tmp / 'ran'}\n")
        return env

    def run_check(self, *args: str, paused: bool = False) -> str:
        pause = self.tmp / "pause"
        if paused:
            pause.write_text("")
        result = subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            cwd=self.project,
            capture_output=True,
            text=True,
            check=False,
            env={
                **os.environ,
                "FIREWORKS_SDK_INDEX_URL": self.index.as_uri(),
                "FIREWORKS_SDK_PAUSE_URL": pause.as_uri(),
                "PATH": str(self.bin),
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.tmp / "ran").exists(), "the check ran the project's Python")
        return result.stdout

    def test_no_venv_is_unknown(self) -> None:
        self.assertTrue(self.run_check().startswith("unknown: no .venv folder"))

    def test_latest_is_current(self) -> None:
        self.venv({"fireworks-ai": pkg("1.2.45"), "fireworks-training-cookbook": pkg("2026.12.17.1", requires=COOKBOOK_REQUIRES)})
        out = self.run_check()
        self.assertTrue(out.startswith("current: "), out)

    def test_sdk_alone_stays_in_its_major(self) -> None:
        self.venv({"fireworks-ai": pkg("1.2.40")})
        out = self.run_check()
        self.assertTrue(out.startswith("outdated: "), out)
        # 2.0.0 is another major and 1.3.0rc1 a prerelease: neither is offered.
        self.assertIn("fireworks-ai 1.2.40 -> 1.2.45", out)
        self.assertIn(".venv/bin/python -m pip install --upgrade fireworks-ai~=1.0\n", out)

    def test_with_cookbook_both_are_named_unpinned(self) -> None:
        self.venv({"fireworks-ai": pkg("1.2.40"), "fireworks-training-cookbook": pkg("2026.12.17.1", requires=COOKBOOK_REQUIRES)})
        out = self.run_check()
        self.assertIn("fireworks-ai 1.2.40 -> 1.2.45", out)
        self.assertIn("--upgrade fireworks-training-cookbook fireworks-ai\n", out)

    def test_sdk_target_follows_the_cookbook_range(self) -> None:
        # The cookbook allows nothing newer than 1.2.40, so 1.2.40 is current.
        self.venv({"fireworks-ai": pkg("1.2.40"), "fireworks-training-cookbook": pkg("2026.12.17.1", requires=["fireworks-ai<1.2.45"])})
        self.assertTrue(self.run_check().startswith("current: "))

    def test_compatible_release_range(self) -> None:
        self.venv({"fireworks-ai": pkg("1.2.40"), "fireworks-training-cookbook": pkg("2026.12.17.1", requires=["fireworks-ai~=1.2.0"])})
        self.assertIn("fireworks-ai 1.2.40 -> 1.2.45", self.run_check())

    def test_calendar_versions_compare_as_numbers(self) -> None:
        # As text, 2026.12.7.1 sorts after 2026.12.17.1.
        self.venv({"fireworks-training-cookbook": pkg("2026.12.7.1", requires=COOKBOOK_REQUIRES)})
        out = self.run_check()
        self.assertIn("fireworks-training-cookbook 2026.12.7.1 -> 2026.12.17.1", out)
        self.assertIn("--upgrade fireworks-training-cookbook\n", out)

    def test_newer_prerelease_is_current(self) -> None:
        self.venv({"fireworks-ai": pkg("1.3.0rc1")})
        self.assertTrue(self.run_check().startswith("current: "))

    def test_release_without_installable_files_is_skipped(self) -> None:
        self.publish({"fireworks-ai": ["1.2.40", "1.2.45", "1.2.46", "1.2.47"]}, files={"1.2.46": [], "1.2.47": [{"yanked": True}]})
        self.venv({"fireworks-ai": pkg("1.2.45")})
        self.assertTrue(self.run_check().startswith("current: "))

    def test_nothing_to_compare_is_unknown_not_current(self) -> None:
        self.publish({"fireworks-ai": ["1.3.0rc1"]})
        self.venv({"fireworks-ai": pkg("1.2.40")})
        self.assertTrue(self.run_check().startswith("unknown: no release"))

    def test_editable_cookbook_is_not_checked(self) -> None:
        self.venv({"fireworks-ai": pkg("1.2.40"), "fireworks-training-cookbook": pkg("2026.12.2.1", editable=True, requires=COOKBOOK_REQUIRES)})
        out = self.run_check()
        self.assertTrue(out.startswith("unknown: "), out)
        self.assertIn("git pull", out)

    def test_editable_sdk_is_not_replaced_by_a_wheel(self) -> None:
        self.venv({"fireworks-ai": pkg("1.2.44", editable=True), "fireworks-training-cookbook": pkg("2026.12.7.1", requires=COOKBOOK_REQUIRES)})
        out = self.run_check()
        self.assertTrue(out.startswith("unknown: fireworks-ai installed from a local checkout"), out)
        self.assertNotIn("pip install", out)

    def test_uv_venv_upgrades_only_the_named_packages(self) -> None:
        self.executable(self.bin / "uv", "#!/bin/sh\nexit 0\n")
        self.venv({"fireworks-ai": pkg("1.2.40"), "fireworks-training-cookbook": pkg("2026.12.17.1", requires=COOKBOOK_REQUIRES)}, pip=False)
        out = self.run_check()
        self.assertIn(
            "uv pip install --python .venv/bin/python --upgrade-package fireworks-training-cookbook"
            " --upgrade-package fireworks-ai fireworks-training-cookbook fireworks-ai\n",
            out,
        )
        self.assertNotIn(" --upgrade ", out)

    def test_no_pip_and_no_uv_prints_no_command(self) -> None:
        self.venv({"fireworks-ai": pkg("1.2.40")}, pip=False)
        out = self.run_check()
        self.assertTrue(out.startswith("outdated: "), out)
        self.assertNotIn("pip install", out)

    def test_env_path_with_spaces_is_quoted(self) -> None:
        env = self.venv({"fireworks-ai": pkg("1.2.40")}, env=self.tmp / "my env")
        out = self.run_check(str(env))
        # An absolute path works from any folder, so no "from this folder".
        self.assertIn(f"Update command:\n  '{env}/bin/python' -m pip install", out)

    def test_windows_layout(self) -> None:
        site = self.project / ".venv" / "Lib" / "site-packages" / "fireworks_ai-1.2.40.dist-info"
        site.mkdir(parents=True)
        (site / "METADATA").write_text("Name: fireworks-ai\nVersion: 1.2.40\n")
        (site.parent / "pip").mkdir()
        self.executable(self.project / ".venv" / "Scripts" / "python.exe", "")
        self.assertIn(".venv/Scripts/python.exe -m pip install --upgrade fireworks-ai~=1.0", self.run_check())

    def test_windows_conda_layout_uses_root_python(self) -> None:
        env = self.project / ".conda"
        site = env / "Lib" / "site-packages" / "fireworks_ai-1.2.40.dist-info"
        site.mkdir(parents=True)
        (site / "METADATA").write_text("Name: fireworks-ai\nVersion: 1.2.40\n")
        (site.parent / "pip").mkdir()
        self.executable(env / "python.exe", "")
        self.assertIn(".conda/python.exe -m pip install --upgrade fireworks-ai~=1.0", self.run_check(".conda"))

    def test_no_launcher_prints_no_command(self) -> None:
        env = self.venv({"fireworks-ai": pkg("1.2.40")})
        (env / "bin" / "python").unlink()
        out = self.run_check()
        self.assertTrue(out.startswith("outdated: "), out)
        self.assertNotIn("pip install", out)

    def test_recreated_venv_reads_the_active_python_folder(self) -> None:
        env = self.venv({"fireworks-ai": pkg("1.2.40")})  # lib/python3.12
        old = env / "lib" / "python3.11" / "site-packages" / "fireworks_ai-1.2.45.dist-info"
        old.mkdir(parents=True)
        (old / "METADATA").write_text("Name: fireworks-ai\nVersion: 1.2.45\n")
        (env / "pyvenv.cfg").write_text("home = /usr/bin\nversion_info = 3.12.4\n")
        self.assertIn("fireworks-ai 1.2.40 -> 1.2.45", self.run_check())

    def test_duplicate_metadata_is_unknown(self) -> None:
        env = self.venv({"fireworks-ai": pkg("1.2.40")})
        other = env / "lib" / "python3.12" / "site-packages" / "fireworks_ai-1.2.45.dist-info"
        other.mkdir()
        (other / "METADATA").write_text("Name: fireworks-ai\nVersion: 1.2.45\n")
        self.assertTrue(self.run_check().startswith("unknown: could not read"))

    def test_paused_by_publisher(self) -> None:
        self.venv({"fireworks-ai": pkg("1.2.40")})
        self.assertTrue(self.run_check(paused=True).startswith("unknown: SDK checks are paused"))

    def test_unreachable_index_is_unknown(self) -> None:
        self.venv({"fireworks-ai": pkg("1.2.40")})
        shutil.rmtree(self.index)
        self.assertTrue(self.run_check().startswith("unknown: could not read"))

    def test_env_without_site_packages_is_unknown(self) -> None:
        (self.project / ".venv").mkdir()
        self.assertTrue(self.run_check().startswith("unknown: could not read"))

    def test_missing_env_argument_is_unknown(self) -> None:
        self.assertTrue(self.run_check("does/not/exist").startswith("unknown: "))

    def test_reads_a_real_environment(self) -> None:
        # This interpreter's own environment; neither package is required here.
        env = Path(sys.prefix)
        out = self.run_check(str(env))
        self.assertRegex(out, r"^(unknown|current|outdated): ")


if __name__ == "__main__":
    unittest.main()
