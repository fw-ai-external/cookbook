"""Repository boundaries checked against tracked files, including staged additions."""

import hashlib
import json
import re
import subprocess
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDIES = Path("case-studies/training")
BUNDLES = STUDIES / "bundles"
ARCHIVES = {
    ".zip",
    ".whl",
    ".egg",
    ".jar",
    ".npz",
    ".gz",
    ".tgz",
    ".tar",
    ".xz",
    ".txz",
    ".bz2",
    ".tbz",
    ".tbz2",
    ".rar",
    ".7z",
    ".zst",
    ".tzst",
    ".lz4",
    ".lzma",
}
# Freeze the existing bytes independently of future edits to the download manifest.
LEGACY = {
    "anti-slop-v2.zip": "e1d6dc8aad9e99fb62a70ec675bc524722836e3e610c98bc5ec7b909885aaf9a",
    "ask-before-acting-v2.zip": "c189f23dd432eb70e9a5190a57825075924838e032a947fa91aecf2ed5fa72b6",
    "caveman-v2.zip": "2a47a1f9279d81e7e597fd8432d184a00cd28957710b120dc4f47c1e85aac16d",
    "e-vasion-v2.zip": "50688e7f907a194f52855a5e1828d41a71a6fa662323a8271e092a2b49a4e0ee",
    "humanizer-v2.zip": "e253f0d3982f6138122762e17b927d46cf345c0f9672909b51ce2fa707ee0e76",
    "taste-v2.zip": "b014029944b5ff1ea676ef973f21bafd6daf044b4a75b2a78fee34299fcdd85a",
}


def is_archive(path: Path, header: bytes) -> bool:
    return (
        path.suffix.lower() in ARCHIVES
        or header.startswith(
            (
                b"PK\x03\x04",
                b"PK\x05\x06",
                b"PK\x07\x08",
                b"\x1f\x8b",
                b"BZh",
                b"\xfd7zXZ\x00",
                b"7z\xbc\xaf\x27\x1c",
                b"Rar!\x1a\x07",
                b"\x28\xb5\x2f\xfd",
                b"\x04\x22\x4d\x18",
            )
        )
        or header[257:262] == b"ustar"
    )


class RepositoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        tracked = subprocess.check_output(
            ["git", "ls-files", "-z", "--", "."], cwd=ROOT
        )
        cls.files = [Path(name) for name in tracked.decode().split("\0") if name]

    def test_no_new_archives(self) -> None:
        for path in self.files:
            source = ROOT / path
            if source.is_symlink():
                continue
            with source.open("rb") as stream:
                if is_archive(path, stream.read(512)):
                    self.assertEqual(path.parent, BUNDLES, str(path))
                    self.assertIn(path.name, LEGACY, str(path))
                    stream.seek(0)
                    self.assertEqual(
                        hashlib.file_digest(stream, "sha256").hexdigest(),
                        LEGACY[path.name],
                        str(path),
                    )

    def test_archive_detection(self) -> None:
        for name, data in [
            ("new.TAR.GZ", b""),
            ("sample.bin", b"PK\x03\x04"),
            ("data", bytes(257) + b"ustar"),
        ]:
            self.assertTrue(is_archive(Path(name), data))
        self.assertFalse(is_archive(Path("rows.jsonl"), b"{}\n"))

    def test_one_way_dependency(self) -> None:
        cookbook = tomllib.loads((ROOT / "training/pyproject.toml").read_text())
        studies = tomllib.loads((ROOT / STUDIES / "pyproject.toml").read_text())
        requirements = [
            re.split(r"[\[<>=!~; ]", req)[0]
            for req in studies["project"]["dependencies"]
        ]
        self.assertIn(cookbook["project"]["name"], requirements)
        self.assertNotIn("case-studies", json.dumps(cookbook).lower().replace("_", "-"))
        for path in self.files:
            if path.parts[0] == "training" and path.suffix == ".py":
                self.assertNotRegex(
                    (ROOT / path).read_text(), r"case[-_]studies", str(path)
                )
