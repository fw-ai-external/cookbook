
from pathlib import Path as _TestPath
import sys as _test_sys
_test_sys.path.insert(0, str(_TestPath(__file__).resolve().parents[1]))

import contextlib
import itertools
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile
from study_data import ensure_data
ROOT = Path(__file__).resolve().parents[2]

class BundleTests(unittest.TestCase):
    def test_shipped_bundles_restore_exact_bytes_idempotently(self):
        catalog = json.loads((ROOT / 'bundles/manifest.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / 'bundles', root / 'bundles')
            for study, entry in catalog['bundles'].items():
                with contextlib.redirect_stdout(io.StringIO()):
                    ensure_data(study, root)
                    ensure_data(study, root)
                for name, expected in entry['files'].items():
                    self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), expected)

    def fixture(self, root, members):
        (root / 'bundles').mkdir()
        archive = root / 'bundles/test.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            for name, data in members.items(): z.writestr(name, data)
        entry = {'archive': archive.name, 'sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                 'files': {k: hashlib.sha256(v).hexdigest() for k,v in members.items()}}
        (root / 'bundles/manifest.json').write_text(json.dumps({'version':1,'bundles':{'test':entry}}))
        return archive

    def test_preserves_modified_data_without_partial_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root, {'study/new.json':b'{}','study/old.json':b'[]'})
            (root / 'study').mkdir()
            target = root / 'study/old.json'; target.write_text('user edits')
            with self.assertRaises(FileExistsError): ensure_data('test', root)
            self.assertEqual(target.read_text(), 'user edits')
            self.assertFalse((root / 'study/new.json').exists())

    def test_rejects_corrupt_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); archive = self.fixture(root, {'study/data.json':b'{}'})
            archive.write_bytes(archive.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError, 'Checksum'): ensure_data('test', root)
            self.assertFalse((root / 'study').exists())

    def test_rejects_traversal_with_matching_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.fixture(root, {'../escape.json':b'{}'})
            with self.assertRaisesRegex(ValueError, 'Unsafe'): ensure_data('test', root)

    def test_invalid_layout_never_partially_restores(self):
        for first, second in [
            ("a/file", "a//file"),
            ("a/file", "a/./file"),
            ("a", "a/file"),
            ("a/file", "b/"),
            ("a/file", "./b"),
            ("a/file", "."),
        ]:
            for names in itertools.permutations([first, second]):
                with self.subTest(names=names), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    self.fixture(root, dict.fromkeys(names, b"value"))
                    with self.assertRaises(ValueError):
                        ensure_data("test", root)
                    self.assertEqual(list(root.iterdir()), [root / "bundles"])

    def test_existing_file_cannot_be_a_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root, {"a/new": b"new", "b/nested/file": b"value"})
            (root / "b").write_bytes(b"original")
            with self.assertRaises(FileExistsError):
                ensure_data("test", root)
            self.assertFalse((root / "a").exists())
            self.assertEqual((root / "b").read_bytes(), b"original")

    def test_two_member_layouts(self) -> None:
        # Two roots, one nested child each and an alias. The reference model
        # accepts only canonical names with no file/directory conflict.
        paths = ("a", "a/x", "a//x", "b", "b/y")
        value = b"content"
        for names in itertools.permutations(paths, 2):
            for states in itertools.product(("missing", "same", "changed", "directory"), repeat=2):
                with self.subTest(names=names, states=states), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    self.fixture(root, dict.fromkeys(names, value))
                    bundles = root / "bundles"

                    # Files and directories in the desired final tree must be disjoint.
                    files = set(names)
                    directories = {name.split("/")[0] for name in names if "/" in name}
                    valid = "a//x" not in files
                    for name, state in zip(("a", "b"), states):
                        if state == "directory":
                            directories.add(name)
                            (root / name).mkdir()
                        elif state != "missing":
                            if name in files and state == "changed":
                                valid = False
                            files.add(name)
                            (root / name).write_bytes(value if state == "same" else b"local")
                    valid = valid and not files.intersection(directories)

                    def snapshot() -> dict[str, bytes | None]:
                        return {
                            str(p.relative_to(root)): p.read_bytes() if p.is_file() else None
                            for p in root.rglob("*") if p != bundles and bundles not in p.parents
                        }

                    expected = snapshot()
                    if valid:
                        expected.update(dict.fromkeys(names, value))
                        expected.update(dict.fromkeys(directories))
                        with contextlib.redirect_stdout(io.StringIO()):
                            ensure_data("test", root)
                            ensure_data("test", root)
                    else:
                        with self.assertRaises((ValueError, FileExistsError)):
                            ensure_data("test", root)
                    self.assertEqual(snapshot(), expected)


if __name__ == '__main__': unittest.main()
