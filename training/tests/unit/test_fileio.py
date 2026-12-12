"""Unit tests for training.utils.fileio -- transparent local / GCS I/O."""

import json
import os
from unittest.mock import MagicMock, patch

import pytest

import training.utils.fileio as fileio

# ---------------------------------------------------------------------------
# Local path tests (no mock needed)
# ---------------------------------------------------------------------------


class TestLocalReadWrite:
    def test_read_bytes_missing(self, tmp_path):
        assert fileio.read_bytes(str(tmp_path / "nope")) == b""

    def test_write_and_read_bytes(self, tmp_path):
        p = str(tmp_path / "data.bin")
        fileio.write_bytes(p, b"hello")
        assert fileio.read_bytes(p) == b"hello"

    def test_write_bytes_creates_parent_dirs(self, tmp_path):
        p = str(tmp_path / "a" / "b" / "file.bin")
        fileio.write_bytes(p, b"nested")
        assert fileio.read_bytes(p) == b"nested"

    def test_write_bytes_atomic(self, tmp_path):
        p = str(tmp_path / "file.txt")
        fileio.write_bytes(p, b"first")
        fileio.write_bytes(p, b"second")
        assert not os.path.exists(p + ".tmp")
        assert fileio.read_bytes(p) == b"second"

    def test_read_text_missing(self, tmp_path):
        assert fileio.read_text(str(tmp_path / "nope")) == ""

    def test_read_text(self, tmp_path):
        p = str(tmp_path / "hello.txt")
        fileio.write_bytes(p, "café\n".encode())
        assert fileio.read_text(p) == "café\n"


class TestLocalAppend:
    def test_append_line(self, tmp_path):
        p = str(tmp_path / "log.txt")
        fileio.append_line(p, "line1\n")
        fileio.append_line(p, "line2\n")
        assert fileio.read_text(p) == "line1\nline2\n"

    def test_append_creates_parent_dirs(self, tmp_path):
        p = str(tmp_path / "sub" / "log.txt")
        fileio.append_line(p, "ok\n")
        assert fileio.read_text(p) == "ok\n"


class TestLocalJsonl:
    def test_roundtrip(self, tmp_path):
        p = str(tmp_path / "data.jsonl")
        fileio.append_jsonl(p, {"step": 1, "loss": 2.5})
        fileio.append_jsonl(p, {"step": 2, "loss": 1.8})

        records = fileio.read_jsonl(p)
        assert len(records) == 2
        assert records[0]["step"] == 1
        assert records[1]["loss"] == 1.8

    def test_read_jsonl_missing(self, tmp_path):
        assert fileio.read_jsonl(str(tmp_path / "nope.jsonl")) == []


class TestLocalWriteJson:
    def test_write_json(self, tmp_path):
        p = str(tmp_path / "out.json")
        fileio.write_json(p, {"status": "ok", "count": 42})
        data = json.loads(fileio.read_text(p))
        assert data == {"status": "ok", "count": 42}


class TestMakedirs:
    def test_local(self, tmp_path):
        d = str(tmp_path / "x" / "y")
        fileio.makedirs(d)
        assert os.path.isdir(d)

    def test_gcs_noop(self):
        fileio.makedirs("gs://bucket/prefix")


class TestJoin:
    def test_local(self):
        assert fileio.join("/a/b", "c", "d") == "/a/b/c/d"

    def test_gcs(self):
        assert fileio.join("gs://bucket/prefix", "sub", "file.txt") == "gs://bucket/prefix/sub/file.txt"

    def test_gcs_trailing_slash(self):
        assert fileio.join("gs://bucket/prefix/", "file.txt") == "gs://bucket/prefix/file.txt"


# ---------------------------------------------------------------------------
# GCS path tests (mocked google.cloud.storage)
# ---------------------------------------------------------------------------


def _make_mock_blob(data: bytes = b""):
    blob = MagicMock()
    blob.exists.return_value = bool(data)
    blob.download_as_bytes.return_value = data

    def capture_upload(payload):
        nonlocal data
        data = payload if isinstance(payload, bytes) else payload.encode()
        blob.download_as_bytes.return_value = data
        blob.exists.return_value = True

    blob.upload_from_string.side_effect = capture_upload
    return blob


class TestGcsReadWrite:
    def test_read_bytes_empty(self):
        blob = _make_mock_blob(b"")
        with patch.object(fileio, "_gcs_bucket_blob", return_value=(None, blob)):
            assert fileio.read_bytes("gs://bucket/key") == b""

    def test_write_and_read(self):
        blob = _make_mock_blob()
        with patch.object(fileio, "_gcs_bucket_blob", return_value=(None, blob)):
            fileio.write_bytes("gs://bucket/key", b"hello-gcs")
            blob.upload_from_string.assert_called_once_with(b"hello-gcs")

    def test_append_line(self):
        blob = _make_mock_blob(b"line1\n")
        with patch.object(fileio, "_gcs_bucket_blob", return_value=(None, blob)):
            fileio.append_line("gs://bucket/key", "line2\n")
            blob.upload_from_string.assert_called_once_with(b"line1\nline2\n")

    def test_append_jsonl(self):
        blob = _make_mock_blob(b'{"step":1}\n')
        with patch.object(fileio, "_gcs_bucket_blob", return_value=(None, blob)):
            fileio.append_jsonl("gs://bucket/key", {"step": 2})
            uploaded = blob.upload_from_string.call_args[0][0]
            lines = [l for l in uploaded.decode().strip().split("\n") if l]
            assert len(lines) == 2
            assert json.loads(lines[1])["step"] == 2

    def test_read_jsonl(self):
        content = b'{"a":1}\n{"a":2}\n'
        blob = _make_mock_blob(content)
        with patch.object(fileio, "_gcs_bucket_blob", return_value=(None, blob)):
            records = fileio.read_jsonl("gs://bucket/key")
            assert len(records) == 2
            assert records[0]["a"] == 1
            assert records[1]["a"] == 2


# ---------------------------------------------------------------------------
# S3 path tests (in-memory stand-in for a boto3 S3 client)
# ---------------------------------------------------------------------------


class _MissingKey(Exception):
    def __init__(self, code: str = "NoSuchKey"):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class _FakeBody:
    def __init__(self, data: bytes):
        self._data = data

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeS3:
    def __init__(self, objects: dict[tuple[str, str], bytes] | None = None):
        self.objects = dict(objects or {})

    def get_object(self, *, Bucket: str, Key: str):
        if Bucket == "no-such-bucket":
            raise _MissingKey("NoSuchBucket")
        if (Bucket, Key) not in self.objects:
            raise _MissingKey()
        return {"Body": _FakeBody(self.objects[(Bucket, Key)])}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes):
        self.objects[(Bucket, Key)] = Body


class TestS3:
    @pytest.fixture
    def s3(self):
        fake = _FakeS3()
        with patch.object(fileio, "_s3_client", return_value=fake):
            yield fake

    def test_read_missing_key_is_empty(self, s3):
        assert fileio.read_bytes("s3://bucket/missing") == b""
        assert fileio.read_jsonl("s3://bucket/missing") == []

    def test_other_read_errors_raise(self, s3):
        with pytest.raises(_MissingKey, match="NoSuchBucket"):
            fileio.read_bytes("s3://no-such-bucket/key")

    def test_write_and_read(self, s3):
        fileio.write_json("s3://bucket/run/checkpoints/dataloader.json", {"step": 5})
        assert s3.objects[("bucket", "run/checkpoints/dataloader.json")] == b'{"step":5}\n'
        assert json.loads(fileio.read_text("s3://bucket/run/checkpoints/dataloader.json")) == {"step": 5}

    def test_append_jsonl_rewrites_the_object(self, s3):
        fileio.append_jsonl("s3://bucket/run/metrics.jsonl", {"step": 1})
        fileio.append_jsonl("s3://bucket/run/metrics.jsonl", {"step": 2})
        assert fileio.read_jsonl("s3://bucket/run/metrics.jsonl") == [{"step": 1}, {"step": 2}]

    def test_makedirs_is_a_no_op(self, s3, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        fileio.makedirs("s3://bucket/prefix")
        assert list(tmp_path.iterdir()) == []

    def test_join(self):
        assert fileio.join("s3://bucket/prefix/", "sub", "file.txt") == "s3://bucket/prefix/sub/file.txt"

    def test_missing_boto3_names_the_package(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def no_boto3(name, *args, **kwargs):
            if name == "boto3":
                raise ImportError("No module named 'boto3'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", no_boto3)
        with pytest.raises(ImportError, match="s3:// paths need boto3"):
            fileio.read_bytes("s3://bucket/key")


class _PrefixScopedS3(_FakeS3):
    """A role with ListBucket on a prefix only: every failed GET is a 403."""

    def __init__(self, objects=None, *, readable: bool = True, can_list: bool = True):
        super().__init__(objects)
        self.readable, self.can_list = readable, can_list

    def get_object(self, *, Bucket: str, Key: str):
        if not self.readable or (Bucket, Key) not in self.objects:
            raise _MissingKey("AccessDenied")
        return super().get_object(Bucket=Bucket, Key=Key)

    def list_objects_v2(self, *, Bucket: str, Prefix: str, MaxKeys: int):
        if not self.can_list:
            raise _MissingKey("AccessDenied")
        keys = sorted(k for b, k in self.objects if b == Bucket and k.startswith(Prefix))
        return {"Contents": [{"Key": k} for k in keys[:MaxKeys]]}


class TestS3PrefixScopedGrant:
    MANIFEST = "s3://bucket/run/checkpoints/dataloader.json"

    def _read(self, client):
        with patch.object(fileio, "_s3_client", return_value=client):
            return fileio.read_bytes(self.MANIFEST)

    def test_a_confirmed_absence_is_empty(self):
        assert self._read(_PrefixScopedS3({("bucket", "run/checkpoints/dataloader.json.tmp"): b"x"})) == b""

    def test_an_existing_unreadable_object_raises(self):
        client = _PrefixScopedS3({("bucket", "run/checkpoints/dataloader.json"): b"{}"}, readable=False)
        with pytest.raises(_MissingKey, match="AccessDenied"):
            self._read(client)

    def test_a_denied_listing_raises(self):
        with pytest.raises(_MissingKey, match="AccessDenied"):
            self._read(_PrefixScopedS3(can_list=False))


@pytest.mark.parametrize(
    "path",
    [
        "s3:/bucket/run/state.json",
        "s3:bucket/run/state.json",
        "s3://bucket/run#a/state.json",
        "s3://bucket/run?v=1/state.json",
        "s3://bucket//run/state.json",
        "s3://bucket",
    ],
)
def test_ambiguous_s3_paths_are_refused(path):
    with patch.object(fileio, "_s3_client", return_value=_FakeS3()):
        with pytest.raises(ValueError, match="s3://bucket/key"):
            fileio.write_bytes(path, b"{}")
        with pytest.raises(ValueError, match="s3://bucket/key"):
            fileio.read_bytes(path)
