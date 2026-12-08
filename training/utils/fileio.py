"""Transparent local / GCS / S3 file I/O.

All functions accept a local path, a ``gs://bucket/key`` URI or an
``s3://bucket/key`` URI. The scheme is detected automatically -- callers never
branch on storage type. ``s3://`` needs ``boto3`` (not a cookbook dependency)
and uses its default credential chain.
"""

from __future__ import annotations

import json
import os
from typing import Any
from urllib.parse import urlparse


def _is_gcs(path: str) -> bool:
    return urlparse(path).scheme == "gs"


def _is_s3(path: str) -> bool:
    return urlparse(path).scheme == "s3"


def _is_remote(path: str) -> bool:
    return _is_gcs(path) or _is_s3(path)


def _s3_client():
    try:
        import boto3
    except ImportError as error:
        raise ImportError("s3:// paths need boto3: pip install boto3") from error
    return boto3.client("s3")


def _s3_bucket_key(path: str) -> tuple[str, str]:
    """The bucket and key of ``s3://bucket/key``, refusing a URI that could name another key.

    A URL parser drops what follows ``?`` or ``#``, and an empty ``//``
    segment is kept by S3 but dropped by code that joins segments, so two
    paths could share one object. Such paths raise ``ValueError``.
    """
    if not path.startswith("s3://"):
        # "s3:/bucket/key" parses as s3 too; cutting a fixed "s3://" off it
        # would drop the bucket's first character and name another bucket.
        raise ValueError(f"{path!r} is not an s3://bucket/key URI")
    bucket, _, key = path[len("s3://") :].partition("/")
    if not bucket or not key or "@" in bucket or "?" in path or "#" in path or "" in key.split("/"):
        raise ValueError(f"{path!r} is not an s3://bucket/key URI without '?', '#' or empty path segments")
    return bucket, key


def _s3_error_code(error: Exception) -> str:
    response = getattr(error, "response", None) or {}
    return str((response.get("Error") or {}).get("Code", ""))


def _is_s3_missing_key(client: Any, error: Exception, bucket: str, key: str) -> bool:
    """Whether a failed GET means the key does not exist.

    With ``ListBucket`` granted only on a prefix, S3 answers 403 rather than
    404 for a missing key. A 403 then counts as missing only when a listing
    from the key shows no exact match (an exact match sorts first). A denied
    listing raises. Directory buckets (``--x-s3``) don't list in order, so a
    403 there is never treated as missing.
    """
    code = _s3_error_code(error)
    if code in ("404", "NoSuchKey", "NotFound"):
        return True
    if code not in ("403", "AccessDenied", "Forbidden") or bucket.endswith("--x-s3"):
        return False
    matches = client.list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=1).get("Contents", [])
    return not matches or matches[0]["Key"] != key


def _gcs_bucket_blob(path: str):
    from google.cloud import storage as gcs_storage

    parsed = urlparse(path)
    client = gcs_storage.Client()
    bucket = client.bucket(parsed.netloc)
    blob = bucket.blob(parsed.path.lstrip("/"))
    return bucket, blob


# -- core primitives -----------------------------------------------------------


def read_bytes(path: str) -> bytes:
    """Read entire file. Returns ``b""`` if the file does not exist."""
    if _is_s3(path):
        bucket, key = _s3_bucket_key(path)
        client = _s3_client()
        try:
            body = client.get_object(Bucket=bucket, Key=key)["Body"]
        except Exception as error:
            if _is_s3_missing_key(client, error, bucket, key):
                return b""
            raise
        with body:
            return body.read()
    if _is_gcs(path):
        _, blob = _gcs_bucket_blob(path)
        if blob.exists():
            return blob.download_as_bytes()
        return b""
    if not os.path.exists(path):
        return b""
    with open(path, "rb") as f:
        return f.read()


def write_bytes(path: str, data: bytes) -> None:
    """Atomically overwrite a file (local: tmp+rename, GCS / S3: upload)."""
    if _is_s3(path):
        bucket, key = _s3_bucket_key(path)
        _s3_client().put_object(Bucket=bucket, Key=key, Body=data)
    elif _is_gcs(path):
        _, blob = _gcs_bucket_blob(path)
        blob.upload_from_string(data)
    else:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)


def append_line(path: str, line: str) -> None:
    """Append a single text line (caller supplies trailing newline).

    GCS and S3 objects cannot be appended to, so this rewrites the object.
    """
    if _is_remote(path):
        existing = read_bytes(path)
        write_bytes(path, existing + line.encode())
    else:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a") as f:
            f.write(line)
            f.flush()


def read_text(path: str) -> str:
    """Read entire file as UTF-8 text. Returns ``""`` if missing."""
    return read_bytes(path).decode("utf-8", errors="replace")


def makedirs(path: str) -> None:
    """Ensure directory exists. No-op for GCS and S3 paths."""
    if not _is_remote(path):
        os.makedirs(path, exist_ok=True)


# -- JSONL helpers -------------------------------------------------------------


def write_json(path: str, data: dict[str, Any]) -> None:
    """Atomically write a single JSON object to *path*."""
    payload = json.dumps(data, separators=(",", ":")) + "\n"
    write_bytes(path, payload.encode())


def append_jsonl(path: str, record: dict[str, Any]) -> None:
    """Append one JSON record as a JSONL line."""
    line = json.dumps(record, separators=(",", ":")) + "\n"
    append_line(path, line)


def read_jsonl(path: str) -> list[dict[str, Any]]:
    """Read all JSONL records from *path*. Returns ``[]`` if missing."""
    text = read_text(path)
    if not text:
        return []
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


# -- path helpers --------------------------------------------------------------


def join(base: str, *parts: str) -> str:
    """Join path segments. Works for local, GCS and S3 paths."""
    if _is_remote(base):
        return base.rstrip("/") + "/" + "/".join(parts)
    return os.path.join(base, *parts)
