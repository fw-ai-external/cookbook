"""Build the TITO bundle and run the isolated Harbor sidecar process."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import signal
import sys
import sysconfig
import tempfile
import zipfile
from contextlib import suppress
from dataclasses import asdict, dataclass
from ipaddress import ip_address
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from training.examples.harbor_rl.tito._runtime_config import (
    CALL_CLASSIFIER_MODES,
    build_engine_options,
    resolve_max_context_tokens,
    sampling_defaults_from_setup,
)

if TYPE_CHECKING:
    from training.utils.rl.rollout.setup import RolloutSetup

SIDECAR_ROOT = "/tmp/fireworks-tito-sidecar"
SIDECAR_BUNDLE_ROOT = f"{SIDECAR_ROOT}/bundle"
SIDECAR_PLUGINS_ROOT = f"{SIDECAR_BUNDLE_ROOT}/plugins"
# The trusted runner reads this signal. The agent never mounts it.
SIDECAR_SIGNAL_ROOT = "/logs/tito-signal"
SIDECAR_CONTEXT_OVERFLOW_PATH = f"{SIDECAR_SIGNAL_ROOT}/context-budget-exhausted.json"
SIDECAR_BIND_ADDRESS_ENV = "FIREWORKS_TITO_SIDECAR_BIND_ADDRESS"
SIDECAR_PORT_ENV = "FIREWORKS_TITO_SIDECAR_PORT"
SIDECAR_LOG_ROOT = "/logs/tito"
SIDECAR_ARTIFACT_PATH = f"{SIDECAR_LOG_ROOT}/trajectory.tito"
SIDECAR_ARTIFACT_MANIFEST_PATH = f"{SIDECAR_LOG_ROOT}/trajectory.json"
SIDECAR_DEBUG_ROOT = f"{SIDECAR_LOG_ROOT}/debug"
SIDECAR_FAILURE_ROOT = f"{SIDECAR_LOG_ROOT}/failures"
SIDECAR_COMPLETE_PATH = f"{SIDECAR_LOG_ROOT}/COMPLETE"
SIDECAR_FAILED_PATH = f"{SIDECAR_LOG_ROOT}/FAILED"
SIDECAR_STDOUT_PATH = f"{SIDECAR_LOG_ROOT}/sidecar.stdout"
SIDECAR_STDERR_PATH = f"{SIDECAR_LOG_ROOT}/sidecar.stderr"

_BUNDLE_VERSION = 8
_MUSL_NATIVE_NAME = "_native_musl.abi3.so"
_MUSL_GCC_NAME = "libgcc_s.so.1"
_DEFAULT_NATIVE_NAME = "_native.abi3.so"
# E2B can exhibit multi-minute startup outliers while the sidecar process is
# still alive. Keep readiness bounded by the wider agent-setup timeout, but do
# not kill a healthy process at the old two-minute bound observed under
# 64-way startup.
_SIDECAR_READY_TIMEOUT_SECONDS = 600
# Full-history long-context trajectories can produce compact artifacts hundreds
# of MiB in size.  Keep finalization bounded, but allow the same 15-minute
# origin window required by the sidecar transport contract; a 120-second bound
# killed a valid 500k-context artifact while it was being serialized.
_SIDECAR_ARTIFACT_FINALIZATION_TIMEOUT_SECONDS = 900
_DEBUG_MAX_LOCAL_BYTES = 2 * 1024**3
_DEBUG_MIN_FREE_BYTES = 512 * 1024**2
_IGNORED_NAMES = frozenset({"__pycache__", ".pytest_cache", ".ruff_cache", "tests"})
# This allowlist is the runtime counterpart of the training SDK package root's
# lazy-export contract. Every imported SDK dependency must be either listed here
# or contained in the copied ``sdk/tito`` tree; the extracted-bundle import test
# executes the real sidecar module to enforce that boundary.
_SDK_RUNTIME_FILES = (
    "__init__.py",
    "_constants.py",
    "_rest_client.py",
    "_sse.py",
    "errors.py",
    "sampling.py",
    "routing.py",
    "sampling_observability.py",
    "tito_debug.py",
)
_COOKBOOK_RUNTIME_FILES = (
    "__init__.py",
    # Ship encoding and certification only. Model builders run on the host.
    "tokenization/__init__.py",
    "tokenization/contracts.py",
    "tokenization/fingerprint.py",
    "tokenization/segmented.py",
    "examples/__init__.py",
    "examples/harbor_rl/__init__.py",
    "examples/harbor_rl/tito/__init__.py",
    "examples/harbor_rl/tito/sidecar.py",
    "examples/harbor_rl/tito/_ingress.py",
    "examples/harbor_rl/tito/_runtime_config.py",
)


@dataclass(frozen=True)
class TITOSidecarSettings:
    """Run-level TITO sidecar settings baked into every launch spec."""

    renderer_name: str
    """Production-certified TITO renderer matching the model and tokenizer."""
    bundle_root: Path
    """Persistent directory for the content-addressed sidecar bundles."""
    prompt_mode: str = "full_history"
    debug_enabled: bool = False
    debug_redact_text: bool = False
    max_masked_tokens: int = 1024
    on_other_mismatch: str = "new_segment"
    keepalive_seconds: float = 5.0
    musl_native_extension: Path | None = None
    """Optional SDK-compatible musl extension for isolated Alpine runtimes."""
    musl_libgcc: Path | None = None
    """The extension's musl libgcc dependency, loaded from its RUNPATH."""

    def __post_init__(self) -> None:
        if not self.renderer_name:
            raise ValueError("TITO renderer_name is required")
        if self.prompt_mode not in {"full_history", "incremental"}:
            raise ValueError("invalid TITO prompt mode")
        if self.max_masked_tokens < 0:
            raise ValueError("TITO max_masked_tokens must be non-negative")
        if self.on_other_mismatch not in {"new_segment", "reject"}:
            raise ValueError("invalid TITO drift policy")
        if self.keepalive_seconds <= 0:
            raise ValueError("TITO keepalive_seconds must be positive")


@dataclass(frozen=True)
class TITOSidecarBundle:
    path: Path
    digest: str


@dataclass(frozen=True)
class TITOSidecarLaunchSpec:
    schema_version: int
    bundle_digest: str
    inference_base_url: str
    api_key: str
    model: str
    renderer_name: str
    prompt_mode: str
    max_context_tokens: int
    max_output_tokens: int
    sampling_defaults: Mapping[str, Any]
    max_masked_tokens: int
    on_other_mismatch: str
    keepalive_seconds: float
    call_classifier: str
    trajectory_metadata: Mapping[str, Any]
    debug_enabled: bool
    debug_run_id: str | None
    debug_max_local_bytes: int | None
    debug_min_free_bytes: int | None
    debug_redact_text: bool
    r3_store_id: str | None = None


def _source_roots() -> tuple[Path, Path]:
    cookbook_root = Path(__file__).resolve().parents[4]
    sdk_module = __import__("fireworks.training.sdk", fromlist=["__file__"])
    sdk_file = getattr(sdk_module, "__file__", None)
    if not sdk_file:
        raise RuntimeError("could not resolve the imported training SDK package")
    sdk_source = Path(sdk_file).resolve().parent
    training_source = cookbook_root / "training"
    if not sdk_source.is_dir() or not training_source.is_dir():
        raise RuntimeError(
            "could not resolve SDK/Cookbook sources for the TITO sidecar bundle"
        )
    return sdk_source, training_source


def _iter_source_files(root: Path):
    for path in sorted(root.rglob("*")):
        if _IGNORED_NAMES.intersection(path.parts):
            continue
        if path.is_symlink():
            raise ValueError(
                "TITO sidecar source bundle does not support symlinks: "
                f"{path.relative_to(root)}"
            )
        if not path.is_file():
            continue
        if path.suffix in {".pyc", ".pyo"}:
            continue
        yield path


def _update_tree_hash(digest: Any, root: Path, prefix: str) -> None:
    for path in _iter_source_files(root):
        relative = path.relative_to(root).as_posix()
        digest.update(f"{prefix}/{relative}\0".encode())
        digest.update(path.read_bytes())


def _copy_source_tree(source: Path, destination: Path) -> None:
    shutil.copytree(
        source,
        destination,
        ignore=shutil.ignore_patterns(
            "__pycache__",
            ".pytest_cache",
            ".ruff_cache",
            "tests",
            "*.pyc",
            "*.pyo",
        ),
    )


def _sdk_runtime_files(sdk_source: Path) -> tuple[str, ...]:
    # Package the dependencies of the installed SDK. SDK 1.2.44 imports
    # concurrency.py, while newer SDKs omit it. SDK 1.2.49's sampler imports
    # _constants.py, which was absent in earlier supported SDKs.
    optional = ("routing.py", "_api_key_file.py", "concurrency.py", "_constants.py")
    return _SDK_RUNTIME_FILES + tuple(
        name for name in optional if (sdk_source / name).is_file()
    )


def _copy_sdk_runtime(
    sdk_source: Path,
    destination: Path,
    runtime_files: tuple[str, ...],
    musl_native: bytes | None = None,
    musl_libgcc: bytes | None = None,
) -> None:
    """Copy only the lightweight training SDK needed by the sidecar."""
    sdk_target = destination / "fireworks" / "training" / "sdk"
    sdk_target.mkdir(parents=True)
    for name in runtime_files:
        shutil.copy2(sdk_source / name, sdk_target / name)
    _copy_source_tree(sdk_source / "tito", sdk_target / "tito")
    if musl_native is not None:
        assert musl_libgcc is not None
        (sdk_target / "tito" / _MUSL_NATIVE_NAME).write_bytes(musl_native)
        (sdk_target / "tito" / _MUSL_GCC_NAME).write_bytes(musl_libgcc)
    for package_root in (
        destination / "fireworks",
        destination / "fireworks" / "training",
    ):
        package_root.mkdir(parents=True, exist_ok=True)
        (package_root / "__init__.py").write_text(
            '"""Minimal package root for the immutable TITO sidecar bundle."""\n',
            encoding="utf-8",
        )


def _tito_renderer_extensions() -> tuple[Any, ...]:
    """Return installed TITO renderer extensions in a deterministic order."""
    from training.renderer.tito.plugins import (
        load_tito_renderer_plugins,
        registered_tito_extensions,
    )

    load_tito_renderer_plugins()
    return registered_tito_extensions()


def _copy_plugin_runtime(extensions: Sequence[Any], destination: Path) -> list[str]:
    """Copy extension-owned TITO packages onto the sandbox import path.

    The sandbox interpreter has no access to the private wheels installed beside
    the trainer, so each extension's self-contained package is shipped in the
    content-addressed bundle and re-registered by entry point at startup.
    """
    destination.mkdir(parents=True, exist_ok=True)
    entry_points: list[str] = []
    for extension in extensions:
        source_root = Path(extension.sidecar_source_root)
        target = destination / source_root.name
        if target.exists():
            raise ValueError(
                "TITO extensions supply conflicting sandbox packages: "
                f"{source_root.name}"
            )
        _copy_source_tree(source_root, target)
        entry_points.append(str(extension.sidecar_entry_point))
    return sorted(entry_points)


def _copy_cookbook_runtime(training_source: Path, destination: Path) -> None:
    training_target = destination / "training"
    _copy_source_tree(training_source / "tito", training_target / "tito")
    # TITO renderers live under training/renderer/tito. The parent
    # training/renderer package eagerly imports heavyweight training renderers
    # (tinker/torch), which the sandbox must not load -- ship a minimal stub
    # for the parent and only the tito subtree.
    renderer_target = training_target / "renderer"
    renderer_target.mkdir(parents=True, exist_ok=True)
    (renderer_target / "__init__.py").write_text(
        '"""Minimal package root for the immutable TITO sidecar bundle."""\n',
        encoding="utf-8",
    )
    _copy_source_tree(
        training_source / "renderer" / "tito",
        renderer_target / "tito",
    )
    for name in _COOKBOOK_RUNTIME_FILES:
        relative = Path(name)
        source = training_source / relative
        target = training_target / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _write_deterministic_zip(source: Path, destination: Path) -> None:
    with zipfile.ZipFile(
        destination,
        mode="w",
        compression=zipfile.ZIP_LZMA,
    ) as archive:
        for path in _iter_source_files(source):
            relative = path.relative_to(source).as_posix()
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            # ZipInfo defaults to STORED; without this the archive-level LZMA
            # is ignored per entry and the bundle ships uncompressed.
            info.compress_type = zipfile.ZIP_LZMA
            info.external_attr = (path.stat().st_mode & 0o777) << 16
            archive.writestr(info, path.read_bytes())


def build_sidecar_bundle(
    setup: RolloutSetup,
    bundle_root: Path,
    *,
    renderer_name: str = "",
    musl_native_extension: Path | None = None,
    musl_libgcc: Path | None = None,
) -> TITOSidecarBundle:
    """Create one content-addressed source/tokenizer bundle shared by trials."""
    sdk_source, training_source = _source_roots()
    runtime_files = _sdk_runtime_files(sdk_source)
    if (musl_native_extension is None) != (musl_libgcc is None):
        raise ValueError("musl TITO extension and libgcc must be supplied together")
    musl_native = None
    musl_gcc_bytes = None
    if musl_native_extension is not None:
        assert musl_libgcc is not None
        musl_source = Path(musl_native_extension).expanduser().resolve(strict=True)
        gcc_source = Path(musl_libgcc).expanduser().resolve(strict=True)
        if not musl_source.is_file() or not gcc_source.is_file():
            raise ValueError("musl TITO extension and libgcc must be regular files")
        musl_native = musl_source.read_bytes()
        musl_gcc_bytes = gcc_source.read_bytes()
        if not musl_native.startswith(b"\x7fELF") or not musl_gcc_bytes.startswith(
            b"\x7fELF"
        ):
            raise ValueError("musl TITO extension and libgcc must be ELF shared libraries")
    digest = hashlib.sha256()
    digest.update(f"tito-sidecar-bundle-v{_BUNDLE_VERSION}\0".encode())
    for name in runtime_files:
        source = sdk_source / name
        digest.update(f"python-sdk/fireworks/training/sdk/{name}\0".encode())
        digest.update(source.read_bytes())
    _update_tree_hash(
        digest,
        sdk_source / "tito",
        "python-sdk/fireworks/training/sdk/tito",
    )
    if musl_native is not None:
        assert musl_gcc_bytes is not None
        digest.update(
            f"python-sdk/fireworks/training/sdk/tito/{_MUSL_NATIVE_NAME}\0".encode()
        )
        digest.update(musl_native)
        digest.update(
            f"python-sdk/fireworks/training/sdk/tito/{_MUSL_GCC_NAME}\0".encode()
        )
        digest.update(musl_gcc_bytes)
    _update_tree_hash(digest, training_source / "tito", "cookbook/training/tito")
    _update_tree_hash(
        digest,
        training_source / "renderer" / "tito",
        "cookbook/training/renderer/tito",
    )
    for name in _COOKBOOK_RUNTIME_FILES:
        source = training_source / name
        digest.update(f"cookbook/training/{name}\0".encode())
        digest.update(source.read_bytes())
    extensions = _tito_renderer_extensions()
    for extension in extensions:
        digest.update(f"plugins/{extension.sidecar_entry_point}\0".encode())
        _update_tree_hash(
            digest,
            Path(extension.sidecar_source_root),
            f"plugins/{Path(extension.sidecar_source_root).name}",
        )
    tokenizer_backend = getattr(setup.tokenizer, "backend_tokenizer", None)
    if tokenizer_backend is None or not hasattr(tokenizer_backend, "to_str"):
        raise ValueError("TITO sidecar requires a serializable fast tokenizer")
    digest.update(tokenizer_backend.to_str().encode())
    digest.update(
        json.dumps(setup.tokenizer.special_tokens_map, sort_keys=True).encode()
    )
    chat_template = getattr(setup.tokenizer, "chat_template", None)
    native_artifacts = {}
    if renderer_name or not chat_template:
        # lazy: registry imports the bundle runtime through renderer plugins.
        from training.renderer.tito.registry import _resolve_certification, get_tito_renderer_certification
        from training.renderer.tito.shared import renderer_artifacts

        certification = _resolve_certification(renderer_name)
        if certification is not None and certification.artifact_files:
            certification = get_tito_renderer_certification(renderer_name, setup.tokenizer)
            native_artifacts = renderer_artifacts(setup.tokenizer, certification)
        elif certification is not None and certification.packaged_contract and not chat_template:
            # Packaged-contract renderers carry no artifact to verify; the
            # tokenizer fingerprint is the contract, so validate it with the
            # same failure timing before accepting a template-less bundle.
            certification = get_tito_renderer_certification(renderer_name, setup.tokenizer)
        packaged_contract = certification is not None and certification.packaged_contract
        if not chat_template and not native_artifacts and not packaged_contract:
            raise ValueError("TITO sidecar requires a tokenizer chat template")
        for filename, source in sorted(native_artifacts.items()):
            digest.update(f"native-renderer/{filename}\0".encode())
            digest.update(source.read_bytes())
    digest.update(
        json.dumps(chat_template, sort_keys=True, ensure_ascii=False).encode()
    )
    bundle_digest = digest.hexdigest()

    bundle_root = Path(bundle_root).expanduser().resolve()
    destination = bundle_root / f"{bundle_digest}.zip"
    if destination.is_file():
        return TITOSidecarBundle(destination, bundle_digest)

    bundle_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{bundle_digest}.", dir=bundle_root))
    descriptor, raw_archive_path = tempfile.mkstemp(
        prefix=f".{bundle_digest}.",
        suffix=".zip",
        dir=bundle_root,
    )
    os.close(descriptor)
    temporary_archive = Path(raw_archive_path)
    try:
        _copy_sdk_runtime(
            sdk_source, temporary / "python-sdk", runtime_files, musl_native, musl_gcc_bytes
        )
        _copy_cookbook_runtime(training_source, temporary / "cookbook")
        plugin_entry_points = _copy_plugin_runtime(extensions, temporary / "plugins")
        tokenizer_dir = temporary / "tokenizer"
        setup.tokenizer.save_pretrained(tokenizer_dir)
        for filename, source in native_artifacts.items():
            target = tokenizer_dir / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        manifest = {
            "schema_version": _BUNDLE_VERSION,
            "sha256": bundle_digest,
            "tokenizer_id": setup.tokenizer_id,
            "model": setup.model,
            "tito_plugin_entry_points": plugin_entry_points,
        }
        if musl_native is not None:
            assert musl_gcc_bytes is not None
            manifest["musl_native_sha256"] = hashlib.sha256(musl_native).hexdigest()
            manifest["musl_libgcc_sha256"] = hashlib.sha256(musl_gcc_bytes).hexdigest()
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        _write_deterministic_zip(temporary, temporary_archive)
        temporary_archive.replace(destination)
    except BaseException:
        temporary_archive.unlink(missing_ok=True)
        raise
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return TITOSidecarBundle(destination, bundle_digest)


def build_launch_spec(
    setup: RolloutSetup,
    bundle: TITOSidecarBundle,
    settings: TITOSidecarSettings,
    *,
    call_classifier: str,
    metadata: Mapping[str, Any],
) -> TITOSidecarLaunchSpec:
    if call_classifier not in CALL_CLASSIFIER_MODES:
        raise ValueError(f"unsupported TITO call classifier: {call_classifier}")
    max_context_tokens = resolve_max_context_tokens(setup)
    max_output_tokens = int(setup.sample_kwargs.get("max_tokens") or 0)
    if (
        max_context_tokens < 2
        or max_output_tokens < 1
        or max_output_tokens >= max_context_tokens
    ):
        raise ValueError("invalid sidecar context/output token limits")
    debug_enabled = settings.debug_enabled
    return TITOSidecarLaunchSpec(
        schema_version=3,
        r3_store_id=getattr(setup.sampler, "r3_store_id", None),
        bundle_digest=bundle.digest,
        inference_base_url=setup.inference_base_url,
        api_key=setup.api_key,
        model=getattr(setup.sampler, "model", setup.model),
        renderer_name=settings.renderer_name,
        prompt_mode=settings.prompt_mode,
        max_context_tokens=max_context_tokens,
        max_output_tokens=max_output_tokens,
        sampling_defaults=sampling_defaults_from_setup(setup),
        max_masked_tokens=settings.max_masked_tokens,
        on_other_mismatch=settings.on_other_mismatch,
        keepalive_seconds=settings.keepalive_seconds,
        call_classifier=call_classifier,
        trajectory_metadata=dict(metadata),
        debug_enabled=debug_enabled,
        debug_run_id=None,
        debug_max_local_bytes=_DEBUG_MAX_LOCAL_BYTES if debug_enabled else None,
        debug_min_free_bytes=_DEBUG_MIN_FREE_BYTES if debug_enabled else None,
        debug_redact_text=settings.debug_redact_text,
    )


def launch_spec_json(spec: TITOSidecarLaunchSpec) -> str:
    return json.dumps(asdict(spec), sort_keys=True, separators=(",", ":"))


def _atomic_write(path: Path, payload: bytes, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(payload)
    temporary.chmod(mode)
    temporary.replace(path)


def _record_context_outcome(error_code: str | None) -> None:
    marker = Path(SIDECAR_CONTEXT_OVERFLOW_PATH)
    if error_code == "tito_context_overflow":
        _atomic_write(marker, b'{"reason": "context_budget_exhausted"}\n', mode=0o644)
    elif error_code is None:
        marker.unlink(missing_ok=True)


async def _wait_for_terminal(
    path: Path, interrupted: asyncio.Event
) -> tuple[str, str | None]:
    while not interrupted.is_set():
        if path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
            status = str(raw.get("status") or "")
            reason = raw.get("reason")
            if status not in {"completed", "abandoned", "failed"}:
                raise ValueError(f"invalid sidecar terminal status: {status!r}")
            return status, None if reason is None else str(reason)
        await asyncio.sleep(0.1)
    return "abandoned", "sidecar_process_interrupted"


def _register_bundled_tito_plugins(
    entry_points: Sequence[str],
    plugins_root: str | Path = SIDECAR_PLUGINS_ROOT,
) -> None:
    """Re-register the bundle's TITO extensions inside the sandbox.

    Entry-point discovery finds nothing here: the bundle ships extension
    sources rather than installed distributions.

    These names come from the extracted manifest, and ``serve`` only compares
    the manifest's recorded digest against the launch spec; it does not
    recompute that digest from the extracted bytes. So treat the names as
    untrusted: import only a top-level package this bundle actually shipped
    under ``plugins/``, which keeps a rewritten manifest from reaching an
    arbitrary module already on the sidecar's import path.
    """
    import importlib

    root = Path(plugins_root)
    for entry_point in entry_points:
        module_name, separator, attribute = str(entry_point).partition(":")
        if not separator or not module_name or not attribute:
            raise ValueError(
                f"invalid bundled TITO plugin entry point: {entry_point!r}"
            )
        package = module_name.partition(".")[0]
        # isidentifier() also rejects the traversal and absolute-path forms a
        # rewritten manifest could otherwise smuggle through the join below.
        if not package.isidentifier() or not (root / package / "__init__.py").is_file():
            raise ValueError(
                f"bundled TITO plugin {entry_point!r} is not a package shipped "
                f"under {root}"
            )
        register = getattr(importlib.import_module(module_name), attribute)
        if not callable(register):
            raise TypeError(
                f"bundled TITO plugin {entry_point!r} must resolve to a callable"
            )
        register()


def _load_launch_spec(spec_path: Path) -> dict[str, Any]:
    """Read a launch spec and reject unsupported versions or lineage settings."""
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec.get("schema_version") != 3:
        raise ValueError("unsupported sidecar launch spec")
    # Current specs omit the setting. Older Cookbook versions wrote "linear" or "tree".
    lineage_mode = spec.get("lineage_mode", "tree")
    if lineage_mode == "linear":
        raise ValueError(
            "TITO linear lineage has been retired. Remove lineage_mode from the "
            "sidecar launch spec to use tree lineage."
        )
    if lineage_mode != "tree":
        raise ValueError(f"unsupported TITO lineage mode in sidecar launch spec: {lineage_mode!r}")
    trajectory_id = spec.get("trajectory_id")
    if not isinstance(trajectory_id, str) or not trajectory_id:
        raise ValueError("sidecar launch spec requires a trajectory ID")
    return spec


def _sidecar_listener() -> tuple[str, int]:
    """Consume the trusted sandbox adapter's sidecar listener settings."""

    address = os.environ.get(SIDECAR_BIND_ADDRESS_ENV)
    port = os.environ.get(SIDECAR_PORT_ENV)
    if address is None or port is None:
        raise ValueError("sidecar listener requires both an IP address and a port")
    try:
        bind_address = ip_address(address)
        bind_port = int(port)
    except ValueError:
        raise ValueError("sidecar listener requires a valid IP address and port") from None
    if bind_address.is_unspecified or not 1 <= bind_port <= 65535:
        raise ValueError("sidecar listener requires a specific IP address and valid port")
    return str(bind_address), bind_port


def _python_uses_musl() -> bool:
    """Choose the native extension for the running interpreter, not its image."""
    host = str(sysconfig.get_config_var("HOST_GNU_TYPE") or "")
    multiarch = str(sysconfig.get_config_var("MULTIARCH") or "")
    if "musl" in (host + multiarch).lower():
        return True
    if "gnu" in (host + multiarch).lower():
        return False
    if "musl" in str(Path(sys.executable).resolve()).lower():
        return True
    from ctypes import CDLL

    try:
        CDLL(None).gnu_get_libc_version
    except AttributeError:
        return True
    return False


def _select_native_extension(bundle_manifest: Mapping[str, Any]) -> None:
    expected_native = bundle_manifest.get("musl_native_sha256")
    expected_gcc = bundle_manifest.get("musl_libgcc_sha256")
    if expected_native is None and expected_gcc is None:
        return
    for expected in (expected_native, expected_gcc):
        if not isinstance(expected, str) or len(expected) != 64 or any(
            character not in "0123456789abcdef" for character in expected
        ):
            raise ValueError("invalid bundled musl TITO library digest")
    directory = Path(SIDECAR_BUNDLE_ROOT) / "python-sdk/fireworks/training/sdk/tito"
    source = directory / _MUSL_NATIVE_NAME
    payload = source.read_bytes()
    gcc = (directory / _MUSL_GCC_NAME).read_bytes()
    if (
        hashlib.sha256(payload).hexdigest() != expected_native
        or hashlib.sha256(gcc).hexdigest() != expected_gcc
    ):
        raise ValueError("bundled musl TITO extension digest mismatch")
    if not _python_uses_musl():
        return
    target = directory / _DEFAULT_NATIVE_NAME
    staged = directory / f"{_DEFAULT_NATIVE_NAME}.tmp"
    staged.write_bytes(payload)
    staged.replace(target)


async def serve(
    spec_path: Path,
    *,
    endpoint_path: Path,
    terminal_path: Path,
) -> None:
    # Validate the spec before importing the SDK or reading the bundle.
    spec = _load_launch_spec(spec_path)
    bind_address, port = _sidecar_listener()
    bundle_manifest = json.loads(
        (Path(SIDECAR_BUNDLE_ROOT) / "manifest.json").read_text(encoding="utf-8")
    )
    if bundle_manifest.get("sha256") != spec.get("bundle_digest"):
        raise ValueError("sidecar bundle digest does not match launch spec")
    _select_native_extension(bundle_manifest)

    from fireworks.training.sdk import (
        DeploymentSampler,
        TITOLocalDebugConfig,
        TITOLocalDebugSink,
        TITOFailureTraceConfig,
    )
    from training.examples.harbor_rl.tito._ingress import (
        HarborTITOSidecar,
        require_harbor_request_policy,
    )
    # lazy: the launch spec must be validated before loading the renderer runtime.
    from training.renderer.tito.registry import _load_sidecar_tito_runtime

    require_harbor_request_policy()
    plugin_entry_points = bundle_manifest.get("tito_plugin_entry_points") or ()
    _register_bundled_tito_plugins(plugin_entry_points)
    renderer_name = str(spec["renderer_name"])
    tokenizer, renderer = _load_sidecar_tito_runtime(
        Path(SIDECAR_BUNDLE_ROOT) / "tokenizer", renderer_name
    )
    engine_options = build_engine_options(spec)
    sampler = DeploymentSampler(
        inference_url=str(spec["inference_base_url"]),
        model=str(spec["model"]),
        api_key=str(spec["api_key"]),
        tokenizer=tokenizer,
    )
    if store_id := spec.get("r3_store_id"):
        sampler.negotiate_routing_matrix_format("parquet_v1", store_id)
    elif any((spec.get("sampling_defaults") or {}).get(key) for key in (
        "include_routing_matrix", "top_sampling_logprobs", "sampling_mask", "sample_extra_tokens"
    )):
        raise ValueError("Replay capture requires a sampler bound to the trainer shared store")
    observer = None
    if bool(spec.get("debug_enabled")):
        observer = TITOLocalDebugSink(
            TITOLocalDebugConfig(
                root_dir=Path(SIDECAR_DEBUG_ROOT),
                run_id=spec.get("debug_run_id"),
                max_local_bytes=int(spec["debug_max_local_bytes"]),
                min_free_bytes=int(spec["debug_min_free_bytes"]),
                redact_text=bool(spec.get("debug_redact_text", False)),
                metadata={"runtime": "harbor-tito-sidecar"},
            )
        )
    sidecar = HarborTITOSidecar.from_deployment_sampler(
        sampler,
        renderer=renderer,
        observer=observer,
        failure_trace_config=TITOFailureTraceConfig(root_dir=Path(SIDECAR_FAILURE_ROOT)),
        on_chat_outcome=_record_context_outcome,
        bind_address=bind_address,
        **engine_options,
    )
    try:
        interrupted = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, interrupted.set)

        await sidecar.start(port=port)
        endpoint = await sidecar.create_trajectory_async(
            metadata=dict(spec.get("trajectory_metadata") or {}),
            trajectory_id=spec["trajectory_id"],
        )
        _atomic_write(
            endpoint_path,
            json.dumps(asdict(endpoint), sort_keys=True).encode() + b"\n",
        )
        status, reason = await _wait_for_terminal(
            terminal_path, interrupted
        )
        if status == "completed":
            artifact = await sidecar.finish_trajectory(endpoint.trajectory_id)
        elif status == "failed":
            artifact = await sidecar.fail_trajectory(
                endpoint.trajectory_id, reason or "agent_failed"
            )
        else:
            artifact = await sidecar.abandon_trajectory(
                endpoint.trajectory_id, reason or "agent_abandoned"
            )
        encoded = artifact.pack()
        _atomic_write(Path(SIDECAR_ARTIFACT_PATH), encoded)
        _atomic_write(
            Path(SIDECAR_ARTIFACT_MANIFEST_PATH),
            (
                json.dumps(
                    {
                        "schema_version": 1,
                        "trajectory_id": artifact.trajectory_id,
                        "status": artifact.status,
                        "terminal_reason": artifact.terminal_reason,
                        "sha256": hashlib.sha256(encoded).hexdigest(),
                        "bytes": len(encoded),
                        "bundle_digest": spec["bundle_digest"],
                    },
                    sort_keys=True,
                    indent=2,
                )
                + "\n"
            ).encode(),
        )
        _atomic_write(Path(SIDECAR_COMPLETE_PATH), b"complete\n")
    finally:
        try:
            await sidecar.close()
        finally:
            sampler.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serve", nargs="?")
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--endpoint", type=Path, required=True)
    parser.add_argument("--terminal", type=Path, required=True)
    args = parser.parse_args()
    if args.serve != "serve":
        parser.error("expected the 'serve' command")
    try:
        asyncio.run(serve(args.spec, endpoint_path=args.endpoint, terminal_path=args.terminal))
    except Exception:
        with suppress(OSError):
            _atomic_write(Path(SIDECAR_FAILED_PATH), b"failed\n")
        raise


if __name__ == "__main__":
    main()


__all__ = [
    "SIDECAR_ARTIFACT_MANIFEST_PATH",
    "SIDECAR_ARTIFACT_PATH",
    "SIDECAR_BUNDLE_ROOT",
    "SIDECAR_COMPLETE_PATH",
    "SIDECAR_CONTEXT_OVERFLOW_PATH",
    "SIDECAR_DEBUG_ROOT",
    "SIDECAR_FAILURE_ROOT",
    "SIDECAR_LOG_ROOT",
    "SIDECAR_STDERR_PATH",
    "SIDECAR_STDOUT_PATH",
    "SIDECAR_ROOT",
    "TITOSidecarBundle",
    "TITOSidecarLaunchSpec",
    "TITOSidecarSettings",
    "build_launch_spec",
    "build_sidecar_bundle",
    "launch_spec_json",
]
