"""Stage and run harness commands in a Harbor task environment."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import tempfile
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpcore
import httpx
import pyqwest


_POLL_SECONDS = 5.0
_RPC_TIMEOUT_SECONDS = 20
_RPC_ATTEMPTS = 3
_RPC_TRANSPORT_ERRORS = (
    httpx.TransportError,
    httpcore.NetworkError,
    httpcore.TimeoutException,
    httpcore.ProtocolError,
    ConnectionError,
    TimeoutError,
    pyqwest.ReadError,
    pyqwest.WriteError,
    pyqwest.StreamError,
)

# One per-invocation lock deduplicates an ambiguous launch response. The worker
# stays alive after publishing its exit code so cleanup can verify PID identity
# before killing its entire process group (including leftover tool processes).
_CONTROL = r"""
import fcntl, json, os, signal, subprocess, sys, time
from pathlib import Path

mode, directory = sys.argv[1:3]
root = Path(directory)
root.mkdir(mode=0o700, exist_ok=True)

def identity(pid, live_only=False):
    try:
        fields = Path('/proc/%s/stat' % pid).read_text().rsplit(')', 1)[1].split()
        return None if live_only and fields[0] == 'Z' else fields[19]
    except FileNotFoundError:
        return None

def publish(name, value):
    temporary = root / (name + '.tmp')
    temporary.write_text(json.dumps(value))
    temporary.replace(root / name)

if mode == 'run':
    # Register before executing anything, even if the spawning RPC was killed.
    # The same lock orders this handshake against cancellation's tombstone.
    with (root / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (root / 'cancelled').exists():
            sys.exit(0)
        publish('pid', {'pid': os.getpid(), 'start': identity(os.getpid())})
    code = subprocess.call(['/bin/bash', '-c', sys.argv[3]])
    publish('exit', {'return_code': code if code >= 0 else 128 - code})
    while True:
        time.sleep(60)

with (root / 'lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if mode == 'launch':
        if (root / 'cancelled').exists():
            raise RuntimeError('harness launch was cancelled')
        if not (root / 'claimed').exists():
            publish('claimed', {'started': time.monotonic()})
            with open(os.devnull, 'rb') as stdin, open(os.devnull, 'wb') as output:
                child = subprocess.Popen(
                    [sys.executable, '-I', '-c', sys.argv[4], 'run', directory, sys.argv[3]],
                    stdin=stdin, stdout=output, stderr=output, start_new_session=True,
                )
        print('{}')
    elif mode == 'status':
        if (root / 'exit').exists():
            print((root / 'exit').read_text())
        elif not (root / 'pid').exists():
            claim = json.loads((root / 'claimed').read_text())
            if time.monotonic() - claim['started'] > 30:
                raise RuntimeError('harness worker did not register within 30 seconds')
            print('{}')
        else:
            record = json.loads((root / 'pid').read_text())
            if record['start'] is None or identity(record['pid'], live_only=True) != record['start']:
                raise RuntimeError('harness worker disappeared without an exit status')
            print('{}')
    elif mode == 'stop':
        (root / 'cancelled').touch()
        if (root / 'pid').exists():
            record = json.loads((root / 'pid').read_text())
            current = identity(record['pid'])
            if record['start'] is None or (current is not None and current != record['start']):
                raise RuntimeError('harness process identity changed; refusing to signal it')
            if current is None or current == record['start']:
                try:
                    os.killpg(record['pid'], signal.SIGKILL)
                except ProcessLookupError:
                    pass
                # Zombies are already dead; waiting for their reaper is unrelated
                # to whether an agent or tool can still mutate the workspace.
                for attempt in range(100):
                    active = False
                    for entry in Path('/proc').glob('[0-9]*/stat'):
                        try:
                            fields = entry.read_text().rsplit(')', 1)[1].split()
                        except (FileNotFoundError, ProcessLookupError):
                            continue
                        if int(fields[2]) == record['pid'] and fields[0] != 'Z':
                            active = True
                            break
                    if not active:
                        break
                    time.sleep(0.01)
                else:
                    raise RuntimeError('harness process group did not stop')
        print('{}')
    else:
        raise ValueError('unknown harness control operation')
"""


async def exec_harness(
    exec_as_agent: Callable[..., Awaitable[Any]],
    environment: Any,
    *,
    command: str,
    log_path: str,
    env: dict[str, str] | None = None,
    timeout_sec: float | None = None,
) -> Any:
    """Detach once, poll short RPCs, and stop the owned group on every exit.

    The installed agent's executor preserves its user, scoped environment and
    nonzero-exit classification. Only idempotent lifecycle RPCs are retried;
    the harness itself is never re-executed after a transport failure.
    """
    directory = f"/tmp/fireworks-harness-{uuid.uuid4().hex}"
    prefix = f"python3 -I -c {shlex.quote(_CONTROL)}"

    async def control(mode: str) -> dict[str, Any]:
        args = [mode, directory]
        if mode == "launch":
            args.extend([command, _CONTROL])
        rpc = prefix + " " + " ".join(shlex.quote(arg) for arg in args)
        for attempt in range(_RPC_ATTEMPTS):
            try:
                result = await exec_as_agent(
                    environment,
                    command=rpc,
                    env=env,
                    timeout_sec=_RPC_TIMEOUT_SECONDS,
                )
                return json.loads(result.stdout)
            except Exception as error:
                # E2B's RPC adapter preserves transport failures as the cause
                # of ConnectError; decoding and command errors are not retries.
                if not isinstance(error, _RPC_TRANSPORT_ERRORS) and not isinstance(
                    error.__cause__, _RPC_TRANSPORT_ERRORS
                ):
                    raise
                if attempt + 1 == _RPC_ATTEMPTS:
                    raise
                await asyncio.sleep(attempt + 1)
        raise AssertionError("unreachable")

    try:
        async with asyncio.timeout(timeout_sec):
            await control("launch")
            while True:
                status = await control("status")
                if "return_code" in status:
                    code = status["return_code"]
                    await control("stop")
                    if code == 0:
                        return None
                    # Failure classification uses bounded evidence; successful
                    # completion never waits for optional agent log collection.
                    return await exec_as_agent(
                        environment,
                        command=f"tail -c 8192 {shlex.quote(log_path)}; exit {int(code)}",
                        timeout_sec=_RPC_TIMEOUT_SECONDS,
                    )
                await asyncio.sleep(_POLL_SECONDS)
    except BaseException as error:
        try:
            await asyncio.shield(control("stop"))
        except Exception as cleanup_error:
            error.add_note(f"harness process cleanup failed: {cleanup_error}")
        raise


def harness_command(
    command: str,
    *,
    status_path: str,
    log_path: str,
    log_filter: str = "",
) -> str:
    """Wrap one harness CLI invocation for an in-sandbox ``exec``.

    The combined output is teed to ``log_path`` (optionally through
    ``log_filter``), the CLI exit status survives the pipe through
    ``status_path``. The controller checks TITO terminal state separately.
    """

    status = shlex.quote(status_path)
    status_dir = shlex.quote(str(Path(status_path).parent))
    log_pipe = f"| {log_filter} " if log_filter else ""
    return (
        f"mkdir -p {status_dir}; rm -f {status}; "
        f"( ( {command} ) </dev/null; printf '%s\\n' \"$?\" > {status}; ) 2>&1 "
        f"{log_pipe}| stdbuf -oL tee {shlex.quote(log_path)}; "
        f"test -s {status} || exit 127; "
        f"agent_status=$(cat {status}); "
        'exit "$agent_status"'
    )


async def quiesce_harness_process(
    environment: Any,
    *,
    process_pattern: str,
) -> None:
    """Stop an orphaned in-sandbox harness before terminalizing TITO state.

    Cancelling Harbor's host-side ``docker compose exec`` does not guarantee
    that the command inside the container exits.  If that process keeps using
    the loopback endpoint while the sidecar is being abandoned, terminal
    artifact publication can race or hang.  Each adapter supplies a narrow
    process signature for its own CLI; the bracketed signature also avoids
    matching this cleanup command's ``pgrep`` invocation.
    """

    if not process_pattern or "\n" in process_pattern:
        raise ValueError("process_pattern must be a non-empty single line")
    result = await environment.exec(
        command=(
            "if command -v pgrep >/dev/null 2>&1; then "
            f"pattern={shlex.quote(process_pattern)}; "
            'pids=$(pgrep -f -- "$pattern" || true); '
            'if test -n "$pids"; then '
            "kill -TERM $pids 2>/dev/null || true; "
            "for _attempt in {1..50}; do "
            'pgrep -f -- "$pattern" >/dev/null 2>&1 || break; '
            "sleep 0.1; "
            "done; "
            'pids=$(pgrep -f -- "$pattern" || true); '
            'test -z "$pids" || kill -KILL $pids 2>/dev/null || true; '
            "fi; "
            "fi"
        ),
        cwd="/",
    )
    if result.return_code != 0:
        detail = (result.stdout or result.stderr or "").strip()
        raise RuntimeError(f"failed to stop the sandbox harness: {detail[-4096:]}")


def _temporary_private_file(payload: str) -> Path:
    descriptor, raw_path = tempfile.mkstemp(prefix="tito-sidecar-", suffix=".json")
    path = Path(raw_path)
    try:
        path.write_text(payload, encoding="utf-8")
        path.chmod(0o600)
    finally:
        # ``mkstemp`` returns an open descriptor; Path.write_text opens its own
        # descriptor and does not close this one.
        os.close(descriptor)
    return path


async def upload_private_text(
    environment: Any,
    *,
    content: str,
    remote_path: str,
) -> None:
    """Upload generated private configuration without logging its contents."""

    local_path = _temporary_private_file(content)
    try:
        await environment.upload_file(local_path, remote_path)
        owner = getattr(environment, "default_user", None)
        if owner is not None:
            target = shlex.quote(remote_path)
            result = await environment.exec(
                f"test -f {target} && test ! -L {target} && chmod 600 -- {target} && "
                f"chown -h -- {shlex.quote(str(owner))} {target}",
                user="root",
            )
            if result.return_code:
                raise RuntimeError("Could not set the private harness configuration owner")
    finally:
        local_path.unlink(missing_ok=True)
