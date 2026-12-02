"""Forward a sandbox's loopback HTTP connections to its mounted TITO socket."""

from __future__ import annotations

import argparse
import asyncio
import os
from contextlib import suppress
from pathlib import Path


async def _copy(
    source: asyncio.StreamReader, destination: asyncio.StreamWriter
) -> None:
    while data := await source.read(64 * 1024):
        destination.write(data)
        await destination.drain()
    destination.write_eof()


async def _forward(
    socket_path: str, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    upstream_writer = None
    try:
        upstream_reader, upstream_writer = await asyncio.open_unix_connection(
            socket_path
        )
        async with asyncio.TaskGroup() as pumps:
            pumps.create_task(_copy(reader, upstream_writer))
            pumps.create_task(_copy(upstream_reader, writer))
    except* OSError:
        # The endpoints handle transport loss. The forwarder never retries.
        pass
    finally:
        for stream in (writer, upstream_writer):
            if stream is not None:
                stream.close()
                with suppress(OSError):
                    await stream.wait_closed()


async def _run(socket_path: str, port: int, ready: Path | None = None) -> None:
    if ready is not None:
        _, connection = await asyncio.open_unix_connection(socket_path)
        connection.close()
        await connection.wait_closed()
    server = await asyncio.start_server(
        lambda reader, writer: _forward(socket_path, reader, writer),
        host="127.0.0.1",
        port=port,
    )
    async with server:
        if ready is not None:
            ready.write_text(str(os.getpid()), encoding="ascii")
        await server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket")
    parser.add_argument("port", type=int)
    parser.add_argument("--ready", type=Path)
    options = parser.parse_args()
    asyncio.run(_run(options.socket, options.port, options.ready))
