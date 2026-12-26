"""Shared SSE framing, keepalive, usage recording, and upstream streaming lifecycle."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Iterator, Mapping
from typing import Any

import anyio
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask
from starlette.types import Receive, Scope, Send

SSE_LINE_PREFIXES: tuple[bytes, ...] = (b"data:", b":", b"event:", b"id:", b"retry:")
SSE_KEEPALIVE_SECONDS: float = 15.0
ANTHROPIC_PING: bytes = b'event: ping\ndata: {"type": "ping"}\n\n'
SSE_COMMENT_PING: bytes = b": ping\n\n"

OnClose = Callable[[], Awaitable[None] | None]


class SSELineBuffer:
    """Incremental byte-line buffer for streaming SSE responses."""

    def __init__(self, *, keepends: bool = False) -> None:
        self._buf = bytearray()
        self._keepends = keepends

    def append_raw(self, chunk: bytes) -> None:
        if chunk:
            self._buf.extend(chunk)

    def drain_lines(self) -> list[bytes]:
        lines: list[bytes] = []
        while True:
            nl = self._buf.find(b"\n")
            if nl == -1:
                break
            line = bytes(self._buf[: nl + 1]) if self._keepends else bytes(self._buf[:nl])
            del self._buf[: nl + 1]
            lines.append(line)
        return lines

    def feed(self, chunk: bytes) -> list[bytes]:
        if not chunk:
            return []
        self._buf.extend(chunk)
        return self.drain_lines()

    def flush(self) -> bytes | None:
        if not self._buf:
            return None
        rest = bytes(self._buf)
        self._buf.clear()
        return rest

    def raw_bytes(self) -> bytes:
        return bytes(self._buf)

    def clear(self) -> None:
        self._buf.clear()

    def __bool__(self) -> bool:
        return bool(self._buf)


def extract_sse_data(line: bytes, *, skip_done: bool = True) -> bytes | None:
    """Extract the stripped payload bytes from a ``data:`` SSE line, or ``None``."""
    stripped = line.lstrip()
    if not stripped.startswith(b"data:"):
        return None
    data = stripped[5:].strip()
    if not data or (skip_done and data == b"[DONE]"):
        return None
    return data


def iter_sse_json_bytes(raw_bytes: bytes) -> Iterator[dict[str, Any]]:
    """Yield parsed JSON dict payloads from ``data:`` lines in a buffered SSE body."""
    for line in raw_bytes.splitlines():
        data = extract_sse_data(line)
        if data is None:
            continue
        try:
            parsed = json.loads(data)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(parsed, dict):
            yield parsed


async def iter_sse_json_stream(stream: AsyncIterator[bytes]) -> AsyncIterator[dict[str, Any]]:
    """Yield parsed JSON dicts from ``data:`` lines in an async byte stream."""
    buf = SSELineBuffer(keepends=False)
    async for chunk in stream:
        for line in buf.feed(chunk):
            data = extract_sse_data(line)
            if data is not None:
                yield json.loads(data)
    rest = buf.flush()
    if rest is not None:
        data = extract_sse_data(rest)
        if data is not None:
            yield json.loads(data)


async def with_sse_keepalive(
    chunks: AsyncIterable[bytes],
    ping: bytes,
    interval: float = SSE_KEEPALIVE_SECONDS,
) -> AsyncIterator[bytes]:
    """Yield ``chunks``, inserting ``ping`` whenever the stream is silent for ``interval``.

    Pings go out only between events, so they never split an upstream event.
    """
    it = chunks.__aiter__()
    pending: asyncio.Task[bytes] | None = None
    tail = b"\n\n"  # last bytes sent; an event may end across two chunks
    try:
        while True:
            if pending is None:
                pending = asyncio.ensure_future(it.__anext__())
            done, _ = await asyncio.wait({pending}, timeout=interval)
            if not done:
                if tail.endswith((b"\n\n", b"\r\n\r\n")):
                    yield ping
                continue
            task, pending = pending, None
            try:
                chunk = task.result()
            except StopAsyncIteration:
                return
            tail = (tail + chunk)[-4:]
            yield chunk
    finally:
        if pending is not None:
            pending.cancel()
            # Shield awaiting the cancelled reader: when Starlette cancels
            # StreamingResponse on client disconnect, an unshielded await
            # exits immediately before httpcore finishes closing the upstream
            # socket, leaving the manager and backend request running.
            with anyio.CancelScope(shield=True):
                with contextlib.suppress(BaseException):
                    await pending


class _ClosingStream:
    """Async iterable with deterministic, idempotent, cancel-shielded cleanup.

    - ``await stream.aclose()`` runs cleanup even if iteration never started.
    - ``__aiter__()`` returns a native async generator so both normal ``async for``
      completion and abandoned-generator finalization invoke ``aclose()``.
    """

    def __init__(self, source: AsyncIterable[bytes], on_close: OnClose | None = None) -> None:
        self._source = source
        self._on_close = on_close
        self._closed = False

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        with anyio.CancelScope(shield=True):
            try:
                source_aclose = getattr(self._source, "aclose", None)
                if callable(source_aclose):
                    res = source_aclose()
                    if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                        await res
            finally:
                if self._on_close is not None:
                    res = self._on_close()
                    if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                        await res

    async def _iterate(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._source:
                yield chunk
        finally:
            await self.aclose()

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self._iterate()


class UpstreamStreamingResponse(StreamingResponse):
    """StreamingResponse that deterministically closes its upstream lifecycle on exit."""

    def __init__(
        self,
        content: AsyncIterable[bytes],
        *,
        on_close: OnClose | None = None,
        status_code: int = 200,
        headers: Mapping[str, str] | None = None,
        media_type: str | None = None,
        background: BackgroundTask | None = None,
    ) -> None:
        self._closing_stream = _ClosingStream(content, on_close=on_close)
        super().__init__(
            self._closing_stream,
            status_code=status_code,
            headers=headers,
            media_type=media_type,
            background=background,
        )

    async def aclose(self) -> None:
        await self._closing_stream.aclose()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.aclose()
