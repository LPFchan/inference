"""Grimoire SSE frame builders and response text/usage extractors."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any

from grimoire import config
from grimoire.proxy.streaming import iter_sse_json_bytes
from grimoire.usage import usage_store as default_usage_store

_USAGE_KEY_RE = re.compile(r'"usage"\s*:\s*\{')


def _nested(obj: Any, *keys: str) -> Any:
    cur = obj
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def _extract_assistant_text(raw_bytes: bytes) -> str:
    pieces: list[str] = []

    for parsed in iter_sse_json_bytes(raw_bytes):
        for choice in parsed.get("choices", []) or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or {}
            message = choice.get("message") or {}
            content = delta.get("content") or message.get("content") or choice.get("text")
            if isinstance(content, str):
                pieces.append(content)

    if pieces:
        return "".join(pieces)

    text = raw_bytes.decode("utf-8", errors="ignore")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return ""
    choices = parsed.get("choices", []) if isinstance(parsed, dict) else []
    if not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message") or {}
    if isinstance(message.get("content"), str):
        return message["content"]
    if isinstance(first.get("text"), str):
        return first["text"]
    return ""


def _usage_from_object(data: Any) -> dict[str, int] | None:
    if not isinstance(data, dict):
        return None
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return None
    input_tokens = usage.get("prompt_tokens", usage.get("input_tokens", 0))
    output_tokens = usage.get("completion_tokens", usage.get("output_tokens", 0))
    cached_tokens = (
        usage.get("cached_tokens")
        or _nested(usage, "prompt_tokens_details", "cached_tokens")
        or _nested(usage, "input_tokens_details", "cached_tokens")
    )
    try:
        input_tokens_int = int(input_tokens or 0)
        output_tokens_int = int(output_tokens or 0)
        cached_tokens_int = int(cached_tokens) if cached_tokens is not None else None
    except (TypeError, ValueError):
        return None
    if input_tokens_int <= 0 and output_tokens_int <= 0:
        return None
    result = {"input_tokens": input_tokens_int, "output_tokens": output_tokens_int}
    if cached_tokens_int is not None and cached_tokens_int > 0:
        result["cached_tokens"] = cached_tokens_int
    return result


def _extract_usage(raw_bytes: bytes) -> dict[str, int] | None:
    """Extract token usage from JSON or final SSE chunks."""
    text = raw_bytes.decode("utf-8", errors="ignore")

    try:
        parsed = json.loads(text)
        usage = _usage_from_object(parsed)
        if usage:
            return usage
    except json.JSONDecodeError:
        pass

    found: dict[str, int] | None = None
    for parsed in iter_sse_json_bytes(raw_bytes):
        usage = _usage_from_object(parsed)
        if usage:
            found = usage
    if found:
        return found

    # Truncated large non-streaming JSON response: extract the top-level
    # `"usage": {...}` object from the captured tail/head bytes.
    decoder = json.JSONDecoder()
    for match in reversed(list(_USAGE_KEY_RE.finditer(text))):
        start = match.start()
        # Ignore escaped \"usage\" appearing inside a JSON string value.
        backslashes = 0
        idx = start - 1
        while idx >= 0 and text[idx] == "\\":
            backslashes += 1
            idx -= 1
        if backslashes % 2 == 1:
            continue
        brace_idx = match.end() - 1
        try:
            obj, _ = decoder.raw_decode(text, brace_idx)
        except json.JSONDecodeError:
            continue
        usage = _usage_from_object({"usage": obj})
        if usage:
            return usage

    return None


def _extract_error_message(raw_bytes: bytes) -> str | None:
    """Extract an SSE or JSON error message if present."""
    for parsed in iter_sse_json_bytes(raw_bytes):
        error = parsed.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str) and error["message"]:
            return error["message"]

    text = raw_bytes.decode("utf-8", errors="ignore")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    error = parsed.get("error") if isinstance(parsed, dict) else None
    if isinstance(error, dict) and isinstance(error.get("message"), str) and error["message"]:
        return error["message"]
    return None


async def record_response_stream(
    stream: AsyncIterator[bytes],
    user_hash: str,
    conversation_id: str | None,
    model_name: str,
    model_cfg: dict[str, Any],
    payload: Any,
    record_history: bool = False,
    record_usage: bool = True,
    *,
    usage_store: Any = None,
    max_usage_capture_bytes: int | None = None,
) -> AsyncIterator[bytes]:
    """Pass response chunks through while capturing head/tail bytes to record token usage."""
    del conversation_id, payload, record_history
    store = usage_store if usage_store is not None else default_usage_store
    capture_cap = (
        config.MAX_USAGE_CAPTURE_BYTES
        if max_usage_capture_bytes is None
        else max_usage_capture_bytes
    )
    usage_head = bytearray()
    usage_tail = bytearray()
    head_limit = min(capture_cap, 64 * 1024) if capture_cap > 0 else 0
    truncated = False
    try:
        async for chunk in stream:
            if capture_cap > 0:
                if len(usage_head) < head_limit:
                    usage_head.extend(chunk[: head_limit - len(usage_head)])
                usage_tail.extend(chunk)
                if len(usage_tail) > capture_cap:
                    del usage_tail[: len(usage_tail) - capture_cap]
                    truncated = True
            yield chunk
    finally:
        usage = _extract_usage(bytes(usage_tail))
        if not usage and truncated and usage_head:
            usage = _extract_usage(bytes(usage_head))
        if usage and record_usage:
            store.record(
                user_hash,
                model_name,
                usage["input_tokens"],
                usage["output_tokens"],
                cost_rates=model_cfg.get("cost"),
                cache_read_input_tokens=usage.get("cached_tokens"),
            )


def _sse_error_frames(completion_id: str, created: int, message: str) -> bytes:
    """SSE error payload plus the [DONE] terminator clients expect."""
    err = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "error": {"message": message, "type": "server_error"},
    }
    return f"data: {json.dumps(err)}\n\n".encode() + b"data: [DONE]\n\n"


def _delta_sse(completion_id: str, created: int, content: str, index: int = 0) -> dict[str, Any]:
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": "",
        "choices": [{
            "index": index,
            "delta": {"role": "assistant", "content": content},
            "finish_reason": None,
        }],
    }


def _final_sse(
    completion_id: str,
    created: int,
    prompt_tokens: int,
    completion_tokens: int,
    content: str,
    ctx_size: int,
    cached_tokens: int | None = None,
) -> dict[str, Any]:
    del content
    usage: dict[str, int] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    payload: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": "",
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": "stop",
        }],
        "usage": usage,
        "context_window": ctx_size,
    }
    if cached_tokens is not None:
        payload["usage"]["cached_tokens"] = cached_tokens
    return payload
