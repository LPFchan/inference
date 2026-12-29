"""Llama-server proxy path — chat completions and generic v1 forwarding."""

import asyncio
import copy
import math
import json
import logging
import re

from grimoire import config
from grimoire.chat_template import apply_chat_template_kwargs
from grimoire.proxy import anthropic
from grimoire.proxy.client import get_proxy_client, send_while_connected
from grimoire.proxy.reasoning_replay import (
    ReasoningTurnRecorder,
    reasoning_replay_cache as default_reasoning_replay_cache,
)
from grimoire.proxy.sse import record_response_stream
from grimoire.proxy.streaming import (
    SSE_LINE_PREFIXES,
    SSELineBuffer,
    UpstreamStreamingResponse,
    extract_sse_data,
)
from grimoire.cache import KVCacheStore
from grimoire.plugins import plugin_manager
from grimoire.registry import registry

logger = logging.getLogger(__name__)

# llama-server slot reserved for conversation KV save/restore. The slot lock
# serialises access to it, and requests carrying a conversation id are pinned
# here so the cache is restored into the slot that actually serves them.
CONVERSATION_SLOT = 0


def _active_backend_url(active, path):
    builder = getattr(active, "backend_url", None)
    if builder is not None:
        return builder(path)
    return f"http://127.0.0.1:{active.port}/{path.lstrip('/')}"


def _remote_headers(active, request, caller):
    builder = getattr(active, "remote_headers", None)
    if builder is None:
        return {}
    return builder(request.headers if request is not None else None, caller)


def _backend_origin(active):
    """The backend's URL for the proxy's request log; empty for local models."""
    cfg = getattr(active, "cfg", None)
    return str((cfg.get("remote-url") if isinstance(cfg, dict) else None) or "")


def _slot_lock(active):
    lock = getattr(active, "_kv_slot_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        active._kv_slot_lock = lock
    return lock


def _kv_store(active):
    store = getattr(active, "kv_cache_store", None)
    if store is None:
        cfg = active.cfg
        store = KVCacheStore(
            ram_dir="/dev/shm/grimoire-slots",
            disk_dir=cfg.get("kv-cache-disk-dir", ""),
            disk_budget_gb=cfg.get("kv-cache-disk-budget-gb", 30.0),
            disk_ttl_hours=cfg.get("kv-cache-disk-ttl-hours", 24.0),
            cap=cfg.get("kv-cache-cap", 8),
            kv_k_type=cfg.get("cache-type-k", "q8_0"),
            kv_v_type=cfg.get("cache-type-v", "q8_0"),
            fa_window=cfg.get("fa-window", 2048),
        )
        active.kv_cache_store = store
    return store


def _backend_request_headers(headers):
    """Return request headers safe to forward to an unauthenticated backend."""
    clean = {}
    blocked = config.HOP_BY_HOP_HEADERS | config.SENSITIVE_PROXY_HEADERS
    for key, value in headers.items():
        if key.lower() in blocked:
            continue
        clean[key] = value
    return clean


def _backend_response_headers(headers):
    clean = {}
    for key, value in headers.items():
        if key.lower() in config.HOP_BY_HOP_HEADERS:
            continue
        clean[key] = value
    return clean


_LOGIT_BIAS_CLI_RE = re.compile(r"^(?P<token>\d+)(?P<sign>[+-])(?P<bias>inf|\d+(?:\.\d+)?)$", re.IGNORECASE)

def _json_safe_bias(value):
    value = float(value)
    if math.isinf(value):
        return 100.0 if value > 0 else -100.0
    return value

def _parse_logit_bias_entries(raw):
    if raw in (None, ""):
        return {}
    if isinstance(raw, dict):
        return {str(int(token)): _json_safe_bias(bias) for token, bias in raw.items()}
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return {}

    parsed = {}
    for item in raw:
        if isinstance(item, str):
            match = _LOGIT_BIAS_CLI_RE.match(item.strip())
            if not match:
                continue
            token = str(int(match.group("token")))
            bias_text = match.group("bias").lower()
            bias = math.inf if bias_text == "inf" else float(bias_text)
            if match.group("sign") == "-":
                bias = -bias
            parsed[token] = _json_safe_bias(bias)
            continue
        if isinstance(item, (list, tuple)) and len(item) == 2:
            token, bias = item
            parsed[str(int(token))] = _json_safe_bias(bias)
            continue
        if isinstance(item, dict):
            parsed.update(_parse_logit_bias_entries(item))
    return parsed

def _apply_model_logit_bias(payload, model_cfg):
    """Merge configured model logit bias into a request payload.

    `logit-bias` is also used for llama-server CLI flags, so it commonly uses
    strings like `262143+5` or `111038-inf`. The backend JSON API expects a
    finite JSON object, so map infinities to hard bias values and let explicit
    request bias override model defaults.
    """
    if not isinstance(payload, dict):
        return payload
    configured = _parse_logit_bias_entries(model_cfg.get("request-logit-bias", model_cfg.get("logit-bias")))
    if not configured:
        return payload
    merged = dict(configured)
    merged.update(_parse_logit_bias_entries(payload.get("logit_bias")))
    if merged:
        payload["logit_bias"] = merged
    return payload


def _normalize_response_payload(
    data, model_name, seen_tool_call_ids=None, reasoning_recorder=None
):
    """Rewrite echoed backend model ids and normalize response fields in place.

    Returns True when `data` was modified.
    - Echoed `model` is rewritten to the public gateway alias.
    - Expose TensorFold prefill counts in the prompt_progress format Chat reads.
    - vLLM 0.26+ emits reasoning in `reasoning` instead of `reasoning_content`;
      populate `reasoning_content` when absent so clients expecting either field work.
    - Some vLLM streaming tool parsers (e.g. step3p5) repeat the full `tool_calls[].id`
      on every delta chunk; strip duplicate ids after the first chunk per tool call
      so clients that concatenate delta ids do not corrupt them.
    """
    changed = False
    if "model" in data and data["model"] != model_name:
        data["model"] = model_name
        changed = True
    choices = data.get("choices")
    if choices == [] and "prompt_progress" not in data and isinstance(data.get("tensorfold"), dict):
        progress = data["tensorfold"].get("progress")
        if isinstance(progress, dict) and all(type(progress.get(k)) is int for k in ("total", "cached", "done")):
            data["prompt_progress"] = {
                "total": progress["total"],
                "cache": progress["cached"],
                "processed": progress["done"],
            }
            changed = True
    if isinstance(choices, list):
        for c_idx, choice in enumerate(choices):
            if not isinstance(choice, dict):
                continue
            choice_idx = choice.get("index", c_idx)
            for field in ("delta", "message"):
                obj = choice.get(field)
                if not isinstance(obj, dict):
                    continue
                reasoning = obj.get("reasoning")
                if isinstance(reasoning, str) and reasoning and not obj.get("reasoning_content"):
                    obj["reasoning_content"] = reasoning
                    changed = True
                if reasoning_recorder is not None:
                    rc = obj.get("reasoning_content")
                    if isinstance(rc, str) and rc:
                        reasoning_recorder.add_reasoning(choice_idx, rc)
                tool_calls = obj.get("tool_calls")
                if isinstance(tool_calls, list):
                    for t_idx, tc in enumerate(tool_calls):
                        if not isinstance(tc, dict):
                            continue
                        tc_id = tc.get("id")
                        if not isinstance(tc_id, str) or not tc_id:
                            continue
                        tc_slot = tc.get("index", t_idx)
                        if field == "delta" and seen_tool_call_ids is not None:
                            key = (choice_idx, tc_slot)
                            if seen_tool_call_ids.get(key) == tc_id:
                                del tc["id"]
                                changed = True
                                continue
                            seen_tool_call_ids[key] = tc_id
                        if reasoning_recorder is not None:
                            reasoning_recorder.add_tool_call_id(choice_idx, tc_slot, tc_id)
    return changed


def _rewrite_sse_line(line, model_name, seen_tool_call_ids=None, reasoning_recorder=None):
    body = extract_sse_data(line)
    if body is None:
        return line
    if line.endswith(b"\r\n"):
        eol = b"\r\n"
    elif line.endswith(b"\n"):
        eol = b"\n"
    else:
        eol = b""
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return line
    if isinstance(data, dict) and _normalize_response_payload(
        data, model_name, seen_tool_call_ids, reasoning_recorder
    ):
        return b"data: " + json.dumps(data).encode() + eol
    return line


def _rewrite_chunk_model(chunk, model_name, reasoning_recorder=None):
    """Normalize one response chunk (SSE event(s) or whole JSON body).

    Rewrites echoed backend model ids back to the public alias, aliases
    `reasoning` to `reasoning_content` when missing, and strips repeated
    streaming tool_call ids. Unparseable payloads pass through unchanged.
    """
    if not chunk:
        return chunk
    stripped = chunk.lstrip()
    if stripped.startswith(b"data:"):
        seen_tool_call_ids = {}
        parts = [
            _rewrite_sse_line(line, model_name, seen_tool_call_ids, reasoning_recorder)
            for line in chunk.splitlines(keepends=True)
        ]
        return b"".join(parts)
    try:
        data = json.loads(chunk)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return chunk
    if isinstance(data, dict) and _normalize_response_payload(
        data, model_name, reasoning_recorder=reasoning_recorder
    ):
        return json.dumps(data).encode()
    return chunk


async def _rewrite_stream_model(stream, model_name, reasoning_recorder=None):
    """Yield response chunks with model ids and vLLM response fields normalized."""
    buf = SSELineBuffer(keepends=True)
    is_sse = None
    seen_tool_call_ids = {}

    try:
        async for chunk in stream:
            if not chunk:
                continue
            if is_sse is True:
                lines = buf.feed(chunk)
                if lines:
                    yield b"".join(
                        _rewrite_sse_line(line, model_name, seen_tool_call_ids, reasoning_recorder)
                        for line in lines
                    )
                continue

            buf.append_raw(chunk)
            if is_sse is None:
                stripped = buf.raw_bytes().lstrip()
                if not stripped:
                    continue
                if stripped.startswith(SSE_LINE_PREFIXES):
                    is_sse = True
                    lines = buf.drain_lines()
                    if lines:
                        yield b"".join(
                            _rewrite_sse_line(
                                line, model_name, seen_tool_call_ids, reasoning_recorder
                            )
                            for line in lines
                        )
                elif any(p.startswith(stripped) for p in SSE_LINE_PREFIXES):
                    continue
                else:
                    is_sse = False

        rest = buf.flush()
        if rest:
            if is_sse:
                yield _rewrite_sse_line(rest, model_name, seen_tool_call_ids, reasoning_recorder)
            else:
                yield _rewrite_chunk_model(rest, model_name, reasoning_recorder)
    finally:
        if reasoning_recorder is not None:
            reasoning_recorder.commit()


async def _proxy_chat(
    requested_model,
    payload,
    active,
    user_hash=None,
    conversation_id=None,
    history_conversation_id=None,
    record_usage=True,
    request=None,
    resolved_model=None,
    response_model=None,
    *,
    reg=None,
    usage_store=None,
    plugins=None,
    reasoning_cache=None,
):
    """Forward a chat request, tracking inflight/KV slot/upstream in a single lifecycle.

    `ModelManager.pick_replica` sends new work to the mirrored copy with the
    fewest requests in flight. The count starts before the first await, so a
    burst of requests sees each other, and covers the wait for the conversation
    slot.
    """
    del history_conversation_id
    active_registry = reg if reg is not None else registry
    active_plugins = plugins if plugins is not None else plugin_manager
    active_reasoning_cache = (
        reasoning_cache if reasoning_cache is not None else default_reasoning_replay_cache
    )
    reasoning_scope_user = user_hash or ""

    active.inflight = getattr(active, "inflight", 0) + 1
    slot_guard = None
    try:
        active_cfg = active.cfg
        requested_name = resolved_model or active_registry.resolve(requested_model) or requested_model
        model_cfg = (
            active_cfg
            if requested_name == active.name
            else (active_registry.get(requested_name) or active_cfg)
        )

        payload = copy.deepcopy(payload)
        if payload.get("stream"):
            so = payload.get("stream_options")
            if isinstance(so, dict):
                so["include_usage"] = True
            else:
                payload["stream_options"] = {"include_usage": True}
        family_defaults = active_registry.get_family_defaults(model_cfg.get("family"))
        payload = apply_chat_template_kwargs(payload, model_cfg, family_defaults)
        payload = active_plugins.before_request(payload, requested_name, model_cfg)
        backend_model_id = await active.get_backend_model_id()
        payload["model"] = backend_model_id
        claude = anthropic.is_anthropic(active_cfg)
        if not claude:
            active_reasoning_cache.restore_messages(
                payload.get("messages"),
                user_hash=reasoning_scope_user,
                model_name=requested_name,
            )
        url = _active_backend_url(active, "v1/messages" if claude else "v1/chat/completions")
        headers = _remote_headers(active, request, user_hash)
        validated_conversation_id = conversation_id if isinstance(conversation_id, str) else None
        if validated_conversation_id:
            validated_conversation_id = "\0".join(
                (active.name, user_hash or "anonymous", validated_conversation_id)
            )

        supports_kv_slots = getattr(active, "supports_kv_slots", active.backend_type == "llama")
        store = _kv_store(active) if supports_kv_slots else None

        client = get_proxy_client()
        needs_slot_guard = validated_conversation_id is not None and supports_kv_slots
        if needs_slot_guard:
            lock = _slot_lock(active)
            await lock.acquire()
            slot_guard = lock

        payload = await active_plugins.before_backend_request(
            payload, requested_name, model_cfg, backend_model_id, client, url, headers
        )
        payload = _apply_model_logit_bias(payload, model_cfg)

        if needs_slot_guard:
            assert store is not None
            # Three-tier KV cache: VRAM -> RAM (tmpfs) -> SSD.
            # The guard is only for slot save/restore mutations; ordinary chat
            # completions carry no conversation id, skip this branch entirely,
            # and stay concurrent across llama-server's configured slots.
            #
            # Pin the request to the same slot we save and restore. Without
            # this, llama-server assigns any idle slot (`id_slot` defaults to
            # -1), so on a model running more than one slot the cache would be
            # restored into slot 0 while the request ran somewhere else.
            payload["id_slot"] = CONVERSATION_SLOT
            slot_url = _active_backend_url(active, f"slots/{CONVERSATION_SLOT}")
            prev_conv = getattr(active, "_current_conv_id", None)
            if validated_conversation_id and validated_conversation_id != prev_conv:
                # Same-model conversation switch: save old to tmpfs, restore target.
                if prev_conv:
                    await store.save_conv(client, slot_url, prev_conv)
                await store.restore_conv(client, slot_url, validated_conversation_id)
                active._current_conv_id = validated_conversation_id

        upstream = await send_while_connected(
            client,
            client.build_request(
                "POST",
                url,
                headers=headers,
                json=anthropic.to_messages(payload) if claude else payload,
            ),
            request,
        )
    except BaseException:
        if slot_guard is not None:
            slot_guard.release()
        active.inflight -= 1
        raise

    non_streaming = not payload.get("stream", True)

    async def body_iter():
        stream = upstream.aiter_raw()
        if claude and upstream.status_code == 200:
            stream = anthropic.from_messages(stream, bool(payload.get("stream")))
        stream = active_plugins.wrap_response_stream(stream, requested_name, model_cfg)
        # Echo explicit compatibility aliases (or a virtual slug like 'default').
        # Fuzzy matches still use the catalog name.
        if response_model is not None:
            response_name = response_model
        else:
            aliases = model_cfg.get("aliases") or ()
            response_name = requested_model if requested_model in aliases else requested_name
        reasoning_recorder = (
            ReasoningTurnRecorder(
                active_reasoning_cache,
                user_hash=reasoning_scope_user,
                model_name=requested_name,
            )
            if not claude and upstream.status_code == 200
            else None
        )
        stream = _rewrite_stream_model(stream, response_name, reasoning_recorder)
        if user_hash:
            stream = record_response_stream(
                stream,
                user_hash,
                None,
                requested_name,
                model_cfg,
                payload,
                record_history=False,
                record_usage=record_usage,
                usage_store=usage_store,
            )
        if non_streaming:
            body_parts = []
            async for chunk in stream:
                body_parts.append(chunk)
            body = b"".join(body_parts)
            try:
                data = json.loads(body)
                if "choices" in data:
                    data["context_window"] = model_cfg.get("ctx-size", config.DEFAULT_CTX_SIZE)
                body = json.dumps(data).encode()
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass
            yield body
        else:
            async for chunk in stream:
                yield chunk

    async def _cleanup():
        try:
            await upstream.aclose()
        finally:
            try:
                if slot_guard is not None:
                    slot_guard.release()
            finally:
                active.inflight -= 1

    resp_headers = {"x-request-id": requested_model, config.INTERNAL_BACKEND_HEADER: _backend_origin(active)}
    content_type = upstream.headers.get("content-type")
    if content_type:
        resp_headers["content-type"] = content_type

    return UpstreamStreamingResponse(
        body_iter(),
        on_close=_cleanup,
        status_code=upstream.status_code,
        headers=resp_headers,
    )
