#!/usr/bin/env python3
"""Grimoire entrypoint - handles model selection, gateway startup, and lifecycle."""

import argparse
import asyncio
import copy
import ctypes
import ipaddress
from collections import OrderedDict
from contextlib import asynccontextmanager
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.parse
import uuid
from datetime import datetime, timezone
from pathlib import Path

import anyio
import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from grimoire import config
from grimoire.chat_template import apply_chat_template_kwargs
from grimoire.auth import account_hash, is_admin, require_api, require_admin
from grimoire.config import (
    LLAMA_SERVER_BIN,
    DEFAULT_CTX_SIZE,
    DEFAULT_N_GPU_LAYERS,
    DEFAULT_PREDICT,
    DEFAULT_STARTUP_TIMEOUT,
    MAX_HISTORY_CAPTURE_BYTES,
    MAX_USAGE_CAPTURE_BYTES,
    QWEN_PROMPT_BLOCK_CACHE_SIZE,
    LEGACY_STATS_PATH,
    WEBUI_DIR,
    HOP_BY_HOP_HEADERS,
    SENSITIVE_PROXY_HEADERS,
    PR_SET_PDEATHSIG,
    MODEL_STATUS_UNLOADED,
    MODEL_STATUS_LOADING,
    MODEL_STATUS_LOADED,
    MODEL_STATUS_FAILED,
    DASHBOARD_WINDOWS_S,
    DASHBOARD_BINS,
    DEFAULT_GENERATION_PARAMS,
)
from grimoire.history import history_store, identity_hash
from grimoire.ingest import download_model_file, model_filename_from_url
from grimoire.plugins import plugin_manager
from grimoire.presets import presets
from grimoire.registry import (
    MODELS_DIR,
    registry,
    resolve_path,
    _looks_like_local_path,
    BACKEND_LLAMA,
    BACKEND_VLLM_REMOTE,
)
from grimoire.model_manager import (
    build_cmd,
    ActiveModel,
    LoadRefused,
    ModelManager,
    detect_gpu_count,
)
from grimoire.proxy.llama import (
    _proxy_chat,
    _backend_request_headers,
    _backend_response_headers,
)
from grimoire.proxy.client import (
    init_proxy_client,
    close_proxy_client,
    get_proxy_client,
    send_while_connected,
)
from grimoire.routes.history import router as history_router, title_backfill_loop
from grimoire.routes.dashboard import router as dashboard_router
from grimoire.routes.models import router as models_router
from grimoire.routes.registry import router as registry_router
from grimoire.routes.plugins import router as plugins_router
from grimoire.routes.settings import router as settings_router
from grimoire.routes.presets import router as presets_router
from grimoire.routes.downloads import router as downloads_router
from grimoire.routes.web_bundle import router as web_bundle_router
from grimoire.routes.web_fetch import router as web_fetch_router
from grimoire.routes.attachments import router as attachments_router
from grimoire.routes.chat_runs import router as chat_runs_router
from grimoire.routes.memory import router as memory_router
from grimoire.chat_runs import chat_run_manager
from grimoire.attachments import attachment_gc_loop
from grimoire.optmem import optmem_nap_coordinator, optmem_nap_loop
from grimoire.proxy.sse import (
    _extract_assistant_text,
    _usage_from_object,
    _extract_usage,
    _extract_tokens_per_sec,
    _extract_chunk_tokens_per_sec,
    _sse_error_frames,
    _delta_sse,
    _final_sse,
)
from grimoire.telemetry import telemetry_sampler, telemetry_store
from grimoire.usage import usage_store

logger = logging.getLogger(__name__)


def _active_backend_url(active, path):
    builder = getattr(active, "backend_url", None)
    if builder is not None:
        return builder(path)
    return f"http://127.0.0.1:{active.port}/{path.lstrip('/')}"

# Keep a single module identity under `python -m grimoire.entrypoint` so
# extracted modules importing `grimoire.entrypoint` reuse the live gateway
# state instead of creating a second module instance.
sys.modules.setdefault("grimoire.entrypoint", sys.modules[__name__])


def parse_args():
    parser = argparse.ArgumentParser(description="Grimoire multi-GPU inference server")
    parser.add_argument("--model", help="Model name to start (from registry)")
    parser.add_argument("--port", type=int, default=9001, help="Gateway port (default: 9001)")
    parser.add_argument("--host", default="0.0.0.0", help="Gateway host (default: 0.0.0.0)")
    return parser.parse_args()



def _cost_by_model():
    data = registry.snapshot()
    return {
        name: cfg.get("cost", {})
        for name, cfg in data.get("models", {}).items()
        if isinstance(cfg, dict)
    }


manager = ModelManager(gpu_count=detect_gpu_count())
logger.info(f"Grimoire starting with {manager.gpu_count} GPU(s)")


@asynccontextmanager
async def lifespan(_app):
    init_proxy_client()
    imported = usage_store.import_legacy_token_stats(
        LEGACY_STATS_PATH,
        identity_hash(config.API_KEY or "anonymous"),
        cost_by_model=_cost_by_model(),
    )
    if imported:
        logger.info(f"Imported legacy token stats from {LEGACY_STATS_PATH}")

    initial_model = getattr(_app.state, "initial_model", None)
    preset_name = presets.get_active_name()

    if preset_name:
        logger.info(f"Restoring preset '{preset_name}' on boot")
        try:
            result = await presets.activate(preset_name, manager, registry)
            logger.info(f"Preset restored: started={result['started']}, "
                        f"failed={result['failed']}, stopped={result['stopped']}")
        except Exception as exc:
            logger.error(f"Failed to restore preset '{preset_name}': {exc}")
            logger.warning("Falling back to always-on boot")
            saved_fixed = presets.get_pre_preset_fixed()
            if saved_fixed is not None:
                registry.swap_fixed(saved_fixed)
            manager.preset_lock = None
            manager.mirror = False
            presets._set_active(None)
            presets._set_pre_preset_fixed(None)
            if initial_model:
                await manager.start_model(initial_model)
            for name, cfg in registry.snapshot().get("models", {}).items():
                if isinstance(cfg, dict) and cfg.get("always-on") and isinstance(cfg.get("cpu-only"), bool):
                    if name != initial_model:
                        try:
                            await manager.start_model(name)
                        except Exception as exc2:
                            logger.error("Failed to start always-on model %s: %s", name, exc2)
    else:
        if initial_model:
            await manager.start_model(initial_model)

        for name, cfg in registry.snapshot().get("models", {}).items():
            if isinstance(cfg, dict) and cfg.get("always-on") and isinstance(cfg.get("cpu-only"), bool):
                if name != initial_model:
                    try:
                        await manager.start_model(name)
                    except Exception as exc:
                        logger.error("Failed to start always-on model %s: %s", name, exc)

    try:
        refreshed = await manager.refresh_remote_statuses()
        if refreshed:
            logger.info("Probed remote backends on boot: %s", refreshed)
    except Exception as exc:
        logger.warning("Remote status probe on boot failed: %s", exc)

    sampler_task = asyncio.create_task(telemetry_sampler())
    title_backfill_task = asyncio.create_task(title_backfill_loop())
    optmem_nap_task = asyncio.create_task(optmem_nap_loop())
    attachment_gc_task = asyncio.create_task(attachment_gc_loop())
    try:
        yield
    finally:
        for bg_task in (attachment_gc_task, optmem_nap_task, title_backfill_task, sampler_task):
            bg_task.cancel()
            try:
                await bg_task
            except (asyncio.CancelledError, Exception):
                pass
        await optmem_nap_coordinator.shutdown()
        await chat_run_manager.shutdown()
        await manager.shutdown(keep_remote=getattr(_app.state, "restarting", False))
        await close_proxy_client()


app = FastAPI(title="Grimoire Gateway", version="0.1.0", lifespan=lifespan)
app.include_router(history_router)
app.include_router(dashboard_router)
app.include_router(models_router)
app.include_router(registry_router)
app.include_router(plugins_router)
app.include_router(settings_router)
app.include_router(presets_router)
app.include_router(downloads_router)
app.include_router(web_bundle_router)
app.include_router(web_fetch_router)
app.include_router(attachments_router)
app.include_router(chat_runs_router)
app.include_router(memory_router)


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "active_models": manager.list_active()
    }


def _history_conversation_id(request, payload):
    if request.headers.get("x-grimoire-conversation-id"):
        return request.headers["x-grimoire-conversation-id"]
    if isinstance(payload.get("conversation_id"), str):
        return payload["conversation_id"]
    metadata = payload.get("metadata")
    if isinstance(metadata, dict) and isinstance(metadata.get("conversation_id"), str):
        return metadata["conversation_id"]
    return None


def _kv_conversation_id(request, history_conversation_id=None):
    """Return the cache-routing ID without opting the web UI into legacy history recording."""
    cache_id = request.headers.get("x-grimoire-kv-conversation-id")
    if isinstance(cache_id, str) and cache_id:
        return cache_id
    return history_conversation_id


def _validated_history_conversation_id(user_hash, conversation_id):
    if not conversation_id:
        return None
    if not history_store.conversation_exists(user_hash, conversation_id):
        return None
    return conversation_id


async def _record_response_stream(
    stream,
    user_hash,
    conversation_id,
    model_name,
    model_cfg,
    payload,
    gpu_index=None,
    record_history=True,
    record_usage=True,
):
    captured = bytearray()
    usage_tail = bytearray()
    try:
        messages = payload.get("messages") if isinstance(payload, dict) else None
        if record_history and conversation_id and isinstance(messages, list):
            message = next((m for m in reversed(messages) if isinstance(m, dict)), None)
            if message and message.get("role") != "assistant":
                try:
                    history_store.append_message(
                        user_hash,
                        conversation_id,
                        message.get("role", "user"),
                        message.get("content"),
                        model=model_name,
                    )
                except KeyError:
                    conversation_id = None

        async for chunk in stream:
            if MAX_USAGE_CAPTURE_BYTES > 0:
                usage_tail.extend(chunk)
                if len(usage_tail) > MAX_USAGE_CAPTURE_BYTES:
                    del usage_tail[:len(usage_tail) - MAX_USAGE_CAPTURE_BYTES]
            if len(captured) < MAX_HISTORY_CAPTURE_BYTES:
                remaining = MAX_HISTORY_CAPTURE_BYTES - len(captured)
                captured.extend(chunk[:remaining])
            yield chunk
    finally:
        raw = bytes(captured)
        usage = _extract_usage(raw)
        if not usage:
            usage = _extract_usage(bytes(usage_tail))
        if usage and record_usage:
            usage_store.record(
                user_hash,
                model_name,
                usage["input_tokens"],
                usage["output_tokens"],
                cost_rates=model_cfg.get("cost"),
                cache_read_input_tokens=usage.get("cached_tokens"),
            )

        if gpu_index is not None:
            tps = _extract_tokens_per_sec(raw)
            if tps is None:
                tps = _extract_tokens_per_sec(bytes(usage_tail))
            if tps is not None and tps > 0:
                telemetry_store.record(time.time(), [(gpu_index, "gpu_tokens_per_sec", tps)])

        assistant_text = _extract_assistant_text(raw)
        if record_history and assistant_text and conversation_id:
            try:
                history_store.append_message(user_hash, conversation_id, "assistant", assistant_text, model=model_name)
            except KeyError:
                pass


# A request never reached the backend: safe to send again elsewhere.
_UNREACHABLE = (httpx.ConnectError, httpx.ConnectTimeout, TimeoutError)
# After a model proves unreachable, its fallback serves directly for this long,
# so each request does not wait out another failed connection or startup.
FALLBACK_HOLD_SECONDS = 60
_fallback_until: dict[str, float] = {}


async def _with_fallback(model_name, request, attempt, replica=None, *, evict=None):
    """Run ``attempt(active)`` on the model, or on its ``fallback`` backend when it cannot be reached.

    ``replica`` names the mirrored copy chosen to serve the request (see
    ``ModelManager.pick_replica``); the fallback still belongs to ``model_name``.
    """
    cfg = registry.get(model_name) or {}
    fallback = cfg.get("fallback")
    should_evict = is_admin(request) if evict is None else bool(evict)
    if not fallback or time.monotonic() >= _fallback_until.get(model_name, 0):
        try:
            return await attempt(await manager.start_replica(model_name, replica, evict=should_evict))
        except _UNREACHABLE as e:
            if not fallback:
                raise
            logger.warning("%s is unreachable (%s); using its fallback backend", model_name, repr(e))
            _fallback_until[model_name] = time.monotonic() + FALLBACK_HOLD_SECONDS
    # The fallback is an API that is always up, so there is nothing to load or
    # track: overlay its fields on the entry and send.
    backend = {key: value for key, value in cfg.items() if key != "fallback"}
    backend.update(fallback)
    return await attempt(ActiveModel(model_name, backend, port=None, gpu=None))


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """Route chat completions to the correct active model."""
    _, user_hash = require_api(request)
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Invalid JSON"})

    requested_model = payload.get("model")
    model_name = registry.resolve(requested_model)
    if not model_name:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{requested_model}' was not found in the registry."
        )

    is_cache_warm = request.headers.get("x-grimoire-cache-warm") == "1"
    if is_cache_warm and (registry.get(model_name) or {}).get("backend") == BACKEND_VLLM_REMOTE:
        return JSONResponse(status_code=200, content={"status": "skipped", "reason": "remote_backend"})

    try:
        history_conversation_id = _history_conversation_id(request, payload)
        history_conversation_id = _validated_history_conversation_id(
            user_hash, history_conversation_id
        )
        conversation_id = _kv_conversation_id(request, history_conversation_id)
        replica = manager.pick_replica(model_name, conversation_id, user_hash)
        return await _with_fallback(model_name, request, lambda active: _proxy_chat(
            requested_model,
            payload,
            active,
            user_hash=user_hash,
            conversation_id=conversation_id,
            history_conversation_id=history_conversation_id,
            record_usage=not is_cache_warm,
            request=request,
        ), replica=replica)
    except HTTPException:
        raise
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to forward request: {e}")
        raise HTTPException(status_code=502, detail="Model server unavailable")



@app.post("/v1/responses")
async def chat_responses(request: Request):
    """Route Responses API calls directly to llama-server (no gateway auth)."""
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Invalid JSON"})

    requested_model = payload.get("model") if isinstance(payload, dict) else None
    model_name = registry.resolve(requested_model) if requested_model else None
    if not model_name:
        active_names = manager.list_active()
        if len(active_names) == 1:
            model_name = active_names[0]
    if not model_name:
        raise HTTPException(status_code=404, detail="No target model resolved for responses request")

    # Strip non-function tools before forwarding to llama-server
    # (llama.cpp Responses API converter only handles "function" type tools)
    if isinstance(payload, dict) and isinstance(payload.get("tools"), list):
        payload["tools"] = [t for t in payload["tools"] if isinstance(t, dict) and t.get("type") == "function"]
        if not payload["tools"]:
            payload.pop("tools", None)
            payload.pop("tool_choice", None)

    # Remove max_output_tokens cap so model has enough tokens for thinking + response
    # (the model's own --predict limit handles the safety cap)
    if isinstance(payload, dict):
        payload.pop("max_output_tokens", None)
        payload.pop("max_tokens", None)

    # The public proxy authenticated this request; key the session by its caller.
    caller = request.headers.get(config.INTERNAL_AUTH_SUB_HEADER)
    caller_hash = account_hash(caller) if caller else None
    served = None

    async def attempt(active):
        nonlocal served
        # In flight on this copy until the response ends (see _proxy_chat).
        active.inflight = getattr(active, "inflight", 0) + 1
        served = active
        try:
            client = get_proxy_client()
            headers = _backend_request_headers(request.headers)
            headers.update(active.remote_headers(request.headers, caller_hash))

            forwarded = copy.deepcopy(payload)
            requested_cfg = registry.get(model_name) or active.cfg
            forwarded = apply_chat_template_kwargs(
                forwarded,
                requested_cfg,
                registry.get_family_defaults(requested_cfg.get("family")),
            )
            forwarded["model"] = await active.get_backend_model_id()
            req = client.build_request(
                "POST",
                _active_backend_url(active, "v1/responses"),
                headers=headers,
                params=request.query_params,
                json=forwarded,
            )
            return await send_while_connected(client, req, request)
        except BaseException:
            active.inflight -= 1
            served = None
            raise

    try:
        replica = manager.pick_replica(model_name, caller_key=caller_hash)
        upstream = await _with_fallback(model_name, request, attempt, replica=replica)
    except HTTPException:
        raise
    except LoadRefused as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to proxy /v1/responses: {e}")
        raise HTTPException(status_code=502, detail="Model server unavailable")

    async def body_iter():
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            served.inflight -= 1
            with anyio.CancelScope(shield=True):
                await upstream.aclose()

    response_headers = _backend_response_headers(upstream.headers)
    return StreamingResponse(body_iter(), status_code=upstream.status_code, headers=response_headers)

@app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy_v1(request: Request, path: str):
    """Proxy other OpenAI-compatible routes to the requested or active backend."""
    _, user_hash = require_api(request)
    payload = None
    body = await request.body()
    if body and request.headers.get("content-type", "").split(";")[0] == "application/json":
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            payload = None

    requested_model = payload.get("model") if isinstance(payload, dict) else None
    model_name = registry.resolve(requested_model) if requested_model else None
    if not model_name:
        active_names = manager.list_active()
        if len(active_names) == 1:
            model_name = active_names[0]
    if not model_name:
        raise HTTPException(status_code=404, detail="No target model resolved for proxy request")

    async def attempt(active):
        client = get_proxy_client()
        headers = _backend_request_headers(request.headers)
        headers.update(active.remote_headers(request.headers, user_hash))

        if isinstance(payload, dict):
            forwarded = copy.deepcopy(payload)
            if isinstance(forwarded.get("messages"), list):
                requested_cfg = registry.get(model_name) or active.cfg
                forwarded = apply_chat_template_kwargs(
                    forwarded,
                    requested_cfg,
                    registry.get_family_defaults(requested_cfg.get("family")),
                )
            forwarded["model"] = await active.get_backend_model_id()
            req = client.build_request(
                request.method,
                _active_backend_url(active, f"v1/{path}"),
                headers=headers,
                params=request.query_params,
                json=forwarded,
            )
        else:
            req = client.build_request(
                request.method,
                _active_backend_url(active, f"v1/{path}"),
                headers=headers,
                params=request.query_params,
                content=body,
            )
        return await send_while_connected(client, req, request)

    try:
        upstream = await _with_fallback(model_name, request, attempt)
    except HTTPException:
        raise
    except LoadRefused as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to proxy /v1/{path}: {e}")
        raise HTTPException(status_code=502, detail="Model server unavailable")

    async def body_iter():
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            with anyio.CancelScope(shield=True):
                await upstream.aclose()

    response_headers = _backend_response_headers(upstream.headers)
    return StreamingResponse(body_iter(), status_code=upstream.status_code, headers=response_headers)


class _WebUIStaticFiles(StaticFiles):
    """Serve the built SPA with revalidated HTML and immutable hashed assets."""

    def file_response(self, full_path, stat_result, scope, status_code=200):
        response = super().file_response(full_path, stat_result, scope, status_code=status_code)
        if response.status_code in (200, 304) and self.directory is not None:
            try:
                rel = Path(full_path).resolve().relative_to(Path(self.directory).resolve()).as_posix()
            except ValueError:
                rel = ""
            if rel.endswith(".html"):
                response.headers["Cache-Control"] = "no-cache"
            elif rel.startswith(("assets/", "_app/immutable/")):
                response.headers["Cache-Control"] = "private, max-age=31536000, immutable"
        return response


def _mount_webui():
    """Mount the built llama.cpp webui as the root chat surface, if available."""
    if not os.path.isdir(WEBUI_DIR):
        logger.warning(
            "GRIMOIRE_WEBUI_DIR=%s does not exist; chat UI will return 404. "
            "Build the webui in your image or set GRIMOIRE_WEBUI_DIR to its build output.",
            WEBUI_DIR,
        )
        return

    app.mount("/", _WebUIStaticFiles(directory=WEBUI_DIR, html=True), name="webui")
    logger.info("Serving llama.cpp webui from %s", WEBUI_DIR)


_MCP_TOKEN_CACHE: dict[tuple[str, str], tuple[str, float]] = {}
_MCP_TOKEN_REFRESH_MARGIN_S = 60.0


def _canonical_mcp_resource(parsed) -> str:
    host = (parsed.hostname or "").lower().rstrip(".")
    port = parsed.port
    default_port = 443 if parsed.scheme == "https" else 80
    netloc = f"{host}:{port}" if port and port != default_port else host
    path = (parsed.path or "").rstrip("/") or "/"
    return f"{parsed.scheme}://{netloc}{path}"


async def _mint_first_party_mcp_token(
    user_hash: str,
    mcp_session: str,
    resource: str,
    *,
    force_refresh: bool = False,
) -> str | None:
    """Exchange a browser lp_auth session for a short-lived resource-bound MCP Bearer token."""
    cache_key = (user_hash, resource)
    now = time.monotonic()
    if not force_refresh:
        cached = _MCP_TOKEN_CACHE.get(cache_key)
        if cached and cached[1] - _MCP_TOKEN_REFRESH_MARGIN_S > now:
            return cached[0]

    try:
        resp = await get_proxy_client().post(
            f"{config.AUTH_ORIGIN}/api/chat/web-mcp-token",
            headers={
                "Cookie": f"{config.AUTH_COOKIE_NAME}={mcp_session}",
                "Origin": config.AUTH_ORIGIN,
            },
            json={"resource": resource},
            timeout=config.AUTH_TIMEOUT_S,
        )
    except httpx.HTTPError as exc:
        logger.warning("Failed to mint MCP token for %s: %s", resource, exc)
        return None

    if resp.status_code != 200:
        logger.info("MCP token mint for %s returned HTTP %s", resource, resp.status_code)
        _MCP_TOKEN_CACHE.pop(cache_key, None)
        return None

    try:
        data = resp.json()
        token = data.get("access_token")
        expires_in = float(data.get("expires_in", 300))
    except (ValueError, TypeError, AttributeError):
        return None
    if not isinstance(token, str) or not token:
        return None

    _MCP_TOKEN_CACHE[cache_key] = (token, now + max(expires_in, 0.0))
    return token


@app.api_route("/cors-proxy", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def cors_proxy(request: Request):
    """CORS proxy for MCP server connections — enables browser-to-MCP via the gateway."""
    _, user_hash = require_api(request)
    target_url = request.query_params.get("url")
    if not target_url:
        return JSONResponse(status_code=400, content={"error": "Missing 'url' query parameter"})

    parsed = urllib.parse.urlparse(target_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise HTTPException(status_code=400, detail="MCP proxy target must be an HTTP(S) URL")
    if parsed.username is not None or parsed.password is not None:
        raise HTTPException(status_code=400, detail="MCP proxy target must not contain credentials")
    try:
        target_port = parsed.port
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="MCP proxy target has an invalid port") from exc
    try:
        addresses = await asyncio.to_thread(
            socket.getaddrinfo,
            parsed.hostname,
            target_port,
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise HTTPException(status_code=400, detail="MCP proxy target hostname could not be resolved") from exc
    if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
        raise HTTPException(
            status_code=403,
            detail="MCP proxy target resolves to a private or non-routable address",
        )
    # Connect to the already-validated address so attacker-controlled DNS
    # cannot rebind the hostname to an internal service between validation and
    # connection. Preserve Host and TLS SNI for the original public hostname.
    selected_address = addresses[0][4][0]
    pinned_host = f"[{selected_address}]" if ":" in selected_address else selected_address
    pinned_netloc = f"{pinned_host}:{target_port}" if target_port is not None else pinned_host
    pinned_url = urllib.parse.urlunparse(parsed._replace(netloc=pinned_netloc))

    if request.method == "OPTIONS":
        origin = request.headers.get("origin", "*")
        return Response(
            status_code=204,
            headers={
                "Access-Control-Allow-Origin": origin,
                "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, PATCH, OPTIONS, HEAD",
                "Access-Control-Allow-Headers": "Content-Type, Accept, Authorization, x-proxy-header-*",
                "Access-Control-Max-Age": "86400",
            },
        )

    body = await request.body()
    headers = {}
    for key, value in request.headers.items():
        low = key.lower()
        if low.startswith("x-proxy-header-"):
            original_key = key[len("x-proxy-header-"):]
            if original_key.lower() in {
                "host", "content-length", "cookie", "x-forwarded-for", "accept-encoding",
                config.INTERNAL_AUTH_SUB_HEADER, config.INTERNAL_AUTH_ROLE_HEADER,
                config.INTERNAL_MCP_SESSION_HEADER,
                "x-grimoire-expected-sub",
            }:
                continue
            headers[original_key] = value
            continue
        if low in SENSITIVE_PROXY_HEADERS or low in {
            "host", "content-length", "x-forwarded-for", "accept-encoding",
            "x-grimoire-expected-sub",
        }:
            continue
        headers[key] = value
    mcp_session = request.headers.get(config.INTERNAL_MCP_SESSION_HEADER, "")
    has_explicit_auth = any(k.lower() in {"authorization", "x-api-key"} for k in headers)
    minted_resource: str | None = None
    if mcp_session and not has_explicit_auth and config.is_first_party_mcp_target(parsed):
        minted_resource = _canonical_mcp_resource(parsed)
        mcp_token = await _mint_first_party_mcp_token(user_hash, mcp_session, minted_resource)
        if mcp_token:
            headers["Authorization"] = f"Bearer {mcp_token}"
            for drop_key in [k for k in headers if k.lower() in {"origin", "referer"}]:
                del headers[drop_key]
    headers.setdefault("Accept", "application/json, text/event-stream")
    headers["Host"] = parsed.netloc

    async with httpx.AsyncClient(timeout=300, follow_redirects=False, trust_env=False) as client:
        try:
            upstream = await client.request(
                method=request.method,
                url=pinned_url,
                headers=headers,
                content=body or None,
                extensions={"sni_hostname": parsed.hostname},
            )
            if upstream.status_code == 401 and minted_resource and mcp_session:
                refreshed = await _mint_first_party_mcp_token(
                    user_hash, mcp_session, minted_resource, force_refresh=True
                )
                if refreshed:
                    headers["Authorization"] = f"Bearer {refreshed}"
                    upstream = await client.request(
                        method=request.method,
                        url=pinned_url,
                        headers=headers,
                        content=body or None,
                        extensions={"sni_hostname": parsed.hostname},
                    )
        except httpx.RequestError as e:
            return JSONResponse(status_code=502, content={"error": f"Proxy error: {e}"})

    if 300 <= upstream.status_code < 400:
        return JSONResponse(
            status_code=502,
            content={"error": "MCP proxy targets must not redirect browser requests"},
        )

    allowed_response_headers = {
        "cache-control",
        "mcp-session-id",
        "retry-after",
        "vary",
        "www-authenticate",
    }
    resp_headers = {}
    for key, value in upstream.headers.items():
        low = key.lower()
        if low in allowed_response_headers:
            resp_headers[key] = value
    content_type = upstream.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type in {"application/json", "text/event-stream"} or content_type.endswith("+json"):
        resp_headers["Content-Type"] = upstream.headers["content-type"]
    else:
        resp_headers["Content-Type"] = "text/plain; charset=utf-8"
    resp_headers["Content-Security-Policy"] = "sandbox; default-src 'none'"
    resp_headers["X-Content-Type-Options"] = "nosniff"
    resp_headers["Access-Control-Allow-Origin"] = request.headers.get("origin", "*")
    resp_headers["Access-Control-Expose-Headers"] = "Mcp-Session-Id, Retry-After, WWW-Authenticate"

    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        headers=resp_headers,
    )


def _exit_soon():
    """Let the response go out, then exit for the container's restart policy."""
    asyncio.get_running_loop().call_later(0.5, os.kill, os.getpid(), signal.SIGTERM)


@app.post("/restart")
async def restart(request: Request):
    """Restart the gateway, keeping models on other machines loaded.

    A plain stop (docker restart, systemctl) is a shutdown and unloads them.
    """
    require_admin(request)
    app.state.restarting = True
    _exit_soon()
    return {"status": "restarting"}


@app.post("/internal/ensure-loaded")
async def ensure_loaded(request: Request):
    """Internal: proxy workers call this to load a cold model on demand.

    Localhost-only (manager binds 127.0.0.1); the public-facing proxy enforces auth.
    """
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON")
    model = payload.get("model") if isinstance(payload, dict) else None
    if not model:
        raise HTTPException(status_code=400, detail="model required")
    try:
        await manager.start_model(model, evict=payload.get("evict") is not False)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"status": "ok", "model": model}


_mount_webui()


def main():
    args = parse_args()
    app.state.initial_model = args.model

    manager_host = "127.0.0.1"
    manager_port = int(os.environ.get("GRIMOIRE_MANAGER_PORT", "9000"))
    proxy_workers = int(os.environ.get("GRIMOIRE_PROXY_WORKERS", "4"))

    # Control plane (this process): owns ModelManager + admin routes, on an
    # internal port. Data plane: N stateless proxy workers own the public port and
    # forward to the manager. This is what lets request throughput scale past a
    # single Python process (see RSH-20260622-001).
    proxy_env = {**os.environ, "GRIMOIRE_MANAGER_URL": f"http://{manager_host}:{manager_port}"}
    proxy = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "grimoire.proxy_app:app",
         "--host", args.host, "--port", str(args.port),
         "--workers", str(proxy_workers), "--log-level", "warning"],
        env=proxy_env,
    )
    logger.info(
        "Started %d proxy workers on %s:%d; manager on %s:%d",
        proxy_workers, args.host, args.port, manager_host, manager_port,
    )
    try:
        # Without a limit, shutdown (and so /restart) waits forever on any
        # open stream, such as a browser's MCP connection through /cors-proxy.
        uvicorn.run(
            app, host=manager_host, port=manager_port, log_level="info",
            timeout_graceful_shutdown=10,
        )
    finally:
        proxy.terminate()
        try:
            proxy.wait(timeout=10)
        except Exception:
            proxy.kill()


if __name__ == "__main__":
    main()
