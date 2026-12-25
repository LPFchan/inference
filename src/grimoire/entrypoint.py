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
from fastapi.responses import JSONResponse, StreamingResponse

from grimoire import config
from grimoire.chat_template import apply_chat_template_kwargs
from grimoire.auth import account_hash, identity_hash, is_admin, may_use, require_api, require_admin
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
    HOP_BY_HOP_HEADERS,
    SENSITIVE_PROXY_HEADERS,
    PR_SET_PDEATHSIG,
    MODEL_STATUS_UNLOADED,
    MODEL_STATUS_LOADING,
    MODEL_STATUS_LOADED,
    MODEL_STATUS_FAILED,
    DEFAULT_GENERATION_PARAMS,
)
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
    DEFAULT_MODEL_SLUG,
    is_default_slug,
)
from grimoire.model_manager import (
    build_cmd,
    ActiveModel,
    LoadRefused,
    ModelManager,
    detect_gpu_count,
)
from grimoire.proxy.llama import (
    _backend_origin,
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
from grimoire.routes.stats import router as stats_router
from grimoire.routes.models import router as models_router
from grimoire.routes.registry import router as registry_router
from grimoire.routes.plugins import router as plugins_router
from grimoire.routes.presets import router as presets_router
from grimoire.proxy.sse import (
    _extract_assistant_text,
    _usage_from_object,
    _extract_usage,
    _sse_error_frames,
    _delta_sse,
    _final_sse,
)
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

    try:
        yield
    finally:
        await manager.shutdown(keep_remote=getattr(_app.state, "restarting", False))
        await close_proxy_client()


app = FastAPI(title="Grimoire Gateway", version="0.1.0", lifespan=lifespan)
app.include_router(stats_router)
app.include_router(models_router)
app.include_router(registry_router)
app.include_router(plugins_router)
app.include_router(presets_router)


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


def _kv_conversation_id(request, fallback_conversation_id=None):
    """Return the KV-cache prefix-routing ID for a chat completion request."""
    cache_id = request.headers.get("x-grimoire-kv-conversation-id")
    if isinstance(cache_id, str) and cache_id:
        return cache_id
    return fallback_conversation_id


async def _record_response_stream(
    stream,
    user_hash,
    conversation_id,
    model_name,
    model_cfg,
    payload,
    record_history=False,
    record_usage=True,
):
    del conversation_id, payload, record_history
    usage_head = bytearray()
    usage_tail = bytearray()
    head_limit = min(MAX_USAGE_CAPTURE_BYTES, 64 * 1024) if MAX_USAGE_CAPTURE_BYTES > 0 else 0
    truncated = False
    try:
        async for chunk in stream:
            if MAX_USAGE_CAPTURE_BYTES > 0:
                if len(usage_head) < head_limit:
                    usage_head.extend(chunk[: head_limit - len(usage_head)])
                usage_tail.extend(chunk)
                if len(usage_tail) > MAX_USAGE_CAPTURE_BYTES:
                    del usage_tail[:len(usage_tail) - MAX_USAGE_CAPTURE_BYTES]
                    truncated = True
            yield chunk
    finally:
        usage = _extract_usage(bytes(usage_tail))
        if not usage and truncated and usage_head:
            usage = _extract_usage(bytes(usage_head))
        if usage and record_usage:
            usage_store.record(
                user_hash,
                model_name,
                usage["input_tokens"],
                usage["output_tokens"],
                cost_rates=model_cfg.get("cost"),
                cache_read_input_tokens=usage.get("cached_tokens"),
            )


# A request never reached the backend: safe to send again elsewhere.
_UNREACHABLE = (httpx.ConnectError, httpx.ConnectTimeout, TimeoutError)
# After a model proves unreachable, its fallback serves directly for this long,
# so each request does not wait out another failed connection or startup.
FALLBACK_HOLD_SECONDS = 60
_fallback_until: dict[str, float] = {}


def fallback_hold_active(model_name):
    """True while requests for *model_name* are served directly by its fallback."""
    return time.monotonic() < _fallback_until.get(model_name, 0)


async def _with_fallback(model_name, request, attempt, replica=None, *, evict=None):
    """Run ``attempt(active)`` on the model, or on its ``fallback`` backend when it cannot be reached.

    ``replica`` names the mirrored copy chosen to serve the request (see
    ``ModelManager.pick_replica``); the fallback still belongs to ``model_name``.
    """
    cfg = registry.get(model_name) or {}
    if not may_use(request, cfg):
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' was not found in the registry.")
    fallback = cfg.get("fallback")
    should_evict = is_admin(request) if evict is None else bool(evict)
    if not fallback or not fallback_hold_active(model_name):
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


async def _run_default_route(attempt_for_target, *, include_loading=False):
    """Resolve 'default' to an online loaded completion model and run ``attempt_for_target(target)``.

    If no completion model is marked online, or if a selected backend is
    unreachable before a response starts (e.g. an external remote service was
    swapped), refresh remote statuses once and try the next online loaded
    completion model. Never cold-loads, evicts, or restarts loading models.
    """
    tried: set[str] = set()
    refreshed = False

    while True:
        target = manager.resolve_default_model(exclude=tried, include_loading=include_loading)
        if not target and not refreshed:
            refreshed = True
            await manager.refresh_remote_statuses()
            target = manager.resolve_default_model(exclude=tried, include_loading=include_loading)
        if not target:
            raise HTTPException(
                status_code=503,
                detail="No online completion model available for 'default'.",
            )
        tried.add(target)
        try:
            return target, await attempt_for_target(target)
        except _UNREACHABLE as exc:
            logger.warning(
                "Default target %s is unreachable (%s); re-checking online models",
                target,
                repr(exc),
            )
            if not refreshed:
                refreshed = True
                await manager.refresh_remote_statuses()
            continue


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
    use_default = not model_name and is_default_slug(requested_model)
    if not model_name and not use_default:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{requested_model}' was not found in the registry."
        )

    is_cache_warm = request.headers.get("x-grimoire-cache-warm") == "1"
    if not use_default and is_cache_warm and (registry.get(model_name) or {}).get("backend") == BACKEND_VLLM_REMOTE:
        return JSONResponse(status_code=200, content={"status": "skipped", "reason": "remote_backend"})

    try:
        fallback_conversation_id = _history_conversation_id(request, payload)
        conversation_id = _kv_conversation_id(request, fallback_conversation_id)
        if use_default:
            async def _attempt_default(target):
                if is_cache_warm and (registry.get(target) or {}).get("backend") == BACKEND_VLLM_REMOTE:
                    return JSONResponse(status_code=200, content={"status": "skipped", "reason": "remote_backend"})
                replica = manager.pick_replica(target, conversation_id, user_hash)
                return await _with_fallback(
                    target,
                    request,
                    lambda active: _proxy_chat(
                        requested_model,
                        payload,
                        active,
                        user_hash=user_hash,
                        conversation_id=conversation_id,
                        record_usage=not is_cache_warm,
                        request=request,
                        resolved_model=target,
                        response_model=DEFAULT_MODEL_SLUG,
                    ),
                    replica=replica,
                    evict=False,
                )

            resolved_target, response = await _run_default_route(_attempt_default)
            response.headers["x-grimoire-resolved-model"] = resolved_target
            return response

        replica = manager.pick_replica(model_name, conversation_id, user_hash)
        return await _with_fallback(model_name, request, lambda active: _proxy_chat(
            requested_model,
            payload,
            active,
            user_hash=user_hash,
            conversation_id=conversation_id,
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
    use_default = not model_name and is_default_slug(requested_model)
    if not model_name and not use_default:
        active_names = manager.list_active()
        if len(active_names) == 1:
            model_name = active_names[0]
    if not model_name and not use_default:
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

    async def attempt(active, target_name):
        nonlocal served
        # In flight on this copy until the response ends (see _proxy_chat).
        active.inflight = getattr(active, "inflight", 0) + 1
        served = active
        try:
            client = get_proxy_client()
            headers = _backend_request_headers(request.headers)
            headers.update(active.remote_headers(request.headers, caller_hash))

            forwarded = copy.deepcopy(payload)
            requested_cfg = registry.get(target_name) or active.cfg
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

    resolved_default = None
    try:
        if use_default:
            async def _attempt_default(target):
                replica = manager.pick_replica(target, caller_key=caller_hash)
                return await _with_fallback(
                    target,
                    request,
                    lambda active: attempt(active, target),
                    replica=replica,
                    evict=False,
                )

            resolved_default, upstream = await _run_default_route(_attempt_default)
        else:
            replica = manager.pick_replica(model_name, caller_key=caller_hash)
            upstream = await _with_fallback(
                model_name,
                request,
                lambda active: attempt(active, model_name),
                replica=replica,
            )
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
    response_headers[config.INTERNAL_BACKEND_HEADER] = _backend_origin(served)
    if resolved_default:
        response_headers["x-grimoire-resolved-model"] = resolved_default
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
    use_default = not model_name and is_default_slug(requested_model)
    if not model_name and not use_default:
        active_names = manager.list_active()
        if len(active_names) == 1:
            model_name = active_names[0]
    if not model_name and not use_default:
        raise HTTPException(status_code=404, detail="No target model resolved for proxy request")

    served = None

    async def attempt(active, target_name):
        nonlocal served
        served = active
        client = get_proxy_client()
        headers = _backend_request_headers(request.headers)
        headers.update(active.remote_headers(request.headers, user_hash))

        if isinstance(payload, dict):
            forwarded = copy.deepcopy(payload)
            if isinstance(forwarded.get("messages"), list):
                requested_cfg = registry.get(target_name) or active.cfg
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

    resolved_default = None
    try:
        if use_default:
            async def _attempt_default(target):
                return await _with_fallback(
                    target,
                    request,
                    lambda active: attempt(active, target),
                    evict=False,
                )

            resolved_default, upstream = await _run_default_route(_attempt_default)
        else:
            upstream = await _with_fallback(
                model_name,
                request,
                lambda active: attempt(active, model_name),
            )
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
    response_headers[config.INTERNAL_BACKEND_HEADER] = _backend_origin(served)
    if resolved_default:
        response_headers["x-grimoire-resolved-model"] = resolved_default
    return StreamingResponse(body_iter(), status_code=upstream.status_code, headers=response_headers)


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
