"""Model management route handlers (/v1/models, /models, /switch, /stop, /props, /ingest)."""

from __future__ import annotations

import asyncio
import logging
import math
import os
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from grimoire.auth import is_admin, may_use, require_api, require_admin
from grimoire.config import (
    DEFAULT_CTX_SIZE,
    DEFAULT_GENERATION_PARAMS,
    MODEL_STATUS_LOADED,
    MODEL_STATUS_UNLOADED,
)
from grimoire.deps import (
    FallbackTrackerDep,
    ManagerDep,
    RegistryDep,
)
from grimoire.ingest import download_model_file, model_filename_from_url
from grimoire.registry import (
    DEFAULT_MODEL_SLUG,
    MODELS_DIR,
    is_completion_model,
    is_default_slug,
    registry as default_registry,
)


router = APIRouter()
logger = logging.getLogger(__name__)


def _backend_url(active: Any, path: str) -> str:
    builder = getattr(active, "backend_url", None)
    if builder is not None:
        return builder(path)
    return f"http://127.0.0.1:{active.port}/{path.lstrip('/')}"


def _synthetic_props(model_name: str | None = None, reg: Any = None) -> dict[str, Any]:
    active_registry = reg if reg is not None else default_registry
    cfg = active_registry.get(model_name) if model_name else None
    capabilities = (cfg or {}).get("capabilities", []) or []
    has_vision = "multimodal" in capabilities or "vision" in capabilities
    return {
        "default_generation_settings": {
            "id": 0,
            "id_task": -1,
            "n_ctx": (cfg or {}).get("ctx-size", DEFAULT_CTX_SIZE),
            "speculative": False,
            "is_processing": False,
            "params": dict(DEFAULT_GENERATION_PARAMS),
            "prompt": "",
            "next_token": {
                "has_next_token": False,
                "has_new_line": False,
                "n_remain": 0,
                "n_decoded": 0,
                "stopping_word": "",
            },
        },
        "total_slots": (cfg or {}).get("parallel", 1),
        "model_path": (cfg or {}).get("file", ""),
        "role": "router",
        "modalities": {"vision": bool(has_vision), "audio": False},
        "chat_template": "",
        "bos_token": "",
        "eos_token": "",
        "build_info": "grimoire",
    }


def _model_payload_name(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return None
    name = payload.get("model")
    return name if isinstance(name, str) and name else None


def _alpha_payload_value(payload: Any, body: bytes) -> float | None:
    if isinstance(payload, bool):
        return None
    if isinstance(payload, (int, float)):
        return float(payload)
    if isinstance(payload, dict):
        value = payload.get("alpha", payload.get("scale"))
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                return None
    if isinstance(payload, str):
        try:
            return float(payload)
        except ValueError:
            return None
    if body:
        try:
            return float(body.decode("utf-8").strip())
        except (UnicodeDecodeError, ValueError):
            return None
    return None


async def _active_alpha_target(request: Request, manager: Any, reg: Any) -> tuple[str, Any]:
    requested = request.query_params.get("model")
    if requested:
        resolved = reg.resolve(requested)
        if not resolved:
            raise HTTPException(status_code=404, detail=f"Model '{requested}' was not found in the registry")
        active = manager.get_active(resolved)
        if not active:
            raise HTTPException(status_code=404, detail=f"Model '{resolved}' is not active")
        return resolved, active

    active_names = manager.list_active()
    if len(active_names) != 1:
        raise HTTPException(
            status_code=409,
            detail=f"Expected exactly one active model or ?model=..., found {len(active_names)}",
        )
    model_name = active_names[0]
    active = manager.get_active(model_name)
    if not active:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' is not active")
    return model_name, active


async def _backend_lora_adapters(active: Any) -> list[dict[str, Any]]:
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(_backend_url(active, "lora-adapters"))
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Backend rejected /lora-adapters GET: {resp.text}")
    try:
        data = resp.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="Backend returned invalid /lora-adapters JSON") from exc
    return data if isinstance(data, list) else []


def _default_model_v1_entry(manager: Any, reg: Any, legacy_chat_app: bool) -> dict[str, Any]:
    """Build the virtual 'default' /v1/models entry reflecting the active hardware model."""
    resolve_default = getattr(manager, "resolve_default_model", None)
    resolved = resolve_default(include_loading=True) if callable(resolve_default) else None

    meta_source = resolved
    if meta_source is None:
        get_default = getattr(reg, "get_default_target", None)
        preferred = get_default() if callable(get_default) else None
        if preferred:
            preferred = reg.resolve(preferred) or preferred
            if is_completion_model(reg.get(preferred)):
                meta_source = preferred

    base = reg.model_metadata(meta_source) if meta_source else None
    cfg = (reg.get(meta_source) or {}) if meta_source else {}
    if base is None:
        base = {
            "id": DEFAULT_MODEL_SLUG,
            "object": "model",
            "created": 0,
            "owned_by": "grimoire",
            "context": DEFAULT_CTX_SIZE,
            "output": None,
            "family": None,
            "capabilities": ["completion"],
            "input_modalities": ["text"],
            "reasoning": {"supported": False, "supported_efforts": []},
            "cost": {"input": 0, "output": 0},
            "backend": "router",
            "api_only": True,
            "pinned_gpu": None,
            "gpu_ids": None,
        }

    item = dict(base)
    item["id"] = DEFAULT_MODEL_SLUG
    item["api_only"] = True
    item["pinned_gpu"] = None
    item["gpu_ids"] = None
    item["resolved_model"] = resolved
    if resolved is not None:
        active = manager.get_active(resolved) is not None
        status = manager.get_status(resolved)
        if status == MODEL_STATUS_UNLOADED and cfg.get("fallback"):
            status = MODEL_STATUS_LOADED
    else:
        active = False
        status = MODEL_STATUS_UNLOADED
    if legacy_chat_app:
        active = False
        status = MODEL_STATUS_UNLOADED
    item["active"] = active
    item["status"] = {"value": status}
    item["in_cache"] = True
    item["path"] = cfg.get("file") or cfg.get("target") or ""
    item["context_window"] = cfg.get("ctx-size", DEFAULT_CTX_SIZE)
    return item


@router.get("/v1/models")
async def get_v1_models(
    request: Request,
    manager: ManagerDep,
    reg: RegistryDep,
    fallback_tracker: FallbackTrackerDep,
    refresh_remote: bool = False,
):
    """Return all registry models in OpenAI-compatible + llama.cpp router shape."""
    del refresh_remote
    require_api(request)
    # Chat pickers group by live remote availability, so probe the backends
    # instead of trusting cached status.
    await manager.refresh_remote_statuses()
    data = [item for item in reg.list_metadata() if may_use(request, reg.get(item["id"]))]
    headers = getattr(request, "headers", None) or {}
    legacy_chat_app = str(headers.get("user-agent") or "").startswith("LostPlusChat/0.1")
    for item in data:
        name = item["id"]
        cfg = reg.get(name) or {}
        primary_status = manager.get_status(name)
        # A model with a fallback is api-only for non-admin callers while
        # requests fall back to it: its own backend is unloaded, or routing is
        # inside the fallback hold. Admin callers keep seeing it in Chat
        # pickers so the operator can still use the fallback subscription when
        # local Sparks are down; static api-only still hides it for everyone.
        is_api_only = bool(cfg.get("api-only", False)) or (
            not is_admin(request)
            and bool(cfg.get("fallback"))
            and (primary_status == MODEL_STATUS_UNLOADED or fallback_tracker.is_active(name))
        )
        item["api_only"] = is_api_only
        item["active"] = manager.get_active(name) is not None
        status = primary_status
        # A fallback is always up, so the model answers even while its own
        # backend is down and nothing is loaded for it.
        if status == MODEL_STATUS_UNLOADED and cfg.get("fallback"):
            status = MODEL_STATUS_LOADED
        # Legacy native Chat.app binaries (<= v2.4.0) derive picker visibility
        # solely from status.value/active and drop unknown JSON fields like
        # api_only. Keep the entry for metadata lookups while marking it
        # unloaded so api-only models stay hidden without a native rebuild.
        if legacy_chat_app and is_api_only:
            item["active"] = False
            status = MODEL_STATUS_UNLOADED
        item["status"] = {"value": status}
        item["in_cache"] = True
        # llama backends carry `file`.
        item["path"] = cfg.get("file") or cfg.get("target") or ""
        item["context_window"] = cfg.get("ctx-size", DEFAULT_CTX_SIZE)
    if not any(item.get("id") == DEFAULT_MODEL_SLUG for item in data):
        data.append(_default_model_v1_entry(manager, reg, legacy_chat_app))
    return {"object": "list", "data": data}


@router.get("/models")
async def get_models(
    request: Request,
    manager: ManagerDep,
    reg: RegistryDep,
):
    """Return registry and active model info."""
    require_api(request)
    return {
        "models": reg.list_all(),
        "metadata": reg.list_metadata(),
        "fixed": reg.list_fixed(),
        # chat-server picks background models from this list for every account.
        "active": [name for name in manager.list_active() if not (reg.get(name) or {}).get("accounts")],
        "gpu_count": manager.gpu_count,
    }


@router.get("/status")
async def status(
    request: Request,
    manager: ManagerDep,
    reg: RegistryDep,
):
    """Return system status."""
    require_api(request)
    active_info: dict[str, Any] = {}
    for name in manager.list_active():
        active = manager.get_active(name)
        if not active:
            continue
        active_info[name] = {
            "port": active.port,
            "started": active.started.isoformat(),
            "running": active.is_running(),
            **manager.override_metadata(name),
            "mirror_gpu": manager.mirror_gpu(name),
        }
    resolve_default = getattr(manager, "resolve_default_model", None)
    get_default = getattr(reg, "get_default_target", None)
    return {
        "models": reg.list_all(),
        "fixed": reg.list_fixed(),
        "active": active_info,
        "default": {
            "preferred": get_default() if callable(get_default) else None,
            "resolved": resolve_default(include_loading=True) if callable(resolve_default) else None,
        },
        "gpu_count": manager.gpu_count,
        "mirror": manager.mirror,
        "runtime_overrides": {
            name: manager.override_metadata(name)
            for name in manager.runtime_override_names()
        },
    }


def _runtime_control_response(model_name: str, operation: str, manager: Any) -> dict[str, Any]:
    metadata = manager.override_metadata(model_name)
    return {
        "status": operation,
        "operation": operation,
        "model": model_name,
        "active": manager.get_active(model_name) is not None,
        **metadata,
    }


async def _runtime_control_call(
    model_name: str,
    operation: str,
    call: Any,
    manager: Any,
    reg: Any,
) -> dict[str, Any]:
    try:
        await call(manager)
        resolved = reg.resolve(model_name) or model_name
        return _runtime_control_response(resolved, operation, manager)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/models/{model_name}/clone")
async def clone_model_endpoint(
    model_name: str,
    request: Request,
    manager: ManagerDep,
    reg: RegistryDep,
):
    require_admin(request)
    try:
        data = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON") from exc
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="Body must be a JSON object")
    gpu_ids = data.get("gpu_ids")
    if (
        not isinstance(gpu_ids, list)
        or len(gpu_ids) < 2
        or any(isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0 for gpu in gpu_ids)
        or len(set(gpu_ids)) != len(gpu_ids)
    ):
        raise HTTPException(status_code=400, detail="gpu_ids must contain at least two unique non-negative integers")
    tensor_split = data.get("tensor_split")
    if tensor_split is not None:
        if not isinstance(tensor_split, list) or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) for value in tensor_split
        ):
            raise HTTPException(status_code=400, detail="tensor_split must be an array of numbers")
    return await _runtime_control_call(
        model_name,
        "cloned",
        lambda mgr: mgr.clone_model(model_name, gpu_ids, tensor_split),
        manager,
        reg,
    )


@router.post("/models/{model_name}/declone")
async def declone_model_endpoint(
    model_name: str,
    request: Request,
    manager: ManagerDep,
    reg: RegistryDep,
):
    require_admin(request)
    return await _runtime_control_call(
        model_name,
        "decloned",
        lambda mgr: mgr.declone_model(model_name),
        manager,
        reg,
    )


@router.post("/models/{model_name}/pin")
async def pin_model_endpoint(
    model_name: str,
    request: Request,
    manager: ManagerDep,
    reg: RegistryDep,
):
    require_admin(request)
    try:
        data = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON") from exc
    if not isinstance(data, dict) or "gpu" not in data:
        raise HTTPException(status_code=400, detail="Body must contain gpu")
    return await _runtime_control_call(
        model_name,
        "pinned",
        lambda mgr: mgr.pin_model(model_name, data["gpu"]),
        manager,
        reg,
    )


@router.post("/models/{model_name}/unpin")
async def unpin_model_endpoint(
    model_name: str,
    request: Request,
    manager: ManagerDep,
    reg: RegistryDep,
):
    require_admin(request)
    return await _runtime_control_call(
        model_name,
        "unpinned",
        lambda mgr: mgr.unpin_model(model_name),
        manager,
        reg,
    )


@router.post("/switch/{model_name}")
async def switch_model(
    model_name: str,
    request: Request,
    manager: ManagerDep,
):
    """Start a model with GPU allocation."""
    require_admin(request)
    try:
        active = await manager.start_model(model_name)
        return {
            "status": "started",
            "model": model_name,
            "gpu": active.gpu,
            "gpus": getattr(active, "gpus", [] if active.gpu is None else [active.gpu]),
            "port": active.port,
        }
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to start {model_name}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/stop/{model_name}")
async def stop_model_endpoint(
    model_name: str,
    request: Request,
    manager: ManagerDep,
):
    """Stop an active model."""
    require_admin(request)
    if not manager.get_active(model_name):
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' is not active")
    try:
        await manager.stop_model(model_name)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"status": "stopped", "model": model_name}


@router.post("/models/load")
async def models_load(
    request: Request,
    manager: ManagerDep,
):
    """Router-mode alias of /switch/{name}, called by stock llama.cpp webui."""
    require_admin(request)
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON")
    name = _model_payload_name(payload)
    if not name:
        raise HTTPException(status_code=400, detail="Missing 'model' in body")
    return await switch_model(name, request, manager=manager)


@router.post("/models/unload")
async def models_unload(
    request: Request,
    manager: ManagerDep,
):
    """Router-mode alias of /stop/{name}, called by stock llama.cpp webui."""
    require_admin(request)
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON")
    name = _model_payload_name(payload)
    if not name:
        raise HTTPException(status_code=400, detail="Missing 'model' in body")
    return await stop_model_endpoint(name, request, manager=manager)


@router.get("/alpha")
async def get_alpha(
    request: Request,
    manager: ManagerDep,
    reg: RegistryDep,
):
    """Return runtime LoRA adapter scales for the active backend."""
    require_api(request)
    model_name, active = await _active_alpha_target(request, manager, reg)
    return {
        "model": model_name,
        "port": active.port,
        "adapters": await _backend_lora_adapters(active),
    }


@router.post("/alpha")
async def set_alpha(
    request: Request,
    manager: ManagerDep,
    reg: RegistryDep,
):
    """Set runtime LoRA alpha for the active backend without rebaking GGUFs."""
    require_admin(request)
    body = await request.body()
    try:
        payload = await request.json()
    except Exception:
        payload = None
    alpha = _alpha_payload_value(payload, body)
    if alpha is None or not math.isfinite(alpha) or alpha < 0:
        raise HTTPException(status_code=400, detail="Body must be a non-negative finite alpha float")

    adapter_id_raw = request.query_params.get("id")
    if adapter_id_raw is None and isinstance(payload, dict):
        body_id = payload.get("id", payload.get("adapter_id"))
        if body_id is not None:
            adapter_id_raw = str(body_id)
    if adapter_id_raw is None:
        adapter_id_raw = "0"
    try:
        adapter_id = int(adapter_id_raw)
    except ValueError:
        raise HTTPException(status_code=400, detail="'id' must be an integer")
    if adapter_id < 0:
        raise HTTPException(status_code=400, detail="'id' must be non-negative")

    model_name, active = await _active_alpha_target(request, manager, reg)
    before = await _backend_lora_adapters(active)
    # The backend replaces its entire adapter-scale list on every call, so a
    # single-entry payload silently zeroes every other adapter's scale. Preserve
    # the current scale for every adapter not targeted by this request.
    scales_by_id = {
        int(entry["id"]): entry.get("scale", 1.0)
        for entry in before
        if isinstance(entry, dict) and "id" in entry
    }
    scales_by_id[adapter_id] = alpha
    updated_payload = [
        {"id": entry_id, "scale": scale} for entry_id, scale in sorted(scales_by_id.items())
    ]
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(
            _backend_url(active, "lora-adapters"),
            json=updated_payload,
        )
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Backend rejected alpha update: {resp.text}")
    after = await _backend_lora_adapters(active)
    return {
        "status": "updated",
        "model": model_name,
        "port": active.port,
        "adapter_id": adapter_id,
        "alpha": alpha,
        "before": before,
        "adapters": after,
    }


@router.post("/ingest")
async def ingest_model(
    request: Request,
    reg: RegistryDep,
):
    """Download and register a new model."""
    require_admin(request)
    try:
        data = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Invalid JSON"})

    model_alias = data.get("alias")
    model_url = data.get("url")
    ctx_size = data.get("ctx-size", DEFAULT_CTX_SIZE)

    if not model_alias or not model_url:
        raise HTTPException(status_code=400, detail="Missing 'alias' or 'url'")

    try:
        model_filename = model_filename_from_url(model_url)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    model_dir = os.path.join(MODELS_DIR, "gguf")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, model_filename)

    if os.path.exists(model_path):
        raise HTTPException(status_code=409, detail=f"Model file already exists at {model_path}")

    try:
        logger.info(f"Downloading model from {model_url} to {model_path}")
        await asyncio.to_thread(download_model_file, model_url, model_path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to download model: {str(e)}")

    try:
        reg.add(model_alias, {
            "file": f"gguf/{model_filename}",
            "mmproj": None,
            "ctx-size": ctx_size,
        })
        logger.info(f"Added model {model_alias} to registry")
        return {"status": "added", "model": model_alias}
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))


@router.get("/props")
async def props(
    request: Request,
    manager: ManagerDep,
    reg: RegistryDep,
    fallback_tracker: FallbackTrackerDep,
):
    """Router-mode /props for the stock llama.cpp webui.

    Without ?model=<id> returns server-wide router props.
    With ?model=<id>&autoload=false returns synthetic per-model props from registry.
    With ?model=<id> (autoload not false) starts the model and proxies its real /props.
    """
    require_api(request)
    model_name = request.query_params.get("model")
    autoload = request.query_params.get("autoload", "true").lower() not in {"false", "0", "no", "off"}

    if not model_name:
        return _synthetic_props(reg=reg)

    resolved = reg.resolve(model_name)
    is_default = not resolved and is_default_slug(model_name)
    if is_default:
        resolved = manager.resolve_default_model(include_loading=not autoload)
        if not resolved and autoload:
            await manager.refresh_remote_statuses()
            resolved = manager.resolve_default_model(include_loading=False)
        if not resolved:
            if not autoload:
                preferred = reg.get_default_target()
                return _synthetic_props(reg.resolve(preferred) if preferred else None, reg=reg)
            raise HTTPException(
                status_code=503,
                detail="No online completion model available for 'default'",
            )
    if not resolved:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not in registry")

    active = manager.get_active(resolved)
    if not autoload and (not active or getattr(active, "status", None) != MODEL_STATUS_LOADED):
        return _synthetic_props(resolved, reg=reg)

    resolved_cfg = reg.get(resolved) or {}
    if resolved_cfg.get("fallback") and fallback_tracker.is_active(resolved):
        return _synthetic_props(resolved, reg=reg)

    try:
        active = await manager.start_model(resolved, evict=False if is_default else is_admin(request))
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        if resolved_cfg.get("fallback"):
            logger.info(f"Falling back to synthetic /props for {resolved}: {e}")
            return _synthetic_props(resolved, reg=reg)
        logger.error(f"Failed to start {resolved} for /props: {e}")
        raise HTTPException(status_code=502, detail="Model server unavailable")

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(_backend_url(active, "props"))
        if resp.status_code == 200:
            data = resp.json()
            data["role"] = "router"
            return data
    except Exception as e:
        logger.info(f"Falling back to synthetic /props for {resolved}: {e}")
    return _synthetic_props(resolved, reg=reg)
