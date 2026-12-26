"""Registry management route handlers (/registry, GGUF files, background ingest)."""

import asyncio
import logging
import os
import time as _time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from grimoire.auth import require_api, require_admin
from grimoire.deps import ManagerDep, RegistryDep
from grimoire.ingest import parse_hf_url, download_model_file_with_progress, _DownloadCancelled, MAX_BYTES as INGEST_MAX_BYTES
from grimoire.registry import (
    DEFAULT_MODEL_SLUG,
    MODELS_DIR,
    is_default_slug,
    registry,
)
from grimoire.schemas import validate_model_config

_REFERENCE_FIELDS = ("file", "mmproj", "mtp-head", "spec-draft-model", "draft", "drafter")
_MAX_GGUF_UPLOAD_BYTES = int(os.environ.get("GRIMOIRE_MAX_GGUF_UPLOAD_BYTES", 40 * 1024**3))

router = APIRouter()
logger = logging.getLogger(__name__)


def _containment_check(filename: str) -> str:
    real_models = os.path.realpath(MODELS_DIR)
    resolved = os.path.realpath(os.path.join(MODELS_DIR, filename))
    if os.path.commonpath([real_models, resolved]) != real_models:
        raise HTTPException(status_code=400, detail="Path escapes models directory")
    return resolved


def _file_referenced_by(filename: str, reg=None) -> list[str]:
    active_registry = reg if reg is not None else registry
    models = active_registry.snapshot().get("models", {})
    refs = []
    for name, cfg in models.items():
        for field in _REFERENCE_FIELDS:
            val = (cfg or {}).get(field)
            if val and str(val) == filename:
                refs.append(name)
                break
    return refs


def _scan_gguf_files(reg=None) -> list[dict]:
    active_registry = reg if reg is not None else registry
    gguf_dir = os.path.join(MODELS_DIR, "gguf")
    if not os.path.isdir(gguf_dir):
        return []
    models = active_registry.snapshot().get("models", {})
    used_map: dict[str, list[str]] = {}
    for name, cfg in models.items():
        for field in _REFERENCE_FIELDS:
            val = (cfg or {}).get(field)
            if val and isinstance(val, str):
                used_map.setdefault(val, []).append(name)
    files = []
    for entry in sorted(os.listdir(gguf_dir)):
        if not entry.lower().endswith(".gguf"):
            continue
        rel_path = f"gguf/{entry}"
        full_path = os.path.join(gguf_dir, entry)
        try:
            size = os.path.getsize(full_path)
        except OSError:
            size = 0
        used_by = used_map.get(rel_path)
        files.append({"filename": rel_path, "size_bytes": size, "used_by": used_by or None})
    return files


def _validate_model_config(data: dict, gpu_count=None, fixed_gpu=None) -> None:
    try:
        validate_model_config(data, gpu_count=gpu_count, fixed_gpu=fixed_gpu)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Registry management endpoints
# ---------------------------------------------------------------------------


@router.get("/registry")
async def get_registry_endpoint(
    request: Request,
    manager: ManagerDep,
    reg: RegistryDep,
):
    """Return full models.json snapshot + GGUF directory scan."""
    require_api(request)
    snapshot = reg.snapshot()
    gguf_files = _scan_gguf_files(reg)
    return {
        "models": snapshot.get("models", {}),
        "fixed": snapshot.get("fixed", {}),
        "default": snapshot.get("default"),
        "family_defaults": snapshot.get("family_defaults", {}),
        "active": manager.list_active(),
        "gpu_count": manager.gpu_count,
        "gguf_files": gguf_files,
        "mmproj_files": [
            f for f in gguf_files
            if (isinstance(f.get("used_by"), list) and len(f["used_by"]) >= 1
                and any(
                    (reg.get(m) or {}).get("mmproj") == f["filename"]
                    for m in f["used_by"]
                ))
        ],
        "gguf_dir": os.path.join(MODELS_DIR, "gguf"),
    }


@router.get("/registry/default")
async def get_registry_default(
    request: Request,
    manager: ManagerDep,
    reg: RegistryDep,
):
    """Return the configured preferred default target and currently resolved online model."""
    require_api(request)
    resolve_default = getattr(manager, "resolve_default_model", None)
    return {
        "preferred": reg.get_default_target(),
        "resolved": resolve_default(include_loading=True) if callable(resolve_default) else None,
    }


@router.put("/registry/default")
async def put_registry_default(
    request: Request,
    manager: ManagerDep,
    reg: RegistryDep,
):
    """Set or clear the preferred target for the automatic 'default' model slug."""
    require_admin(request)
    try:
        data = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON")
    if not isinstance(data, dict) or "model" not in data:
        raise HTTPException(status_code=400, detail="Body must be a JSON object with a 'model' key")
    try:
        preferred = reg.set_default_target(data.get("model"))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    resolve_default = getattr(manager, "resolve_default_model", None)
    return {
        "preferred": preferred,
        "resolved": resolve_default(include_loading=True) if callable(resolve_default) else None,
    }


@router.get("/registry/model/{name}")
async def get_registry_model(name: str, request: Request, reg: RegistryDep):
    """Return a single model config from the registry."""
    require_api(request)
    cfg = reg.get(name)
    if cfg is None:
        raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
    return cfg


@router.put("/registry/model/{name}")
async def put_registry_model(
    name: str,
    request: Request,
    manager: ManagerDep,
    reg: RegistryDep,
):
    """Upsert a model entry."""
    require_admin(request)
    if is_default_slug(name):
        raise HTTPException(
            status_code=400,
            detail=f"Model name '{DEFAULT_MODEL_SLUG}' is reserved for automatic routing",
        )
    try:
        data = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON")
    _validate_model_config(
        data,
        gpu_count=manager.gpu_count,
        fixed_gpu=reg.get_fixed_gpu(name),
    )

    created = False
    try:
        result = reg.add(name, data)
        created = True
    except ValueError:
        result = reg.update(name, data)

    valid, msg = reg.validate(name, gpu_count=manager.gpu_count)
    return JSONResponse(
        content={"model": result, "valid": valid, "message": msg},
        status_code=201 if created else 200,
    )


@router.delete("/registry/model/{name}")
async def delete_registry_model(
    name: str,
    request: Request,
    reg: RegistryDep,
    delete_gguf: bool = False,
    delete_mtp_head: bool = False,
    force: bool = False,
):
    """Remove a model entry with optional shared-file gate."""
    require_admin(request)
    cfg = reg.get(name)
    if cfg is None:
        raise HTTPException(status_code=404, detail=f"Model '{name}' not found")

    # Collect files to check / delete
    files_to_maybe_delete: list[tuple[str, str]] = []
    if delete_gguf and cfg.get("file"):
        files_to_maybe_delete.append(("file", cfg["file"]))
    if delete_mtp_head and cfg.get("mtp-head"):
        files_to_maybe_delete.append(("mtp-head", cfg["mtp-head"]))
    # mmproj is never deleted (frequently shared)

    # Remove the registry entry first
    reg.remove(name)

    # Check shared references
    shared = {}
    for _, rel_path in files_to_maybe_delete:
        other_refs = _file_referenced_by(rel_path, reg)
        if other_refs:
            shared[rel_path] = other_refs

    if shared and not force:
        return JSONResponse(
            content={"status": "removed", "shared_files": shared},
            status_code=200,
        )

    # Delete files
    deleted = []
    for _, rel_path in files_to_maybe_delete:
        try:
            real_path = _containment_check(rel_path)
            if os.path.isfile(real_path):
                os.remove(real_path)
                deleted.append(rel_path)
        except (HTTPException, OSError) as e:
            logger.warning(f"Failed to delete {rel_path}: {e}")

    return {"status": "removed", "deleted_files": deleted}


@router.delete("/registry/gguf")
async def delete_registry_gguf(
    request: Request,
    reg: RegistryDep,
    filename: str = "",
):
    """Delete an orphaned GGUF file."""
    require_admin(request)
    if not filename:
        raise HTTPException(status_code=400, detail="'filename' query parameter is required")
    real_path = _containment_check(filename)
    if not os.path.isfile(real_path):
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")
    refs = _file_referenced_by(filename, reg)
    if refs:
        raise HTTPException(
            status_code=409,
            detail=f"File is still referenced by: {', '.join(refs)}",
        )
    try:
        os.remove(real_path)
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete file: {e}")
    return {"status": "deleted"}


@router.post("/registry/upload")
async def upload_registry_gguf(request: Request, file: UploadFile):
    """Upload a .gguf file to the models directory."""
    require_admin(request)
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    original = file.filename
    if not original.lower().endswith(".gguf"):
        raise HTTPException(status_code=400, detail="Only .gguf files are accepted")

    safe_name = Path(original).name
    if not safe_name or safe_name != original or ".." in safe_name:
        raise HTTPException(status_code=400, detail="Invalid filename")

    gguf_dir = os.path.join(MODELS_DIR, "gguf")
    os.makedirs(gguf_dir, exist_ok=True)
    target_path = os.path.join(gguf_dir, safe_name)

    if os.path.exists(target_path):
        raise HTTPException(status_code=409, detail=f"File already exists: gguf/{safe_name}")

    try:
        total = 0
        with open(target_path, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                total += len(chunk)
                if total > _MAX_GGUF_UPLOAD_BYTES:
                    f.close()
                    os.remove(target_path)
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds max size of {_MAX_GGUF_UPLOAD_BYTES} bytes",
                    )
                f.write(chunk)
    except HTTPException:
        raise
    except OSError as e:
        try:
            os.remove(target_path)
        except OSError:
            pass
        raise HTTPException(status_code=507, detail=f"Disk write failed: {e}")
    except Exception as e:
        try:
            os.remove(target_path)
        except OSError:
            pass
        raise HTTPException(status_code=500, detail=f"Upload failed: {e}")

    return {"filename": f"gguf/{safe_name}", "size_bytes": total}


# ---------------------------------------------------------------------------
# Ingest infrastructure (background downloads with progress)
# ---------------------------------------------------------------------------

_ingest_tasks: dict[str, dict] = {}
_ingest_lock = asyncio.Lock()


async def prune_old_ingest_tasks():
    """Periodically remove old ingest task entries and orphaned files."""
    while True:
        await asyncio.sleep(600)  # every 10 minutes
        cutoff = _time.time() - 3600  # 1 hour ago
        async with _ingest_lock:
            stale_ids = [
                tid for tid, t in _ingest_tasks.items()
                if t.get("_completed_at", _time.time()) < cutoff
            ]
            for tid in stale_ids:
                task = _ingest_tasks.pop(tid, None)
                if not task:
                    continue
                # Only remove target_path for terminal-failure tasks. For
                # status == "done", target_path is the registered model file
                # and must be preserved.
                if task.get("status") in ("cancelled", "failed"):
                    for path_key in ("tmp_path", "target_path"):
                        p = task.get(path_key)
                        if p and os.path.isfile(p):
                            try:
                                os.remove(p)
                            except OSError:
                                pass
            # Clean orphaned .part files older than 1 hour
            gguf_dir = os.path.join(MODELS_DIR, "gguf")
            if os.path.isdir(gguf_dir):
                for entry in os.listdir(gguf_dir):
                    if not entry.endswith(".part"):
                        continue
                    part_path = os.path.join(gguf_dir, entry)
                    try:
                        if _time.time() - os.path.getmtime(part_path) > 3600:
                            os.remove(part_path)
                    except OSError:
                        pass


# ---------------------------------------------------------------------------
# Ingest endpoints (HuggingFace URL → download → register)
# ---------------------------------------------------------------------------


@router.post("/registry/ingest-start")
async def ingest_start(request: Request, reg: RegistryDep):
    """Parse a HuggingFace URL and start a background download."""
    require_admin(request)
    try:
        data = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON")

    url = data.get("url")
    if not url or not isinstance(url, str):
        raise HTTPException(status_code=400, detail="'url' is required")

    try:
        download_url, filename = parse_hf_url(url)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    suggested_alias = os.path.splitext(os.path.basename(filename))[0].lower()

    task_id = os.urandom(8).hex()
    gguf_dir = os.path.join(MODELS_DIR, "gguf")
    os.makedirs(gguf_dir, exist_ok=True)
    target_path = os.path.join(gguf_dir, os.path.basename(filename))

    task = {
        "task_id": task_id,
        "status": "downloading",
        "filename": os.path.basename(filename),
        "suggested_alias": suggested_alias,
        "downloaded_bytes": 0,
        "total_bytes": None,
        "target_path": target_path,
        "cancelled": False,
        "configured": False,
        "alias": None,
        "load_settings_from": None,
        "error": None,
        "last_poll_at": None,
        "last_poll_bytes": None,
    }

    async with _ingest_lock:
        _ingest_tasks[task_id] = task

    async def _run_download():
        try:
            await asyncio.to_thread(
                download_model_file_with_progress,
                download_url, target_path, task, max_bytes=INGEST_MAX_BYTES
            )
            async with _ingest_lock:
                if task["configured"]:
                    _register_model(task_id, reg)
                    task["status"] = "done"
                else:
                    task["status"] = "awaiting_configure"
                task["_completed_at"] = _time.time()
        except _DownloadCancelled:
            async with _ingest_lock:
                task["status"] = "cancelled"
                task["_completed_at"] = _time.time()
                if os.path.isfile(target_path):
                    try:
                        os.remove(target_path)
                    except OSError:
                        pass
        except Exception as e:
            async with _ingest_lock:
                task["status"] = "failed"
                task["error"] = str(e)
                task["_completed_at"] = _time.time()

    asyncio.create_task(_run_download())

    return {
        "status": "started",
        "task_id": task_id,
        "filename": os.path.basename(filename),
        "suggested_alias": suggested_alias,
    }


@router.post("/registry/ingest-configure")
async def ingest_configure(request: Request, reg: RegistryDep):
    """Save config for a download task. Model is registered when download completes."""
    require_admin(request)
    try:
        data = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON")

    task_id = data.get("task_id")
    if not task_id:
        raise HTTPException(status_code=400, detail="'task_id' is required")

    alias = data.get("alias")
    if not alias or not isinstance(alias, str):
        raise HTTPException(status_code=400, detail="'alias' is required")

    load_settings_from = data.get("load_settings_from")
    if load_settings_from and not isinstance(load_settings_from, str):
        raise HTTPException(status_code=400, detail="'load_settings_from' must be a string or null")

    async with _ingest_lock:
        task = _ingest_tasks.get(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="Task not found")
        if task["status"] in ("cancelled", "failed", "done"):
            raise HTTPException(
                status_code=400,
                detail=f"Task is in terminal state: {task['status']}",
            )

        task["configured"] = True
        task["alias"] = alias
        task["load_settings_from"] = load_settings_from

        # Validate merged config if settings source specified
        if load_settings_from:
            src = reg.get(load_settings_from)
            if not src:
                raise HTTPException(status_code=404, detail=f"Source model '{load_settings_from}' not found")

        if task["status"] in ("awaiting_configure", "downloading"):
            # If download is already done, register immediately
            if task["status"] == "awaiting_configure":
                _register_model(task_id, reg)
                task["status"] = "done"

    return {"status": "configured"}


@router.get("/registry/ingest-status/{task_id}")
async def ingest_status(task_id: str, request: Request):
    """Poll the status of a background download."""
    require_api(request)
    async with _ingest_lock:
        task = _ingest_tasks.get(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="Task not found")

        now = _time.time()

        # Compute speed from last poll
        speed_bytes_per_sec = None
        if task.get("last_poll_at") and task.get("last_poll_bytes") is not None:
            delta_t = now - task["last_poll_at"]
            delta_b = task["downloaded_bytes"] - task["last_poll_bytes"]
            if delta_t > 0:
                speed_bytes_per_sec = int(delta_b / delta_t)

        task["last_poll_at"] = now
        task["last_poll_bytes"] = task["downloaded_bytes"]

        response = {
            "status": task["status"],
            "filename": task["filename"],
            "suggested_alias": task["suggested_alias"],
            "downloaded_bytes": task["downloaded_bytes"],
            "total_bytes": task["total_bytes"],
            "speed_bytes_per_sec": speed_bytes_per_sec,
        }

        if task["status"] == "done":
            response["alias"] = task["alias"]
        if task["status"] == "failed":
            response["error"] = task["error"]

        return response


@router.delete("/registry/ingest-status/{task_id}")
async def ingest_cancel(task_id: str, request: Request):
    """Cancel a background download."""
    require_admin(request)
    async with _ingest_lock:
        task = _ingest_tasks.get(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="Task not found")
        if task["status"] not in ("downloading", "awaiting_configure"):
            return {"status": "already_finished"}

        task["cancelled"] = True

    # Wait briefly for the chunk loop to notice the flag
    await asyncio.sleep(1)

    async with _ingest_lock:
        if os.path.isfile(task.get("target_path", "")):
            try:
                os.remove(task["target_path"])
            except OSError:
                pass
        tmp = task.get("tmp_path")
        if tmp and os.path.isfile(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        task["status"] = "cancelled"
        task["_completed_at"] = _time.time()

    return {"status": "cancelled"}


# ---------------------------------------------------------------------------
# GGUF file management
# ---------------------------------------------------------------------------


@router.patch("/registry/gguf")
async def rename_gguf(
    request: Request,
    reg: RegistryDep,
    filename: str = "",
    new_filename: str = "",
):
    """Rename a GGUF file and update all model configs referencing it."""
    require_admin(request)
    if not filename or not new_filename:
        raise HTTPException(status_code=400, detail="'filename' and 'new_filename' are required")

    # Containment check on old file
    real_old = _containment_check(filename)
    if not os.path.isfile(real_old):
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")

    # New filename must end with .gguf
    if not new_filename.lower().endswith(".gguf"):
        raise HTTPException(status_code=400, detail="'new_filename' must end with .gguf")

    # Containment check on parent of new filename (file doesn't exist yet)
    new_parent = os.path.realpath(os.path.join(MODELS_DIR, os.path.dirname(new_filename) or "."))
    real_models = os.path.realpath(MODELS_DIR)
    if os.path.commonpath([real_models, new_parent]) != real_models:
        raise HTTPException(status_code=400, detail="Path escapes models directory")

    real_new = os.path.join(new_parent, os.path.basename(new_filename))

    # Collision check
    if os.path.exists(real_new):
        raise HTTPException(status_code=409, detail=f"'{new_filename}' already exists")

    try:
        os.rename(real_old, real_new)
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"Rename failed: {e}")

    # Update all model configs referencing the old filename
    updated = []
    for model_name in reg.list_all():
        cfg = reg.get(model_name)
        changed = False
        for field in _REFERENCE_FIELDS:
            if cfg and cfg.get(field) == filename:
                cfg[field] = new_filename
                changed = True
        if changed:
            reg.update(model_name, cfg)
            updated.append(model_name)

    return {"status": "renamed", "updated_models": updated}


def _register_model(task_id: str, reg=None):
    """Register a completed download into the registry. Caller must hold _ingest_lock."""
    active_registry = reg if reg is not None else registry
    task = _ingest_tasks.get(task_id)
    if not task:
        return

    alias = task.get("alias")
    filename = task.get("filename")
    if not alias or not filename:
        return

    config = {
        "file": f"gguf/{filename}",
        "capabilities": ["completion"],
        "ctx-size": 262144,
        "predict": 16384,
        "parallel": 1,
        "n-gpu-layers": 999,
        "cache-type-k": "q8_0",
        "cache-type-v": "q8_0",
        "cost": {"input": 0, "output": 0, "cache_read": 0},
    }

    # Merge settings from source model if specified
    load_from = task.get("load_settings_from")
    if load_from:
        src = active_registry.get(load_from)
        if src:
            for k, v in src.items():
                if k not in ("file", "alias", "added", "backend",
                             "mtp-head", "spec-draft-model", "draft", "drafter"):
                    config[k] = v

    # Strip incompatible combos
    if config.get("speculative-type") == "mtp" and not config.get("mtp-head"):
        config.pop("speculative-type", None)
    caps = config.get("capabilities") or []
    if ("multimodal" in caps or "vision" in caps) and not config.get("mmproj"):
        config["capabilities"] = [c for c in caps if c not in ("multimodal", "vision")]

    active_registry.add(alias, config)
    task["alias"] = alias
