"""OptMem persistent memory routes (/memory/*)."""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException, Request

from grimoire.auth import require_api
from grimoire.optmem import OptMemError, optmem_nap_coordinator, optmem_store
from grimoire.settings import settings_store

router = APIRouter()
logger = logging.getLogger(__name__)

MEMORY_ENABLED_SETTING_KEY = "memoryEnabled"


def is_memory_enabled_for_user(user_hash: str) -> bool:
    """OptMem is enabled by default unless the user explicitly disables it."""
    raw = settings_store.get(user_hash, MEMORY_ENABLED_SETTING_KEY)
    if raw is None:
        return True
    lowered = raw.strip().lower()
    if lowered in ("false", "0", "no", "off"):
        return False
    return True


@router.get("/memory")
async def get_memory_overview(request: Request):
    """Return OptMem status, config, wake snapshot, and recent entries for this account."""
    _, user_hash = require_api(request)
    raw_limit = request.query_params.get("recent", "20")
    try:
        recent_limit = max(1, min(200, int(raw_limit)))
    except ValueError:
        recent_limit = 20
    include_wake = request.query_params.get("wake", "true").lower() not in ("0", "false", "no")
    try:
        data = optmem_store.stats(user_hash, include_wake=include_wake, recent_limit=recent_limit)
    except OptMemError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    data["enabled"] = is_memory_enabled_for_user(user_hash)
    return data


@router.get("/memory/wake")
async def get_memory_wake(request: Request):
    """Render the OptMem wake context for this account."""
    _, user_hash = require_api(request)
    raw_budget = request.query_params.get("lines")
    budget: int | None = None
    if raw_budget is not None:
        try:
            budget = int(raw_budget)
            if budget < 1:
                raise ValueError
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="'lines' must be a positive integer") from exc
    try:
        res = optmem_store.wake(user_hash, budget=budget)
    except OptMemError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if res["pendingCompressions"] > 0:
        optmem_nap_coordinator.schedule_nap(user_hash)
    return res


@router.post("/memory/note")
async def post_memory_note(request: Request):
    """Append one memory line and schedule background tree compression if needed."""
    _, user_hash = require_api(request)
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Body must be a JSON object")
    text = body.get("text")
    date_str = body.get("date")
    if not isinstance(text, str):
        raise HTTPException(status_code=400, detail="Missing string 'text'")
    if date_str is not None and not isinstance(date_str, str):
        raise HTTPException(status_code=400, detail="'date' must be a YYYY-MM-DD string")
    try:
        res = optmem_store.note(user_hash, text, date_str=date_str)
    except OptMemError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if res["pendingCompressions"] > 0:
        optmem_nap_coordinator.schedule_nap(user_hash)
    return res


@router.get("/memory/recall")
async def get_memory_recall(request: Request):
    """Regex-search all memories ever recorded for this account."""
    _, user_hash = require_api(request)
    pattern = request.query_params.get("q") or request.query_params.get("pattern") or ""
    try:
        return await asyncio.to_thread(optmem_store.recall, user_hash, pattern)
    except OptMemError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/memory/zoom/{block_id}")
async def get_memory_zoom(block_id: str, request: Request):
    """Expand one OptMem binary-tree node into its two halves."""
    _, user_hash = require_api(request)
    try:
        return optmem_store.zoom(user_hash, block_id)
    except OptMemError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/memory/forget/{block_id}")
async def post_memory_forget(block_id: str, request: Request):
    """Drop a summary node and its ancestors; schedules background rebuild."""
    _, user_hash = require_api(request)
    try:
        res = optmem_store.forget(user_hash, block_id)
    except OptMemError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if res["pendingCompressions"] > 0:
        optmem_nap_coordinator.schedule_nap(user_hash)
    return res


@router.post("/memory/nap")
async def post_memory_nap(request: Request):
    """Run pending OptMem tree compressions for this account."""
    _, user_hash = require_api(request)
    model: str | None = None
    max_blocks: int | None = None
    raw_body = await request.body()
    if raw_body.strip():
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Body must be a JSON object")
        if isinstance(body.get("model"), str) and body["model"].strip():
            model = body["model"].strip()
        if isinstance(body.get("maxBlocks"), int) and body["maxBlocks"] > 0:
            max_blocks = body["maxBlocks"]
    stats = await optmem_nap_coordinator.run_nap_for_user(
        user_hash, preferred_model=model, max_blocks=max_blocks
    )
    return stats


@router.put("/memory/config")
async def put_memory_config(request: Request):
    """Update OptMem config knobs and/or the per-user enabled flag."""
    _, user_hash = require_api(request)
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Body must be a JSON object")

    if "enabled" in body:
        enabled = bool(body["enabled"])
        settings_store.set(user_hash, MEMORY_ENABLED_SETTING_KEY, "true" if enabled else "false")

    knob_updates: dict[str, int | None] = {}
    for key in ("WAKE_LINES", "ENTRY_CHARS", "PART_CHARS", "PART_LINES"):
        if key in body:
            knob_updates[key] = body[key]
    if "wakeLines" in body and "WAKE_LINES" not in knob_updates:
        knob_updates["WAKE_LINES"] = body["wakeLines"]

    try:
        cfg = (
            optmem_store.set_config(user_hash, knob_updates)
            if knob_updates
            else optmem_store.get_config(user_hash)
        )
    except OptMemError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "enabled": is_memory_enabled_for_user(user_hash),
        "config": cfg,
    }
