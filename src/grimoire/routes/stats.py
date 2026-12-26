"""Token and equivalent-cost usage stats route handlers (/stats, /stats/global)."""

import asyncio

from fastapi import APIRouter, Request

from grimoire.auth import require_admin, require_api
from grimoire.deps import UsageStoreDep

router = APIRouter()


@router.get("/stats")
async def get_stats(request: Request, usage_store: UsageStoreDep):
    """Return per-key token and equivalent-cost usage totals."""
    _, user_hash = require_api(request)
    return await asyncio.to_thread(usage_store.summary, user_hash=user_hash)


@router.get("/stats/global")
async def get_global_stats(request: Request, usage_store: UsageStoreDep):
    """Return global token and equivalent-cost usage totals."""
    require_admin(request)
    return await asyncio.to_thread(usage_store.summary)
