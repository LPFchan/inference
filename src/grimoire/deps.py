"""FastAPI dependency providers and shared gateway runtime state containers."""

from __future__ import annotations

import time
from typing import Annotated, Any

from fastapi import Depends, Request

from grimoire.plugins import plugin_manager as default_plugin_manager
from grimoire.presets import presets as default_presets
from grimoire.registry import registry as default_registry
from grimoire.usage import usage_store as default_usage_store

FALLBACK_HOLD_SECONDS: float = 60.0


class FallbackTracker:
    """Tracks models temporarily routed directly to their fallback backend."""

    def __init__(self, hold_seconds: float = FALLBACK_HOLD_SECONDS) -> None:
        self.hold_seconds = hold_seconds
        self.until: dict[str, float] = {}

    def is_active(self, model_name: str) -> bool:
        """True while requests for ``model_name`` are served directly by its fallback."""
        return time.monotonic() < self.until.get(model_name, 0.0)

    def mark_unreachable(self, model_name: str) -> None:
        self.until[model_name] = time.monotonic() + self.hold_seconds


def get_manager(request: Request) -> Any:
    return request.app.state.manager


def get_registry(request: Request) -> Any:
    return getattr(request.app.state, "registry", default_registry)


def get_presets(request: Request) -> Any:
    return getattr(request.app.state, "presets", default_presets)


def get_usage_store(request: Request) -> Any:
    return getattr(request.app.state, "usage_store", default_usage_store)


def get_fallback_tracker(request: Request) -> FallbackTracker:
    tracker = getattr(request.app.state, "fallback_tracker", None)
    if tracker is None:
        tracker = FallbackTracker()
        request.app.state.fallback_tracker = tracker
    return tracker


def get_plugin_manager(request: Request) -> Any:
    return getattr(request.app.state, "plugin_manager", default_plugin_manager)


ManagerDep = Annotated[Any, Depends(get_manager)]
RegistryDep = Annotated[Any, Depends(get_registry)]
PresetsDep = Annotated[Any, Depends(get_presets)]
UsageStoreDep = Annotated[Any, Depends(get_usage_store)]
FallbackTrackerDep = Annotated[FallbackTracker, Depends(get_fallback_tracker)]
PluginManagerDep = Annotated[Any, Depends(get_plugin_manager)]
