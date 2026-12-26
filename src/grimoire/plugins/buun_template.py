"""Buun Qwen3.6 chat template plugin — toggles the hardened Jinja template for Qwen-family models."""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from grimoire.plugins.base import Plugin
from grimoire.registry import registry as default_registry

logger = logging.getLogger(__name__)

BUUN_TEMPLATE_PATH = "/templates/buun-Qwen3.6-chat_template.jinja"
QWEN_FAMILIES = {"qwen"}


class BuunTemplatePlugin(Plugin):
    """Toggle the buun Qwen3.6 chat template on/off for Qwen-family models.

    When enabled, sets ``chat-template-file`` on all Qwen-family models in the
    registry and restarts any active Qwen models so they pick up the new template.
    When disabled, clears ``chat-template-file`` and restarts.

    The seed ``etc/models.json`` should have ``chat-template-file`` set for all
    Qwen models so that the default (enabled) state is correct on first startup.
    """

    def __init__(self, *, manager: Any = None, registry: Any = None) -> None:
        super().__init__()
        self._manager = manager
        self._registry = registry

    def bind(self, *, manager: Any = None, registry: Any = None) -> None:
        if manager is not None:
            self._manager = manager
        if registry is not None:
            self._registry = registry

    def _default_enabled(self) -> bool:
        return True

    def _info(self) -> dict[str, Any]:
        return {
            "name": "Buun Qwen3.6 Chat Template",
            "key": "BUUN_TEMPLATE",
            "description": "Uses the hardened buun Qwen3.6 chat template (25 fixes over official) for all Qwen-family models. Toggling restarts active Qwen models.",
        }

    def set_enabled(self, enabled: bool) -> None:
        previous = self._enabled_override
        self._enabled_override = enabled
        if previous != enabled:
            self._schedule_apply(enabled)

    def _schedule_apply(self, enabled: bool) -> None:
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self._apply(enabled))
        except RuntimeError:
            logger.warning("BUUN_TEMPLATE: No running event loop; cannot restart models")

    async def _apply(self, enabled: bool) -> None:
        reg = self._registry if self._registry is not None else default_registry
        mgr = self._manager

        if enabled and not os.path.exists(BUUN_TEMPLATE_PATH):
            logger.error("BUUN_TEMPLATE: Template file not found at %s", BUUN_TEMPLATE_PATH)
            return

        needs_restart: list[str] = []
        for name in reg.list_all():
            cfg = reg.get(name)
            if not cfg or cfg.get("family") not in QWEN_FAMILIES:
                continue
            current = cfg.get("chat-template-file")
            if enabled and current != BUUN_TEMPLATE_PATH:
                try:
                    reg.update(name, {"chat-template-file": BUUN_TEMPLATE_PATH})
                    needs_restart.append(name)
                    logger.info("BUUN_TEMPLATE: Enabled template for %s", name)
                except Exception:
                    logger.exception("BUUN_TEMPLATE: Failed to update registry for %s", name)
            elif not enabled and current is not None:
                try:
                    reg.update(name, {"chat-template-file": None})
                    needs_restart.append(name)
                    logger.info("BUUN_TEMPLATE: Disabled template for %s", name)
                except Exception:
                    logger.exception("BUUN_TEMPLATE: Failed to update registry for %s", name)

        if mgr is None:
            if needs_restart:
                logger.warning("BUUN_TEMPLATE: No manager bound; cannot restart %s", needs_restart)
            return

        for name in needs_restart:
            if mgr.get_active(name):
                try:
                    await mgr.stop_model(name)
                    await mgr.start_model(name)
                    logger.info(
                        "BUUN_TEMPLATE: Restarted %s (template %s)",
                        name,
                        "enabled" if enabled else "disabled",
                    )
                except Exception:
                    logger.exception("BUUN_TEMPLATE: Failed to restart %s", name)
