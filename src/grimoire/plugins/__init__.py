"""Plugin hooks for Grimoire request and response transforms."""

import json
import os
from threading import RLock

from grimoire.plugins.base import Plugin, PluginManager
from grimoire.plugins.tool_arg_sanitize import ToolArgSanitizePlugin
from grimoire.plugins.buun_template import BuunTemplatePlugin
from grimoire.plugins.structured_cot import QwenStructuredCotPlugin
from grimoire.plugins.tool_plan import StructuredToolPlanPlugin

DEFAULT_PLUGIN_STATES_PATH = os.environ.get(
    "GRIMOIRE_PLUGIN_STATES_PATH",
    "/var/lib/grimoire/plugin-states.json",
)
FALLBACK_PLUGIN_STATES_PATH = os.path.expanduser("~/.local/share/grimoire/plugin-states.json")


class PluginStateStore:
    """Lightweight JSON-backed store for persisted plugin toggle states."""

    def __init__(self, path: str = DEFAULT_PLUGIN_STATES_PATH):
        self.path = path
        self._lock = RLock()
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
        except OSError:
            self.path = FALLBACK_PLUGIN_STATES_PATH
            os.makedirs(os.path.dirname(self.path), exist_ok=True)

    def _read_all(self) -> dict[str, bool]:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                return {str(k): bool(v) for k, v in data.items()}
        except (OSError, ValueError):
            pass
        return {}

    def get_all(self, _user_hash: str | None = None) -> dict[str, str]:
        with self._lock:
            return {f"plugin.{k}": json.dumps(v) for k, v in self._read_all().items()}

    def set(self, _user_hash: str, key: str, raw_value: str) -> None:
        plugin_key = key[len("plugin."):] if key.startswith("plugin.") else key
        try:
            enabled = bool(json.loads(raw_value))
        except (json.JSONDecodeError, TypeError, ValueError):
            enabled = str(raw_value).lower() in {"1", "true", "yes", "on"}
        with self._lock:
            states = self._read_all()
            states[plugin_key] = enabled
            tmp_path = f"{self.path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(states, fh, indent=2, sort_keys=True)
            os.replace(tmp_path, self.path)


plugin_state_store = PluginStateStore()

plugin_manager = PluginManager([
    # Runs first: clean malformed tool-call args before any downstream transform
    # or the backend's func_args_not_string sees them.
    ToolArgSanitizePlugin(),
    BuunTemplatePlugin(),
    QwenStructuredCotPlugin(),
    StructuredToolPlanPlugin(),
])


def restore_plugin_states(user_hash: str, store=None):
    """Restore persisted plugin toggle states from the plugin state store."""
    target_store = store or plugin_state_store
    try:
        all_settings = target_store.get_all(user_hash)
        for key, raw in all_settings.items():
            if key.startswith("plugin."):
                plugin_key = key[len("plugin."):]
                try:
                    enabled = json.loads(raw)
                    plugin_manager.set_enabled(plugin_key, enabled)
                except (json.JSONDecodeError, ValueError):
                    pass
    except Exception:
        pass
