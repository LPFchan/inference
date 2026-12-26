"""Plugin hooks for Grimoire request and response transforms."""

import json
import os
import sqlite3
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
        self._migrated = False

    def _legacy_settings_candidates(self) -> list[str]:
        candidates: list[str] = []
        same_dir = os.path.join(os.path.dirname(self.path), "settings.sqlite3")
        candidates.append(same_dir)
        env_path = os.environ.get("GRIMOIRE_SETTINGS_PATH", "").strip()
        if env_path and env_path not in candidates:
            candidates.append(env_path)
        return candidates

    def _migrate_from_legacy_settings_locked(self) -> dict[str, bool]:
        """One-time best-effort migration of `plugin.*` toggles from legacy settings.sqlite3."""
        if self._migrated:
            return {}
        self._migrated = True
        if os.path.exists(self.path):
            return {}

        migrated: dict[str, bool] = {}
        for db_path in self._legacy_settings_candidates():
            if not os.path.isfile(db_path):
                continue
            try:
                conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
                try:
                    rows = conn.execute(
                        "SELECT key, value FROM settings WHERE key LIKE 'plugin.%' ORDER BY updated_at ASC"
                    ).fetchall()
                finally:
                    conn.close()
            except Exception:
                continue

            for key, raw_value in rows:
                if not isinstance(key, str) or not key.startswith("plugin."):
                    continue
                plugin_key = key[len("plugin."):]
                if not plugin_key:
                    continue
                try:
                    enabled = bool(json.loads(raw_value))
                except (json.JSONDecodeError, TypeError, ValueError):
                    enabled = str(raw_value).lower() in {"1", "true", "yes", "on"}
                migrated[plugin_key] = enabled
            if migrated:
                try:
                    tmp_path = f"{self.path}.tmp"
                    with open(tmp_path, "w", encoding="utf-8") as fh:
                        json.dump(migrated, fh, indent=2, sort_keys=True)
                    os.replace(tmp_path, self.path)
                except OSError:
                    pass
                break
        return migrated

    def _read_all(self) -> dict[str, bool]:
        if not os.path.exists(self.path):
            migrated = self._migrate_from_legacy_settings_locked()
            if migrated:
                return migrated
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


def restore_plugin_states(user_hash: str, store=None, *, plugin_manager=None):
    """Restore persisted plugin toggle states from the plugin state store."""
    target_store = store or plugin_state_store
    target_manager = plugin_manager if plugin_manager is not None else globals()["plugin_manager"]
    try:
        all_settings = target_store.get_all(user_hash)
        for key, raw in all_settings.items():
            if key.startswith("plugin."):
                plugin_key = key[len("plugin."):]
                try:
                    enabled = json.loads(raw)
                    target_manager.set_enabled(plugin_key, enabled)
                except (json.JSONDecodeError, ValueError):
                    pass
    except Exception:
        pass
