import asyncio
from datetime import datetime, timezone
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("GRIMOIRE_HISTORY_PATH", str(Path(tempfile.gettempdir()) / "grimoire-test-history.sqlite3"))
os.environ.setdefault("GRIMOIRE_USAGE_PATH", str(Path(tempfile.gettempdir()) / "grimoire-test-usage.sqlite3"))

from fastapi import HTTPException

import grimoire.config as config
import grimoire.entrypoint as entrypoint
import grimoire.model_manager as mm_module
import grimoire.routes.registry as registry_routes
from grimoire.auth import identity_hash
from grimoire.registry import ModelRegistry


class FakeRequest:
    def __init__(self, headers=None, cookies=None):
        self.headers = headers or {}
        self.cookies = cookies or {}


class DropInBlockerTests(unittest.TestCase):
    def test_manager_auth_and_admin_boundaries(self):
        with self.assertRaises(HTTPException) as unauth:
            entrypoint.require_api(FakeRequest())
        self.assertEqual(unauth.exception.status_code, 401)

        sub, user_hash = entrypoint.require_api(
            FakeRequest(headers={config.INTERNAL_AUTH_SUB_HEADER: "42"})
        )
        self.assertEqual(sub, "42")
        self.assertEqual(user_hash, identity_hash("auth.lost.plus:42"))

        with self.assertRaises(HTTPException) as forbidden:
            entrypoint.require_admin(FakeRequest(headers={config.INTERNAL_AUTH_SUB_HEADER: "42"}))
        self.assertEqual(forbidden.exception.status_code, 403)

        admin_sub, _ = entrypoint.require_admin(FakeRequest(headers={
            config.INTERNAL_AUTH_SUB_HEADER: "42",
            config.INTERNAL_AUTH_ROLE_HEADER: "administrator",
        }))
        self.assertEqual(admin_sub, "42")

    def test_build_cmd_binds_backend_to_loopback(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as model_file:
            cmd = entrypoint.build_cmd({"file": model_file.name}, port=8001)
        self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")

    def test_build_cmd_merges_template_kwargs_and_keeps_reasoning_per_request(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as model_file, patch.object(
            mm_module.registry,
            "get_family_defaults",
            return_value={
                "extra-args": ["--chat-template-kwargs", '{"preserve_thinking":true}']
            },
        ):
            cfg = {
                "file": model_file.name,
                "family": "qwen",
                "extra-args": ["--chat-template-kwargs", '{"reasoning_effort":"low"}'],
            }
            original = json.loads(json.dumps(cfg))
            cmd = entrypoint.build_cmd(cfg, port=8001)

        self.assertEqual(cmd.count("--chat-template-kwargs"), 1)
        kwargs = json.loads(cmd[cmd.index("--chat-template-kwargs") + 1])
        self.assertEqual(kwargs, {"preserve_thinking": True})
        self.assertEqual(cfg, original)

    def test_build_cmd_uses_family_chat_template_with_model_override(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as model_file, \
             tempfile.NamedTemporaryFile(suffix=".jinja") as family_template, \
             tempfile.NamedTemporaryFile(suffix=".jinja") as model_template, \
             patch.object(
                 mm_module.registry,
                 "get_family_defaults",
                 return_value={"chat-template-file": family_template.name},
             ):
            inherited = entrypoint.build_cmd(
                {"file": model_file.name, "family": "gemma4"},
                port=8001,
            )
            overridden = entrypoint.build_cmd(
                {
                    "file": model_file.name,
                    "family": "gemma4",
                    "chat-template-file": model_template.name,
                },
                port=8001,
            )

        self.assertEqual(
            inherited[inherited.index("--chat-template-file") + 1],
            family_template.name,
        )
        self.assertEqual(
            overridden[overridden.index("--chat-template-file") + 1],
            model_template.name,
        )

    def test_start_model_reuses_command_equivalent_reasoning_alias(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as model_file:
            configs = {
                "qwen-xhigh": {
                    "file": model_file.name,
                    "extra-args": ["--chat-template-kwargs", '{"reasoning_effort":"xhigh"}'],
                },
                "qwen-low": {
                    "file": model_file.name,
                    "extra-args": ["--chat-template-kwargs", '{"reasoning_effort":"low"}'],
                },
            }

            class FakeRegistry:
                def resolve(self, name):
                    return name if name in configs else None

                def get(self, name):
                    value = configs.get(name)
                    return json.loads(json.dumps(value)) if value else None

                def get_family_defaults(self, family):
                    return {}

                def get_fixed_gpu(self, name):
                    return None

            class FakeActive:
                name = "qwen-xhigh"
                cfg = configs["qwen-xhigh"]
                status = config.MODEL_STATUS_LOADED

                def is_running(self):
                    return True

            old_registry = mm_module.registry
            try:
                mm_module.registry = FakeRegistry()
                manager = entrypoint.ModelManager(gpu_count=1)
                active = FakeActive()
                manager.active[active.name] = active

                reused = asyncio.run(manager.start_model("qwen-low"))

                self.assertIs(reused, active)
                self.assertIs(manager.get_active("qwen-low"), active)
                self.assertEqual(manager.get_status("qwen-low"), config.MODEL_STATUS_LOADED)
                self.assertEqual(list(manager.active), ["qwen-xhigh"])
            finally:
                mm_module.registry = old_registry

    def test_command_equivalence_does_not_merge_unrelated_aliases_or_replicas(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as model_file:
            configs = {
                "plain-a": {"file": model_file.name},
                "plain-b": {"file": model_file.name},
                "reasoning-a": {
                    "file": model_file.name,
                    "replica_peers": ["reasoning-a-copy"],
                    "extra-args": ["--chat-template-kwargs", '{"reasoning_effort":"low"}'],
                },
                "reasoning-b": {
                    "file": model_file.name,
                    "replica_peers": ["reasoning-b-copy"],
                    "extra-args": ["--chat-template-kwargs", '{"reasoning_effort":"high"}'],
                },
            }

            class FakeRegistry:
                def get(self, name):
                    return configs.get(name)

                def get_family_defaults(self, family):
                    return {}

                def get_fixed_gpu(self, name):
                    return None

            class FakeActive:
                def __init__(self, name):
                    self.name = name
                    self.cfg = configs[name]

                def is_running(self):
                    return True

            old_registry = mm_module.registry
            try:
                mm_module.registry = FakeRegistry()
                manager = entrypoint.ModelManager(gpu_count=2)
                manager.active["plain-a"] = FakeActive("plain-a")
                self.assertEqual(manager._compatible_active_entry("plain-b"), (None, None))

                manager.active = {"reasoning-a": FakeActive("reasoning-a")}
                self.assertEqual(manager._compatible_active_entry("reasoning-b"), (None, None))

                sharded = dict(configs["reasoning-b"], **{"gpu-ids": [0, 1]})
                configs["reasoning-sharded"] = sharded
                self.assertEqual(manager._compatible_active_entry("reasoning-sharded"), (None, None))
            finally:
                mm_module.registry = old_registry

    def test_webui_cache_id_does_not_enable_legacy_history_recording(self):
        request = FakeRequest(headers={"x-grimoire-kv-conversation-id": "conv-cache"})
        payload = {"messages": []}

        history_id = entrypoint._history_conversation_id(request, payload)

        self.assertIsNone(history_id)
        self.assertEqual(entrypoint._kv_conversation_id(request, history_id), "conv-cache")

    def test_pinning_shared_alias_does_not_stop_process_owner(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as model_file:
            configs = {
                "reasoning-base": {
                    "file": model_file.name,
                    "extra-args": ["--chat-template-kwargs", '{"reasoning_effort":"high"}'],
                },
                "reasoning-low": {
                    "file": model_file.name,
                    "extra-args": ["--chat-template-kwargs", '{"reasoning_effort":"low"}'],
                },
            }

            class FakeRegistry:
                def resolve(self, name):
                    return name if name in configs else None

                def get(self, name):
                    return configs.get(name)

                def get_family_defaults(self, family):
                    return {}

                def get_fixed_gpu(self, name):
                    return None

                def is_fixed(self, name):
                    return False

            class FakeActive:
                name = "reasoning-base"
                cfg = configs[name]
                gpu = 0
                gpus = (0,)
                status = config.MODEL_STATUS_LOADED

                def __init__(self):
                    self.running = True
                    self.stop_calls = 0

                def is_running(self):
                    return self.running

                def stop(self):
                    self.stop_calls += 1
                    self.running = False

            with patch.object(mm_module, "registry", FakeRegistry()):
                manager = entrypoint.ModelManager(gpu_count=2)
                owner = FakeActive()
                manager.active[owner.name] = owner
                self.assertIs(manager.get_active("reasoning-low"), owner)

                active, metadata = asyncio.run(manager.pin_model("reasoning-low", 1))

                self.assertIsNone(active)
                self.assertIsNone(metadata["gpu"])
                self.assertEqual(metadata["pinned_gpu"], 1)
                self.assertEqual(owner.stop_calls, 0)
                self.assertTrue(owner.is_running())
                self.assertEqual(list(manager.active), ["reasoning-base"])

                owner.running = False
                self.assertEqual(manager._incumbents_on(0), [])

    def test_proxy_headers_strip_credentials_and_hop_by_hop_headers(self):
        headers = entrypoint._backend_request_headers({
            "authorization": "Bearer secret",
            "x-grimoire-token": "secret",
            "cookie": "gw_session=secret",
            "host": "chat.lost.plus",
            "content-length": "123",
            "content-type": "application/json",
        })
        self.assertEqual(headers, {"content-type": "application/json"})

    def test_registry_reads_seed_but_saves_to_state_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state" / "models.json"
            seed_path = Path(tmp) / "seed.json"
            seed_path.write_text(json.dumps({"models": {"seed-model": {"file": "seed.gguf"}}, "fixed": {}}))

            registry = ModelRegistry(path=str(state_path), seed_path=str(seed_path))
            self.assertEqual(registry.list_all(), ["seed-model"])
            self.assertFalse(state_path.exists())

            registry.add("new-model", {"file": "new.gguf"})
            saved = json.loads(state_path.read_text())
            self.assertIn("seed-model", saved["models"])
            self.assertIn("new-model", saved["models"])

    def test_stop_model_resolves_alias_before_stopping(self):
        class FakeRegistry:
            def resolve(self, name):
                return "canonical" if name == "alias" else name

        class FakeActive:
            def __init__(self):
                self.stopped = False

            def is_running(self):
                return True

            def stop(self):
                self.stopped = True

        old_registry = mm_module.registry
        try:
            mm_module.registry = FakeRegistry()
            manager = entrypoint.ModelManager(gpu_count=1)
            active = FakeActive()
            manager.active["canonical"] = active
            stopped = asyncio.run(manager.stop_model("alias"))
            self.assertTrue(stopped)
            self.assertTrue(active.stopped)
            self.assertNotIn("canonical", manager.active)
        finally:
            mm_module.registry = old_registry

    def test_start_model_rolls_back_oldest_eviction_when_replacement_fails(self):
        class FakeRegistry:
            def resolve(self, name):
                return name

            def get(self, name):
                return {"file": "replacement.gguf"}

            def validate(self, name, gpu_count=None):
                return True, "OK"

            def get_fixed_gpu(self, name):
                return None

            def is_fixed(self, name):
                return False

        class FakeIncumbent:
            def __init__(self):
                self.name = "incumbent"
                self.cfg = {"file": "incumbent.gguf"}
                self.gpu = 0
                self.port = 8001
                self.backend_type = "llama"
                self.started = datetime.now(timezone.utc)
                self.stop_calls = 0
                self.restarted = 0
                self.status = None

            def stop(self):
                self.stop_calls += 1

            def is_running(self):
                return True

        async def fake_start_active_model(active):
            if active.name == "replacement":
                raise RuntimeError("replacement boom")
            active.restarted += 1

        old_registry = mm_module.registry
        try:
            mm_module.registry = FakeRegistry()
            manager = entrypoint.ModelManager(gpu_count=1)
            incumbent = FakeIncumbent()
            manager.active[incumbent.name] = incumbent

            with patch.object(manager, "_start_active_model", side_effect=fake_start_active_model):
                with self.assertRaises(RuntimeError) as cm:
                    asyncio.run(manager.start_model("replacement"))

            self.assertIn("replacement boom", str(cm.exception))
            self.assertIs(manager.active.get("incumbent"), incumbent)
            self.assertNotIn("replacement", manager.active)
            self.assertEqual(incumbent.stop_calls, 1)
            self.assertEqual(incumbent.restarted, 1)
        finally:
            mm_module.registry = old_registry

    def test_failed_replacement_stop_stays_tracked_as_failed(self):
        class FakeRegistry:
            def resolve(self, name):
                return name

            def get(self, name):
                return {"file": "replacement.gguf"}

            def validate(self, name, gpu_count=None):
                return True, "OK"

            def get_fixed_gpu(self, name):
                return None

            def is_fixed(self, name):
                return False

        class FakeIncumbent:
            def __init__(self):
                self.name = "incumbent"
                self.cfg = {"file": "incumbent.gguf"}
                self.gpu = 0
                self.port = 8001
                self.backend_type = "llama"
                self.started = datetime.now(timezone.utc)

            def stop(self):
                return None

            def is_running(self):
                return True

        class FakeReplacement:
            def __init__(self, name, cfg, port, gpu):
                self.name = name
                self.cfg = cfg
                self.port = port
                self.gpu = gpu
                self.backend_type = "llama"
                self.status = None
                self.stop_calls = 0

            def stop(self):
                self.stop_calls += 1
                raise RuntimeError("stop boom")

            def is_running(self):
                return True

        async def fake_start_active_model(active):
            raise RuntimeError("replacement boom")

        old_registry = mm_module.registry
        try:
            mm_module.registry = FakeRegistry()
            manager = entrypoint.ModelManager(gpu_count=1)
            manager.active["incumbent"] = FakeIncumbent()

            with patch.object(mm_module, "ActiveModel", FakeReplacement), \
                 patch.object(manager, "_start_active_model", side_effect=fake_start_active_model):
                with self.assertRaises(RuntimeError) as cm:
                    asyncio.run(manager.start_model("replacement"))

            self.assertIn("replacement boom", str(cm.exception))
            self.assertIn("failed to stop replacement: stop boom", str(cm.exception))
            failed = manager.active.get("replacement")
            self.assertIsNotNone(failed)
            self.assertEqual(failed.status, config.MODEL_STATUS_FAILED)
            self.assertEqual(failed.stop_calls, 1)
        finally:
            mm_module.registry = old_registry

    def test_failed_incumbent_cleanup_stays_tracked_when_rollback_restart_fails(self):
        class FakeRegistry:
            def resolve(self, name):
                return name

            def get(self, name):
                return {"file": "replacement.gguf"}

            def validate(self, name, gpu_count=None):
                return True, "OK"

            def get_fixed_gpu(self, name):
                return None

            def is_fixed(self, name):
                return False

        class FakeIncumbent:
            def __init__(self):
                self.name = "incumbent"
                self.cfg = {"file": "incumbent.gguf"}
                self.gpu = 0
                self.port = 8001
                self.backend_type = "llama"
                self.started = datetime.now(timezone.utc)
                self.stop_calls = 0
                self.restart_calls = 0
                self.status = None

            def stop(self):
                self.stop_calls += 1
                if self.stop_calls >= 2:
                    raise RuntimeError("incumbent stop boom")

            def is_running(self):
                return True

        async def fake_start_active_model(active):
            if active.name == "replacement":
                raise RuntimeError("replacement boom")
            active.restart_calls += 1
            raise RuntimeError("restart boom")

        old_registry = mm_module.registry
        try:
            mm_module.registry = FakeRegistry()
            manager = entrypoint.ModelManager(gpu_count=1)
            incumbent = FakeIncumbent()
            manager.active[incumbent.name] = incumbent

            with patch.object(manager, "_start_active_model", side_effect=fake_start_active_model):
                with self.assertRaises(RuntimeError) as cm:
                    asyncio.run(manager.start_model("replacement"))

            self.assertIn("replacement boom", str(cm.exception))
            self.assertIn("rollback failed for evicted incumbents", str(cm.exception))
            self.assertIn("failed to stop incumbent: incumbent stop boom", str(cm.exception))
            failed = manager.active.get("incumbent")
            self.assertIs(failed, incumbent)
            self.assertEqual(failed.status, config.MODEL_STATUS_FAILED)
            self.assertEqual(failed.restart_calls, 1)
            self.assertEqual(failed.stop_calls, 2)
        finally:
            mm_module.registry = old_registry

    def test_usage_is_recorded_from_tail_beyond_history_capture_limit(self):
        class FakeUsageStore:
            def __init__(self):
                self.records = []

            def record(self, *args, **kwargs):
                self.records.append((args, kwargs))

        async def stream():
            yield b"x" * 128 + b"\n\n"
            yield b'data: {"usage":{"prompt_tokens":3,"completion_tokens":4}}\n\n'

        async def consume(async_iter):
            return [chunk async for chunk in async_iter]

        old_usage_store = entrypoint.usage_store
        old_history_capture = entrypoint.MAX_HISTORY_CAPTURE_BYTES
        old_usage_capture = entrypoint.MAX_USAGE_CAPTURE_BYTES
        fake_usage = FakeUsageStore()
        try:
            entrypoint.usage_store = fake_usage
            entrypoint.MAX_HISTORY_CAPTURE_BYTES = 1
            entrypoint.MAX_USAGE_CAPTURE_BYTES = 1024
            chunks = asyncio.run(consume(entrypoint._record_response_stream(
                stream(),
                user_hash="user",
                conversation_id=None,
                model_name="model",
                model_cfg={"cost": {}},
                payload={},
                record_history=False,
            )))
            self.assertEqual(len(chunks), 2)
            self.assertEqual(fake_usage.records[0][0][2:4], (3, 4))
        finally:
            entrypoint.usage_store = old_usage_store
            entrypoint.MAX_HISTORY_CAPTURE_BYTES = old_history_capture
            entrypoint.MAX_USAGE_CAPTURE_BYTES = old_usage_capture

    def test_cache_warm_skipped_for_remote_backend(self):
        from unittest import mock

        called = []

        async def fake_with_fallback(*args, **kwargs):
            called.append((args, kwargs))
            return {"ok": True}

        with mock.patch.object(entrypoint, "require_api", return_value=("sub", "hash")), \
             mock.patch.object(entrypoint.registry, "resolve", return_value="Inkling-2-Mini"), \
             mock.patch.object(entrypoint.registry, "get", return_value={"backend": "vllm-remote"}), \
             mock.patch.object(entrypoint, "_with_fallback", side_effect=fake_with_fallback):
            request = mock.MagicMock()
            request.headers = {"x-grimoire-cache-warm": "1"}
            request.json = mock.AsyncMock(return_value={
                "model": "Inkling-2-Mini",
                "messages": [{"role": "user", "content": "hi"}],
                "n_predict": 0,
                "stream": False,
            })
            resp = asyncio.run(entrypoint.chat_completions(request))
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(json.loads(resp.body), {"status": "skipped", "reason": "remote_backend"})
            self.assertEqual(called, [])

    def test_ingested_model_preserves_source_mmproj(self):
        class FakeRegistry:
            def __init__(self):
                self.added = None
            def get(self, name):
                if name != "gemma-vision":
                    raise AssertionError(name)
                return {
                    "file": "gguf/base.gguf",
                    "mmproj": "gguf/gemma4-mmproj-BF16.gguf",
                    "capabilities": ["completion", "multimodal"],
                    "ctx-size": 120000,
                    "cache-type-k": "turbo4",
                    "cache-type-v": "turbo4",
                }
            def add(self, alias, config):
                self.added = (alias, config)
        fake_registry = FakeRegistry()
        old_registry = registry_routes.registry
        try:
            registry_routes.registry = fake_registry
            registry_routes._ingest_tasks["task-mmproj"] = {
                "alias": "derived-vision",
                "filename": "derived.gguf",
                "load_settings_from": "gemma-vision",
            }
            registry_routes._register_model("task-mmproj")
        finally:
            registry_routes.registry = old_registry
            registry_routes._ingest_tasks.pop("task-mmproj", None)
        alias, config = fake_registry.added
        self.assertEqual(alias, "derived-vision")
        self.assertEqual(config["file"], "gguf/derived.gguf")
        self.assertEqual(config["mmproj"], "gguf/gemma4-mmproj-BF16.gguf")
        self.assertEqual(config["capabilities"], ["completion", "multimodal"])
if __name__ == "__main__":
    unittest.main()
