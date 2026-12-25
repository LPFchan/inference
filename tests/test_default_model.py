"""Tests for the automatic virtual 'default' model routing slug."""

import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault(
    "GRIMOIRE_HISTORY_PATH",
    str(Path(tempfile.gettempdir()) / "grimoire-default-test-history.sqlite3"),
)
os.environ.setdefault(
    "GRIMOIRE_USAGE_PATH",
    str(Path(tempfile.gettempdir()) / "grimoire-default-test-usage.sqlite3"),
)
os.environ.setdefault("GRIMOIRE_REGISTRY_SEED_PATH", str(ROOT / "etc" / "models.grimoire.json"))
os.environ.setdefault(
    "GRIMOIRE_REGISTRY_PATH",
    str(Path(tempfile.gettempdir()) / "grimoire-default-test-registry.json"),
)

from fastapi.testclient import TestClient

import grimoire.config as config
import grimoire.entrypoint as entrypoint
import grimoire.model_manager as model_manager_pkg
import grimoire.proxy.llama as llama_proxy
import grimoire.routes.models as models_routes
import grimoire.routes.registry as registry_routes
from grimoire.model_manager.active_model import ActiveModel
from grimoire.model_manager.manager import ModelManager
from grimoire.registry import ModelRegistry


class _FakeUpstream:
    def __init__(self, body: bytes, *, status_code: int = 200, content_type: str = "application/json"):
        self.status_code = status_code
        self.headers = {"content-type": content_type}
        self._body = body
        self.closed = False

    async def aiter_raw(self):
        yield self._body

    async def aclose(self):
        self.closed = True


class DefaultModelSlugTests(unittest.TestCase):
    def _make_registry(self, models, *, default=None, family_defaults=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "models.json"
        payload = {
            "models": models,
            "fixed": {},
            "family_defaults": family_defaults or {},
        }
        if default is not None:
            payload["default"] = default
        path.write_text(json.dumps(payload))
        return ModelRegistry(path=str(path), seed_path="")

    def _make_remote_active(
        self,
        name: str,
        cfg: dict,
        *,
        status: str = config.MODEL_STATUS_LOADED,
        started: datetime | None = None,
        running: bool = True,
    ) -> ActiveModel:
        active = ActiveModel(name, cfg, port=None, gpu=None)
        active.remote_running = running
        active.status = status
        if started is not None:
            active.started = started
        return active

    def test_seed_configures_deepseek_as_default_target(self):
        seed = json.loads((ROOT / "etc" / "models.grimoire.json").read_text())
        self.assertEqual(seed.get("default"), "DeepSeek-V4.1-Flash-1214")

    def test_registry_default_target_crud_and_reserved_name(self):
        reg = self._make_registry(
            {
                "chat-a": {
                    "backend": "vllm-remote",
                    "remote-url": "http://host-a:8001",
                    "capabilities": ["completion"],
                },
                "embed-a": {
                    "file": "gguf/embed.gguf",
                    "capabilities": ["embedding"],
                },
            }
        )
        self.assertIsNone(reg.get_default_target())
        self.assertEqual(reg.set_default_target("chat-a"), "chat-a")
        self.assertEqual(reg.get_default_target(), "chat-a")

        with self.assertRaises(ValueError):
            reg.set_default_target("embed-a")
        with self.assertRaises(ValueError):
            reg.set_default_target("default")
        with self.assertRaises(KeyError):
            reg.set_default_target("missing-model")
        with self.assertRaises(ValueError):
            reg.add("default", {"backend": "vllm-remote", "remote-url": "http://x:1"})

        # Removing the preferred model clears the default pointer cleanly.
        reg.remove("chat-a")
        self.assertIsNone(reg.get_default_target())

    def test_resolve_default_model_prefers_target_then_automatic_online(self):
        reg = self._make_registry(
            {
                "Mistral-5-Flash-Preview": {
                    "backend": "vllm-remote",
                    "remote-url": "http://spark2:8892",
                    "capabilities": ["completion", "multimodal"],
                },
                "Qwen4-35B-A3B": {
                    "backend": "vllm-remote",
                    "remote-url": "http://qwen4-llama:18001",
                    "capabilities": ["completion", "multimodal"],
                },
                "Step-5-Preview": {
                    "backend": "vllm-remote",
                    "remote-url": "http://spark2:8890",
                    "capabilities": ["completion"],
                },
                "DeepSeek-API": {
                    "backend": "vllm-remote",
                    "remote-url": "http://spark2:8891",
                    "capabilities": ["completion"],
                    "api-only": True,
                },
                "Hosted-API": {
                    "backend": "vllm-remote",
                    "remote-url": "https://api.example.com",
                    "remote-api-key-env": "EXAMPLE_KEY",
                    "capabilities": ["completion"],
                },
                "eastself-embedder-0.6B": {
                    "file": "gguf/embed.gguf",
                    "capabilities": ["embedding"],
                },
            },
            default="Mistral-5-Flash-Preview",
        )
        mgr = ModelManager(gpu_count=2)
        t0 = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)

        with patch.object(model_manager_pkg, "registry", reg):
            # Nothing online yet.
            self.assertIsNone(mgr.resolve_default_model())

            # Embedder and hosted API alone are not eligible hardware completion models.
            mgr.active["eastself-embedder-0.6B"] = ActiveModel(
                "eastself-embedder-0.6B", reg.get("eastself-embedder-0.6B"), port=8001, gpu=0
            )
            mgr.active["eastself-embedder-0.6B"].status = config.MODEL_STATUS_LOADED
            mgr.active["eastself-embedder-0.6B"].is_running = lambda: True
            mgr.active["Hosted-API"] = self._make_remote_active("Hosted-API", reg.get("Hosted-API"), started=t0)
            self.assertIsNone(mgr.resolve_default_model())

            # When preferred is offline, picks whatever completion model is online.
            mgr.active["DeepSeek-API"] = self._make_remote_active(
                "DeepSeek-API", reg.get("DeepSeek-API"), started=t0 + timedelta(minutes=2)
            )
            self.assertEqual(mgr.resolve_default_model(), "DeepSeek-API")

            # Non-api-only model beats api-only model even if started earlier.
            mgr.active["Qwen4-35B-A3B"] = self._make_remote_active(
                "Qwen4-35B-A3B", reg.get("Qwen4-35B-A3B"), started=t0 + timedelta(minutes=1)
            )
            self.assertEqual(mgr.resolve_default_model(), "Qwen4-35B-A3B")

            # Most recently started non-api-only model wins when preferred is offline.
            mgr.active["Step-5-Preview"] = self._make_remote_active(
                "Step-5-Preview", reg.get("Step-5-Preview"), started=t0 + timedelta(minutes=5)
            )
            self.assertEqual(mgr.resolve_default_model(), "Step-5-Preview")

            # Preferred model wins whenever it is online.
            mgr.active["Mistral-5-Flash-Preview"] = self._make_remote_active(
                "Mistral-5-Flash-Preview", reg.get("Mistral-5-Flash-Preview"), started=t0
            )
            self.assertEqual(mgr.resolve_default_model(), "Mistral-5-Flash-Preview")

            # Mirror twins are never returned.
            twin = self._make_remote_active(
                "Qwen4-35B-A3B@mirror", reg.get("Qwen4-35B-A3B"), started=t0 + timedelta(minutes=10)
            )
            twin.twin_of = "Qwen4-35B-A3B"
            mgr.active["Qwen4-35B-A3B@mirror"] = twin
            self.assertEqual(
                mgr.resolve_default_model(exclude={"Mistral-5-Flash-Preview"}),
                "Step-5-Preview",
            )

    def test_v1_models_status_registry_default_and_chat_routing(self):
        reg = self._make_registry(
            {
                "Mistral-5-Flash-Preview": {
                    "backend": "vllm-remote",
                    "family": "mistral",
                    "remote-url": "http://spark2.invalid:8892",
                    "backend-model-id": "Mistral-5-Flash-Preview",
                    "capabilities": ["completion", "multimodal"],
                    "ctx-size": 262144,
                },
                "Step-5-Preview": {
                    "backend": "vllm-remote",
                    "family": "step",
                    "remote-url": "http://spark2.invalid:8890",
                    "backend-model-id": "Step-5-Preview",
                    "capabilities": ["completion"],
                    "ctx-size": 409600,
                },
            },
            default="Mistral-5-Flash-Preview",
            family_defaults={
                "mistral": {
                    "vllm-reasoning-efforts": ["low", "high", "max"],
                    "vllm-default-effort": "high",
                },
                "step": {
                    "vllm-reasoning-efforts": ["low", "medium", "high"],
                    "vllm-default-effort": "medium",
                },
            },
        )
        mgr = ModelManager(gpu_count=2)
        t0 = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
        mgr.active["Mistral-5-Flash-Preview"] = self._make_remote_active(
            "Mistral-5-Flash-Preview", reg.get("Mistral-5-Flash-Preview"), started=t0
        )

        auth = {
            config.INTERNAL_AUTH_SUB_HEADER: "test-user",
            config.INTERNAL_AUTH_ROLE_HEADER: "administrator",
        }
        client = TestClient(entrypoint.app)

        with (
            patch.object(model_manager_pkg, "registry", reg),
            patch.object(entrypoint, "registry", reg),
            patch.object(entrypoint, "manager", mgr),
            patch.object(models_routes, "registry", reg),
            patch.object(models_routes, "_get_manager", return_value=mgr),
            # /v1/models probes remotes on every list. Keep this fixture's simulated availability.
            patch.object(mgr, "refresh_remote_statuses", new_callable=AsyncMock),
            patch.object(registry_routes, "registry", reg),
            patch.object(registry_routes, "_get_manager", return_value=mgr),
            patch.object(llama_proxy, "registry", reg),
        ):
            # /v1/models advertises 'default' as api_only inheriting Mistral's capabilities.
            v1_resp = client.get("/v1/models", headers=auth)
            self.assertEqual(v1_resp.status_code, 200)
            by_id = {item["id"]: item for item in v1_resp.json()["data"]}
            self.assertIn("default", by_id)
            default_item = by_id["default"]
            self.assertTrue(default_item["api_only"])
            self.assertTrue(default_item["active"])
            self.assertEqual(default_item["status"]["value"], config.MODEL_STATUS_LOADED)
            self.assertEqual(default_item["resolved_model"], "Mistral-5-Flash-Preview")
            self.assertEqual(default_item["context"], 262144)
            self.assertEqual(default_item["input_modalities"], ["text", "image"])
            self.assertEqual(default_item["reasoning"]["supported_efforts"], ["low", "high", "max"])

            # Legacy Chat.app hides 'default' as unloaded/inactive.
            legacy_resp = client.get(
                "/v1/models",
                headers={**auth, "user-agent": "LostPlusChat/0.1"},
            )
            legacy_default = {item["id"]: item for item in legacy_resp.json()["data"]}["default"]
            self.assertFalse(legacy_default["active"])
            self.assertEqual(legacy_default["status"]["value"], config.MODEL_STATUS_UNLOADED)

            # /status reports preferred + resolved default.
            status_resp = client.get("/status", headers=auth)
            self.assertEqual(status_resp.status_code, 200)
            self.assertEqual(
                status_resp.json()["default"],
                {"preferred": "Mistral-5-Flash-Preview", "resolved": "Mistral-5-Flash-Preview"},
            )

            # PUT /registry/model/default is rejected as reserved.
            reserved = client.put(
                "/registry/model/default",
                headers=auth,
                json={"backend": "vllm-remote", "remote-url": "http://spark2.invalid:8892"},
            )
            self.assertEqual(reserved.status_code, 400)

            # PUT /registry/default updates preferred target and accepts null to clear.
            upd = client.put("/registry/default", headers=auth, json={"model": "Step-5-Preview"})
            self.assertEqual(upd.status_code, 200)
            self.assertEqual(
                upd.json(),
                {"preferred": "Step-5-Preview", "resolved": "Mistral-5-Flash-Preview"},
            )
            clr = client.put("/registry/default", headers=auth, json={"model": None})
            self.assertEqual(clr.status_code, 200)
            self.assertEqual(
                clr.json(),
                {"preferred": None, "resolved": "Mistral-5-Flash-Preview"},
            )

            # POST /v1/chat/completions with model="default" forwards to active backend,
            # echoes "model": "default", sets x-grimoire-resolved-model, and records real model usage.
            sent_payloads = []
            recorded_usage = []

            class _FakeClient:
                def build_request(self, method, url, headers=None, params=None, json=None, content=None):
                    return {"method": method, "url": url, "json": json}

            async def _fake_send(_client, req, _request):
                sent_payloads.append(req)
                body = json.dumps(
                    {
                        "id": "chatcmpl-1",
                        "model": "Mistral-5-Flash-Preview",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                    }
                ).encode()
                return _FakeUpstream(body)

            with (
                patch.object(llama_proxy, "get_proxy_client", return_value=_FakeClient()),
                patch.object(llama_proxy, "send_while_connected", side_effect=_fake_send),
                patch.object(
                    entrypoint.usage_store,
                    "record",
                    side_effect=lambda *args, **kwargs: recorded_usage.append((args, kwargs)),
                ),
            ):
                resp = client.post(
                    "/v1/chat/completions",
                    headers=auth,
                    json={"model": "default", "messages": [{"role": "user", "content": "hi"}], "stream": False},
                )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers.get("x-grimoire-resolved-model"), "Mistral-5-Flash-Preview")
            self.assertEqual(resp.json()["model"], "default")
            self.assertEqual(sent_payloads[0]["json"]["model"], "Mistral-5-Flash-Preview")
            self.assertEqual(recorded_usage[0][0][1], "Mistral-5-Flash-Preview")

            # Streaming SSE also echoes "model": "default" and exposes x-grimoire-resolved-model.
            async def _fake_stream_send(_client, req, _request):
                chunk = (
                    b'data: {"id":"chatcmpl-s1","model":"Mistral-5-Flash-Preview",'
                    b'"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                return _FakeUpstream(chunk, content_type="text/event-stream")

            with (
                patch.object(llama_proxy, "get_proxy_client", return_value=_FakeClient()),
                patch.object(llama_proxy, "send_while_connected", side_effect=_fake_stream_send),
            ):
                s_resp = client.post(
                    "/v1/chat/completions",
                    headers=auth,
                    json={"model": "default", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                )
            self.assertEqual(s_resp.status_code, 200)
            self.assertEqual(s_resp.headers.get("x-grimoire-resolved-model"), "Mistral-5-Flash-Preview")
            first_event = next(
                line for line in s_resp.text.splitlines() if line.startswith("data: ") and line != "data: [DONE]"
            )
            self.assertEqual(json.loads(first_event.removeprefix("data: "))["model"], "default")

            # Hardware swap: Mistral goes unreachable, refresh discovers Step-5-Preview, request succeeds.
            sent_payloads.clear()

            async def _fake_refresh():
                mgr.active["Mistral-5-Flash-Preview"].remote_running = False
                mgr.active["Mistral-5-Flash-Preview"].status = config.MODEL_STATUS_UNLOADED
                mgr.active["Step-5-Preview"] = self._make_remote_active(
                    "Step-5-Preview",
                    reg.get("Step-5-Preview"),
                    started=t0 + timedelta(minutes=5),
                )
                return {
                    "Mistral-5-Flash-Preview": config.MODEL_STATUS_UNLOADED,
                    "Step-5-Preview": config.MODEL_STATUS_LOADED,
                }

            async def _swap_send(_client, req, _request):
                sent_payloads.append(req)
                if "8892" in req["url"]:
                    raise httpx.ConnectError("connection refused")
                body = json.dumps(
                    {
                        "id": "chatcmpl-2",
                        "model": "Step-5-Preview",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "from step"}}],
                    }
                ).encode()
                return _FakeUpstream(body)

            with (
                patch.object(mgr, "refresh_remote_statuses", side_effect=_fake_refresh),
                patch.object(llama_proxy, "get_proxy_client", return_value=_FakeClient()),
                patch.object(llama_proxy, "send_while_connected", side_effect=_swap_send),
            ):
                swap_resp = client.post(
                    "/v1/chat/completions",
                    headers=auth,
                    json={"model": "default", "messages": [{"role": "user", "content": "hello"}], "stream": False},
                )
            self.assertEqual(swap_resp.status_code, 200)
            self.assertEqual(swap_resp.headers.get("x-grimoire-resolved-model"), "Step-5-Preview")
            self.assertEqual(swap_resp.json()["model"], "default")
            self.assertEqual(len(sent_payloads), 2)
            self.assertIn("8890", sent_payloads[1]["url"])

            # /v1/responses and /v1/completions also route 'default' cleanly.
            sent_payloads.clear()
            with (
                patch.object(entrypoint, "get_proxy_client", return_value=_FakeClient()),
                patch.object(entrypoint, "send_while_connected", side_effect=_swap_send),
            ):
                r_resp = client.post(
                    "/v1/responses",
                    headers=auth,
                    json={"model": "default", "input": "ping"},
                )
                c_resp = client.post(
                    "/v1/completions",
                    headers=auth,
                    json={"model": "default", "prompt": "ping"},
                )
            self.assertEqual(r_resp.status_code, 200)
            self.assertEqual(r_resp.headers.get("x-grimoire-resolved-model"), "Step-5-Preview")
            self.assertEqual(c_resp.status_code, 200)
            self.assertEqual(c_resp.headers.get("x-grimoire-resolved-model"), "Step-5-Preview")

            # A loading-only remote model is advertised as loading on /v1/models,
            # but inference/props autoload do not select or restart it.
            mgr.active.clear()
            mgr.active["Mistral-5-Flash-Preview"] = self._make_remote_active(
                "Mistral-5-Flash-Preview",
                reg.get("Mistral-5-Flash-Preview"),
                status=config.MODEL_STATUS_LOADING,
                started=t0,
            )
            with (
                patch.object(mgr, "refresh_remote_statuses", new=AsyncMock(return_value={})),
                patch.object(mgr, "start_model", new=AsyncMock()) as start_spy,
            ):
                loading_chat = client.post(
                    "/v1/chat/completions",
                    headers=auth,
                    json={"model": "default", "messages": [{"role": "user", "content": "hi"}]},
                )
                loading_props = client.get("/props", params={"model": "default"}, headers=auth)
                loading_props_no_autoload = client.get(
                    "/props",
                    params={"model": "default", "autoload": "false"},
                    headers=auth,
                )
                v1_loading = client.get("/v1/models", headers=auth)
            self.assertEqual(loading_chat.status_code, 503)
            self.assertEqual(loading_props.status_code, 503)
            self.assertEqual(loading_props_no_autoload.status_code, 200)
            self.assertEqual(
                loading_props_no_autoload.json()["default_generation_settings"]["n_ctx"],
                262144,
            )
            start_spy.assert_not_called()
            default_loading = {item["id"]: item for item in v1_loading.json()["data"]}["default"]
            self.assertEqual(default_loading["status"]["value"], config.MODEL_STATUS_LOADING)
            self.assertEqual(default_loading["resolved_model"], "Mistral-5-Flash-Preview")

            # When nothing is online even after remote refresh, returns 503 without cold-loading.
            mgr.active.clear()
            with patch.object(mgr, "refresh_remote_statuses", new=AsyncMock(return_value={})):
                offline_resp = client.post(
                    "/v1/chat/completions",
                    headers=auth,
                    json={"model": "default", "messages": [{"role": "user", "content": "hi"}]},
                )
                props_offline = client.get(
                    "/props",
                    params={"model": "default", "autoload": "false"},
                    headers=auth,
                )
                v1_offline = client.get("/v1/models", headers=auth)
            self.assertEqual(offline_resp.status_code, 503)
            self.assertEqual(props_offline.status_code, 200)
            default_offline = {item["id"]: item for item in v1_offline.json()["data"]}["default"]
            self.assertFalse(default_offline["active"])
            self.assertEqual(default_offline["status"]["value"], config.MODEL_STATUS_UNLOADED)
            self.assertIsNone(default_offline["resolved_model"])

    def test_preferred_default_with_fallback_resolves_and_routes_while_primary_offline(self):
        reg = self._make_registry(
            {
                "DeepSeek-V4.1-Flash-1214": {
                    "backend": "vllm-remote",
                    "family": "deepseek-v4.1",
                    "remote-url": "http://spark2.invalid:8891",
                    "backend-model-id": "DeepSeek-V4.1-Flash-1214",
                    "capabilities": ["completion", "multimodal"],
                    "ctx-size": 400000,
                    "startup-timeout": 2,
                    "fallback": {
                        "remote-url": "https://opencode.invalid/zen/go",
                        "remote-api-key-env": "OPENCODE_GO_API_KEY",
                        "remote-session-header": "x-opencode-session",
                        "backend-model-id": "deepseek-v4.1-flash",
                    },
                },
                "intangerine-gemma4-12b-v6": {
                    "backend": "vllm-remote",
                    "family": "gemma4",
                    "remote-url": "http://local-gpu.invalid:8001",
                    "backend-model-id": "intangerine-gemma4-12b-v6",
                    "capabilities": ["completion", "multimodal"],
                    "ctx-size": 131072,
                },
            },
            default="DeepSeek-V4.1-Flash-1214",
        )
        mgr = ModelManager(gpu_count=2)
        t0 = datetime(2026, 12, 25, 9, 0, tzinfo=timezone.utc)
        mgr.active["intangerine-gemma4-12b-v6"] = self._make_remote_active(
            "intangerine-gemma4-12b-v6",
            reg.get("intangerine-gemma4-12b-v6"),
            started=t0,
        )

        auth = {
            config.INTERNAL_AUTH_SUB_HEADER: "test-user",
            config.INTERNAL_AUTH_ROLE_HEADER: "administrator",
        }
        client = TestClient(entrypoint.app)
        sent_requests = []

        class _FakeClient:
            def build_request(self, method, url, headers=None, params=None, json=None, content=None):
                return {"method": method, "url": url, "headers": headers or {}, "json": json}

        async def _fake_send(_client, req, _request):
            sent_requests.append(req)
            body = json.dumps(
                {
                    "id": "chatcmpl-fb",
                    "model": req["json"]["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "from fallback"}}],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 3},
                }
            ).encode()
            return _FakeUpstream(body)

        async def _unreachable_start(name, replica=None, *, evict=True):
            if name == "DeepSeek-V4.1-Flash-1214":
                raise httpx.ConnectError("connection refused")
            return mgr.active[name]

        with (
            patch.dict(os.environ, {"OPENCODE_GO_API_KEY": "test-opencode-key"}),
            patch.object(model_manager_pkg, "registry", reg),
            patch.object(entrypoint, "registry", reg),
            patch.object(entrypoint, "manager", mgr),
            patch.object(entrypoint, "_fallback_until", {}),
            patch.object(models_routes, "registry", reg),
            patch.object(models_routes, "_get_manager", return_value=mgr),
            patch.object(mgr, "refresh_remote_statuses", new_callable=AsyncMock),
            patch.object(mgr, "start_replica", side_effect=_unreachable_start),
            patch.object(mgr, "start_model", side_effect=_unreachable_start),
            patch.object(registry_routes, "registry", reg),
            patch.object(registry_routes, "_get_manager", return_value=mgr),
            patch.object(llama_proxy, "registry", reg),
            patch.object(llama_proxy, "get_proxy_client", return_value=_FakeClient()),
            patch.object(llama_proxy, "send_while_connected", side_effect=_fake_send),
            patch.object(entrypoint, "get_proxy_client", return_value=_FakeClient()),
            patch.object(entrypoint, "send_while_connected", side_effect=_fake_send),
        ):
            # Even with another local model online, preferred+fallback resolves to DeepSeek.
            self.assertEqual(mgr.resolve_default_model(), "DeepSeek-V4.1-Flash-1214")
            self.assertEqual(
                mgr.resolve_default_model(exclude={"DeepSeek-V4.1-Flash-1214"}),
                "intangerine-gemma4-12b-v6",
            )

            # /status and /registry/default report preferred == resolved == DeepSeek.
            status_resp = client.get("/status", headers=auth)
            self.assertEqual(status_resp.status_code, 200)
            self.assertEqual(
                status_resp.json()["default"],
                {"preferred": "DeepSeek-V4.1-Flash-1214", "resolved": "DeepSeek-V4.1-Flash-1214"},
            )
            reg_default = client.get("/registry/default", headers=auth)
            self.assertEqual(
                reg_default.json(),
                {"preferred": "DeepSeek-V4.1-Flash-1214", "resolved": "DeepSeek-V4.1-Flash-1214"},
            )

            # /v1/models advertises 'default' as loaded (via fallback) with DeepSeek metadata.
            v1_resp = client.get("/v1/models", headers=auth)
            default_item = {item["id"]: item for item in v1_resp.json()["data"]}["default"]
            self.assertEqual(default_item["resolved_model"], "DeepSeek-V4.1-Flash-1214")
            self.assertEqual(default_item["status"]["value"], config.MODEL_STATUS_LOADED)
            self.assertEqual(default_item["context"], 400000)
            self.assertFalse(default_item["active"])

            # /props?model=default returns synthetic props instead of 502 while on fallback.
            props_resp = client.get("/props", params={"model": "default"}, headers=auth)
            self.assertEqual(props_resp.status_code, 200)
            self.assertEqual(props_resp.json()["default_generation_settings"]["n_ctx"], 400000)

            # /v1/chat/completions, /v1/responses, and /v1/completions all route via fallback.
            chat_resp = client.post(
                "/v1/chat/completions",
                headers=auth,
                json={"model": "default", "messages": [{"role": "user", "content": "hi"}], "stream": False},
            )
            self.assertEqual(chat_resp.status_code, 200)
            self.assertEqual(chat_resp.headers.get("x-grimoire-resolved-model"), "DeepSeek-V4.1-Flash-1214")
            self.assertEqual(chat_resp.json()["model"], "default")
            self.assertEqual(sent_requests[-1]["url"], "https://opencode.invalid/zen/go/v1/chat/completions")
            self.assertEqual(sent_requests[-1]["json"]["model"], "deepseek-v4.1-flash")
            self.assertEqual(sent_requests[-1]["headers"].get("authorization"), "Bearer test-opencode-key")

            responses_resp = client.post(
                "/v1/responses",
                headers=auth,
                json={"model": "default", "input": "ping"},
            )
            self.assertEqual(responses_resp.status_code, 200)
            self.assertEqual(responses_resp.headers.get("x-grimoire-resolved-model"), "DeepSeek-V4.1-Flash-1214")
            self.assertEqual(sent_requests[-1]["url"], "https://opencode.invalid/zen/go/v1/responses")
            self.assertEqual(sent_requests[-1]["json"]["model"], "deepseek-v4.1-flash")

            comp_resp = client.post(
                "/v1/completions",
                headers=auth,
                json={"model": "default", "prompt": "ping"},
            )
            self.assertEqual(comp_resp.status_code, 200)
            self.assertEqual(comp_resp.headers.get("x-grimoire-resolved-model"), "DeepSeek-V4.1-Flash-1214")
            self.assertEqual(sent_requests[-1]["url"], "https://opencode.invalid/zen/go/v1/completions")
            self.assertEqual(sent_requests[-1]["json"]["model"], "deepseek-v4.1-flash")

            # If the fallback itself is also unreachable, 'default' fails over to the next online model.
            async def _fallback_down_send(_client, req, _request):
                sent_requests.append(req)
                if "opencode.invalid" in req["url"]:
                    raise httpx.ConnectError("fallback unreachable")
                body = json.dumps(
                    {
                        "id": "chatcmpl-local",
                        "model": "intangerine-gemma4-12b-v6",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "from local"}}],
                    }
                ).encode()
                return _FakeUpstream(body)

            with patch.object(llama_proxy, "send_while_connected", side_effect=_fallback_down_send):
                failover_resp = client.post(
                    "/v1/chat/completions",
                    headers=auth,
                    json={"model": "default", "messages": [{"role": "user", "content": "hi"}], "stream": False},
                )
            self.assertEqual(failover_resp.status_code, 200)
            self.assertEqual(failover_resp.headers.get("x-grimoire-resolved-model"), "intangerine-gemma4-12b-v6")
            self.assertEqual(failover_resp.json()["model"], "default")

            # If fallback credentials are missing, skip the offline preferred fallback
            # and resolve to the available online hardware model instead.
            with patch.dict(os.environ, {"OPENCODE_GO_API_KEY": ""}):
                self.assertEqual(mgr.resolve_default_model(), "intangerine-gemma4-12b-v6")

            # Even when zero local models are active, preferred+fallback still resolves
            # when its credentials are present, and returns None when they are absent.
            mgr.active.clear()
            self.assertEqual(mgr.resolve_default_model(), "DeepSeek-V4.1-Flash-1214")
            with patch.dict(os.environ, {"OPENCODE_GO_API_KEY": ""}):
                self.assertIsNone(mgr.resolve_default_model())


if __name__ == "__main__":
    unittest.main()
