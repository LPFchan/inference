"""OpenAI-compatible capability metadata derived from registry aliases."""

import json
import tempfile
import unittest
from pathlib import Path

from grimoire.registry import ModelRegistry


class ModelMetadataCapabilityTests(unittest.TestCase):
    def make_registry(self, models, family_defaults=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "models.json"
        path.write_text(
            json.dumps(
                {
                    "models": models,
                    "fixed": {},
                    "family_defaults": family_defaults or {},
                }
            )
        )
        return ModelRegistry(path=str(path), seed_path="")

    def test_input_modalities_preserve_capabilities_for_text_and_multimodal_models(self):
        registry = self.make_registry(
            {
                "text-model": {"capabilities": ["completion"]},
                "vision-model": {"capabilities": ["completion", "multimodal"]},
                "vision-alias": {"capabilities": ["vision"]},
            }
        )

        text = registry.model_metadata("text-model")
        vision = registry.model_metadata("vision-model")
        alias = registry.model_metadata("vision-alias")
        self.assertEqual(text["capabilities"], ["completion"])
        self.assertEqual(text["input_modalities"], ["text"])
        self.assertEqual(vision["capabilities"], ["completion", "multimodal"])
        self.assertEqual(vision["input_modalities"], ["text", "image"])
        self.assertEqual(alias["input_modalities"], ["text", "image"])

    def test_effort_and_strength_aliases_and_unsupported_base(self):
        registry = self.make_registry(
            {
                "qwen-low": {
                    "family": "qwen",
                    "extra-args": ["--chat-template-kwargs", '{"reasoning_effort":"low"}'],
                },
                "muse-high": {
                    "family": "muse",
                    "extra-args": ["--chat-template-kwargs", '{"reasoning_strength":"high"}'],
                },
                "qwen-base": {"family": "qwen"},
            },
            {"qwen": {"extra-args": ["--chat-template-kwargs", '{"preserve_thinking":true}']}},
        )
        self.assertEqual(
            registry.model_metadata("qwen-low")["reasoning"],
            {"supported_efforts": ["low"], "default_effort": "low", "default_enabled": True, "mandatory": True},
        )
        self.assertEqual(
            registry.model_metadata("muse-high")["reasoning"],
            {"supported_efforts": ["high"], "default_effort": "high", "default_enabled": True, "mandatory": True},
        )
        self.assertEqual(
            registry.model_metadata("qwen-base")["reasoning"],
            {"supported": False, "supported_efforts": []},
        )

    def test_vllm_remote_family_reasoning_capabilities(self):
        base = {
            "backend": "vllm-remote",
            "family": "qwen",
            "remote-agent-url": "http://mangchi.tail.lost.plus:9700",
            "remote-url": "http://mangchi.tail.lost.plus:8001",
            "remote-model-id": "qwen-remote",
        }
        supported = self.make_registry(
            {"qwen-remote": base},
            {"qwen": {"vllm-reasoning-efforts": ["xhigh", "medium", "low"], "vllm-default-effort": "xhigh"}},
        )
        self.assertEqual(
            supported.model_metadata("qwen-remote")["reasoning"],
            {"supported_efforts": ["xhigh", "medium", "low"], "default_effort": "xhigh", "default_enabled": True, "mandatory": False},
        )

        unsupported = self.make_registry(
            {"plain-remote": base},
            {"qwen": {"extra-args": ["--chat-template-kwargs", "{}"]}},
        )
        self.assertEqual(
            unsupported.model_metadata("plain-remote")["reasoning"],
            {"supported": False, "supported_efforts": []},
        )

        malformed = self.make_registry({"bad-remote": base}, {"qwen": {"vllm-reasoning-efforts": "xhigh"}})
        self.assertEqual(malformed.model_metadata("bad-remote")["reasoning"], {})

    def test_flash_1214_advertises_distinct_tensorfold_efforts(self):
        path = Path(__file__).resolve().parents[1] / "etc/models.grimoire.json"
        seed = json.loads(path.read_text())
        registry = self.make_registry(seed["models"], seed["family_defaults"])
        model = registry.model_metadata("DeepSeek-V4.1-Flash-1214")
        self.assertEqual(
            model["reasoning"],
            {
                "supported_efforts": ["none", "low", "high", "max"],
                "default_effort": "high",
                "default_enabled": True,
                "mandatory": False,
            },
        )
        self.assertFalse(model["api_only"])
        self.assertEqual(registry.resolve("DeepSeek-V4.1-Flash-1017"), "DeepSeek-V4.1-Flash-1214")

    def test_api_only_metadata_validation_and_v1_models_visibility(self):
        import asyncio
        from unittest.mock import patch

        from fastapi import HTTPException

        from grimoire import config as grimoire_config
        from grimoire.config import MODEL_STATUS_LOADED, MODEL_STATUS_UNLOADED
        from grimoire.routes import models as models_route
        from grimoire.routes.registry import _validate_model_config

        registry = self.make_registry(
            {
                "public-model": {
                    "backend": "vllm-remote",
                    "remote-url": "http://spark2.tail.lost.plus:8892",
                },
                "hidden-model": {
                    "aliases": ["hidden-alias"],
                    "backend": "vllm-remote",
                    "remote-url": "http://spark2.tail.lost.plus:8891",
                    "api-only": True,
                    "fallback": {"remote-url": "https://opencode.ai/zen/go"},
                },
                "fallback-down": {
                    "backend": "vllm-remote",
                    "remote-url": "http://spark2.tail.lost.plus:8891",
                    "fallback": {"remote-url": "https://opencode.ai/zen/go"},
                },
                "fallback-up": {
                    "backend": "vllm-remote",
                    "remote-url": "http://spark2.tail.lost.plus:8894",
                    "fallback": {"remote-url": "https://opencode.ai/zen/go"},
                },
                "fallback-hold": {
                    "backend": "vllm-remote",
                    "remote-url": "http://spark2.tail.lost.plus:8895",
                    "fallback": {"remote-url": "https://opencode.ai/zen/go"},
                },
                "bad-api-only": {
                    "backend": "vllm-remote",
                    "remote-url": "http://spark2.tail.lost.plus:8893",
                    "api-only": "yes",
                },
            }
        )
        self.assertFalse(registry.model_metadata("public-model")["api_only"])
        self.assertTrue(registry.model_metadata("hidden-model")["api_only"])
        self.assertEqual(registry.resolve("hidden-alias"), "hidden-model")
        self.assertEqual(registry.validate("hidden-model"), (True, "OK"))
        valid, reason = registry.validate("bad-api-only")
        self.assertFalse(valid)
        self.assertIn("'api-only'", reason)
        with self.assertRaises(HTTPException) as exc:
            _validate_model_config(
                {
                    "backend": "vllm-remote",
                    "remote-url": "http://spark2.tail.lost.plus:8893",
                    "api-only": "yes",
                }
            )
        self.assertEqual(exc.exception.status_code, 400)

        class _FakeManager:
            async def refresh_remote_statuses(self):
                return {}

            def get_active(self, name):
                return object() if name in {"public-model", "fallback-up", "fallback-hold"} else None

            def get_status(self, name):
                return MODEL_STATUS_LOADED if name in {"public-model", "fallback-up", "fallback-hold"} else MODEL_STATUS_UNLOADED

        api_req = type("Req", (), {"headers": {"user-agent": "curl/8.0"}})()
        chat_app_req = type("Req", (), {"headers": {"user-agent": "LostPlusChat/0.1"}})()
        admin_req = type(
            "Req",
            (),
            {"headers": {"user-agent": "curl/8.0", grimoire_config.INTERNAL_AUTH_ROLE_HEADER: "administrator"}},
        )()

        from grimoire.deps import FallbackTracker

        tracker = FallbackTracker()
        tracker.mark_unreachable("fallback-hold")
        manager = _FakeManager()

        with patch.object(models_route, "require_api", return_value=None):
            api_resp = asyncio.run(
                models_route.get_v1_models(api_req, manager=manager, reg=registry, fallback_tracker=tracker)
            )
            chat_resp = asyncio.run(
                models_route.get_v1_models(chat_app_req, manager=manager, reg=registry, fallback_tracker=tracker)
            )
            admin_resp = asyncio.run(
                models_route.get_v1_models(admin_req, manager=manager, reg=registry, fallback_tracker=tracker)
            )

        api_by_id = {item["id"]: item for item in api_resp["data"]}
        self.assertFalse(api_by_id["public-model"]["api_only"])
        self.assertEqual(api_by_id["public-model"]["status"]["value"], MODEL_STATUS_LOADED)
        self.assertTrue(api_by_id["hidden-model"]["api_only"])
        self.assertEqual(api_by_id["hidden-model"]["status"]["value"], MODEL_STATUS_LOADED)
        # A fallback is api-only only while its own backend is unloaded.
        self.assertFalse(registry.model_metadata("fallback-down")["api_only"])
        self.assertTrue(api_by_id["fallback-down"]["api_only"])
        self.assertEqual(api_by_id["fallback-down"]["status"]["value"], MODEL_STATUS_LOADED)
        self.assertFalse(api_by_id["fallback-up"]["api_only"])
        self.assertEqual(api_by_id["fallback-up"]["status"]["value"], MODEL_STATUS_LOADED)
        # A loaded model inside the fallback hold is still opencode-routed.
        self.assertTrue(api_by_id["fallback-hold"]["api_only"])

        chat_by_id = {item["id"]: item for item in chat_resp["data"]}
        self.assertEqual(chat_by_id["public-model"]["status"]["value"], MODEL_STATUS_LOADED)
        self.assertTrue(chat_by_id["hidden-model"]["api_only"])
        self.assertFalse(chat_by_id["hidden-model"]["active"])
        self.assertEqual(chat_by_id["hidden-model"]["status"]["value"], MODEL_STATUS_UNLOADED)
        self.assertTrue(chat_by_id["fallback-down"]["api_only"])
        self.assertFalse(chat_by_id["fallback-down"]["active"])
        self.assertEqual(chat_by_id["fallback-down"]["status"]["value"], MODEL_STATUS_UNLOADED)
        self.assertFalse(chat_by_id["fallback-up"]["api_only"])
        self.assertTrue(chat_by_id["fallback-up"]["active"])
        self.assertEqual(chat_by_id["fallback-up"]["status"]["value"], MODEL_STATUS_LOADED)
        self.assertTrue(chat_by_id["fallback-hold"]["api_only"])
        self.assertFalse(chat_by_id["fallback-hold"]["active"])
        self.assertEqual(chat_by_id["fallback-hold"]["status"]["value"], MODEL_STATUS_UNLOADED)

        admin_by_id = {item["id"]: item for item in admin_resp["data"]}
        self.assertTrue(admin_by_id["hidden-model"]["api_only"])
        self.assertFalse(admin_by_id["fallback-down"]["api_only"])
        self.assertEqual(admin_by_id["fallback-down"]["status"]["value"], MODEL_STATUS_LOADED)
        self.assertFalse(admin_by_id["fallback-hold"]["api_only"])
        self.assertEqual(admin_by_id["fallback-hold"]["status"]["value"], MODEL_STATUS_LOADED)

    def test_mistral_5_flash_advertises_native_efforts(self):
        path = Path(__file__).resolve().parents[1] / "etc/models.grimoire.json"
        seed = json.loads(path.read_text())
        registry = self.make_registry(seed["models"], seed["family_defaults"])
        model = registry.model_metadata("Mistral-5-Flash-Preview")
        self.assertEqual(
            model["reasoning"],
            {
                "supported_efforts": ["low", "high", "max"],
                "default_effort": "high",
                "default_enabled": True,
                "mandatory": False,
            },
        )
        self.assertEqual(model["capabilities"], ["completion", "multimodal"])
        self.assertEqual(model["input_modalities"], ["text", "image"])

    def test_claude_fable_5_2_advertises_always_on_efforts(self):
        path = Path(__file__).resolve().parents[1] / "etc/models.grimoire.json"
        seed = json.loads(path.read_text())
        registry = self.make_registry(seed["models"], seed["family_defaults"])
        model = registry.model_metadata("Claude-Fable-5.2")
        self.assertEqual(
            model["reasoning"],
            {
                "supported_efforts": ["low", "medium", "high", "xhigh", "max"],
                "default_effort": "high",
                "default_enabled": True,
                "mandatory": False,
            },
        )
        self.assertEqual(model["context"], 1000000)
        self.assertEqual(model["capabilities"], ["completion", "multimodal"])
        self.assertEqual(model["input_modalities"], ["text", "image"])
        self.assertEqual(model["cost"], {"input": 8, "output": 40, "cache_read": 0.2})

    def test_malformed_or_conflicting_reasoning_configuration_is_unknown(self):
        registry = self.make_registry(
            {
                "bad-json": {
                    "extra-args": ["--chat-template-kwargs", '{"reasoning_effort":'],
                },
                "duplicate-key": {
                    "extra-args": [
                        "--chat-template-kwargs",
                        '{"reasoning_effort":"low","reasoning_effort":"high"}',
                    ],
                },
                "both-keys": {
                    "chat-template-kwargs": {
                        "reasoning_effort": "low",
                        "reasoning_strength": "low",
                    }
                },
                "empty": {
                    "chat-template-kwargs": {"reasoning_effort": ""},
                },
            }
        )
        for name in ("bad-json", "duplicate-key", "both-keys", "empty"):
            self.assertEqual(registry.model_metadata(name)["reasoning"], {}, name)


if __name__ == "__main__":
    unittest.main()
