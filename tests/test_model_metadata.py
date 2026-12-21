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
