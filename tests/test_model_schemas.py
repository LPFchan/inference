"""Tests for unified Pydantic v2 model configuration schemas and shared validation."""

import json
from pathlib import Path

import pytest
from fastapi import HTTPException

from grimoire import config, ingest
from grimoire.model_manager import ModelManager
from grimoire.registry import ModelRegistry
from grimoire.routes.registry import _validate_model_config
from grimoire.schemas import ModelConfig, RegistryFile, validate_model_config

ROOT = Path(__file__).resolve().parents[1]


def test_production_models_json_files_parse_with_pydantic_schema():
    files = sorted((ROOT / "etc").glob("models.*.json"))
    assert files, "Expected at least one etc/models.*.json seed file"
    for path in files:
        raw = json.loads(path.read_text(encoding="utf-8"))
        parsed = RegistryFile.model_validate(raw)
        assert set(parsed.models.keys()) == set(raw.get("models", {}).keys())
        for name, cfg in raw.get("models", {}).items():
            model = validate_model_config(cfg)
            assert isinstance(model, ModelConfig), f"{path.name}:{name}"


def test_extra_fields_are_preserved_for_wire_compatibility():
    raw = {
        "file": "gguf/example.gguf",
        "family": "gemma4",
        "capabilities": ["completion", "multimodal"],
        "ctx-size": 131072,
        "custom-metadata": {"owner": "grimoire"},
    }
    parsed = validate_model_config(raw)
    dumped = parsed.model_dump(by_alias=True, exclude_unset=True)
    assert dumped["file"] == "gguf/example.gguf"
    assert dumped["ctx-size"] == 131072
    assert dumped["custom-metadata"] == {"owner": "grimoire"}


@pytest.mark.parametrize(
    "payload,expected_fragment",
    [
        ("not-a-dict", "JSON object"),
        ({}, "'file'"),
        ({"file": ""}, "'file'"),
        ({"file": "m.gguf", "backend": "unknown"}, "Unknown backend"),
        ({"file": "m.gguf", "predict": True}, "'predict'"),
        ({"file": "m.gguf", "predict": 0}, "'predict'"),
        ({"file": "m.gguf", "ctx-size": True}, "'ctx-size'"),
        ({"file": "m.gguf", "ctx-size": "1024"}, "'ctx-size'"),
        ({"file": "m.gguf", "vram-budget-mib": True}, "'vram-budget-mib'"),
        ({"file": "m.gguf", "vram-budget-mib": 0}, "'vram-budget-mib'"),
        ({"file": "m.gguf", "vram-budget-mib": 1.5}, "'vram-budget-mib'"),
        ({"file": "m.gguf", "cache-type-k": "q5_0"}, "'cache-type-k'"),
        ({"file": "m.gguf", "cost": {"input": True}}, "'cost.input'"),
        ({"file": "m.gguf", "cost": {"output": -0.1}}, "'cost.output'"),
        ({"file": "m.gguf", "extra-args": [123]}, "'extra-args'"),
        ({"file": "m.gguf", "accounts": []}, "'accounts'"),
        ({"file": "m.gguf", "accounts": [""]}, "'accounts'"),
        ({"file": "m.gguf", "api-only": "yes"}, "'api-only'"),
        ({"file": "m.gguf", "speculative-type": "mtp"}, "'mtp-head'"),
        ({"file": "m.gguf", "speculative-type": "dflash"}, "dflash"),
        ({"file": "m.gguf", "pflash": True}, "'pflash'"),
        ({"file": "m.gguf", "park-unpark": True}, "'park-unpark'"),
        ({"file": "m.gguf", "gpu-ids": [0]}, "'gpu-ids'"),
        ({"file": "m.gguf", "gpu-ids": [0, True]}, "'gpu-ids'"),
        ({"file": "m.gguf", "gpu-ids": [0, 0]}, "'gpu-ids'"),
        ({"file": "m.gguf", "gpu-ids": [0, 1], "cpu-only": True}, "cpu-only"),
        ({"file": "m.gguf", "gpu-ids": [0, 1], "vram-budget-mib": 1000}, "vram-budget-mib"),
        ({"backend": "vllm-remote", "remote-url": "http://user:pass@host:8000"}, "'remote-url'"),
        ({"backend": "vllm-remote", "remote_url": "http://host:8000"}, "'remote-url'"),
        (
            {
                "backend": "vllm-remote",
                "remote-url": "http://host:8000",
                "remote-agent-url": "http://host:9700",
            },
            "'remote-model-id'",
        ),
        (
            {
                "backend": "vllm-remote",
                "remote-url": "http://host:8000",
                "remote-api-key-env": "",
            },
            "'remote-api-key-env'",
        ),
        (
            {
                "backend": "vllm-remote",
                "remote-url": "http://host:8000",
                "remote-session-header": None,
            },
            "'remote-session-header'",
        ),
        (
            {
                "backend": "vllm-remote",
                "remote-url": "http://host:8000",
                "fallback": {"remote-url": "http://host:8001", "remote-agent-url": "http://host:9700"},
            },
            "'fallback'",
        ),
    ],
)
def test_invalid_configs_rejected_consistently_by_schema_and_route(payload, expected_fragment):
    with pytest.raises(ValueError, match=expected_fragment):
        validate_model_config(payload, gpu_count=2)

    with pytest.raises(HTTPException) as exc_info:
        _validate_model_config(payload, gpu_count=2)
    assert exc_info.value.status_code == 400
    assert expected_fragment in exc_info.value.detail


def test_all_three_validators_enforce_gpu_placement_invariants(tmp_path):
    (tmp_path / "m.gguf").write_bytes(b"weights")
    reg_path = tmp_path / "models.json"
    reg_path.write_text(
        json.dumps(
            {
                "models": {"m": {"file": str(tmp_path / "m.gguf"), "gpu-ids": [0, 1]}},
                "fixed": {"m": 1},
            }
        ),
        encoding="utf-8",
    )
    reg = ModelRegistry(path=str(reg_path), seed_path="")

    ok, msg = reg.validate("m", gpu_count=2)
    assert not ok
    assert "primary" in msg

    with pytest.raises(HTTPException) as exc_info:
        _validate_model_config({"file": "m.gguf", "gpu-ids": [0, 1]}, gpu_count=2, fixed_gpu=1)
    assert exc_info.value.status_code == 400
    assert "primary" in exc_info.value.detail

    manager = ModelManager(gpu_count=2)
    manager._runtime_overrides["m"] = manager._override("m")
    with pytest.raises(ValueError, match="outside range 0-1"):
        manager._validate_effective_config("m", {"file": "m.gguf", "gpu-ids": [0, 2]})


def test_env_helpers_deduplicated_between_config_and_ingest(monkeypatch):
    assert ingest.env_int is config.env_int
    assert ingest.env_bool is config.env_bool

    monkeypatch.setenv("GRIMOIRE_TEST_INT", "42")
    assert config.env_int("GRIMOIRE_TEST_INT", 7) == 42
    monkeypatch.setenv("GRIMOIRE_TEST_INT", "not-an-int")
    assert config.env_int("GRIMOIRE_TEST_INT", 7) == 7

    monkeypatch.setenv("GRIMOIRE_TEST_BOOL", "yes")
    assert config.env_bool("GRIMOIRE_TEST_BOOL", False) is True
    monkeypatch.setenv("GRIMOIRE_TEST_BOOL", "0")
    assert config.env_bool("GRIMOIRE_TEST_BOOL", True) is False
