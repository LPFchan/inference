"""Models limited to some accounts (`accounts` in the registry)."""

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

import grimoire.entrypoint as entrypoint
import grimoire.model_manager as model_manager_pkg
import grimoire.proxy.llama as llama_proxy
import grimoire.routes.models as models_routes
from grimoire import config
from grimoire.model_manager import ActiveModel, ModelManager
from grimoire.registry import ModelRegistry

PRIVATE = {
    "backend": "vllm-remote",
    "remote-url": "https://api.anthropic.com",
    "remote-api-key-env": "TEST_CLAUDE_KEY",
    "backend-model-id": "claude-sonnet-4-6",
    "accounts": ["1"],
    "capabilities": ["completion"],
    "ctx-size": 200000,
}


def _headers(sub, role="administrator"):
    return {config.INTERNAL_AUTH_SUB_HEADER: sub, config.INTERNAL_AUTH_ROLE_HEADER: role}


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_CLAUDE_KEY", "secret")
    registry = ModelRegistry(path=str(tmp_path / "models.json"), seed_path=str(tmp_path / "missing.json"))
    registry.add("Private", dict(PRIVATE))
    manager = ModelManager(gpu_count=1)
    active = ActiveModel("Private", registry.get("Private"), port=None, gpu=None)
    active.remote_running, active.status = True, config.MODEL_STATUS_LOADED
    # The only active model: routes that fall back to "the one that is loaded" land on it.
    manager.active["Private"] = active
    sent = AsyncMock(side_effect=AssertionError("reached the backend"))
    with (
        patch.object(model_manager_pkg, "registry", registry),
        patch.object(entrypoint, "registry", registry),
        patch.object(entrypoint, "manager", manager),
        patch.object(models_routes, "registry", registry),
        patch.object(models_routes, "_get_manager", return_value=manager),
        patch.object(manager, "refresh_remote_statuses", new_callable=AsyncMock),
        patch.object(llama_proxy, "registry", registry),
        patch.object(entrypoint, "_proxy_chat", sent),
        patch.object(entrypoint, "send_while_connected", sent),
        patch.object(entrypoint, "get_proxy_client"),
    ):
        yield TestClient(entrypoint.app), sent


def test_only_the_listed_account_sees_the_model(gateway):
    client, _ = gateway
    ids = lambda sub: {row["id"] for row in client.get("/v1/models", headers=_headers(sub)).json()["data"]}
    assert "Private" in ids("1")
    assert "Private" not in ids("2")
    # Shared by every account's background jobs.
    listing = client.get("/models", headers=_headers("1")).json()
    assert listing["active"] == [] and "Private" in listing["models"]


@pytest.mark.parametrize("path", ["chat/completions", "responses", "messages"])
@pytest.mark.parametrize("model", ["Private", "private", "unknown", "default", None])
def test_other_accounts_never_reach_the_backend(gateway, path, model):
    client, sent = gateway
    response = client.post(f"/v1/{path}", headers=_headers("2"), json={"model": model, "messages": []})
    assert response.status_code in {404, 503}, response.text
    sent.assert_not_called()


@pytest.mark.parametrize("path", ["chat/completions", "responses", "messages"])
def test_the_listed_account_reaches_the_backend(gateway, path):
    client, sent = gateway
    client.post(f"/v1/{path}", headers=_headers("1", "user"), json={"model": "Private", "messages": []})
    sent.assert_called_once()


def test_claude_api_requests_carry_a_version(monkeypatch):
    monkeypatch.setenv("TEST_CLAUDE_KEY", "secret")
    active = ActiveModel("Private", dict(PRIVATE), port=None, gpu=None)
    assert active.remote_headers()["anthropic-version"] == "2023-06-01"
    assert active.remote_headers({"anthropic-version": "2026-10-21"})["anthropic-version"] == "2026-10-21"
    other = ActiveModel("Other", dict(PRIVATE, **{"remote-url": "https://opencode.ai/zen/go"}), port=None, gpu=None)
    assert "anthropic-version" not in other.remote_headers()


@pytest.mark.parametrize("accounts", [[], "1", [1], [""]])
def test_a_malformed_list_is_a_config_error(tmp_path, accounts):
    registry = ModelRegistry(path=str(tmp_path / "models.json"), seed_path=str(tmp_path / "missing.json"))
    registry.add("Private", dict(PRIVATE, accounts=accounts))
    valid, reason = registry.validate("Private")
    assert not valid and "'accounts'" in reason
