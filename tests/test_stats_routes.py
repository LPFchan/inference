"""Stats routes remain active after retiring the standalone dashboard and telemetry."""

from fastapi.testclient import TestClient

from grimoire import config, entrypoint
from grimoire.routes import stats as stats_routes


class _FakeUsageStore:
    def summary(self, user_hash=None):
        return {
            "scope": user_hash or "global",
            "total": {"total_tokens": 42},
            "models": {},
        }


def test_stats_and_global_stats_routes(monkeypatch):
    monkeypatch.setattr(stats_routes, "usage_store", _FakeUsageStore())
    client = TestClient(entrypoint.app)
    user_headers = {
        config.INTERNAL_AUTH_SUB_HEADER: "user-1",
        config.INTERNAL_AUTH_ROLE_HEADER: "user",
    }
    admin_headers = {
        config.INTERNAL_AUTH_SUB_HEADER: "admin-1",
        config.INTERNAL_AUTH_ROLE_HEADER: "administrator",
    }

    res = client.get("/stats", headers=user_headers)
    assert res.status_code == 200
    assert res.json()["total"]["total_tokens"] == 42
    assert res.json()["scope"] != "global"

    denied = client.get("/stats/global", headers=user_headers)
    assert denied.status_code == 403

    allowed = client.get("/stats/global", headers=admin_headers)
    assert allowed.status_code == 200
    assert allowed.json()["scope"] == "global"


def test_retired_dashboard_routes_return_404():
    client = TestClient(entrypoint.app)
    headers = {
        config.INTERNAL_AUTH_SUB_HEADER: "admin-1",
        config.INTERNAL_AUTH_ROLE_HEADER: "administrator",
    }
    assert client.get("/stats/dashboard", headers=headers).status_code == 404
    assert client.put("/stats/card-order", headers=headers, json={"card_order": []}).status_code == 404
