"""POST /restart keeps models on other machines loaded; a plain stop does not."""

import asyncio

from fastapi.testclient import TestClient

from grimoire import config, entrypoint
from grimoire.model_manager import ModelManager


class _Active:
    def __init__(self, backend):
        self.cfg = {"backend": backend}
        self.stopped = False

    def stop(self):
        self.stopped = True


def _manager():
    mgr = ModelManager(gpu_count=1)
    mgr._publish_routes = lambda: None
    mgr.active = {"local": _Active("llama"), "remote": _Active("vllm-remote")}
    return mgr, dict(mgr.active)


def test_shutdown_unloads_remote_only_when_not_restarting():
    mgr, models = _manager()
    asyncio.run(mgr.shutdown())
    assert models["local"].stopped and models["remote"].stopped

    mgr2, models2 = _manager()
    asyncio.run(mgr2.shutdown(keep_remote=True))
    assert models2["local"].stopped
    assert not models2["remote"].stopped


def test_restart_route_is_admin_only(monkeypatch):
    exits = []
    monkeypatch.setattr(entrypoint, "_exit_soon", lambda: exits.append(True))
    monkeypatch.setattr(entrypoint.app.state, "restarting", False, raising=False)
    client = TestClient(entrypoint.app)
    headers = {config.INTERNAL_AUTH_SUB_HEADER: "someone"}

    user = client.post("/restart", headers={**headers, config.INTERNAL_AUTH_ROLE_HEADER: "user"})
    assert user.status_code == 403 and exits == []

    admin = client.post("/restart", headers={**headers, config.INTERNAL_AUTH_ROLE_HEADER: "administrator"})
    assert admin.status_code == 200 and exits == [True]
    assert entrypoint.app.state.restarting is True


def test_lifespan_boot_survives_remote_probe_error(monkeypatch):
    class FakeUsage:
        def import_legacy_token_stats(self, *a, **kw):
            return 0

    class FakePresets:
        def get_active_name(self):
            return None

    class FakeRegistry:
        def snapshot(self):
            return {"models": {}}

    class FakeManager:
        gpu_count = 1

        async def refresh_remote_statuses(self):
            raise RuntimeError("remote host unreachable")

        async def shutdown(self, keep_remote=False):
            return None

    monkeypatch.setattr(entrypoint, "init_proxy_client", lambda: None)
    monkeypatch.setattr(entrypoint, "close_proxy_client", lambda: asyncio.sleep(0))

    test_app = entrypoint.create_app(
        registry=FakeRegistry(),
        manager=FakeManager(),
        presets=FakePresets(),
        usage_store=FakeUsage(),
    )

    entered = []

    async def _run():
        async with entrypoint.lifespan(test_app):
            entered.append(True)

    asyncio.run(_run())
    assert entered == [True]
