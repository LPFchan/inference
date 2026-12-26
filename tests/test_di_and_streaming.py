"""Regression tests for explicit DI, unified streaming lifecycle, BuunTemplatePlugin restart, and async mangchi Docker calls."""

import asyncio
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from grimoire import config
from grimoire.deps import get_manager
from grimoire.entrypoint import create_app
from grimoire.mangchi_agent import LaunchSpec, ResidencyManager, Resident
from grimoire.model_manager import ModelManager
from grimoire.plugins.buun_template import BuunTemplatePlugin
from grimoire.proxy.streaming import (
    SSELineBuffer,
    UpstreamStreamingResponse,
    extract_sse_data,
    iter_sse_json_stream,
)


def test_importing_entrypoint_does_not_spawn_nvidia_smi(tmp_path):
    """`uvicorn grimoire.entrypoint:app` import path must not spawn nvidia-smi at import time."""
    repo_root = Path(__file__).resolve().parents[1]
    script = """
import subprocess
from unittest.mock import patch

def _forbid_nvidia_smi(*args, **kwargs):
    cmd = args[0] if args else kwargs.get("args")
    if isinstance(cmd, (list, tuple)) and cmd and "nvidia-smi" in str(cmd[0]):
        raise AssertionError(f"nvidia-smi spawned at import time: {cmd}")
    raise AssertionError(f"unexpected subprocess.run at import time: {cmd}")

with patch.object(subprocess, "run", side_effect=_forbid_nvidia_smi):
    from uvicorn.importer import import_from_string
    app = import_from_string("grimoire.entrypoint:app")
    gw_app = import_from_string("grimoire.gateway:app")
    assert app is gw_app
    import grimoire.entrypoint as ep
    assert ep.manager is ep.app.state.manager
    assert ep.manager._gpu_count is None
print("OK")
"""
    env = {
        **os.environ,
        "PYTHONPATH": str(repo_root / "src"),
        "GRIMOIRE_USAGE_PATH": str(tmp_path / "usage.sqlite3"),
        "GRIMOIRE_REGISTRY_PATH": str(tmp_path / "models.json"),
        "GRIMOIRE_PRESETS_DIR": str(tmp_path / "presets"),
        "GRIMOIRE_PLUGIN_STATES_PATH": str(tmp_path / "plugin-states.json"),
    }
    res = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr or res.stdout
    assert res.stdout.strip() == "OK"


def test_create_app_isolates_state_and_supports_dependency_overrides():
    class _StubReg:
        def __init__(self, models):
            self._models = models

        def list_all(self):
            return list(self._models)

        def list_metadata(self):
            return []

        def list_fixed(self):
            return {}

        def get(self, name):
            return self._models.get(name)

    reg_a = _StubReg({"model-a": {"file": "a.gguf"}})
    reg_b = _StubReg({"model-b": {"file": "b.gguf"}})
    mgr_a = ModelManager(gpu_count=1, registry=reg_a)
    mgr_b = ModelManager(gpu_count=2, registry=reg_b)

    app_a = create_app(registry=reg_a, manager=mgr_a)
    app_b = create_app(registry=reg_b, manager=mgr_b)
    assert isinstance(app_a, FastAPI) and isinstance(app_b, FastAPI)

    headers = {config.INTERNAL_AUTH_SUB_HEADER: "u1"}
    resp_a = TestClient(app_a).get("/models", headers=headers).json()
    resp_b = TestClient(app_b).get("/models", headers=headers).json()
    assert resp_a["models"] == ["model-a"] and resp_a["gpu_count"] == 1
    assert resp_b["models"] == ["model-b"] and resp_b["gpu_count"] == 2

    # FastAPI dependency_overrides works directly on the DI provider.
    override_mgr = ModelManager(gpu_count=4, registry=reg_a)
    app_a.dependency_overrides[get_manager] = lambda: override_mgr
    resp_override = TestClient(app_a).get("/models", headers=headers).json()
    assert resp_override["gpu_count"] == 4


def test_buun_template_plugin_stops_then_starts_active_qwen_models(tmp_path, monkeypatch):
    tpl = tmp_path / "buun.jinja"
    tpl.write_text("{{ messages }}")
    monkeypatch.setattr("grimoire.plugins.buun_template.BUUN_TEMPLATE_PATH", str(tpl))

    models = {
        "qwen-active": {"family": "qwen", "chat-template-file": None},
        "qwen-idle": {"family": "qwen", "chat-template-file": None},
        "gemma-active": {"family": "gemma4", "chat-template-file": None},
    }

    class _Reg:
        def list_all(self):
            return list(models)

        def get(self, name):
            return models.get(name)

        def update(self, name, patch):
            models[name].update(patch)

    events: list[tuple[str, str]] = []

    class _Mgr:
        def get_active(self, name):
            return object() if name in {"qwen-active", "gemma-active"} else None

        async def stop_model(self, name):
            events.append(("stop", name))
            return True

        async def start_model(self, name):
            events.append(("start", name))
            return object()

    plugin = BuunTemplatePlugin(manager=_Mgr(), registry=_Reg())
    asyncio.run(plugin._apply(True))

    assert models["qwen-active"]["chat-template-file"] == str(tpl)
    assert models["qwen-idle"]["chat-template-file"] == str(tpl)
    assert models["gemma-active"]["chat-template-file"] is None
    assert events == [("stop", "qwen-active"), ("start", "qwen-active")]

    events.clear()
    asyncio.run(plugin._apply(False))
    assert models["qwen-active"]["chat-template-file"] is None
    assert models["qwen-idle"]["chat-template-file"] is None
    assert events == [("stop", "qwen-active"), ("start", "qwen-active")]


def test_upstream_streaming_response_closes_deterministically():
    async def scenario():
        closed = []

        async def source():
            yield b"chunk-1"
            yield b"chunk-2"

        # Case 1: aclose() before iteration runs on_close immediately and idempotently.
        resp1 = UpstreamStreamingResponse(source(), on_close=lambda: closed.append("c1"))
        await resp1.body_iterator.aclose()
        await resp1.body_iterator.aclose()
        assert closed == ["c1"]

        # Case 2: ASGI cancellation mid-stream runs on_close deterministically in __call__.
        closed.clear()

        async def slow_source():
            yield b"first"
            await asyncio.sleep(10)

        resp2 = UpstreamStreamingResponse(slow_source(), on_close=lambda: closed.append("c2"))

        async def receive():
            await asyncio.sleep(10)
            return {"type": "http.disconnect"}

        sent_bodies = 0

        async def send(msg):
            nonlocal sent_bodies
            if msg["type"] == "http.response.body":
                sent_bodies += 1
                raise asyncio.CancelledError()

        scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
        with pytest.raises(asyncio.CancelledError):
            await resp2(scope, receive, send)
        assert sent_bodies == 1
        assert closed == ["c2"]

    asyncio.run(scenario())


def test_sse_line_buffer_and_json_stream():
    buf = SSELineBuffer(keepends=True)
    assert buf.feed(b'data: {"a":') == []
    assert buf.feed(b'1}\r\n: keepalive\n') == [b'data: {"a":1}\r\n', b": keepalive\n"]
    assert extract_sse_data(b'data: {"a":1}\r\n') == b'{"a":1}'
    assert extract_sse_data(b"data: [DONE]\n") is None
    assert extract_sse_data(b": ping\n") is None

    async def chunks():
        yield b'data: {"x":'
        yield b' 1}\ndata: [DONE]\ndata: {"x": 2}'

    async def collect():
        return [ev async for ev in iter_sse_json_stream(chunks())]

    assert asyncio.run(collect()) == [{"x": 1}, {"x": 2}]


def test_mangchi_agent_docker_calls_do_not_block_event_loop(monkeypatch):
    spec = LaunchSpec(
        model_path="/models/m",
        resident_gb=10,
        port=8005,
        vllm_docker_image="vllm:test",
    )
    mgr = ResidencyManager({"m": spec}, budget_gib=100, available_gib=lambda: 100.0)
    resident = Resident(name="m", spec=spec, process=None, port=8005, container="mangchi-vllm-m")
    called_threads: list[int] = []
    main_tid = threading.get_ident()

    def slow_stop(_name, _timeout):
        called_threads.append(threading.get_ident())
        time.sleep(0.08)

    def slow_running(_name):
        called_threads.append(threading.get_ident())
        return False

    def slow_remove(_name):
        called_threads.append(threading.get_ident())
        time.sleep(0.05)

    monkeypatch.setattr(mgr, "_stop_container", slow_stop)
    monkeypatch.setattr(mgr, "_container_running", slow_running)
    monkeypatch.setattr(mgr, "_remove_container", slow_remove)
    monkeypatch.setattr(mgr, "_probe_health", AsyncMock(return_value=False))

    async def scenario():
        ticks = 0
        done = False

        async def heartbeat():
            nonlocal ticks
            while not done:
                ticks += 1
                await asyncio.sleep(0.01)

        hb = asyncio.create_task(heartbeat())
        try:
            await mgr._reap_container(resident)
        finally:
            done = True
            await hb
        return ticks

    ticks = asyncio.run(scenario())
    assert ticks >= 3
    assert called_threads and all(tid != main_tid for tid in called_threads)


def test_llama_slot_guard_cancel_while_waiting_does_not_release_other_owner(monkeypatch):
    """Cancelling a chat request queued on the KV-slot lock must not release the current owner's lock."""
    from grimoire.proxy import llama as llama_proxy

    class FakeActive:
        name = "test-model"
        backend_type = "llama"
        supports_kv_slots = True
        cfg = {"ctx-size": 4096}
        port = 8080
        inflight = 0

        async def get_backend_model_id(self):
            return "test-model"

    active = FakeActive()
    monkeypatch.setattr(llama_proxy, "_kv_store", lambda _a: object())
    monkeypatch.setattr(llama_proxy, "get_proxy_client", lambda: object())
    monkeypatch.setattr(llama_proxy.plugin_manager, "before_request", lambda p, *a: p)

    async def scenario():
        lock = llama_proxy._slot_lock(active)
        await lock.acquire()
        try:
            waiter = asyncio.create_task(
                llama_proxy._proxy_chat(
                    active.name,
                    {"model": active.name, "messages": [{"role": "user", "content": "hi"}], "stream": True},
                    active,
                    user_hash="u1",
                    conversation_id="conv-queued",
                )
            )
            # Let waiter reach `await lock.acquire()`.
            await asyncio.sleep(0.02)
            assert waiter.done() is False
            assert lock.locked() is True
            assert active.inflight == 1

            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter

            # Original owner's lock must still be held and releasable without RuntimeError.
            assert lock.locked() is True
            assert active.inflight == 0
        finally:
            lock.release()
        assert lock.locked() is False

    asyncio.run(scenario())


def test_mangchi_agent_status_async_snapshots_residents_across_concurrent_mutation(monkeypatch):
    """status_async must snapshot mgr.resident on the event loop so concurrent dict mutations cannot raise."""
    spec_a = LaunchSpec(model_path="/models/a", resident_gb=10, port=8005, vllm_docker_image="vllm:test")
    spec_b = LaunchSpec(model_path="/models/b", resident_gb=12, port=8006, vllm_docker_image="vllm:test")
    mgr = ResidencyManager({"a": spec_a, "b": spec_b}, budget_gib=100, available_gib=lambda: 80.0)
    mgr.resident["a"] = Resident(name="a", spec=spec_a, process=None, port=8005, container="mangchi-vllm-a")
    mgr.resident["b"] = Resident(name="b", spec=spec_b, process=None, port=8006, container="mangchi-vllm-b")

    started = threading.Event()
    release = threading.Event()

    def slow_alive(_r):
        started.set()
        release.wait(timeout=2.0)
        return True

    monkeypatch.setattr(mgr, "_group_alive", slow_alive)

    async def scenario():
        task = asyncio.create_task(mgr.status_async())
        await asyncio.to_thread(started.wait, 2.0)
        # Mutate mgr.resident on the event loop while worker thread runs blocking probes.
        mgr.resident.pop("b")
        release.set()
        result = await task
        assert result["used_gib"] == 22.0
        assert sorted(r["name"] for r in result["resident"]) == ["a", "b"]
        assert all(r["alive"] is True for r in result["resident"])

    asyncio.run(scenario())


def test_mangchi_agent_cancelled_docker_launch_reaps_container(monkeypatch):
    """Cancelling load() while docker run -d is still executing must settle the launcher and reap its container."""
    from grimoire import mangchi_agent

    spec = LaunchSpec(
        model_path="/models/m",
        resident_gb=10,
        port=8005,
        vllm_docker_image="vllm:test",
    )
    mgr = ResidencyManager({"m": spec}, budget_gib=100, available_gib=lambda: 100.0)

    wait_started = threading.Event()
    terminated = threading.Event()
    reaped: list[str] = []

    class FakeProc:
        pid = 99999

        def poll(self):
            return 0 if terminated.is_set() else None

        def terminate(self):
            terminated.set()

        def kill(self):
            terminated.set()

        def wait(self, timeout=None):
            wait_started.set()
            terminated.wait(timeout=2.0)
            return 0

    monkeypatch.setattr(mangchi_agent.subprocess, "Popen", lambda *a, **kw: FakeProc())
    monkeypatch.setattr(mgr, "_remove_container", lambda name: reaped.append(f"rm:{name}"))
    monkeypatch.setattr(mgr, "_stop_container", lambda name, _t: reaped.append(f"stop:{name}"))
    monkeypatch.setattr(mgr, "_container_running", lambda _name: False)

    async def scenario():
        load_task = asyncio.create_task(mgr.load("m"))
        await asyncio.to_thread(wait_started.wait, 2.0)
        res = await mgr.unload("m")
        assert res["status"] == "unloaded"
        with pytest.raises(mangchi_agent.HTTPException) as exc_info:
            await load_task
        assert exc_info.value.status_code == 409
        assert terminated.is_set()
        assert "stop:mangchi-vllm-m" in reaped
        assert reaped.count("rm:mangchi-vllm-m") >= 2
        assert "m" not in mgr.resident

    asyncio.run(scenario())
