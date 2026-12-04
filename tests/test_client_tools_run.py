"""Tests for server-side chat run client-tool delegation (DEC-20261203-001)."""

from __future__ import annotations

import asyncio
import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from grimoire import chat_runs, entrypoint
from grimoire.history import HistoryStore
from grimoire.routes import chat_runs as chat_runs_routes


def _sse_chunk(delta: dict, finish_reason: str | None = None) -> bytes:
    payload = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


def _patch_env(tmp_path, monkeypatch, stream_factory):
    store = HistoryStore(path=str(tmp_path / "history.sqlite3"))
    mgr = chat_runs.ChatRunManager()
    monkeypatch.setattr(entrypoint, "history_store", store)
    monkeypatch.setattr("grimoire.chat_runs.chat_run_manager", mgr)
    monkeypatch.setattr("grimoire.routes.chat_runs.chat_run_manager", mgr)
    monkeypatch.setattr(entrypoint, "chat_run_manager", mgr)
    monkeypatch.setattr(entrypoint.registry, "resolve", lambda name: name)
    monkeypatch.setattr(
        entrypoint.registry,
        "get",
        lambda name: {"capabilities": ["completion", "vision"], "ctx-size": 8192},
    )
    monkeypatch.setattr(entrypoint.manager, "pick_replica", lambda *_a, **_kw: None)

    calls: list[dict] = []

    async def fake_with_fallback(model_name, _req, attempt, replica=None, *, evict=None):
        return await attempt(object())

    async def fake_proxy_chat(requested_model, payload, _active, **kwargs):
        idx = len(calls)
        calls.append({"model": requested_model, "payload": payload, "kwargs": kwargs})
        status_code, body_iter = stream_factory(idx, payload, kwargs)
        return StreamingResponse(body_iter, status_code=status_code, media_type="text/event-stream")

    async def fake_title(*_a, **_kw):
        return None

    monkeypatch.setattr(entrypoint, "_with_fallback", fake_with_fallback)
    monkeypatch.setattr("grimoire.proxy.llama._proxy_chat", fake_proxy_chat)
    monkeypatch.setattr("grimoire.routes.history._call_title_completion", fake_title)
    return store, mgr, calls


def test_normalize_client_tools_enforces_allowlist_and_blocks_passage():
    tools = chat_runs.normalize_client_tools([
        {
            "source": "local",
            "definition": {
                "type": "function",
                "function": {"name": "local_read_file", "description": "Read", "parameters": {"type": "object"}},
            },
        },
        {
            "source": "browser",
            "definition": {
                "type": "function",
                "function": {"name": "browser_snapshot", "description": "Snap", "parameters": {"type": "object"}},
            },
        },
        {
            "source": "cua",
            "definition": {
                "type": "function",
                "function": {"name": "cua_screenshot", "description": "Screen", "parameters": {"type": "object"}},
            },
        },
        {
            "source": "local",
            "definition": {
                "type": "function",
                "function": {"name": "fleet_read_skill", "description": "Skill", "parameters": {"type": "object"}},
            },
        },
        # Must be rejected: reserved server tools, arbitrary names, and Passage.
        {
            "source": "local",
            "definition": {
                "type": "function",
                "function": {"name": "question", "parameters": {"type": "object"}},
            },
        },
        {
            "source": "local",
            "definition": {
                "type": "function",
                "function": {"name": "tool_search", "parameters": {"type": "object"}},
            },
        },
        {
            "source": "local",
            "definition": {
                "type": "function",
                "function": {"name": "local_passage_dump", "parameters": {"type": "object"}},
            },
        },
        {
            "source": "local",
            "definition": {
                "type": "function",
                "function": {"name": "arbitrary_evil_tool", "parameters": {"type": "object"}},
            },
        },
    ])
    assert set(tools.keys()) == {
        "local_read_file",
        "browser_snapshot",
        "cua_screenshot",
        "fleet_read_skill",
    }
    assert tools["local_read_file"]["source"] == "local"
    assert tools["browser_snapshot"]["source"] == "browser"
    assert tools["cua_screenshot"]["source"] == "cua"


def test_client_tool_delegation_roundtrip_with_screenshot(tmp_path, monkeypatch):
    def stream_factory(idx, _payload, _kwargs):
        async def gen():
            if idx == 0:
                yield _sse_chunk(
                    {
                        "tool_calls": [{
                            "index": 0,
                            "id": "call_local_1",
                            "type": "function",
                            "function": {
                                "name": "local_read_file",
                                "arguments": json.dumps({"path": "shot.png"}),
                            },
                        }]
                    },
                    finish_reason="tool_calls",
                )
            else:
                yield _sse_chunk({"content": "I can see the red pixel!"}, finish_reason="stop")
            yield b"data: [DONE]\n\n"

        return 200, gen()

    store, mgr, calls = _patch_env(tmp_path, monkeypatch, stream_factory)
    user_hash = "user_hash_ct"
    conv = store.upsert_conversation_tree(user_hash, {"id": "conv_ct", "name": "New chat"})

    async def scenario():
        run, _, _ = await mgr.start_run(
            user_hash=user_hash,
            user_sub="sub_1",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="Look at shot.png",
            model="GLM-5.3",
            client_tools=[{
                "source": "local",
                "definition": {
                    "type": "function",
                    "function": {
                        "name": "local_read_file",
                        "description": "Read a workspace file",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    },
                },
            }],
        )

        for _ in range(100):
            if run.pending_client_tool is not None:
                break
            await asyncio.sleep(0.02)

        assert run.pending_client_tool is not None
        assert run.pending_client_tool["toolName"] == "local_read_file"
        assert run.pending_client_tool["source"] == "local"
        assert run.to_status_dict()["pendingClientTool"]["requestId"] == run.pending_client_tool["requestId"]

        tiny_png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ZkAAAAASUVORK5CYII="
        accepted = run.submit_client_tool_result(
            run.pending_client_tool["requestId"],
            {
                "output": "Image file loaded.",
                "isError": False,
                "screenshotDataUrl": tiny_png,
            },
        )
        assert accepted is True
        await run.task
        assert run.status == "completed"
        assert run.content == "I can see the red pixel!"
        assert run.pending_client_tool is None

        round1_tool_names = [t["function"]["name"] for t in calls[0]["payload"]["tools"]]
        assert "local_read_file" in round1_tool_names
        round2_msgs = calls[1]["payload"]["messages"]
        assert any(
            isinstance(m.get("content"), list)
            and any(
                part.get("type") == "image_url"
                and part.get("image_url", {}).get("url") == tiny_png
                for part in m["content"]
            )
            for m in round2_msgs
        )

    asyncio.run(scenario())


def test_client_tool_delegation_cancels_cleanly_on_stop(tmp_path, monkeypatch):
    def stream_factory(_idx, _payload, _kwargs):
        async def gen():
            yield _sse_chunk(
                {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_shell_1",
                        "type": "function",
                        "function": {
                            "name": "local_shell_exec",
                            "arguments": json.dumps({"command": "sleep 60"}),
                        },
                    }]
                },
                finish_reason="tool_calls",
            )
            yield b"data: [DONE]\n\n"

        return 200, gen()

    store, mgr, _ = _patch_env(tmp_path, monkeypatch, stream_factory)
    user_hash = "user_hash_stop"
    conv = store.upsert_conversation_tree(user_hash, {"id": "conv_stop", "name": "New chat"})

    async def scenario():
        run, _, _ = await mgr.start_run(
            user_hash=user_hash,
            user_sub="sub_1",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="Run sleep",
            model="GLM-5.3",
            client_tools=[{
                "source": "local",
                "definition": {
                    "type": "function",
                    "function": {
                        "name": "local_shell_exec",
                        "description": "Run shell",
                        "parameters": {"type": "object"},
                    },
                },
            }],
        )

        for _ in range(100):
            if run.pending_client_tool is not None:
                break
            await asyncio.sleep(0.02)

        assert run.pending_client_tool is not None
        stopped = await mgr.stop_run(run)
        assert stopped is True
        assert run.status == "stopped"
        assert run.pending_client_tool is None

    asyncio.run(scenario())


def test_tool_result_http_route_validates_and_delivers(monkeypatch):
    mgr = chat_runs.ChatRunManager()
    loop_holder: dict = {}

    app = FastAPI()
    app.include_router(chat_runs_routes.router)
    monkeypatch.setattr(chat_runs_routes, "chat_run_manager", mgr)
    monkeypatch.setattr(chat_runs_routes, "require_api", lambda request: ("sub_1", "hash_1"))

    client = TestClient(app)
    resp_missing = client.post(
        "/history/conv_1/runs/run_missing/tool-result",
        json={"requestId": "ct_1", "output": "ok"},
    )
    assert resp_missing.status_code == 404

    class _StubRun:
        user_hash = "hash_1"
        conversation_id = "conv_1"
        run_id = "run_1"
        client_session_id = "sess_owner_1"

        def submit_client_tool_result(self, req_id, payload):
            loop_holder["req_id"] = req_id
            loop_holder["payload"] = payload
            return True

    mgr._runs["run_1"] = _StubRun()  # type: ignore[assignment]
    resp_caps = client.get("/chat-runs/capabilities")
    assert resp_caps.status_code == 200
    assert resp_caps.json()["clientTools"] is True

    # Also verify against the full assembled entrypoint FastAPI app (no route shadowing).
    from grimoire import entrypoint as entrypoint_mod

    full_client = TestClient(entrypoint_mod.app)
    resp_full = full_client.get("/chat-runs/capabilities")
    assert resp_full.status_code == 200
    assert resp_full.json() == {
        "clientTools": True,
        "webBundle": True,
        "optmem": True,
        "fileAttachments": True,
    }

    resp_wrong_session = client.post(
        "/history/conv_1/runs/run_1/tool-result",
        json={"requestId": "ct_42", "clientSessionId": "sess_other", "output": "nope"},
    )
    assert resp_wrong_session.status_code == 403

    resp_ok = client.post(
        "/history/conv_1/runs/run_1/tool-result",
        json={"requestId": "ct_42", "clientSessionId": "sess_owner_1", "output": "hello", "isError": False},
    )
    assert resp_ok.status_code == 200
    assert resp_ok.json() == {"accepted": True, "runId": "run_1", "requestId": "ct_42"}
    assert loop_holder["req_id"] == "ct_42"
    assert loop_holder["payload"]["output"] == "hello"


def test_client_tool_rejects_malformed_json_and_times_out_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(chat_runs, "CLIENT_TOOL_TIMEOUT_SECONDS", 0.08)

    def stream_factory(idx, _payload, _kwargs):
        async def gen():
            if idx == 0:
                yield _sse_chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_bad_json",
                                "type": "function",
                                "function": {
                                    "name": "browser_click",
                                    "arguments": "{bad json",
                                },
                            },
                            {
                                "index": 1,
                                "id": "call_blank",
                                "type": "function",
                                "function": {
                                    "name": "browser_click",
                                    "arguments": "   ",
                                },
                            },
                            {
                                "index": 2,
                                "id": "call_nan",
                                "type": "function",
                                "function": {
                                    "name": "browser_click",
                                    "arguments": '{"x": NaN}',
                                },
                            },
                            {
                                "index": 3,
                                "id": "call_overflow",
                                "type": "function",
                                "function": {
                                    "name": "browser_click",
                                    "arguments": '{"x": 1e309}',
                                },
                            },
                            {
                                "index": 4,
                                "id": "call_timeout",
                                "type": "function",
                                "function": {
                                    "name": "local_read_file",
                                    "arguments": json.dumps({"path": "a.txt"}),
                                },
                            },
                        ]
                    },
                    finish_reason="tool_calls",
                )
                yield b"data: [DONE]\n\n"
            else:
                yield _sse_chunk({"content": "Recovered from errors"}, finish_reason="stop")
                yield b"data: [DONE]\n\n"

        return 200, gen()

    store, mgr, _ = _patch_env(tmp_path, monkeypatch, stream_factory)
    user_hash = "user_hash_err"
    conv = store.upsert_conversation_tree(user_hash, {"id": "conv_err", "name": "New chat"})

    async def scenario():
        run, _, _ = await mgr.start_run(
            user_hash=user_hash,
            user_sub="sub_1",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="Test invalid args and timeout",
            model="GLM-5.3",
            client_session_id="sess_123",
            client_tools=[
                {
                    "source": "local",
                    "definition": {
                        "type": "function",
                        "function": {"name": "browser_click", "parameters": {"type": "object"}},
                    },
                },
                {
                    "source": "local",
                    "definition": {
                        "type": "function",
                        "function": {"name": "local_read_file", "parameters": {"type": "object"}},
                    },
                },
            ],
        )
        await run.task
        assert run.status == "completed"
        assert run.content == "Recovered from errors"
        dispatched = [
            json.loads(payload)
            for _seq, ev_name, payload in run.events
            if ev_name == "client_tool_required"
        ]
        # Malformed, blank, and non-finite JSON must never be dispatched to the desktop client.
        assert [d["toolName"] for d in dispatched] == ["local_read_file"]
        assert "clientSessionId" not in dispatched[0]
        assert dispatched[0]["timeoutMs"] == 80
        assert isinstance(dispatched[0]["expiresAt"], int) and dispatched[0]["expiresAt"] > 0
        by_id = {tc["id"]: tc for tc in run.tool_calls}
        assert by_id["call_bad_json"]["status"] == "error"
        assert "Invalid JSON" in by_id["call_bad_json"]["error"]
        assert by_id["call_blank"]["status"] == "error"
        assert by_id["call_nan"]["status"] == "error"
        assert "non-finite" in by_id["call_nan"]["error"]
        assert by_id["call_overflow"]["status"] == "error"
        assert "non-finite" in by_id["call_overflow"]["error"]
        assert by_id["call_timeout"]["status"] == "error"
        assert "timed out" in by_id["call_timeout"]["error"]

    asyncio.run(scenario())
