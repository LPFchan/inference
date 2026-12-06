"""Tests for durable server-side web/PWA chat runs (/history/{id}/runs*)."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from grimoire import config, entrypoint, proxy_app
from grimoire.auth import AuthIdentity, account_hash
from grimoire.chat_mcp import McpServerConfig, is_blocked_mcp_target
from grimoire.chat_runs import ChatRunManager
from grimoire.history import HistoryStore


AUTH_USER = {
    config.INTERNAL_AUTH_SUB_HEADER: "test-user",
    config.INTERNAL_AUTH_ROLE_HEADER: "user",
}


def _sse_chunk(
    delta: dict,
    *,
    finish_reason: str | None = None,
    usage: dict | None = None,
    prompt_progress: dict | None = None,
) -> bytes:
    payload: dict = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        payload["usage"] = usage
    if prompt_progress is not None:
        payload["prompt_progress"] = prompt_progress
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


def _parse_sse_events(raw_text: str) -> list[tuple[int, str, dict]]:
    events: list[tuple[int, str, dict]] = []
    cur_id = 0
    cur_event = ""
    cur_data: list[str] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.rstrip("\r")
        if not line:
            if cur_data:
                events.append((cur_id, cur_event, json.loads("\n".join(cur_data))))
                cur_id = 0
                cur_event = ""
                cur_data = []
            continue
        if line.startswith("id:"):
            cur_id = int(line[3:].strip())
        elif line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            cur_data.append(line[5:].strip())
    if cur_data:
        events.append((cur_id, cur_event, json.loads("\n".join(cur_data))))
    return events


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    store = HistoryStore(path=str(tmp_path / "history.sqlite3"))
    mgr = ChatRunManager()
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
    return store, mgr


def _patch_model_streams(monkeypatch, stream_factory):
    calls: list[dict] = []

    async def fake_with_fallback(model_name, _req, attempt, replica=None, *, evict=None):
        return await attempt(object())

    async def fake_proxy_chat(requested_model, payload, _active, **kwargs):
        idx = len(calls)
        calls.append({"model": requested_model, "payload": payload, "kwargs": kwargs})
        status_code, body_iter = stream_factory(idx, payload, kwargs)
        return StreamingResponse(body_iter, status_code=status_code, media_type="text/event-stream")

    monkeypatch.setattr(entrypoint, "_with_fallback", fake_with_fallback)
    monkeypatch.setattr("grimoire.proxy.llama._proxy_chat", fake_proxy_chat)
    return calls


def test_run_survives_subscriber_disconnect_and_replays_after_cursor(isolated_env, monkeypatch):
    async def scenario():
        store, mgr = isolated_env
        user_hash = account_hash("test-user")
        conv = store.upsert_conversation_tree(user_hash, {"id": "conv-bg", "name": "New chat"})

        release_second_half = asyncio.Event()

        def make_stream(_idx, _payload, _kwargs):
            async def gen():
                yield _sse_chunk({"reasoning_content": "Thinking step 1."})
                yield _sse_chunk({"content": "Hello "})
                await release_second_half.wait()
                yield _sse_chunk({"content": "world!"}, finish_reason="stop")
                yield b"data: [DONE]\n\n"

            return 200, gen()

        _patch_model_streams(monkeypatch, make_stream)

        async def fake_title(*_a, **_kw):
            return "Greeting Chat"

        monkeypatch.setattr("grimoire.routes.history._call_title_completion", fake_title)
        monkeypatch.setattr(
            "grimoire.routes.history._resolve_title_model", lambda *_a, **_kw: "test-model"
        )

        run, user_msg, assistant_msg = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="hi there",
            model="test-model",
            mcp_session="secret-cookie",
        )

        for _ in range(50):
            if len(run.events) >= 2:
                break
            await asyncio.sleep(0.01)

        first_cursor = run.events[-1][0]
        assert run.status == "running"
        snapshot = run.to_status_dict()
        assert snapshot["node"]["content"] == "Hello "
        assert snapshot["node"]["reasoningContent"] == "Thinking step 1."
        assert snapshot["lastSeq"] == first_cursor

        # Phone is asleep (zero subscribers); release remaining tokens.
        release_second_half.set()
        await asyncio.wait_for(run.task, timeout=3.0)

        assert run.status == "completed"
        assert run.stream_closed is True
        assert run.mcp_session == ""

        replayed = [ev for ev in run.events if ev[0] > first_cursor]
        names = [ev[1] for ev in replayed]
        assert "delta" in names
        assert "done" in names
        assert "title_updated" in names
        delta_texts = [
            json.loads(ev[2]).get("contentDelta", "") for ev in replayed if ev[1] == "delta"
        ]
        assert "".join(delta_texts) == "world!"

        saved = store.get_conversation_tree(user_hash, conv["id"])
        assert saved["name"] == "Greeting Chat"
        saved_assistant = next(m for m in saved["messages"] if m["id"] == assistant_msg["id"])
        assert saved_assistant["content"] == "Hello world!"
        assert saved_assistant["reasoningContent"] == "Thinking step 1."
        assert user_msg["id"] in {m["id"] for m in saved["messages"]}

    asyncio.run(scenario())


def test_multi_round_web_fetch_splits_pre_and_post_tool_thinking_and_persists_chain(
    isolated_env, monkeypatch
):
    async def scenario():
        store, mgr = isolated_env
        user_hash = account_hash("test-user")
        conv = store.upsert_conversation_tree(user_hash, {"id": "conv-tools", "name": "Existing"})

        async def fake_fetch_public_url(url: str):
            return (
                b"<html><body><p>Middle layers matter most.</p></body></html>",
                "text/html",
                url,
                None,
                False,
            )

        monkeypatch.setattr("grimoire.chat_runs._fetch_public_url", fake_fetch_public_url)

        def make_stream(idx, _payload, _kwargs):
            async def gen():
                if idx == 0:
                    yield _sse_chunk({"reasoning_content": "Let me fetch that link."})
                    yield _sse_chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_wf_1",
                                    "type": "function",
                                    "function": {
                                        "name": "web_fetch",
                                        "arguments": json.dumps({"url": "https://example.com/post"}),
                                    },
                                }
                            ]
                        },
                        finish_reason="tool_calls",
                    )
                    yield b"data: [DONE]\n\n"
                else:
                    yield _sse_chunk({"reasoning_content": "Now I have the page text."})
                    yield _sse_chunk(
                        {"content": "Summary: middle layers matter most."},
                        finish_reason="stop",
                    )
                    yield b"data: [DONE]\n\n"

            return 200, gen()

        calls = _patch_model_streams(monkeypatch, make_stream)

        run, _u, _a = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="Check https://example.com/post",
            model="test-model",
        )
        await asyncio.wait_for(run.task, timeout=3.0)

        assert run.status == "completed"
        assert len(calls) == 2
        assert run.final_node is not None
        segs = run.final_node["segments"]
        assert len(segs) == 3
        assert segs[0]["kind"] == "activity"
        assert segs[0]["reasoning"] == "Let me fetch that link."
        assert len(segs[0]["toolCalls"]) == 1
        assert segs[0]["toolCalls"][0]["name"] == "web_fetch"
        assert segs[1]["kind"] == "activity"
        assert segs[1]["reasoning"] == "Now I have the page text."
        assert segs[1]["toolCalls"] == []
        assert segs[2] == {"kind": "text", "text": "Summary: middle layers matter most."}

        saved = store.get_conversation_tree(user_hash, conv["id"])
        roles = [m["role"] for m in saved["messages"]]
        assert roles == ["user", "assistant", "tool", "assistant"]
        assert saved["currNode"] == saved["messages"][-1]["id"]
        assert "Middle layers matter most." in saved["messages"][2]["content"]

        # Turn 2 using the initial Turn 1 assistant placeholder ID must attach to the
        # true multi-round tail in SQLite rather than branching off Round 0.
        run2, u2, _a2 = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=_a["id"],
            content="Follow up on that",
            model="test-model",
        )
        await asyncio.wait_for(run2.task, timeout=3.0)
        assert run2.status == "completed"
        saved2 = store.get_conversation_tree(user_hash, conv["id"])
        saved_u2 = next(m for m in saved2["messages"] if m["id"] == u2["id"])
        assert saved_u2["parent"] == saved["messages"][-1]["id"]

    asyncio.run(scenario())


def test_explicit_stop_cancels_stream_and_preserves_partial_output(isolated_env, monkeypatch):
    async def scenario():
        store, mgr = isolated_env
        user_hash = account_hash("test-user")
        conv = store.upsert_conversation_tree(user_hash, {"id": "conv-stop", "name": "Existing"})

        stream_closed = asyncio.Event()
        started = asyncio.Event()

        def make_stream(_idx, _payload, _kwargs):
            async def gen():
                try:
                    yield _sse_chunk({"content": "Partial answer"})
                    started.set()
                    await asyncio.sleep(30)
                finally:
                    stream_closed.set()

            return 200, gen()

        _patch_model_streams(monkeypatch, make_stream)

        run, _u, assistant_msg = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="Write a long essay",
            model="test-model",
        )
        await asyncio.wait_for(started.wait(), timeout=2.0)

        stopped = await mgr.stop_run(run)
        assert stopped is True
        await asyncio.wait_for(stream_closed.wait(), timeout=2.0)
        assert run.status == "stopped"
        done_ev = next(ev for ev in run.events if ev[1] == "done")
        done_data = json.loads(done_ev[2])
        assert done_data["stopped"] is True
        assert done_data["node"]["content"] == "Partial answer"

        saved = store.get_conversation_tree(user_hash, conv["id"])
        saved_a = next(m for m in saved["messages"] if m["id"] == assistant_msg["id"])
        assert saved_a["content"] == "Partial answer"

    asyncio.run(scenario())


def test_reactive_overflow_compaction_retries_and_persists_compaction_extra(
    isolated_env, monkeypatch
):
    async def scenario():
        store, mgr = isolated_env
        user_hash = account_hash("test-user")
        conv = store.upsert_conversation_tree(user_hash, {"id": "conv-compact", "name": "Long"})
        m1 = store.create_message_branch(
            user_hash,
            conv["id"],
            {"id": "m1", "role": "user", "content": "Earlier prompt " * 20, "timestamp": 100},
        )
        m2 = store.create_message_branch(
            user_hash,
            conv["id"],
            {"id": "m2", "role": "assistant", "content": "Earlier reply " * 20, "parent": m1["id"], "timestamp": 101},
        )

        def make_stream(idx, _payload, _kwargs):
            if idx == 0:
                async def err_gen():
                    yield b'{"error":{"message":"exceed_context_size: prompt is too long"}}'

                return 400, err_gen()
            if idx == 1:
                # Compaction summary call (must omit KV conversation id)
                async def sum_gen():
                    yield _sse_chunk({"content": "Compact summary of earlier turns."}, finish_reason="stop")
                    yield b"data: [DONE]\n\n"

                return 200, sum_gen()

            async def final_gen():
                yield _sse_chunk({"content": "Recovered after compaction!"}, finish_reason="stop")
                yield b"data: [DONE]\n\n"

            return 200, final_gen()

        calls = _patch_model_streams(monkeypatch, make_stream)

        run, _u, assistant_msg = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=m2["id"],
            content="Follow-up question",
            model="test-model",
        )
        await asyncio.wait_for(run.task, timeout=3.0)

        assert run.status == "completed"
        assert len(calls) == 3
        assert calls[1]["kwargs"]["conversation_id"] is None  # summary never evicts KV slot
        assert run.final_node is not None
        assert run.final_node["content"] == "Recovered after compaction!"
        assert run.final_node["compaction"]["summary"] == "Compact summary of earlier turns."

        saved = store.get_conversation_tree(user_hash, conv["id"])
        saved_a = next(m for m in saved["messages"] if m["id"] == assistant_msg["id"])
        assert any(item.get("type") == "chat_compaction" for item in (saved_a.get("extra") or []))

    asyncio.run(scenario())


def test_http_routes_start_replay_status_and_passage_block(isolated_env, monkeypatch):
    store, _mgr = isolated_env
    user_hash = account_hash("test-user")
    store.upsert_conversation_tree(user_hash, {"id": "conv-http", "name": "Existing"})

    def make_stream(_idx, _payload, _kwargs):
        async def gen():
            yield _sse_chunk({"content": "Hi via HTTP"}, finish_reason="stop")
            yield b"data: [DONE]\n\n"

        return 200, gen()

    _patch_model_streams(monkeypatch, make_stream)

    assert is_blocked_mcp_target(server_id="passage", url="https://example.com/mcp") is True
    assert is_blocked_mcp_target(server_id="vault", url="https://passage.lost.plus/mcp") is True

    client = TestClient(entrypoint.app)
    resp = client.post(
        "/history/conv-http/runs",
        headers=AUTH_USER,
        json={
            "content": "hello",
            "model": "test-model",
            "mcpServers": [
                {"id": "passage", "name": "Passage", "url": "https://passage.lost.plus/mcp"}
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    run_id = body["runId"]

    ev_resp = client.get(
        f"/history/conv-http/runs/{run_id}/events?after=0",
        headers=AUTH_USER,
    )
    assert ev_resp.status_code == 200
    parsed = _parse_sse_events(ev_resp.text)
    assert any(name == "done" and data["node"]["content"] == "Hi via HTTP" for _, name, data in parsed)

    # Status query with ?runId= returns the completed snapshot.
    status_resp = client.get(f"/history/conv-http/run?runId={run_id}", headers=AUTH_USER)
    assert status_resp.status_code == 200
    assert status_resp.json()["run"]["status"] == "completed"

    # Replaying after the last seq yields no duplicate events.
    last_seq = parsed[-1][0]
    ev_resp2 = client.get(
        f"/history/conv-http/runs/{run_id}/events?after={last_seq}",
        headers=AUTH_USER,
    )
    assert ev_resp2.status_code == 200
    assert _parse_sse_events(ev_resp2.text) == []

    # Different user cannot read this run.
    other_headers = {
        config.INTERNAL_AUTH_SUB_HEADER: "other-user",
        config.INTERNAL_AUTH_ROLE_HEADER: "user",
    }
    assert (
        client.get(f"/history/conv-http/runs/{run_id}/events", headers=other_headers).status_code
        == 404
    )


def test_proxy_forwards_mcp_session_for_chat_run_start_only_with_cookie(monkeypatch):
    captured: list[dict] = []

    class FakeUpstream:
        status_code = 200
        headers = {"content-type": "application/json"}

        async def aiter_raw(self):
            yield b'{"ok":true}'

        async def aclose(self):
            pass

    class FakeClient:
        def build_request(self, method, url, headers=None, params=None, content=None):
            captured.append({"method": method, "url": url, "headers": dict(headers or {})})
            return object()

    async def fake_send(_client, _req, _request):
        return FakeUpstream()

    async def fake_auth(_request):
        return AuthIdentity(sub="user-1", role="user", email="", name="", services=())

    monkeypatch.setattr(proxy_app, "authenticate_public", fake_auth)
    monkeypatch.setattr(proxy_app, "get_proxy_client", lambda: FakeClient())
    monkeypatch.setattr(proxy_app, "send_while_connected", fake_send)

    client = TestClient(proxy_app.app, cookies={config.AUTH_COOKIE_NAME: "sess-token-123"})
    r1 = client.post(
        "/history/conv-1/runs",
        json={"model": "m", "content": "hi"},
    )
    assert r1.status_code == 200
    assert captured[-1]["headers"].get(config.INTERNAL_MCP_SESSION_HEADER) == "sess-token-123"

    r2 = client.post(
        "/history/conv-1/runs",
        headers={"Authorization": "Bearer api-key"},
        json={"model": "m", "content": "hi"},
    )
    assert r2.status_code == 200
    assert config.INTERNAL_MCP_SESSION_HEADER not in captured[-1]["headers"]


def test_mcp_discovery_split_utf8_and_partial_persist_on_round2_error(isolated_env, monkeypatch):
    async def scenario():
        store, mgr = isolated_env
        user_hash = account_hash("test-user")
        conv = store.upsert_conversation_tree(user_hash, {"id": "conv-mcp-utf8", "name": "Existing"})

        async def fake_list_tools(self, **_kw):
            return [
                {
                    "name": "search",
                    "description": "Search docs",
                    "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}},
                }
            ]

        async def fake_call_tool(self, name, args, **_kw):
            return {"content": [{"type": "text", "text": f"Found {args.get('q')}"}], "isError": False}

        monkeypatch.setattr("grimoire.chat_mcp.ServerMcpClient.list_tools", fake_list_tools)
        monkeypatch.setattr("grimoire.chat_mcp.ServerMcpClient.call_tool", fake_call_tool)

        korean_sse = _sse_chunk({"content": "안녕하세요"}, finish_reason=None)
        # Split directly inside the first 3-byte UTF-8 Korean character.
        split_at = korean_sse.index("안".encode("utf-8")) + 1

        def make_stream(idx, _payload, _kwargs):
            if idx == 0:
                async def gen0():
                    yield korean_sse[:split_at]
                    yield korean_sse[split_at:]
                    yield _sse_chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_mcp_1",
                                    "type": "function",
                                    "function": {
                                        "name": "mcp__exa__search",
                                        "arguments": json.dumps({"q": "layers"}),
                                    },
                                }
                            ]
                        },
                        finish_reason="tool_calls",
                    )
                    yield b"data: [DONE]\n\n"

                return 200, gen0()

            async def gen1():
                yield _sse_chunk({"content": "Partial round 2"})
                raise RuntimeError("Upstream connection reset")

            return 200, gen1()

        _patch_model_streams(monkeypatch, make_stream)

        run, _u, _a = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="search layers",
            model="test-model",
            mcp_servers=[McpServerConfig(id="exa", name="Exa", url="https://mcp.exa.ai/mcp")],
        )
        await asyncio.wait_for(run.task, timeout=3.0)

        assert run.status == "error"
        assert "Upstream connection reset" in (run.error or "")
        assert run.final_node is not None
        assert "안녕하세요" in run.final_node["content"]
        assert "\ufffd" not in run.final_node["content"]
        assert "Partial round 2" in run.final_node["content"]

        # Verify SQLite persisted Round 1 assistant + tool result + Round 2 partial output!
        saved = store.get_conversation_tree(user_hash, conv["id"])
        roles = [m["role"] for m in saved["messages"]]
        assert roles == ["user", "assistant", "tool", "assistant"]
        assert saved["messages"][1]["content"] == "안녕하세요"
        assert "Found layers" in saved["messages"][2]["content"]
        assert saved["messages"][3]["content"] == "Partial round 2"

    asyncio.run(scenario())


def test_stop_during_mcp_discovery_finalizes_stopped_and_closes_stream(isolated_env, monkeypatch):
    async def scenario():
        store, mgr = isolated_env
        user_hash = account_hash("test-user")
        conv = store.upsert_conversation_tree(user_hash, {"id": "conv-mcp-cancel", "name": "Existing"})

        discovery_started = asyncio.Event()

        async def slow_list_tools(self, **_kw):
            discovery_started.set()
            await asyncio.sleep(30)
            return []

        monkeypatch.setattr("grimoire.chat_mcp.ServerMcpClient.list_tools", slow_list_tools)

        run, _u, _a = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="search something",
            model="test-model",
            mcp_servers=[McpServerConfig(id="exa", name="Exa", url="https://mcp.exa.ai/mcp")],
            mcp_session="cookie-secret",
        )
        await asyncio.wait_for(discovery_started.wait(), timeout=2.0)

        stopped = await mgr.stop_run(run)
        assert stopped is True
        await asyncio.wait_for(run.task, timeout=2.0)

        assert run.status == "stopped"
        assert run.stream_closed is True
        assert run.finished_at is not None
        assert run.mcp_session == ""
        assert mgr.get_active_run(user_hash, conv["id"]) is None
        done_events = [json.loads(ev[2]) for ev in run.events if ev[1] == "done"]
        assert len(done_events) == 1
        assert done_events[0]["stopped"] is True

    asyncio.run(scenario())


def test_fleet_agents_md_and_read_skill_tool_execution(isolated_env, monkeypatch):
    async def scenario():
        store, mgr = isolated_env
        user_hash = account_hash("test-user")
        conv = store.upsert_conversation_tree(user_hash, {"id": "conv-fleet", "name": "Existing"})

        class FakeResp:
            def __init__(self, status_code: int, body: dict):
                self.status_code = status_code
                self._body = body
                self.text = json.dumps(body)

            def json(self):
                return self._body

        class FakeHttpClient:
            async def get(self, url, headers=None, params=None, timeout=None):
                assert headers and "cookie-fleet" in headers.get("Cookie", "")
                if params and params.get("path") == "SKILL.md":
                    return FakeResp(200, {"text": "# Bro Skill\nExplain plainly."})
                return FakeResp(200, {"files": [{"path": "SKILL.md"}, {"path": "notes.md"}]})

        monkeypatch.setattr("grimoire.proxy.client.get_proxy_client", lambda: FakeHttpClient())

        def make_stream(idx, payload, _kwargs):
            if idx == 0:
                async def gen0():
                    yield _sse_chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_skill_1",
                                    "type": "function",
                                    "function": {
                                        "name": "fleet_read_skill",
                                        "arguments": json.dumps({"name": "bro"}),
                                    },
                                }
                            ]
                        },
                        finish_reason="tool_calls",
                    )
                    yield b"data: [DONE]\n\n"

                return 200, gen0()

            async def gen1():
                yield _sse_chunk({"content": "Plain answer."}, finish_reason="stop")
                yield b"data: [DONE]\n\n"

            return 200, gen1()

        calls = _patch_model_streams(monkeypatch, make_stream)

        run, _u, _a = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="explain this simply",
            model="test-model",
            mcp_session="cookie-fleet",
            fleet={
                "enabled": True,
                "agentsMd": "Always keep replies concise.",
                "skills": [
                    {
                        "name": "bro",
                        "description": "Restate in plain language",
                        "folder": "bro",
                        "sourceKind": "folder",
                    }
                ],
            },
        )
        await asyncio.wait_for(run.task, timeout=3.0)

        assert run.status == "completed"
        assert len(calls) == 2
        sys_msg = calls[0]["payload"]["messages"][0]["content"]
        assert "Always keep replies concise." in sys_msg
        assert "fleet_read_skill" in sys_msg
        tool_names = [t["function"]["name"] for t in (calls[0]["payload"].get("tools") or [])]
        assert "fleet_read_skill" in tool_names
        tool_msg = next(m for m in calls[1]["payload"]["messages"] if m["role"] == "tool")
        assert "Explain plainly." in tool_msg["content"]
        assert "notes.md" in tool_msg["content"]

    asyncio.run(scenario())


def test_stop_during_llama_header_wait_releases_kv_slot_lock(isolated_env, monkeypatch):
    from grimoire.proxy import llama as llama_proxy

    async def scenario():
        store, mgr = isolated_env
        user_hash = account_hash("test-user")
        conv = store.upsert_conversation_tree(user_hash, {"id": "conv-lock", "name": "Existing"})

        class FakeActive:
            name = "test-model"
            backend_type = "llama"
            supports_kv_slots = True
            port = 19999
            gpu = 0
            gpus = [0]
            cfg = {"ctx-size": 8192}
            inflight = 0

            async def get_backend_model_id(self):
                return "test-model"

        class FakeKvStore:
            async def save_conv(self, *_a, **_kw):
                pass

            async def restore_conv(self, *_a, **_kw):
                pass

        class FakeHttpClient:
            def build_request(self, method, url, headers=None, json=None):
                return {"method": method, "url": url, "headers": headers, "json": json}

        active = FakeActive()
        header_wait_started = asyncio.Event()

        async def fake_with_fallback(_model_name, _req, attempt, replica=None, *, evict=None):
            return await attempt(active)

        async def blocked_send(_client, _req, _request):
            header_wait_started.set()
            await asyncio.sleep(30)

        monkeypatch.setattr(entrypoint, "_with_fallback", fake_with_fallback)
        monkeypatch.setattr(llama_proxy, "_kv_store", lambda _a: FakeKvStore())
        monkeypatch.setattr(llama_proxy, "get_proxy_client", lambda: FakeHttpClient())
        monkeypatch.setattr(llama_proxy, "send_while_connected", blocked_send)
        monkeypatch.setattr(llama_proxy.plugin_manager, "before_request", lambda p, *a: p)

        async def passthrough_before_backend(p, *a):
            return p

        monkeypatch.setattr(
            llama_proxy.plugin_manager, "before_backend_request", passthrough_before_backend
        )

        run, _u, _a = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="trigger header wait",
            model="test-model",
        )
        await asyncio.wait_for(header_wait_started.wait(), timeout=2.0)

        slot_lock = llama_proxy._slot_lock(active)
        assert slot_lock.locked() is True
        assert active.inflight == 1

        stopped = await mgr.stop_run(run)
        assert stopped is True
        await asyncio.wait_for(run.task, timeout=2.0)

        assert run.status == "stopped"
        assert run.stream_closed is True
        assert slot_lock.locked() is False
        assert active.inflight == 0

    asyncio.run(scenario())


def test_stop_before_stream_drain_starts_releases_kv_slot_lock_and_upstream(
    isolated_env, monkeypatch
):
    from grimoire.proxy import llama as llama_proxy

    async def scenario():
        store, mgr = isolated_env
        user_hash = account_hash("test-user")
        conv = store.upsert_conversation_tree(user_hash, {"id": "conv-handoff", "name": "Existing"})

        class FakeActive:
            name = "test-model"
            backend_type = "llama"
            supports_kv_slots = True
            port = 19999
            gpu = 0
            gpus = [0]
            cfg = {"ctx-size": 8192}
            inflight = 0

            async def get_backend_model_id(self):
                return "test-model"

        class FakeKvStore:
            async def save_conv(self, *_a, **_kw):
                pass

            async def restore_conv(self, *_a, **_kw):
                pass

        class FakeUpstream:
            status_code = 200
            headers = {"content-type": "text/event-stream"}
            closed = False

            async def aiter_raw(self):
                yield _sse_chunk({"content": "Should not leak"}, finish_reason="stop")
                yield b"data: [DONE]\n\n"

            async def aclose(self):
                self.closed = True

        class FakeHttpClient:
            def build_request(self, method, url, headers=None, json=None):
                return {"method": method, "url": url, "headers": headers, "json": json}

        active = FakeActive()
        upstream = FakeUpstream()
        run_ref: list = []

        async def fake_with_fallback(_model_name, _req, attempt, replica=None, *, evict=None):
            resp = await attempt(active)
            # Mark stop right as response acquisition finishes, before _drain_stream starts.
            run_ref[0].stop_requested = True
            return resp

        async def immediate_send(_client, _req, _request):
            return upstream

        monkeypatch.setattr(entrypoint, "_with_fallback", fake_with_fallback)
        monkeypatch.setattr(llama_proxy, "_kv_store", lambda _a: FakeKvStore())
        monkeypatch.setattr(llama_proxy, "get_proxy_client", lambda: FakeHttpClient())
        monkeypatch.setattr(llama_proxy, "send_while_connected", immediate_send)
        monkeypatch.setattr(llama_proxy.plugin_manager, "before_request", lambda p, *a: p)

        async def passthrough_before_backend(p, *a):
            return p

        monkeypatch.setattr(
            llama_proxy.plugin_manager, "before_backend_request", passthrough_before_backend
        )

        run, _u, _a = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="stop before drain",
            model="test-model",
        )
        run_ref.append(run)
        await asyncio.wait_for(run.task, timeout=2.0)

        slot_lock = llama_proxy._slot_lock(active)
        assert run.status == "stopped"
        assert run.stream_closed is True
        assert upstream.closed is True
        assert slot_lock.locked() is False
        assert active.inflight == 0

    asyncio.run(scenario())


def test_server_resolves_pending_fleet_snapshot_when_client_sends_enabled_only(
    isolated_env, monkeypatch
):
    async def scenario():
        store, mgr = isolated_env
        user_hash = account_hash("test-user")
        conv = store.upsert_conversation_tree(user_hash, {"id": "conv-fleet-lazy", "name": "Existing"})

        class FakeResp:
            def __init__(self, status_code: int, body: dict):
                self.status_code = status_code
                self._body = body

            def json(self):
                return self._body

        class FakeHttpClient:
            async def get(self, url, headers=None, params=None, timeout=None):
                assert headers and "cookie-lazy" in headers.get("Cookie", "")
                if url.endswith("/api/fleet/agents-md"):
                    return FakeResp(200, {"present": True, "content": "Prefer short answers.", "size": 21})
                if url.endswith("/api/fleet/skills/mine"):
                    return FakeResp(
                        200,
                        {
                            "folders": [{"folder": "bro", "description": "Plain language"}],
                            "installs": [],
                            "builtins": [],
                        },
                    )
                return FakeResp(404, {})

        monkeypatch.setattr("grimoire.proxy.client.get_proxy_client", lambda: FakeHttpClient())

        def make_stream(_idx, _payload, _kwargs):
            async def gen():
                yield _sse_chunk({"content": "Got it."}, finish_reason="stop")
                yield b"data: [DONE]\n\n"

            return 200, gen()

        calls = _patch_model_streams(monkeypatch, make_stream)

        run, _u, _a = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="hi",
            model="test-model",
            mcp_session="cookie-lazy",
            fleet={"enabled": True},
        )
        await asyncio.wait_for(run.task, timeout=3.0)

        assert run.status == "completed"
        sys_msg = calls[0]["payload"]["messages"][0]["content"]
        assert "Prefer short answers." in sys_msg
        assert "bro" in sys_msg
        tool_names = [t["function"]["name"] for t in (calls[0]["payload"].get("tools") or [])]
        assert "fleet_read_skill" in tool_names

    asyncio.run(scenario())


def test_sse_error_envelope_marks_run_error_and_persists_partial_text(isolated_env, monkeypatch):
    async def scenario():
        store, mgr = isolated_env
        user_hash = account_hash("test-user")
        conv = store.upsert_conversation_tree(user_hash, {"id": "conv-sse-err", "name": "Existing"})

        def make_stream(_idx, _payload, _kwargs):
            async def gen():
                yield _sse_chunk({"content": "Partial before crash"})
                yield b'data: {"error":{"message":"Upstream stream failed"}}\n\n'
                yield b"data: [DONE]\n\n"

            return 200, gen()

        _patch_model_streams(monkeypatch, make_stream)

        run, _u, assistant_msg = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="say hi",
            model="test-model",
        )
        await asyncio.wait_for(run.task, timeout=3.0)

        assert run.status == "error"
        assert run.error == "Upstream stream failed"
        assert run.final_node is not None
        assert run.final_node["content"] == "Partial before crash"
        assert run.final_node["error"] == "Upstream stream failed"

        saved = store.get_conversation_tree(user_hash, conv["id"])
        saved_a = next(m for m in saved["messages"] if m["id"] == assistant_msg["id"])
        assert saved_a["content"] == "Partial before crash"

    asyncio.run(scenario())


def test_concurrent_start_run_serializes_replacement_without_orphaning_active_run(
    isolated_env, monkeypatch
):
    async def scenario():
        store, mgr = isolated_env
        user_hash = account_hash("test-user")
        conv = store.upsert_conversation_tree(user_hash, {"id": "conv-race", "name": "Existing"})

        run0_started = asyncio.Event()
        release_winner = asyncio.Event()
        stream_idx = 0

        def make_stream(_idx, _payload, _kwargs):
            nonlocal stream_idx
            my_idx = stream_idx
            stream_idx += 1

            async def gen():
                if my_idx == 0:
                    run0_started.set()
                    await asyncio.sleep(30)
                else:
                    await release_winner.wait()
                    yield _sse_chunk({"content": f"Winner {my_idx}"}, finish_reason="stop")
                    yield b"data: [DONE]\n\n"

            return 200, gen()

        _patch_model_streams(monkeypatch, make_stream)

        run0, _u0, _a0 = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="initial",
            model="test-model",
        )
        await asyncio.wait_for(run0_started.wait(), timeout=2.0)

        t1 = asyncio.create_task(
            mgr.start_run(
                user_hash=user_hash,
                user_sub="test-user",
                is_admin_caller=False,
                conversation_id=conv["id"],
                parent_id=None,
                content="replacement 1",
                model="test-model",
            )
        )
        t2 = asyncio.create_task(
            mgr.start_run(
                user_hash=user_hash,
                user_sub="test-user",
                is_admin_caller=False,
                conversation_id=conv["id"],
                parent_id=None,
                content="replacement 2",
                model="test-model",
            )
        )
        (run1, _, _), (run2, _, _) = await asyncio.gather(t1, t2)

        assert run0.status == "stopped"
        # First replacement must already be stopped before the second takes ownership.
        assert run1.status == "stopped"
        assert mgr.get_active_run(user_hash, conv["id"]) is run2

        release_winner.set()
        await asyncio.wait_for(run2.task, timeout=3.0)
        assert run2.status == "completed"
        assert mgr.get_active_run(user_hash, conv["id"]) is None

    asyncio.run(scenario())


def test_http_consumer_abandoned_after_first_chunk_releases_kv_lock_on_asyncgen_finalize(
    isolated_env, monkeypatch
):
    import gc
    from grimoire.proxy import llama as llama_proxy

    async def scenario():
        class FakeActive:
            name = "test-model"
            backend_type = "llama"
            supports_kv_slots = True
            port = 19999
            gpu = 0
            gpus = [0]
            cfg = {"ctx-size": 8192}
            inflight = 0

            async def get_backend_model_id(self):
                return "test-model"

        class FakeKvStore:
            async def save_conv(self, *_a, **_kw):
                pass

            async def restore_conv(self, *_a, **_kw):
                pass

        class FakeUpstream:
            status_code = 200
            headers = {"content-type": "text/event-stream"}
            closed = False

            async def aiter_raw(self):
                yield _sse_chunk({"content": "chunk 1"})
                yield _sse_chunk({"content": "chunk 2"}, finish_reason="stop")
                yield b"data: [DONE]\n\n"

            async def aclose(self):
                self.closed = True

        class FakeHttpClient:
            def build_request(self, method, url, headers=None, json=None):
                return {"method": method, "url": url, "headers": headers, "json": json}

        active = FakeActive()
        upstream = FakeUpstream()

        async def immediate_send(_client, _req, _request):
            return upstream

        monkeypatch.setattr(llama_proxy, "_kv_store", lambda _a: FakeKvStore())
        monkeypatch.setattr(llama_proxy, "get_proxy_client", lambda: FakeHttpClient())
        monkeypatch.setattr(llama_proxy, "send_while_connected", immediate_send)
        monkeypatch.setattr(llama_proxy.plugin_manager, "before_request", lambda p, *a: p)

        async def passthrough_before_backend(p, *a):
            return p

        monkeypatch.setattr(
            llama_proxy.plugin_manager, "before_backend_request", passthrough_before_backend
        )

        send_blocked = asyncio.Event()

        async def consumer():
            resp = await llama_proxy._proxy_chat(
                active.name,
                {"model": active.name, "messages": [{"role": "user", "content": "hi"}], "stream": True},
                active,
                user_hash="u1",
                conversation_id="conv-send-cancel",
            )
            async for _chunk in resp.body_iterator:
                # Simulate Starlette suspended inside `await send(...)` when client disconnects.
                send_blocked.set()
                await asyncio.sleep(30)

        task = asyncio.create_task(consumer())
        await asyncio.wait_for(send_blocked.wait(), timeout=2.0)

        slot_lock = llama_proxy._slot_lock(active)
        assert slot_lock.locked() is True
        assert active.inflight == 1

        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        del task

        # Trigger async-generator finalization just like the event loop on abandoned ASGI responses.
        gc.collect()
        for _ in range(50):
            if upstream.closed and not slot_lock.locked() and active.inflight == 0:
                break
            await asyncio.sleep(0.01)

        assert upstream.closed is True
        assert slot_lock.locked() is False
        assert active.inflight == 0

    asyncio.run(scenario())


def test_artifact_create_and_edit_persist_and_rehydrate_across_turns(isolated_env, monkeypatch):
    async def scenario():
        store, mgr = isolated_env
        user_hash = account_hash("test-user")
        conv = store.upsert_conversation_tree(user_hash, {"id": "conv-art", "name": "Artifacts"})

        created_artifact_id: list[str] = []

        def make_stream(idx, payload, _kwargs):
            async def gen():
                if idx == 0:
                    tool_names = [t["function"]["name"] for t in (payload.get("tools") or [])]
                    assert "artifact_create" in tool_names
                    assert "artifact_edit" in tool_names
                    assert "question" in tool_names
                    yield _sse_chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_art_1",
                                    "type": "function",
                                    "function": {
                                        "name": "artifact_create",
                                        "arguments": json.dumps(
                                            {
                                                "name": "guide.md",
                                                "mime_type": "text/markdown",
                                                "content": "# Draft v1\nHello",
                                            }
                                        ),
                                    },
                                }
                            ]
                        },
                        finish_reason="tool_calls",
                    )
                    yield b"data: [DONE]\n\n"
                elif idx == 1:
                    tool_msg = next(
                        m for m in reversed(payload["messages"]) if m.get("role") == "tool"
                    )
                    assert "Created artifact " in tool_msg["content"]
                    art_id = tool_msg["content"].split("Created artifact ", 1)[1].split(":", 1)[0]
                    created_artifact_id.append(art_id)
                    yield _sse_chunk({"content": "Created guide.md for you."}, finish_reason="stop")
                    yield b"data: [DONE]\n\n"
                elif idx == 2:
                    yield _sse_chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_art_2",
                                    "type": "function",
                                    "function": {
                                        "name": "artifact_edit",
                                        "arguments": json.dumps(
                                            {
                                                "artifact_id": created_artifact_id[0],
                                                "content": "# Draft v2\nUpdated",
                                            }
                                        ),
                                    },
                                }
                            ]
                        },
                        finish_reason="tool_calls",
                    )
                    yield b"data: [DONE]\n\n"
                else:
                    yield _sse_chunk({"content": "Updated guide.md."}, finish_reason="stop")
                    yield b"data: [DONE]\n\n"

            return 200, gen()

        _patch_model_streams(monkeypatch, make_stream)

        run1, _u1, a1 = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="Make a guide",
            model="test-model",
        )
        await asyncio.wait_for(run1.task, timeout=3.0)
        assert run1.status == "completed"
        assert run1.final_node is not None
        assert len(run1.final_node.get("artifacts") or []) == 1
        art1 = run1.final_node["artifacts"][0]
        assert art1["artifactId"] == created_artifact_id[0]
        assert art1["name"] == "guide.md"
        assert art1["content"] == "# Draft v1\nHello"

        # Delta event carried the artifact for live auto-open
        delta_events = [json.loads(p) for _, name, p in run1.events if name == "delta"]
        assert any(
            isinstance(d.get("artifact"), dict) and d["artifact"]["artifactId"] == created_artifact_id[0]
            for d in delta_events
        )

        # Persisted tool message has legacy-compatible artifact extra
        saved_tree = store.get_conversation_tree(user_hash, conv["id"])
        tool_msgs = [m for m in saved_tree["messages"] if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert tool_msgs[0]["extra"][0]["presentation"] == "artifact"
        assert tool_msgs[0]["extra"][0]["artifactId"] == created_artifact_id[0]

        # Turn 2 edits the artifact rehydrated from SQLite history
        run2, _u2, _a2 = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=a1["id"],
            content="Update it to v2",
            model="test-model",
        )
        await asyncio.wait_for(run2.task, timeout=3.0)
        assert run2.status == "completed"
        assert run2.final_node is not None
        assert run2.final_node["artifacts"][0]["artifactId"] == created_artifact_id[0]
        assert run2.final_node["artifacts"][0]["content"] == "# Draft v2\nUpdated"

    asyncio.run(scenario())


def test_question_tool_pauses_exposes_pending_and_resumes_via_route(isolated_env, monkeypatch):
    import time as _time

    store, mgr = isolated_env
    user_hash = account_hash("test-user")
    conv = store.upsert_conversation_tree(user_hash, {"id": "conv-q-http", "name": "Questions"})

    def make_stream(idx, payload, _kwargs):
        async def gen():
            if idx == 0:
                yield _sse_chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_q_1",
                                "type": "function",
                                "function": {
                                    "name": "question",
                                    "arguments": json.dumps(
                                        {
                                            "questions": [
                                                {
                                                    "header": "Format",
                                                    "question": "Which format should I use?",
                                                    "type": "single_choice",
                                                    "options": [
                                                        {
                                                            "label": "Markdown",
                                                            "description": "Plain readable doc",
                                                        },
                                                        {
                                                            "label": "HTML",
                                                            "description": "Standalone web page",
                                                        },
                                                    ],
                                                }
                                            ]
                                        }
                                    ),
                                },
                            }
                        ]
                    },
                    finish_reason="tool_calls",
                )
                yield b"data: [DONE]\n\n"
            else:
                tool_msg = next(
                    m for m in reversed(payload["messages"]) if m.get("role") == "tool"
                )
                assert 'User has answered your questions: "Which format should I use?"="Markdown".' in tool_msg["content"]
                yield _sse_chunk({"content": "Great, using Markdown!"}, finish_reason="stop")
                yield b"data: [DONE]\n\n"

        return 200, gen()

    _patch_model_streams(monkeypatch, make_stream)

    with TestClient(entrypoint.app) as client:
        start_resp = client.post(
            f"/history/{conv['id']}/runs",
            headers=AUTH_USER,
            json={"model": "test-model", "content": "Help me format this"},
        )
        assert start_resp.status_code == 200
        run_id = start_resp.json()["runId"]

        # Poll /run until pendingQuestion appears
        pending = None
        for _ in range(50):
            status_resp = client.get(f"/history/{conv['id']}/run", headers=AUTH_USER)
            assert status_resp.status_code == 200
            run_data = status_resp.json()["run"]
            if run_data and run_data.get("pendingQuestion"):
                pending = run_data["pendingQuestion"]
                break
            _time.sleep(0.02)

        assert pending is not None
        assert pending["toolCallId"] == "call_q_1"
        assert pending["questions"][0]["header"] == "Format"

        ans_resp = client.post(
            f"/history/{conv['id']}/runs/{run_id}/question",
            headers=AUTH_USER,
            json={"requestId": pending["requestId"], "answers": [["Markdown"]]},
        )
        assert ans_resp.status_code == 200
        assert ans_resp.json()["answered"] is True

        sse_resp = client.get(
            f"/history/{conv['id']}/runs/{run_id}/events?after=0",
            headers=AUTH_USER,
        )
        assert sse_resp.status_code == 200
        events = _parse_sse_events(sse_resp.text)
        ev_names = [name for _, name, _ in events]
        assert "question_required" in ev_names
        assert "done" in ev_names
        done_payload = next(p for _, name, p in events if name == "done")
        assert done_payload["node"]["content"] == "Great, using Markdown!"
        assert done_payload["node"]["toolCalls"][0]["status"] == "completed"


def test_question_tool_dismissal_and_stop_cancellation(isolated_env, monkeypatch):
    async def scenario():
        store, mgr = isolated_env
        user_hash = account_hash("test-user")
        conv = store.upsert_conversation_tree(user_hash, {"id": "conv-q-dismiss", "name": "Dismiss"})

        def make_stream(idx, payload, _kwargs):
            async def gen():
                if idx == 0:
                    yield _sse_chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_q_dismiss",
                                    "type": "function",
                                    "function": {
                                        "name": "question",
                                        "arguments": json.dumps(
                                            {
                                                "questions": [
                                                    {
                                                        "header": "Topic",
                                                        "question": "Pick a topic?",
                                                        "type": "freeform",
                                                    }
                                                ]
                                            }
                                        ),
                                    },
                                }
                            ]
                        },
                        finish_reason="tool_calls",
                    )
                    yield b"data: [DONE]\n\n"
                else:
                    tool_msg = next(
                        m for m in reversed(payload["messages"]) if m.get("role") == "tool"
                    )
                    assert tool_msg["content"] == "The user dismissed this question."
                    yield _sse_chunk({"content": "No problem, proceeding."}, finish_reason="stop")
                    yield b"data: [DONE]\n\n"

            return 200, gen()

        _patch_model_streams(monkeypatch, make_stream)

        run, _u, _a = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="Ask me something",
            model="test-model",
        )
        for _ in range(50):
            if run.pending_question is not None:
                break
            await asyncio.sleep(0.01)
        assert run.pending_question is not None
        req_id = run.pending_question["requestId"]
        assert run.answer_question(req_id, None) is True

        await asyncio.wait_for(run.task, timeout=3.0)
        assert run.status == "completed"
        assert run.final_node is not None
        assert run.final_node["content"] == "No problem, proceeding."
        assert run.final_node["toolCalls"][0]["status"] == "error"
        assert run.final_node["toolCalls"][0]["error"] == "The user dismissed this question."

        # Now verify stop cancels a waiting question cleanly
        def make_stream_stop(_idx, _payload, _kwargs):
            async def gen():
                yield _sse_chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_q_stop",
                                "type": "function",
                                "function": {
                                    "name": "question",
                                    "arguments": json.dumps(
                                        {
                                            "questions": [
                                                {
                                                    "header": "Stop",
                                                    "question": "Will you stop?",
                                                    "type": "freeform",
                                                }
                                            ]
                                        }
                                    ),
                                },
                            }
                        ]
                    },
                    finish_reason="tool_calls",
                )
                yield b"data: [DONE]\n\n"

            return 200, gen()

        _patch_model_streams(monkeypatch, make_stream_stop)
        run2, _u2, _a2 = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="Ask again",
            model="test-model",
        )
        for _ in range(50):
            if run2.pending_question is not None:
                break
            await asyncio.sleep(0.01)
        assert run2.pending_question is not None
        assert await mgr.stop_run(run2) is True
        await asyncio.wait_for(run2.task, timeout=3.0)
        assert run2.status == "stopped"
        assert run2.pending_question is None

    asyncio.run(scenario())


def test_chat_run_mid_turn_steer_at_tool_boundary_and_post_stream(isolated_env, monkeypatch):
    """Queueing a steer mid-turn injects at the next tool boundary and post-stream without cutting off."""
    import copy
    from grimoire.chat_runs import fold_conversation_tree

    store, mgr = isolated_env
    user_hash = account_hash("test-user")
    conv = store.upsert_conversation_tree(user_hash, {"id": "conv_steer_1", "name": "New chat"})

    seen_payloads: list[dict] = []

    def make_stream(call_idx, payload, _kwargs):
        seen_payloads.append(copy.deepcopy(payload))

        if call_idx == 0:
            async def gen0():
                yield _sse_chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_q_steer",
                                "type": "function",
                                "function": {
                                    "name": "question",
                                    "arguments": json.dumps(
                                        {
                                            "questions": [
                                                {
                                                    "header": "Target",
                                                    "question": "Which target?",
                                                    "type": "freeform",
                                                }
                                            ]
                                        }
                                    ),
                                },
                            }
                        ]
                    },
                    finish_reason="tool_calls",
                )
                yield b"data: [DONE]\n\n"

            return 200, gen0()

        if call_idx == 1:
            async def gen1():
                yield _sse_chunk({"content": "First steered answer."})
                await asyncio.sleep(0.05)
                yield _sse_chunk({}, finish_reason="stop")
                yield b"data: [DONE]\n\n"

            return 200, gen1()

        async def gen2():
            yield _sse_chunk({"content": "Post-stream follow-up answer."}, finish_reason="stop")
            yield b"data: [DONE]\n\n"

        return 200, gen2()

    _patch_model_streams(monkeypatch, make_stream)

    async def scenario():
        run, _u1, a1 = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="Start project",
            model="test-model",
        )

        for _ in range(50):
            if run.pending_question is not None:
                break
            await asyncio.sleep(0.01)
        assert run.pending_question is not None

        s_drop = run.enqueue_steer(steer_id="steer_drop", content="Ignore me")
        s_keep = run.enqueue_steer(steer_id="steer_keep", content="Use minimal JSON")
        assert s_drop is not None and s_keep is not None
        assert run.cancel_steer("steer_drop") is True
        assert run.cancel_steer("steer_drop") is False
        assert [s["id"] for s in run.to_status_dict()["pendingSteers"]] == ["steer_keep"]

        assert run.answer_question(run.pending_question["requestId"], [["Linux"]]) is True

        for _ in range(100):
            if any(ev_name == "steered" for _, ev_name, _ in run.events):
                break
            await asyncio.sleep(0.01)
        s_post = run.enqueue_steer(steer_id="steer_post", content="Now summarize in 1 line")
        assert s_post is not None

        await asyncio.wait_for(run.task, timeout=5.0)
        assert run.status == "completed"
        assert run.final_node is not None
        assert run.final_node["content"] == "Post-stream follow-up answer."
        assert run.enqueue_steer(steer_id="late", content="Too late") is None

        steered_events = [
            json.loads(payload) for _, ev_name, payload in run.events if ev_name == "steered"
        ]
        assert len(steered_events) == 2
        assert steered_events[0]["previousMessageId"] == a1["id"]
        assert steered_events[0]["consumedSteerIds"] == ["steer_keep"]
        assert steered_events[0]["userMessage"]["content"] == "Use minimal JSON"
        assert steered_events[1]["consumedSteerIds"] == ["steer_post"]
        assert steered_events[1]["userMessage"]["content"] == "Now summarize in 1 line"

        assert len(seen_payloads) == 3
        assert seen_payloads[1]["messages"][-2]["role"] == "tool"
        assert seen_payloads[1]["messages"][-1] == {"role": "user", "content": "Use minimal JSON"}
        assert seen_payloads[2]["messages"][-2] == {
            "role": "assistant",
            "content": "First steered answer.",
        }
        assert seen_payloads[2]["messages"][-1] == {
            "role": "user",
            "content": "Now summarize in 1 line",
        }

        raw = store.get_conversation_tree(user_hash, conv["id"])
        assert raw is not None
        nodes, _, curr_node, _ = fold_conversation_tree(raw)
        assert curr_node == run.assistant_message_id
        user_contents = [
            n["content"]
            for n in sorted(nodes.values(), key=lambda x: x["timestamp"])
            if n["role"] == "user"
        ]
        assert user_contents == ["Start project", "Use minimal JSON", "Now summarize in 1 line"]

    asyncio.run(scenario())


def test_sse_processor_accepts_vllm_reasoning():
    from grimoire.chat_runs import _ChatSseProcessor

    proc = _ChatSseProcessor()
    reasoning_deltas = []
    chunks = [
        _sse_chunk({"content": None, "reasoning": "step 1 "}),
        _sse_chunk({"content": None, "reasoning": "step 2"}),
        _sse_chunk({"content": "answer"}, finish_reason="stop"),
        b"data: [DONE]\n\n",
    ]
    for c in chunks:
        proc.feed_text(
            c.decode("utf-8"),
            on_prefill=lambda _: None,
            on_reasoning=reasoning_deltas.append,
            on_content=lambda _: None,
        )

    summary = proc.to_summary()
    assert summary["reasoning_content"] == "step 1 step 2"
    assert reasoning_deltas == ["step 1 ", "step 2"]
    assert summary["content"] == "answer"


def test_step_compaction_prefills_assistant_turn_for_local_step_only(monkeypatch):
    from grimoire import chat_runs

    captured = []

    async def fake_stream_completion(run, kv_conv_id, body, **kwargs):
        captured.append((run.model, body))
        return {"content": "Compact summary."}

    monkeypatch.setattr(chat_runs, "_stream_completion_inprocess", fake_stream_completion)

    configs = {
        "Step-5-Preview": {"family": "step", "backend": "vllm-remote"},
        "Step-Hosted": {"family": "step", "backend": "vllm-remote", "remote-api-key-env": "KEY"},
        "Other-Model": {"family": "qwen", "backend": "vllm-remote"},
    }
    monkeypatch.setattr(chat_runs.registry, "resolve", lambda m: m)
    monkeypatch.setattr(chat_runs.registry, "get", lambda m: configs.get(m))

    async def scenario():
        for model in ("Step-5-Preview", "Step-Hosted", "Other-Model"):
            run = chat_runs.ChatRun(
                run_id=f"run_{model}",
                conversation_id="conv_1",
                user_hash="u1",
                user_sub="sub1",
                is_admin_caller=False,
                assistant_message_id="a1",
                user_message_id="u1",
                model=model,
                assistant_timestamp=1,
                expected_title="New chat",
                was_blank_conversation=False,
                system_prompt="",
                local_date="2026-12-03",
            )
            out = await chat_runs._run_compaction_summary(
                run,
                prior_summary=None,
                older_messages=[{"role": "user", "content": "hi"}],
                context_length=131072,
            )
            assert out == "Compact summary."

    asyncio.run(scenario())

    local_step_body = captured[0][1]
    assert local_step_body["messages"][-1] == {"role": "assistant", "content": "\n"}
    assert local_step_body["add_generation_prompt"] is False
    assert local_step_body["continue_final_message"] is True

    for _, other_body in captured[1:]:
        assert other_body["messages"][-1]["role"] == "user"
        assert "add_generation_prompt" not in other_body
        assert "continue_final_message" not in other_body


def test_sse_processor_dedupes_repeated_tool_call_ids():
    from grimoire.chat_runs import _ChatSseProcessor

    proc = _ChatSseProcessor()
    chunks = [
        _sse_chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "chatcmpl-tool-1234",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": ""},
                    }
                ]
            }
        ),
        _sse_chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "chatcmpl-tool-1234",
                        "type": "function",
                        "function": {"name": None, "arguments": '{"q":"hi"}'},
                    }
                ]
            },
            finish_reason="tool_calls",
        ),
        b"data: [DONE]\n\n",
    ]
    for c in chunks:
        proc.feed_text(c.decode("utf-8"), on_prefill=lambda _: None, on_reasoning=lambda _: None, on_content=lambda _: None)

    summary = proc.to_summary()
    assert len(summary["tool_calls"]) == 1
    assert summary["tool_calls"][0]["id"] == "chatcmpl-tool-1234"
    assert summary["tool_calls"][0]["function"]["name"] == "web_search"
    assert summary["tool_calls"][0]["function"]["arguments"] == '{"q":"hi"}'


def test_select_tools_for_turn_keeps_web_search_and_tweet_fetch_eager():
    from grimoire.chat_mcp import (
        TOOL_SEARCH_TOOL_NAME,
        is_always_eager_mcp_tool,
        search_mcp_tools,
        select_tools_for_turn,
    )

    def mk_mcp(server: str, name: str) -> dict:
        return {
            "serverName": server,
            "definition": {
                "type": "function",
                "function": {
                    "name": name,
                    "description": f"Tool {name}",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        }

    mcp = [
        mk_mcp("Exa", "mcp__exa__web_search_exa"),
        mk_mcp("Exa", "mcp__exa__web_fetch_exa"),
        mk_mcp("tweet-fetch", "mcp__tweet__fetch_tweet"),
        mk_mcp("tweet-fetch", "mcp__tweet__get_replies"),
        *[mk_mcp("Photos", f"mcp__photos__tool_{i:02d}") for i in range(10)],
    ]
    assert is_always_eager_mcp_tool(mcp[0]) is True
    assert is_always_eager_mcp_tool(mcp[1]) is False
    assert is_always_eager_mcp_tool(mcp[2]) is True
    assert is_always_eager_mcp_tool(mcp[3]) is False

    direct = [
        {
            "type": "function",
            "function": {
                "name": "web_fetch",
                "description": "Fetch URL",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    initial = select_tools_for_turn(direct, mcp, set())
    names = [t["function"]["name"] for t in initial]
    assert names == [
        "web_fetch",
        "mcp__exa__web_search_exa",
        "mcp__tweet__fetch_tweet",
        TOOL_SEARCH_TOOL_NAME,
    ]
    tool_search_desc = initial[-1]["function"]["description"]
    assert "Exa (1)" in tool_search_desc
    assert "tweet-fetch (1)" in tool_search_desc
    assert "Photos (10)" in tool_search_desc

    # Unlocking a deferred tool appends after tool_search without duplicating eager tools.
    next_turn = select_tools_for_turn(
        direct,
        mcp,
        {"mcp__exa__web_search_exa", "mcp__photos__tool_00"},
    )
    assert [t["function"]["name"] for t in next_turn] == [
        "web_fetch",
        "mcp__exa__web_search_exa",
        "mcp__tweet__fetch_tweet",
        TOOL_SEARCH_TOOL_NAME,
        "mcp__photos__tool_00",
    ]

    # Browsing or searching deferred tools excludes already-eager tools.
    browse = search_mcp_tools(mcp, "*", limit=20)
    browse_names = [m["definition"]["function"]["name"] for m in browse["matches"]]
    assert browse["totalMatched"] == 12
    assert "mcp__exa__web_search_exa" not in browse_names
    assert "mcp__tweet__fetch_tweet" not in browse_names
    assert "mcp__exa__web_fetch_exa" in browse_names
    assert "mcp__tweet__get_replies" in browse_names

    exa_search = search_mcp_tools(mcp, "exa", limit=10)
    assert [m["definition"]["function"]["name"] for m in exa_search["matches"]] == [
        "mcp__exa__web_fetch_exa",
    ]


def test_build_completion_messages_preserves_prior_turn_reasoning():
    from grimoire.chat_compaction import estimate_completion_message_tokens, estimate_text_tokens
    from grimoire.chat_runs import build_completion_messages_from_index

    path = [
        {"id": "u1", "role": "user", "content": "DIY estrogen?"},
        {
            "id": "a1",
            "role": "assistant",
            "content": "From soy or yam phytosterols.",
            "reasoningContent": "Usually extraction from wild yams (diosgenin).",
        },
        {"id": "u2", "role": "user", "content": "And without reasoning?"},
        {
            "id": "a2",
            "role": "assistant",
            "content": "No thoughts here.",
            "reasoningContent": "   \n  ",
        },
        {"id": "u3", "role": "user", "content": "Use a tool"},
        {
            "id": "a3",
            "role": "assistant",
            "content": "Final tool answer.",
            "reasoningContent": "Round 1 thought.\n\nRound 2 thought.",
            "segments": [
                {
                    "kind": "activity",
                    "reasoning": "Round 1 thought.",
                    "toolCalls": [
                        {
                            "id": "call_1",
                            "name": "web_fetch",
                            "args": {"url": "https://example.com"},
                            "result": "ok",
                        }
                    ],
                },
                {
                    "kind": "activity",
                    "reasoning": "Round 2 thought.",
                    "toolCalls": [],
                },
                {"kind": "text", "text": "Final tool answer."},
            ],
        },
        {"id": "u4", "role": "user", "content": "Flat tool call"},
        {
            "id": "a4",
            "role": "assistant",
            "content": "Flat answer.",
            "reasoningContent": "Flat tool thought.",
            "toolCalls": [
                {
                    "id": "call_2",
                    "name": "web_fetch",
                    "args": {"url": "https://example.org"},
                    "result": "ok2",
                }
            ],
        },
        {"id": "u5", "role": "user", "content": "Follow-up"},
    ]

    msgs, _ = build_completion_messages_from_index(path, 0)

    # Non-tool assistant turn preserves reasoning_content; whitespace-only omits it.
    assert msgs[1] == {
        "role": "assistant",
        "content": "From soy or yam phytosterols.",
        "reasoning_content": "Usually extraction from wild yams (diosgenin).",
    }
    assert msgs[3] == {"role": "assistant", "content": "No thoughts here."}
    assert "reasoning_content" not in msgs[3]

    # Multi-round tool node preserves per-round reasoning on both tool-call and final messages.
    assert msgs[5]["role"] == "assistant"
    assert msgs[5]["reasoning_content"] == "Round 1 thought."
    assert msgs[5]["tool_calls"][0]["id"] == "call_1"
    assert msgs[6]["role"] == "tool"
    assert msgs[7] == {
        "role": "assistant",
        "content": "Final tool answer.",
        "reasoning_content": "Round 2 thought.",
    }

    # Flat toolCalls node attaches reasoning to the tool-call round without duplicating on final text.
    assert msgs[9]["role"] == "assistant"
    assert msgs[9]["reasoning_content"] == "Flat tool thought."
    assert msgs[10]["role"] == "tool"
    assert msgs[11] == {"role": "assistant", "content": "Flat answer."}
    assert "reasoning_content" not in msgs[11]

    # Token estimator accounts for reasoning_content.
    without_rc = {"role": "assistant", "content": "From soy or yam phytosterols."}
    with_rc = dict(msgs[1])
    assert estimate_completion_message_tokens(with_rc) == (
        estimate_completion_message_tokens(without_rc)
        + estimate_text_tokens(with_rc["reasoning_content"])
    )


def test_tool_loop_and_followup_turn_preserve_reasoning_end_to_end(isolated_env, monkeypatch):
    async def scenario():
        store, mgr = isolated_env
        user_hash = "u_preserve_think"
        conv = store.create_conversation(user_hash, title="Preserve Thinking")

        async def fake_fetch_public_url(url, _session, _max_chars=None):
            return ("Fetched body text.", "Example", url, None, False)

        monkeypatch.setattr("grimoire.chat_runs._fetch_public_url", fake_fetch_public_url)

        def make_stream(idx, _payload, _kwargs):
            async def gen():
                if idx == 0:
                    yield _sse_chunk({"reasoning_content": "R0: need to fetch link."})
                    yield _sse_chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_pt_1",
                                    "type": "function",
                                    "function": {
                                        "name": "web_fetch",
                                        "arguments": json.dumps({"url": "https://example.com"}),
                                    },
                                }
                            ]
                        },
                        finish_reason="tool_calls",
                    )
                    yield b"data: [DONE]\n\n"
                elif idx == 1:
                    yield _sse_chunk({"reasoning_content": "R1: got the page."})
                    yield _sse_chunk({"content": "Turn 1 answer."}, finish_reason="stop")
                    yield b"data: [DONE]\n\n"
                else:
                    yield _sse_chunk({"reasoning_content": "R2: checking prior thoughts."})
                    yield _sse_chunk({"content": "Turn 2 answer."}, finish_reason="stop")
                    yield b"data: [DONE]\n\n"

            return 200, gen()

        calls = _patch_model_streams(monkeypatch, make_stream)

        # Turn 1 (with tool call)
        run1, _u1, _a1 = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="Fetch example.com",
            model="test-model",
        )
        await asyncio.wait_for(run1.task, timeout=3.0)
        assert run1.status == "completed"
        assert len(calls) == 2

        # In-turn round 1 received round 0's reasoning_content on the assistant tool_calls message.
        round1_asst = [m for m in calls[1]["payload"]["messages"] if m.get("role") == "assistant"]
        assert len(round1_asst) == 1
        assert round1_asst[0]["reasoning_content"] == "R0: need to fetch link."

        # Turn 2 follows up on Turn 1's leaf node.
        saved = store.get_conversation_tree(user_hash, conv["id"])
        run2, _u2, _a2 = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=saved["currNode"],
            content="What did you think before?",
            model="test-model",
        )
        await asyncio.wait_for(run2.task, timeout=3.0)
        assert run2.status == "completed"
        assert len(calls) == 3

        # Turn 2 received BOTH rounds of Turn 1's reasoning_content.
        turn2_asst = [m for m in calls[2]["payload"]["messages"] if m.get("role") == "assistant"]
        assert len(turn2_asst) == 2
        assert turn2_asst[0]["reasoning_content"] == "R0: need to fetch link."
        assert turn2_asst[1]["reasoning_content"] == "R1: got the page."
        assert turn2_asst[1]["content"] == "Turn 1 answer."

    asyncio.run(scenario())


def test_html_render_tool_validates_rejects_vh_and_persists(isolated_env, monkeypatch):
    from grimoire.chat_tools_builtin import (
        find_html_viewport_height_unit,
        validate_html_render_arguments,
    )

    assert find_html_viewport_height_unit("<style>.x { min-height: 100vh; }</style>") == "100vh"
    assert find_html_viewport_height_unit('<div style="height: 50dvh"></div>') == "50dvh"
    assert find_html_viewport_height_unit("<!-- <div style='height:100vh'></div> -->") is None
    assert (
        find_html_viewport_height_unit('<style>.a::after { content: "100vh"; width: 50vmin; }</style>')
        is None
    )
    assert find_html_viewport_height_unit('<img src="data:image/png;base64,abc100vhXYZ">') is None

    validated = validate_html_render_arguments({
        "title": "  Latency chart  ",
        "html": "<div>Chart</div>",
        "height": 9999,
    })
    assert validated == {"title": "Latency chart", "html": "<div>Chart</div>", "height": 2000}

    async def scenario():
        store, mgr = isolated_env
        user_hash = account_hash("test-user")
        conv = store.upsert_conversation_tree(user_hash, {"id": "conv-html", "name": "HTML"})

        def make_stream(idx, payload, _kwargs):
            async def gen():
                if idx == 0:
                    tool_names = [t["function"]["name"] for t in (payload.get("tools") or [])]
                    assert "html_render" in tool_names
                    yield _sse_chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_html_bad",
                                    "type": "function",
                                    "function": {
                                        "name": "html_render",
                                        "arguments": json.dumps({
                                            "title": "Bad",
                                            "html": "<style>body{height:100vh}</style><div>oops</div>",
                                            "height": 320,
                                        }),
                                    },
                                }
                            ]
                        },
                        finish_reason="tool_calls",
                    )
                    yield b"data: [DONE]\n\n"
                elif idx == 1:
                    tool_msg = next(
                        m for m in reversed(payload["messages"]) if m.get("role") == "tool"
                    )
                    assert "viewport height unit (100vh)" in tool_msg["content"]
                    yield _sse_chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_html_ok",
                                    "type": "function",
                                    "function": {
                                        "name": "html_render",
                                        "arguments": json.dumps({
                                            "title": "Throughput comparison",
                                            "html": "<div id='chart'>SVG chart</div>",
                                            "height": 280,
                                        }),
                                    },
                                }
                            ]
                        },
                        finish_reason="tool_calls",
                    )
                    yield b"data: [DONE]\n\n"
                else:
                    tool_msg = next(
                        m for m in reversed(payload["messages"]) if m.get("role") == "tool"
                    )
                    assert 'Rendered inline HTML visual "Throughput comparison"' in tool_msg["content"]
                    yield _sse_chunk({"content": "GPU 1 leads on prefill."}, finish_reason="stop")
                    yield b"data: [DONE]\n\n"

            return 200, gen()

        _patch_model_streams(monkeypatch, make_stream)

        run, _u, _a = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="Compare throughput visually",
            model="test-model",
        )
        await asyncio.wait_for(run.task, timeout=3.0)
        assert run.status == "completed"
        assert run.final_node is not None
        tcs = run.final_node["toolCalls"]
        assert len(tcs) == 2
        assert tcs[0]["status"] == "error"
        assert tcs[1]["status"] == "completed"
        assert tcs[1]["source"] == "local"
        assert tcs[1]["args"] == {
            "title": "Throughput comparison",
            "html": "<div id='chart'>SVG chart</div>",
            "height": 280,
        }

        # Rehydrate from persisted tree and verify tool call survives reload cleanly.
        from grimoire.chat_runs import fold_conversation_tree

        raw = store.get_conversation_tree(user_hash, conv["id"])
        nodes, _tails, curr_node, _remap = fold_conversation_tree(raw)
        assert curr_node is not None
        leaf = nodes[curr_node]
        assert leaf["toolCalls"][1]["name"] == "html_render"
        assert leaf["toolCalls"][1]["source"] == "local"
        assert leaf["toolCalls"][1]["status"] == "completed"
        assert leaf["toolCalls"][1]["args"]["title"] == "Throughput comparison"

    asyncio.run(scenario())


def test_html_render_interleaved_text_and_visuals_preserve_segment_order(isolated_env, monkeypatch):
    async def scenario():
        store, mgr = isolated_env
        user_hash = account_hash("test-user")
        conv = store.upsert_conversation_tree(user_hash, {"id": "conv-html-seq", "name": "Interleaved"})

        def make_stream(idx, payload, _kwargs):
            async def gen():
                if idx == 0:
                    yield _sse_chunk({"content": "First, decode speed:"})
                    yield _sse_chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_seq_1",
                                    "type": "function",
                                    "function": {
                                        "name": "html_render",
                                        "arguments": json.dumps({
                                            "title": "Decode speed",
                                            "html": "<div>Chart 1</div>",
                                            "height": 200,
                                        }),
                                    },
                                }
                            ]
                        },
                        finish_reason="tool_calls",
                    )
                    yield b"data: [DONE]\n\n"
                elif idx == 1:
                    yield _sse_chunk({"content": "Next, KV memory:"})
                    yield _sse_chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_seq_2",
                                    "type": "function",
                                    "function": {
                                        "name": "html_render",
                                        "arguments": json.dumps({
                                            "title": "KV memory",
                                            "html": "<div>Chart 2</div>",
                                            "height": 180,
                                        }),
                                    },
                                }
                            ]
                        },
                        finish_reason="tool_calls",
                    )
                    yield b"data: [DONE]\n\n"
                else:
                    yield _sse_chunk({"content": "Summary complete."}, finish_reason="stop")
                    yield b"data: [DONE]\n\n"

            return 200, gen()

        _patch_model_streams(monkeypatch, make_stream)

        run, _u, _a = await mgr.start_run(
            user_hash=user_hash,
            user_sub="test-user",
            is_admin_caller=False,
            conversation_id=conv["id"],
            parent_id=None,
            content="Explain with interleaved visuals",
            model="test-model",
        )
        await asyncio.wait_for(run.task, timeout=3.0)
        assert run.status == "completed"

        from grimoire.chat_runs import fold_conversation_tree

        raw = store.get_conversation_tree(user_hash, conv["id"])
        nodes, _tails, curr_node, _remap = fold_conversation_tree(raw)
        assert curr_node is not None
        segs = nodes[curr_node]["segments"]
        assert [s["kind"] for s in segs] == ["text", "activity", "text", "activity", "text"]
        assert segs[0]["text"] == "First, decode speed:"
        assert segs[1]["toolCalls"][0]["args"]["title"] == "Decode speed"
        assert segs[2]["text"] == "Next, KV memory:"
        assert segs[3]["toolCalls"][0]["args"]["title"] == "KV memory"
        assert segs[4]["text"] == "Summary complete."

    asyncio.run(scenario())
