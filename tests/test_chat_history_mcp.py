"""Tests for FTS5 conversation search, paged chat history tools, /history/search, and /mcp."""

from __future__ import annotations

import json
import sqlite3
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from grimoire import config
from grimoire.auth import AuthIdentity, account_hash
from grimoire.chat_history_tools import (
    CHAT_HISTORY_TOOL_NAMES,
    ChatHistoryToolError,
    execute_chat_history_tool,
)
from grimoire.history import HistoryStore


def _make_tree_conv(
    store: HistoryStore,
    user_hash: str,
    conv_id: str,
    title: str,
    messages: list[dict],
    *,
    model: str = "qwen4-35b",
    last_modified: int = 1_700_000_000_000,
):
    store.upsert_conversation_tree(
        user_hash,
        {
            "id": conv_id,
            "name": title,
            "model": model,
            "lastModified": last_modified,
        },
    )
    parent_id = None
    for idx, m in enumerate(messages):
        created = store.create_message_branch(
            user_hash,
            conv_id,
            {
                "id": m.get("id") or f"{conv_id}_m{idx}",
                "parent": m.get("parent", parent_id),
                "role": m.get("role", "user"),
                "type": m.get("type", m.get("role", "user")),
                "content": m.get("content", ""),
                "timestamp": m.get("timestamp", last_modified + idx * 1000),
                "extra": m.get("extra"),
                "toolCalls": m.get("toolCalls"),
                "model": m.get("model", model),
            },
        )
        parent_id = created["id"]
    # Keep deterministic ordering timestamp after message inserts.
    store.patch_conversation_tree(user_hash, conv_id, {"lastModified": last_modified})


def test_fts_search_titles_messages_artifacts_cjk_and_isolation(tmp_path):
    store = HistoryStore(path=str(tmp_path / "history.sqlite3"))
    u1 = account_hash("user-1")
    u2 = account_hash("user-2")

    _make_tree_conv(
        store,
        u1,
        "conv-sourdough",
        "Weekend Baking Notes",
        [
            {"id": "m1", "role": "user", "content": "How do I hydrate sourdough starter at 75%?"},
            {
                "id": "m2",
                "role": "assistant",
                "content": "<think>secret chain of thought xylophone</think>Use a 1:2:2 ratio with warm water.",
                "extra": [
                    {
                        "presentation": "artifact",
                        "artifactId": "art-1",
                        "name": "levain-schedule.md",
                        "mimeType": "text/markdown",
                        "content": "Autolyse for 45 minutes before adding kosher salt.",
                    }
                ],
            },
        ],
        last_modified=1_700_000_100_000,
    )
    _make_tree_conv(
        store,
        u1,
        "conv-korean",
        "자막 파이프라인 정리",
        [
            {
                "id": "mk1",
                "role": "user",
                "content": "서울역에서 html_render로 v1.8.1 릴리즈 노트 차트를 그려줘 data:image/png;base64,AAAAABBBBBCCCCCDDDDD",
            }
        ],
        last_modified=1_700_000_200_000,
    )
    _make_tree_conv(
        store,
        u2,
        "conv-other",
        "Other Account Sourdough",
        [{"id": "mo1", "role": "user", "content": "sourdough secret belonging to user 2"}],
        last_modified=1_700_000_300_000,
    )

    # Message body search + account isolation
    res = store.search_conversations(u1, "sourdough")
    assert res["total"] == 1
    assert res["results"][0]["conversationId"] == "conv-sourdough"
    assert "message" in res["results"][0]["matchedIn"]
    assert res["results"][0]["messageId"] == "m1"
    assert "sourdough" in res["results"][0]["snippet"].lower()

    # Artifact content search
    art_res = store.search_conversations(u1, "autolyse")
    assert art_res["total"] == 1
    assert art_res["results"][0]["conversationId"] == "conv-sourdough"
    assert "artifact" in art_res["results"][0]["matchedIn"]
    assert "levain-schedule.md" in art_res["results"][0]["snippet"]

    # Stripped <think> and base64 payloads are never indexed
    assert store.search_conversations(u1, "xylophone")["total"] == 0
    assert store.search_conversations(u1, "AAAAABBBBBCCCCC")["total"] == 0

    # Korean inflection, mid-word snake_case, and dotted version search
    ko_res = store.search_conversations(u1, "서울역")
    assert [r["conversationId"] for r in ko_res["results"]] == ["conv-korean"]
    sub_res = store.search_conversations(u1, "render")
    assert [r["conversationId"] for r in sub_res["results"]] == ["conv-korean"]
    ver_res = store.search_conversations(u1, "v1.8.1")
    assert [r["conversationId"] for r in ver_res["results"]] == ["conv-korean"]

    # Mutations stay in sync: rename, message edit, delete
    store.patch_conversation_tree(u1, "conv-sourdough", {"name": "Brioche Guide"})
    assert store.search_conversations(u1, "Brioche")["total"] == 1
    assert store.search_conversations(u1, "Weekend Baking")["total"] == 0

    store.update_message_tree(u1, "conv-sourdough", "m1", {"content": "How do I fold focaccia dough?"})
    assert store.search_conversations(u1, "sourdough")["total"] == 0
    assert store.search_conversations(u1, "focaccia")["total"] == 1

    store.delete_conversation_with_options(u1, "conv-sourdough")
    assert store.search_conversations(u1, "focaccia")["total"] == 0


def test_fts_backfill_on_existing_database(tmp_path):
    db_path = tmp_path / "legacy.sqlite3"
    store1 = HistoryStore(path=str(db_path))
    u1 = account_hash("legacy-user")
    store1.create_conversation(
        u1,
        title="Old Migration Chat",
        messages=[{"role": "user", "content": "remember the tungsten filament spec"}],
    )
    # Simulate upgrading an existing DB with an empty FTS docs table.
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM history_fts_docs")
    store2 = HistoryStore(path=str(db_path))
    res = store2.search_conversations(u1, "tungsten")
    assert res["total"] == 1
    assert res["results"][0]["title"] == "Old Migration Chat"


def test_chat_list_cursor_pagination_and_chat_read_paging(tmp_path):
    store = HistoryStore(path=str(tmp_path / "history.sqlite3"))
    u1 = account_hash("pager-user")

    for i in range(5):
        _make_tree_conv(
            store,
            u1,
            f"c{i}",
            f"Chat {i}",
            [
                {"id": f"c{i}_u0", "role": "user", "content": f"Question {i}"},
                {"id": f"c{i}_a0", "role": "assistant", "content": f"Answer {i} " + ("x" * 2500)},
                {"id": f"c{i}_u1", "role": "user", "content": f"Followup {i}"},
                {"id": f"c{i}_a1", "role": "assistant", "content": f"Final {i}"},
            ],
            last_modified=1_700_000_000_000 + i * 10_000,
        )

    page1 = execute_chat_history_tool(store, u1, "chat_list", {"limit": 2})
    assert [c["conversationId"] for c in page1["conversations"]] == ["c4", "c3"]
    assert page1["hasMore"] is True
    assert page1["nextCursor"]
    assert page1["conversations"][0]["link"].endswith("/?chat=c4")

    page2 = execute_chat_history_tool(
        store, u1, "chat_list", {"limit": 2, "cursor": page1["nextCursor"]}
    )
    assert [c["conversationId"] for c in page2["conversations"]] == ["c2", "c1"]
    assert page2["hasMore"] is True

    page3 = execute_chat_history_tool(
        store, u1, "chat_list", {"limit": 2, "cursor": page2["nextCursor"]}
    )
    assert [c["conversationId"] for c in page3["conversations"]] == ["c0"]
    assert page3["hasMore"] is False
    assert page3["nextCursor"] is None

    # Default chat_read returns newest turns first (chronological within page)
    latest = execute_chat_history_tool(store, u1, "chat_read", {"conversation_id": "c4", "limit": 2})
    assert latest["totalMessages"] == 4
    assert [m["index"] for m in latest["messages"]] == [2, 3]
    assert latest["hasMoreBefore"] is True
    assert latest["earlierIndex"] == 2
    assert latest["hasMoreAfter"] is False

    # Page backward using earlierIndex
    older = execute_chat_history_tool(
        store,
        u1,
        "chat_read",
        {"conversation_id": "c4", "limit": 2, "before_index": latest["earlierIndex"]},
    )
    assert [m["index"] for m in older["messages"]] == [0, 1]
    assert older["hasMoreBefore"] is False
    assert older["hasMoreAfter"] is True
    assert older["nextIndex"] == 1

    # Read from start with after_index=-1 and test long-message continuation
    from_start = execute_chat_history_tool(
        store,
        u1,
        "chat_read",
        {"conversation_id": "c4", "limit": 2, "after_index": -1, "max_chars": 1200},
    )
    long_msg = from_start["messages"][1]
    assert long_msg["truncated"] is True
    assert isinstance(long_msg["nextTextOffset"], int)

    cont = execute_chat_history_tool(
        store,
        u1,
        "chat_read",
        {
            "conversation_id": "c4",
            "message_id": "c4_a0",
            "text_offset": long_msg["nextTextOffset"],
            "max_chars": 3000,
        },
    )
    assert len(cont["messages"]) == 1
    assert cont["messages"][0]["truncated"] is False
    assert len(long_msg["content"]) + len(cont["messages"][0]["content"]) == len(
        "Answer 4 " + ("x" * 2500)
    )

    with pytest.raises(ChatHistoryToolError):
        execute_chat_history_tool(store, account_hash("stranger"), "chat_read", {"conversation_id": "c4"})


def test_history_search_route_and_mcp_server_routes(tmp_path, monkeypatch):
    from grimoire import entrypoint
    from grimoire.routes import history as history_routes
    from grimoire.routes import mcp_server as mcp_routes

    store = HistoryStore(path=str(tmp_path / "route_history.sqlite3"))
    monkeypatch.setattr(entrypoint, "history_store", store)
    monkeypatch.setattr(history_routes, "_history_store", lambda: store)
    monkeypatch.setattr(mcp_routes, "_history_store", lambda: store)

    sub = "acct-42"
    uh = account_hash(sub)
    _make_tree_conv(
        store,
        uh,
        "conv-nginx",
        "Nginx Reverse Proxy",
        [
            {"id": "mn1", "role": "user", "content": "How do I enable HTTP/2 keepalives in nginx?"},
            {"id": "mn2", "role": "assistant", "content": "Set keepalive_timeout 65s in http {}."},
        ],
    )

    client = TestClient(entrypoint.app)
    auth_headers = {
        config.INTERNAL_AUTH_SUB_HEADER: sub,
        config.INTERNAL_AUTH_ROLE_HEADER: "user",
    }

    # REST /history/search works and does not collide with /history/{conversation_id}
    r = client.get("/history/search", params={"q": "keepalive_timeout"}, headers=auth_headers)
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 1
    assert body["results"][0]["conversationId"] == "conv-nginx"
    assert body["results"][0]["messageId"] == "mn2"

    # MCP initialize
    r_init = client.post(
        "/mcp",
        headers=auth_headers,
        json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
    )
    assert r_init.status_code == 200
    assert r_init.json()["result"]["protocolVersion"] == "2025-06-18"
    assert r_init.json()["result"]["serverInfo"]["name"] == "chat.lost.plus"

    # MCP notification returns 202 empty
    r_notif = client.post(
        "/mcp",
        headers=auth_headers,
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    assert r_notif.status_code == 202

    # MCP tools/list returns all 3 read-only tools with cache header
    r_list = client.post(
        "/mcp",
        headers=auth_headers,
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    )
    assert r_list.status_code == 200
    assert "max-age=300" in r_list.headers.get("cache-control", "")
    tool_names = {t["name"] for t in r_list.json()["result"]["tools"]}
    assert tool_names == set(CHAT_HISTORY_TOOL_NAMES)

    # MCP tools/call chat_search
    r_call = client.post(
        "/mcp",
        headers=auth_headers,
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "chat_search", "arguments": {"query": "keepalive"}},
        },
    )
    assert r_call.status_code == 200
    call_res = r_call.json()["result"]
    assert call_res["isError"] is False
    parsed = json.loads(call_res["content"][0]["text"])
    assert parsed["total"] == 1
    assert parsed["results"][0]["conversationId"] == "conv-nginx"
    assert "chat=conv-nginx" in parsed["results"][0]["link"]

    # GET /mcp -> 405, DELETE /mcp -> 204
    assert client.get("/mcp", headers=auth_headers).status_code == 405
    assert client.delete("/mcp", headers=auth_headers).status_code == 204


def test_proxy_mcp_oauth_discovery_cors_and_no_cookie_fallback():
    from grimoire import proxy_app

    client = TestClient(proxy_app.app)

    # RFC 9728 protected-resource metadata is public
    meta = client.get("/.well-known/oauth-protected-resource/mcp")
    assert meta.status_code == 200
    meta_json = meta.json()
    assert meta_json["resource"] == f"{config.PUBLIC_ORIGIN}/mcp"
    assert meta_json["authorization_servers"] == [config.AUTH_ORIGIN]
    assert meta_json["scopes_supported"] == [config.AUTH_TOKEN_SERVICE]

    # CORS preflight works without auth
    pre = client.options("/mcp", headers={"Origin": "https://claude.ai"})
    assert pre.status_code == 204
    assert pre.headers["access-control-allow-origin"] == "https://claude.ai"
    assert "authorization" in pre.headers["access-control-allow-headers"].lower()

    # Missing credential returns OAuth-aware 401 even if a browser cookie is present
    unauth = client.post(
        "/mcp",
        cookies={config.AUTH_COOKIE_NAME: "browser-session-cookie"},
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
    )
    assert unauth.status_code == 401
    www_auth = unauth.headers.get("www-authenticate", "")
    assert 'realm="auth.lost.plus"' in www_auth
    assert "/.well-known/oauth-protected-resource/mcp" in www_auth
    assert f'scope="{config.AUTH_TOKEN_SERVICE}"' in www_auth

    # Valid bearer credential forwards to manager /mcp
    fake_ident = AuthIdentity(sub="acct-42", email="a@b.c", name="A", role="user", services=("chat",))
    with (
        patch.object(proxy_app, "authenticate_mcp_public", new=AsyncMock(return_value=fake_ident)),
        patch.object(
            proxy_app,
            "_forward_to_manager",
            new=AsyncMock(return_value=proxy_app.Response('{"ok":true}', media_type="application/json")),
        ) as fwd_mock,
    ):
        ok = client.post(
            "/mcp",
            headers={"Authorization": "Bearer test-token", "Origin": "https://example.com"},
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert ok.status_code == 200
        assert ok.headers["access-control-allow-origin"] == "https://example.com"
        assert fwd_mock.await_count == 1
        assert fwd_mock.await_args.args[1] == "mcp"


def test_chat_run_exposes_and_executes_chat_history_tools(tmp_path, monkeypatch):
    import asyncio
    from grimoire import chat_runs as cr
    from grimoire import entrypoint as ep
    from grimoire.routes import memory as memory_routes
    from grimoire.settings import SettingsStore

    hstore = HistoryStore(str(tmp_path / "run_history.sqlite3"))
    sstore = SettingsStore(str(tmp_path / "run_settings.sqlite3"))
    monkeypatch.setattr(ep, "history_store", hstore)
    monkeypatch.setattr(memory_routes, "settings_store", sstore)

    u = account_hash("run-user")
    _make_tree_conv(
        hstore,
        u,
        "conv-old",
        "Deployment Checklist",
        [
            {"id": "old-u1", "role": "user", "content": "Where does the caddy config live?"},
            {"id": "old-a1", "role": "assistant", "content": "It lives at /etc/caddy/Caddyfile on oci-ubuntu."},
        ],
    )
    hstore.upsert_conversation_tree(u, {"id": "conv-now", "name": "New chat"})

    mgr = cr.ChatRunManager()
    captured: list[dict] = []

    async def fake_stream(run, conv_id, req_body, **kwargs):
        captured.append(json.loads(json.dumps(req_body)))
        if len(captured) == 1:
            return {
                "content": "",
                "reasoning": "",
                "tool_calls": [
                    {
                        "id": "call_hist_1",
                        "type": "function",
                        "function": {
                            "name": "chat_search",
                            "arguments": json.dumps({"query": "Caddyfile"}),
                        },
                    }
                ],
                "usage": None,
                "timings": None,
                "finish_reason": "tool_calls",
            }
        return {
            "content": "Found it in [Deployment Checklist](https://chat.lost.plus/?chat=conv-old).",
            "reasoning": "",
            "tool_calls": [],
            "usage": None,
            "timings": None,
            "finish_reason": "stop",
        }

    async def _run():
        with (
            patch.object(cr, "_stream_completion_inprocess", side_effect=fake_stream),
            patch.object(cr, "_generate_turn1_title_for_run", new=AsyncMock()),
        ):
            run, _, _ = await mgr.start_run(
                user_hash=u,
                user_sub="run-user",
                is_admin_caller=False,
                conversation_id="conv-now",
                parent_id=None,
                content="Where did we say the caddy config lives?",
                model="qwen4-35b",
                local_date="2026-12-09",
            )
            await run.task

    asyncio.run(_run())
    assert len(captured) == 2
    advertised = {t["function"]["name"] for t in captured[0]["tools"]}
    assert CHAT_HISTORY_TOOL_NAMES.issubset(advertised)
    tool_msgs = [m for m in captured[1]["messages"] if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    tool_payload = json.loads(tool_msgs[0]["content"])
    assert tool_payload["total"] == 1
    assert tool_payload["results"][0]["conversationId"] == "conv-old"
    assert "/etc/caddy/Caddyfile" in tool_payload["results"][0]["snippet"]


def test_long_conversation_does_not_crowd_out_older_matches_or_date_bounds(tmp_path):
    store = HistoryStore(path=str(tmp_path / "crowd.sqlite3"))
    u = account_hash("crowd-user")

    _make_tree_conv(
        store,
        u,
        "conv-older",
        "Older Thread",
        [{"id": "o1", "role": "user", "content": "single needle mention here"}],
        last_modified=1_700_000_000_000,
    )
    _make_tree_conv(
        store,
        u,
        "conv-huge",
        "Huge Thread",
        [
            {"id": f"h{i}", "role": "user", "content": f"message {i} repeating needle many times"}
            for i in range(210)
        ],
        last_modified=1_700_010_000_000,
    )

    both = store.search_conversations(u, "needle", limit=10)
    assert both["total"] == 2
    assert {r["conversationId"] for r in both["results"]} == {"conv-huge", "conv-older"}

    bounded = store.search_conversations(u, "needle", limit=10, before_ms=1_700_005_000_000)
    assert bounded["total"] == 1
    assert bounded["results"][0]["conversationId"] == "conv-older"

    # Substring fallback (e.g. non-word punctuation or mid-word) also respects grouping & date bounds.
    sub_bounded = store.search_conversations(u, "eedl", limit=10, before_ms=1_700_005_000_000)
    assert sub_bounded["total"] == 1
    assert sub_bounded["results"][0]["conversationId"] == "conv-older"


def test_fts_diacritics_and_mixed_legacy_tree_paging(tmp_path):
    store = HistoryStore(path=str(tmp_path / "mixed.sqlite3"))
    u = account_hash("mixed-user")

    # Diacritics normalization proves the FTS5 path (not just LIKE fallback) executed cleanly.
    _make_tree_conv(
        store,
        u,
        "conv-old-tree",
        "Café Recipes",
        [{"id": "cafe-1", "role": "user", "content": "crème brûlée tips"}],
        last_modified=1_700_000_000_000,  # Nov 2023
    )
    cafe_res = store.search_conversations(u, "cafe")
    assert cafe_res["total"] == 1
    assert cafe_res["results"][0]["conversationId"] == "conv-old-tree"
    brulee_res = store.search_conversations(u, "brulee")
    assert brulee_res["total"] == 1
    assert brulee_res["results"][0]["conversationId"] == "conv-old-tree"

    # Legacy create_conversation() leaves last_modified_ms NULL; it must still sort above Nov 2023.
    legacy = store.create_conversation(
        u,
        title="Brand New Legacy Chat",
        messages=[{"role": "user", "content": "hello from legacy API"}],
    )
    page1 = store.list_conversations_paged(u, limit=1)
    assert [c["conversationId"] for c in page1["conversations"]] == [legacy["id"]]
    assert page1["hasMore"] is True
    assert page1["nextCursor"]

    page2 = store.list_conversations_paged(u, limit=1, cursor=page1["nextCursor"])
    assert [c["conversationId"] for c in page2["conversations"]] == ["conv-old-tree"]
    assert page2["hasMore"] is False


def test_substring_search_all_terms_and_pagination_invariance(tmp_path):
    store = HistoryStore(path=str(tmp_path / "sub.sqlite3"))
    u = account_hash("sub-user")

    _make_tree_conv(
        store,
        u,
        "conv-six",
        "Counting",
        [{"id": "six-1", "role": "user", "content": "one two three four five six"}],
        last_modified=1_700_000_000_000,
    )
    assert store.search_conversations(u, "one two three four five six unicorn")["total"] == 0

    for i in range(12):
        _make_tree_conv(
            store,
            u,
            f"conv-r-{i}",
            f"Render Chat {i}",
            [{"id": f"r-{i}", "role": "user", "content": f"render pipeline {i}"}],
            last_modified=1_700_000_010_000 + i * 1000,
        )
    _make_tree_conv(
        store,
        u,
        "conv-prerender",
        "Build Step",
        [{"id": "pre-1", "role": "user", "content": "prerender step failed"}],
        last_modified=1_700_000_500_000,
    )

    p1 = store.search_conversations(u, "render", limit=10, offset=0)
    p2 = store.search_conversations(u, "render", limit=10, offset=10)
    assert p1["total"] == 13
    assert p2["total"] == 13
    p1_ids = [r["conversationId"] for r in p1["results"]]
    p2_ids = [r["conversationId"] for r in p2["results"]]
    assert len(set(p1_ids) & set(p2_ids)) == 0
    assert "conv-prerender" in set(p1_ids) | set(p2_ids)




