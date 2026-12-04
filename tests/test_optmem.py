"""Tests for OptMem store, auto-nap coordinator, REST routes, and chat run integration."""

from __future__ import annotations

import asyncio
import json
import os
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from grimoire.auth import account_hash
from grimoire.chat_runs import ChatRunManager, assemble_system_prompt
from grimoire.history import HistoryStore
from grimoire.optmem import (
    LOG_REC,
    RAW_MAX,
    TREE_REC,
    OptMemError,
    OptMemNapCoordinator,
    OptMemStore,
    clean_nap_summary,
    cover,
    parse_block_id,
)


def _u(name: str = "tester") -> str:
    return account_hash(name)


def test_cover_matches_optmem_invariants():
    assert cover(0, 96) == []
    assert cover(10, 96) == [(i, i + 1) for i in range(10)]
    blocks = cover(300, 96)
    assert len(blocks) <= 96
    # Contiguous tiling of [0, 300) with aligned power-of-two blocks
    cursor = 0
    for lo, hi in blocks:
        assert lo == cursor
        size = hi - lo
        assert size >= 1 and (size & (size - 1)) == 0
        assert lo % size == 0
        cursor = hi
    assert cursor == 300
    # Most recent memories remain verbatim (size == 1)
    assert blocks[-1] == (299, 300)
    assert blocks[-2] == (298, 299)


def test_store_binary_layout_and_utf8(tmp_path):
    store = OptMemStore(str(tmp_path))
    u = _u("alice")

    r0 = store.note(u, "yeowool likes foxes and builds lost.plus services", date_str="2026-05-10")
    r1 = store.note(u, "여울은 서울 시간(GMT+9)을 사용한다 🦊", date_str="2026-05-11")
    assert r0["id"] == 0
    assert r1["id"] == 1
    assert r1["pendingCompressions"] == 1

    log_file = os.path.join(store.user_dir(u, create=False), "LOG.txt")
    assert os.path.getsize(log_file) == 2 * LOG_REC

    # Write tree summary for 0-1
    assert store.tree_put(u, 0, 2, "yeowool builds lost.plus and uses GMT+9") is True
    tree_file = os.path.join(store.user_dir(u, create=False), "TREE", "2")
    assert os.path.getsize(tree_file) == TREE_REC
    assert store.pending_count(u) == 0

    # Recall works across ASCII and Korean UTF-8
    hits = store.recall(u, "GMT\\+9")
    assert hits["totalHits"] == 1
    assert "여울" in hits["matches"][0]

    # Zoom opens #0-1 into the two raw memories
    zoomed = store.zoom(u, "0-1")
    assert len(zoomed["lines"]) == 2
    assert zoomed["lines"][0].startswith("#0 2026-05-10 ")
    assert zoomed["lines"][1].startswith("#1 2026-05-11 ")

    # Forget drops summary but preserves LOG.txt
    forgot = store.forget(u, "0-1")
    assert forgot["forgottenCount"] == 1
    assert store.log_len(u) == 2
    assert store.pending_count(u) == 1


def test_recall_bounds_catastrophic_backtracking(tmp_path):
    import time

    store = OptMemStore(str(tmp_path))
    u = _u("redos")
    store.note(u, "a" * 80 + "!", date_str="2026-05-12")
    for pat in (r"(a+)+$", r"(a|aa)+$"):
        t0 = time.monotonic()
        try:
            res = store.recall(u, pat, timeout_s=0.1)
            assert res["totalHits"] == 0
        except OptMemError as exc:
            assert "timed out" in str(exc).lower()
        assert time.monotonic() - t0 < 0.5


def test_store_validation_and_crash_repair(tmp_path):
    store = OptMemStore(str(tmp_path))
    u = _u("bob")

    with pytest.raises(OptMemError):
        store.user_dir("../escape")
    with pytest.raises(OptMemError):
        store.note(u, "")
    with pytest.raises(OptMemError):
        store.note(u, "line1\nline2")
    with pytest.raises(OptMemError):
        store.note(u, "a" * 281)
    with pytest.raises(OptMemError):
        parse_block_id("1-2")  # unaligned
    with pytest.raises(OptMemError):
        parse_block_id("0-2")  # non-power-of-two

    store.note(u, "valid entry", date_str="2026-05-10")
    # Simulate crashed partial write at tail of LOG.txt
    lp = os.path.join(store.user_dir(u, create=False), "LOG.txt")
    with open(lp, "ab") as f:
        f.write(b"#1 2026-05-11 partial")
    r = store.note(u, "recovered entry", date_str="2026-05-11")
    assert r["id"] == 1
    assert os.path.getsize(lp) == 2 * LOG_REC


def test_import_and_nap_hierarchy(tmp_path):
    store = OptMemStore(str(tmp_path))
    u = _u("import-user")

    items = [(f"2026-05-{1 + (i // 4):02d}", f"Durable fact number {i}") for i in range(32)]
    res = store.import_entries(u, items)
    assert res["imported"] == 32
    assert res["totalMemories"] == 32
    # 32 memories -> 16 (size 2) + 8 (size 4) + 4 (size 8) + 2 (size 16) + 1 (size 32) = 31 blocks
    assert res["pendingCompressions"] == 31

    # Verify get_nap_inputs uses raw log for <= RAW_MAX and halves for > RAW_MAX
    assert "#0 2026-05-01" in store.get_nap_inputs(u, 0, RAW_MAX)

    # Non-monotonic import date must fail
    with pytest.raises(OptMemError):
        store.import_entries(u, [("2026-04-01", "too old")])

    coord = OptMemNapCoordinator(store)

    async def fake_completion(_model, prompt, _user_hash):
        first_line = prompt.splitlines()[0]
        return f"<think>brief thought</think>\nSummary of {first_line.split()[2]}"

    async def _run():
        with (
            patch("grimoire.optmem._select_nap_model", return_value="Step-5-Preview"),
            patch("grimoire.optmem._call_nap_completion", side_effect=fake_completion),
        ):
            return await coord.run_nap_for_user(u, max_blocks=64)

    nap_res = asyncio.run(_run())
    assert nap_res["compressed"] == 31
    assert nap_res["failed"] == 0
    assert nap_res["remaining"] == 0

    # Level 32 used two level-16 summaries
    inputs_32 = store.get_nap_inputs(u, 0, 32)
    assert "#0-15 " in inputs_32 and "#16-31 " in inputs_32

    # Wake with small budget uses tree summaries
    w = store.wake(u, budget=8)
    assert w["totalMemories"] == 32
    assert w["missingBlocks"] == []
    assert any(line.startswith("#0-15 ") for line in w["lines"])
    assert w["lines"][-1].startswith("#31 ")


def test_clean_nap_summary():
    assert clean_nap_summary('<think>reasoning</think>\n"#0-15 Built OptMem cleanly."') == "Built OptMem cleanly."
    assert clean_nap_summary("16-31: Shipped v1.7.0") == "Shipped v1.7.0"
    assert clean_nap_summary("<think>unclosed") is None


def test_memory_routes_and_user_isolation(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from grimoire.routes import memory as memory_routes
    from grimoire.settings import SettingsStore

    store = OptMemStore(str(tmp_path / "optmem"))
    settings = SettingsStore(str(tmp_path / "settings.sqlite3"))
    coord = OptMemNapCoordinator(store)

    monkeypatch.setattr(memory_routes, "optmem_store", store)
    monkeypatch.setattr(memory_routes, "optmem_nap_coordinator", coord)
    monkeypatch.setattr(memory_routes, "settings_store", settings)

    app = FastAPI()
    app.include_router(memory_routes.router)
    client = TestClient(app)

    alice_h = _u("alice")
    bob_h = _u("bob")

    with patch.object(memory_routes, "require_api", return_value=("alice", alice_h)):
        r = client.post("/memory/note", json={"text": "Alice secret fact", "date": "2026-12-01"})
        assert r.status_code == 200
        assert r.json()["id"] == 0

        r2 = client.get("/memory")
        assert r2.status_code == 200
        assert r2.json()["enabled"] is True
        assert r2.json()["totalMemories"] == 1

        r3 = client.put("/memory/config", json={"enabled": False, "wakeLines": 48})
        assert r3.status_code == 200
        assert r3.json()["enabled"] is False
        assert r3.json()["config"]["WAKE_LINES"] == 48

    # Bob cannot see Alice's memories
    with patch.object(memory_routes, "require_api", return_value=("bob", bob_h)):
        rb = client.get("/memory/recall", params={"q": "Alice"})
        assert rb.status_code == 200
        assert rb.json()["totalHits"] == 0


def test_chat_run_freezes_wake_snapshot_and_executes_memory_tools(tmp_path, monkeypatch):
    from grimoire import chat_runs as cr
    from grimoire import entrypoint as ep
    from grimoire.routes import memory as memory_routes
    from grimoire.settings import SettingsStore

    hstore = HistoryStore(str(tmp_path / "history.sqlite3"))
    mstore = OptMemStore(str(tmp_path / "optmem"))
    sstore = SettingsStore(str(tmp_path / "settings.sqlite3"))
    coord = OptMemNapCoordinator(mstore)

    monkeypatch.setattr(ep, "history_store", hstore)
    monkeypatch.setattr(cr, "optmem_store", mstore)
    monkeypatch.setattr(cr, "optmem_nap_coordinator", coord)
    monkeypatch.setattr(memory_routes, "settings_store", sstore)

    u = _u("chat-user")
    mstore.note(u, "User prefers spring animations over ease-in-out", date_str="2026-12-01")

    conv = hstore.upsert_conversation_tree(u, {"id": "conv-mem", "name": "New chat"})
    mgr = ChatRunManager()

    captured_requests: list[dict] = []

    async def fake_stream(run, conv_id, req_body, **kwargs):
        captured_requests.append(json.loads(json.dumps(req_body)))
        call_idx = len(captured_requests)
        if call_idx == 1:
            return {
                "content": "",
                "reasoning": "",
                "tool_calls": [
                    {
                        "id": "call_mem_1",
                        "type": "function",
                        "function": {
                            "name": "memory_note",
                            "arguments": json.dumps({"text": "User works on Chat.app"}),
                        },
                    }
                ],
                "usage": None,
                "timings": None,
                "finish_reason": "tool_calls",
            }
        return {
            "content": "Noted!",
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
            patch.object(coord, "schedule_nap") as mock_nap,
        ):
            run1, _, asst1 = await mgr.start_run(
                user_hash=u,
                user_sub="chat-user",
                is_admin_caller=True,
                conversation_id=conv["id"],
                parent_id=None,
                content="Remember that I work on Chat.app",
                model="Step-5-Preview",
                local_date="2026-12-04",
            )
            await run1.task

            # Turn 2 in the SAME conversation must reuse the exact Turn-1 system prompt
            run2, _, _ = await mgr.start_run(
                user_hash=u,
                user_sub="chat-user",
                is_admin_caller=True,
                conversation_id=conv["id"],
                parent_id=asst1["id"],
                content="Thanks!",
                model="Step-5-Preview",
                local_date="2026-12-04",
            )
            await run2.task
            return mock_nap.call_count

    nap_calls = asyncio.run(_run())
    assert mstore.log_len(u) == 2
    assert nap_calls >= 1

    # Turn 1 had memory_note in tools and pre-existing memory in system prompt
    sys_turn1 = captured_requests[0]["messages"][0]["content"]
    sys_turn2 = captured_requests[2]["messages"][0]["content"]
    assert "User prefers spring animations" in sys_turn1
    assert "User works on Chat.app" not in sys_turn1
    # KV-cache invariant: Turn 2 system prompt is byte-for-byte identical to Turn 1
    assert sys_turn2 == sys_turn1

    tool_names = {t["function"]["name"] for t in captured_requests[0]["tools"]}
    assert {"memory_note", "memory_recall", "memory_zoom", "memory_forget"}.issubset(tool_names)

    # Sanity check assemble_system_prompt ordering (OptMem comes after User Instructions)
    assembled = assemble_system_prompt(
        "Step-5-Preview", "2026-12-04", "Be concise.", None, memory_context="#0 2026-12-01 hi"
    )
    assert assembled.index("## User Instructions") < assembled.index("## Memory (OptMem)")


def test_chat_run_appends_optmem_to_explicit_system_message(tmp_path, monkeypatch):
    from grimoire import chat_runs as cr
    from grimoire import entrypoint as ep
    from grimoire.routes import memory as memory_routes
    from grimoire.settings import SettingsStore

    hstore = HistoryStore(str(tmp_path / "history.sqlite3"))
    mstore = OptMemStore(str(tmp_path / "optmem"))
    sstore = SettingsStore(str(tmp_path / "settings.sqlite3"))
    coord = OptMemNapCoordinator(mstore)

    monkeypatch.setattr(ep, "history_store", hstore)
    monkeypatch.setattr(cr, "optmem_store", mstore)
    monkeypatch.setattr(cr, "optmem_nap_coordinator", coord)
    monkeypatch.setattr(memory_routes, "settings_store", sstore)

    u = _u("sys-user")
    mstore.note(u, "User runs Grimoire on Linux", date_str="2026-12-01")
    conv = hstore.upsert_conversation_tree(u, {"id": "conv-explicit-sys", "name": "Legacy"})
    sys_msg = hstore.create_message_branch(
        u,
        conv["id"],
        {"id": "msg_sys", "role": "system", "type": "system", "content": "Custom system policy."},
    )

    mgr = ChatRunManager()
    captured: list[dict] = []

    async def fake_stream(run, conv_id, req_body, **kwargs):
        captured.append(json.loads(json.dumps(req_body)))
        return {
            "content": "Done",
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
                user_sub="sys-user",
                is_admin_caller=True,
                conversation_id=conv["id"],
                parent_id=sys_msg["id"],
                content="Hello",
                model="Step-5-Preview",
                local_date="2026-12-04",
            )
            await run.task

    asyncio.run(_run())
    sys_content = captured[0]["messages"][0]["content"]
    assert sys_content.startswith("Custom system policy.")
    assert "## Memory (OptMem)" in sys_content
    assert "User runs Grimoire on Linux" in sys_content
