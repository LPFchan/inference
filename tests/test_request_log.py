"""Tests for the Spark request log and its hook in the public proxy."""

import asyncio
import gc
import json
import os
import sqlite3
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from grimoire import config, proxy_app, request_log
from grimoire.auth import AuthIdentity

SPARK = "http://spark2.example:8891"
ALICE = AuthIdentity("u-1", "a@b.c", "Alice", "user", ("chat",))


def _sse(*events):
    return [f"data: {json.dumps(event)}\n\n".encode() for event in events] + [b"data: [DONE]\n\n"]


CHAT = _sse(
    {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"reasoning_content": "hm"}}]},
    {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"content": "Hi"}}]},
    {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "id": "t", "function": {"name": "ls", "arguments": "{\"a\""}}]}}]},
    {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "function": {"arguments": ":1}"}}]}, "finish_reason": "tool_calls"}]},
    {"id": "chatcmpl-1", "choices": [], "usage": {
        "prompt_tokens": 9, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 3}}},
)
RESPONSES = _sse(
    {"type": "response.created", "response": {"id": "resp_1"}},
    {"type": "response.reasoning_text.delta", "delta": "hm"},
    {"type": "response.output_text.delta", "delta": "Hi"},
    {"type": "response.completed", "response": {"id": "resp_1", "status": "completed", "usage": {
        "input_tokens": 9, "output_tokens": 4, "input_tokens_details": {"cached_tokens": 3}}}},
)
MESSAGES = _sse(
    {"type": "message_start", "message": {"id": "msg_1", "usage": {
        "input_tokens": 6, "output_tokens": 0, "cache_read_input_tokens": 3, "cache_creation_input_tokens": 0}}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hi"}},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}},
)
CHAT_JSON = [json.dumps({"id": "chatcmpl-2", "choices": [{"message": {"content": "Hi", "reasoning_content": "hm"},
             "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 4,
             "prompt_tokens_details": {"cached_tokens": 3}}}).encode()]


@pytest.fixture
def log(monkeypatch, tmp_path):
    """The proxy with a log whose thread is replaced by explicit flushes."""
    log = request_log.RequestLog(str(tmp_path / "requests.sqlite3"))
    log._thread = object()
    monkeypatch.setattr(proxy_app, "request_log", log)
    monkeypatch.setattr(proxy_app, "authenticate_public", AsyncMock(return_value=ALICE))
    monkeypatch.setattr(request_log.registry, "resolve", lambda name: name)
    monkeypatch.setattr(request_log.registry, "get", lambda name: {"remote-url": SPARK if name == "spark" else "http://x"})
    return log


def _call(monkeypatch, path, chunks, *, model="spark", backend=SPARK, status=200, stream=True):
    class Upstream:
        status_code = status
        headers = {"content-type": "text/event-stream" if stream else "application/json"}
        if backend is not None:
            headers[config.INTERNAL_BACKEND_HEADER] = backend

        async def aiter_raw(self):
            for chunk in chunks:
                yield chunk

        async def aclose(self):
            pass

    class Client:
        def build_request(self, *args, **kwargs):
            return object()

    monkeypatch.setattr(proxy_app, "get_proxy_client", lambda: Client())
    monkeypatch.setattr(proxy_app, "send_while_connected", AsyncMock(return_value=Upstream()))
    return TestClient(proxy_app.app).post(path, headers={
        "authorization": "Bearer SECRET-KEY", "user-agent": "agent/1", "cf-connecting-ip": "203.0.113.9",
    }, json={"model": model, "stream": stream, "reasoning_effort": "high",
             "messages": [{"role": "user", "content": "PRIVATE PROMPT"}]})


def _rows(log):
    conn = log._connect()
    log.flush(conn)
    conn.row_factory = sqlite3.Row
    return [dict(row) for row in conn.execute("SELECT * FROM requests")]


@pytest.mark.parametrize("path, chunks, stream, finish", [
    ("/v1/chat/completions", CHAT, True, "tool_calls"),
    ("/v1/chat/completions", CHAT_JSON, False, "stop"),
    ("/v1/responses", RESPONSES, True, "completed"),
    ("/v1/messages", MESSAGES, True, "end_turn"),
])
def test_records_reply_identity_and_usage(monkeypatch, log, path, chunks, stream, finish):
    response = _call(monkeypatch, path, chunks, stream=stream)
    assert response.content == b"".join(chunks)
    assert config.INTERNAL_BACKEND_HEADER not in response.headers

    (row,) = _rows(log)
    assert (row["content"], row["reasoning"], row["finish_reason"]) == ("Hi", "hm", finish)
    assert (row["prompt_tokens"], row["cached_tokens"], row["output_tokens"]) == (9, 3, 4)
    assert (row["sub"], row["email"], row["user_agent"], row["client_ip"]) == ("u-1", "a@b.c", "agent/1", "203.0.113.9")
    assert (row["state"], row["backend"], row["requested_effort"], row["messages"]) == ("done", SPARK, "high", 1)
    assert (row["first_token_at"] is not None) == stream
    assert not log._open


def test_split_events_and_tool_calls_are_joined(monkeypatch, log):
    whole = b"".join(CHAT)
    _call(monkeypatch, "/v1/chat/completions", [whole[i:i + 7] for i in range(0, len(whole), 7)])
    (row,) = _rows(log)
    assert row["content"] == "Hi"
    assert json.loads(row["tool_calls"]) == [{"name": "ls", "arguments": '{"a":1}'}]


def test_never_stores_credentials_or_prompts(monkeypatch, log):
    _call(monkeypatch, "/v1/chat/completions", CHAT)
    stored = json.dumps(_rows(log))
    assert "SECRET-KEY" not in stored and "PRIVATE PROMPT" not in stored
    assert os.stat(log.path).st_mode & 0o077 == 0


def test_keeps_only_what_a_spark_served(monkeypatch, log):
    _call(monkeypatch, "/v1/chat/completions", CHAT, model="local", backend="")
    _call(monkeypatch, "/v1/chat/completions", CHAT, backend="https://fallback.example")
    assert _rows(log) == [] and not log._open
    _call(monkeypatch, "/v1/chat/completions", CHAT, model="default")
    assert len(_rows(log)) == 1


def test_gateway_error_for_a_spark_model_is_recorded(monkeypatch, log):
    _call(monkeypatch, "/v1/chat/completions", [b'{"detail":"Model server unavailable"}'],
          backend=None, status=502, stream=False)
    (row,) = _rows(log)
    assert (row["state"], row["http_status"], row["error"]) == ("error", 502, "Model server unavailable")


def test_a_broken_log_does_not_reach_the_caller(monkeypatch, log):
    monkeypatch.setattr(request_log, "Record", lambda *args: 1 / 0)
    assert _call(monkeypatch, "/v1/chat/completions", CHAT).content == b"".join(CHAT)


@pytest.mark.parametrize("chunks, state", [(CHAT, "done"), (CHAT[:2], "cancelled")])
def test_client_leaving_after_the_last_token_is_not_a_cancellation(monkeypatch, log, chunks, state):
    record = request_log.Record(_request(), "v1/chat/completions", b'{"model":"spark"}', ALICE)
    record.respond(200, {"content-type": "text/event-stream"}, SPARK)
    for chunk in chunks:
        record.feed(chunk)
    record.finish("cancelled")
    assert record.absorb()
    assert record.row["state"] == state


def test_client_leaving_before_the_first_chunk_closes_the_record(monkeypatch, log):
    _call(monkeypatch, "/v1/chat/completions", CHAT)  # installs the fake upstream
    _rows(log)

    async def abandon():
        response = await proxy_app._forward_to_manager(_request(), "v1/chat/completions", b'{"model":"spark"}', ALICE)
        assert log._open[0].end is None
        await response.body_iterator.aclose()

    asyncio.run(abandon())
    gc.collect()
    assert log._open[0].end[0] == "cancelled"


def _request():
    return Request({"type": "http", "method": "POST", "path": "/", "query_string": b"", "headers": []})
