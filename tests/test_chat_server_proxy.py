"""Tests for Chat server proxying, internal-secret auth, and anti-spoofing in proxy_app."""

from __future__ import annotations

import asyncio
import gc
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from grimoire import auth, config, proxy_app
from grimoire.auth import AuthIdentity


def _raw_request(headers=None, method="GET", path="/"):
    raw = [(key.lower().encode(), value.encode()) for key, value in (headers or {}).items()]
    return Request({"type": "http", "method": method, "path": path, "query_string": b"", "headers": raw})


def _install_fake_upstream(monkeypatch):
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
            captured.append({
                "method": method,
                "url": str(url),
                "headers": {k.lower(): v for k, v in (headers or {}).items()},
                "params": dict(params or {}),
                "content": content,
            })
            return object()

    async def fake_send(_client, _req, _request):
        return FakeUpstream()

    monkeypatch.setattr(proxy_app, "get_proxy_client", lambda: FakeClient())
    monkeypatch.setattr(proxy_app, "send_while_connected", fake_send)
    return captured


@pytest.mark.parametrize(
    "path",
    [
        "/history",
        "/history/conv-1",
        "/settings",
        "/settings/theme",
        "/memory",
        "/memory/wake",
        "/library",
        "/library/item-1",
        "/web-bundle/manifest.json",
        "/web-fetch",
        "/downloads/latest.json",
        "/cors-proxy",
        "/chat-runs/capabilities",
        "/",
        "/assets/index-abc.js",
    ],
)
def test_chat_routes_forward_to_chat_server_and_503_when_unconfigured(monkeypatch, path):
    captured = _install_fake_upstream(monkeypatch)
    fake_ident = AuthIdentity("u-1", "a@b.c", "Alice", "user", ("chat",))
    monkeypatch.setattr(proxy_app, "authenticate_public", AsyncMock(return_value=fake_ident))
    monkeypatch.setattr(config, "CHAT_SERVER_URL", "http://chat-server.internal:9002")
    monkeypatch.setattr(config, "INTERNAL_SECRET", "internal-tok")

    client = TestClient(proxy_app.app)
    resp = client.get(path)
    assert resp.status_code == 200, path
    assert captured[-1]["url"].startswith("http://chat-server.internal:9002/")
    assert captured[-1]["headers"][config.INTERNAL_AUTH_SUB_HEADER] == "u-1"
    assert captured[-1]["headers"][config.INTERNAL_AUTH_ROLE_HEADER] == "user"
    assert captured[-1]["headers"][config.INTERNAL_SECRET_HEADER] == "internal-tok"

    # Unconfigured CHAT_SERVER_URL returns 503 JSON
    monkeypatch.setattr(config, "CHAT_SERVER_URL", "")
    resp_503 = client.get(path)
    assert resp_503.status_code == 503, path
    assert "Chat server unavailable" in resp_503.json()["detail"]


@pytest.mark.parametrize(
    "path",
    [
        "/models",
        "/models/load",
        "/registry",
        "/presets",
        "/plugins",
        "/stats",
        "/stats/plugins",
        "/status",
        "/props",
        "/restart",
        "/switch/qwen4",
        "/stop/qwen4",
        "/alpha",
        "/ingest",
    ],
)
def test_inference_routes_stay_on_manager(monkeypatch, path):
    captured = _install_fake_upstream(monkeypatch)
    fake_ident = AuthIdentity("admin-1", "a@b.c", "Admin", "administrator", ("chat",))
    monkeypatch.setattr(proxy_app, "authenticate_public", AsyncMock(return_value=fake_ident))
    monkeypatch.setattr(config, "CHAT_SERVER_URL", "http://chat-server.internal:9002")
    monkeypatch.setattr(config, "INTERNAL_SECRET", "internal-tok")

    client = TestClient(proxy_app.app)
    resp = client.get(path)
    assert resp.status_code == 200, path
    assert captured[-1]["url"].startswith(f"{proxy_app.MANAGER_URL}/")
    assert config.INTERNAL_SECRET_HEADER not in captured[-1]["headers"]


def test_public_pwa_assets_forward_to_chat_server_without_auth_and_strip_spoofed_headers(monkeypatch):
    captured = _install_fake_upstream(monkeypatch)
    monkeypatch.setattr(config, "CHAT_SERVER_URL", "http://chat-server.internal:9002")
    monkeypatch.setattr(config, "INTERNAL_SECRET", "internal-tok")

    client = TestClient(proxy_app.app)
    for path in (
        "/manifest.webmanifest",
        "/.well-known/assetlinks.json",
        "/favicon.png",
        "/favicon.ico",
        "/icons/icon-192.png",
        "/apple-touch-icon.png",
        "/apple-touch-icon-180x180.png",
    ):
        resp = client.get(
            path,
            headers={
                config.INTERNAL_AUTH_SUB_HEADER: "attacker",
                config.INTERNAL_AUTH_ROLE_HEADER: "administrator",
                config.INTERNAL_SECRET_HEADER: "spoofed",
            },
        )
        assert resp.status_code == 200, path
        assert captured[-1]["url"] == f"http://chat-server.internal:9002{path}"
        assert config.INTERNAL_AUTH_SUB_HEADER not in captured[-1]["headers"]
        assert config.INTERNAL_AUTH_ROLE_HEADER not in captured[-1]["headers"]
        assert config.INTERNAL_SECRET_HEADER not in captured[-1]["headers"]


def test_proxy_mcp_oauth_discovery_cors_and_chat_server_forwarding(monkeypatch):
    captured = _install_fake_upstream(monkeypatch)
    monkeypatch.setattr(config, "CHAT_SERVER_URL", "http://chat-server.internal:9002")
    monkeypatch.setattr(config, "INTERNAL_SECRET", "internal-tok")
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

    # Valid bearer credential forwards to chat-server /mcp
    fake_ident = AuthIdentity(sub="acct-42", email="a@b.c", name="A", role="user", services=("chat",))
    with patch.object(proxy_app, "authenticate_mcp_public", new=AsyncMock(return_value=fake_ident)):
        ok = client.post(
            "/mcp",
            headers={"Authorization": "Bearer test-token", "Origin": "https://example.com"},
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert ok.status_code == 200
        assert ok.headers["access-control-allow-origin"] == "https://example.com"
        assert captured[-1]["url"] == "http://chat-server.internal:9002/mcp"
        assert captured[-1]["headers"][config.INTERNAL_AUTH_SUB_HEADER] == "acct-42"
        assert captured[-1]["headers"][config.INTERNAL_SECRET_HEADER] == "internal-tok"


def test_internal_secret_auth_valid_invalid_missing_and_mcp_rejection(monkeypatch):
    monkeypatch.setattr(config, "INTERNAL_SECRET", "s3cr3t-val")

    async def fail_hub(_req):
        raise AssertionError("auth.lost.plus must not be called for valid internal secret")

    client = httpx.AsyncClient(transport=httpx.MockTransport(fail_hub))
    monkeypatch.setattr(auth, "get_proxy_client", lambda: client)

    # 1. Valid secret + sub on allowed route succeeds without hitting auth hub,
    #    and ALWAYS downgrades caller-supplied administrator role to "user".
    ident = asyncio.run(
        auth.authenticate_public(
            _raw_request({
                config.INTERNAL_SECRET_HEADER: "s3cr3t-val",
                config.INTERNAL_AUTH_SUB_HEADER: "svc-user",
                config.INTERNAL_AUTH_ROLE_HEADER: "administrator",
            }),
            allow_internal_secret=True,
        )
    )
    assert ident.sub == "svc-user"
    assert ident.role == "user"

    # 1b. Valid secret on a non-allowed endpoint (default allow_internal_secret=False) -> 403
    with pytest.raises(HTTPException) as exc_disallowed:
        asyncio.run(
            auth.authenticate_public(
                _raw_request({
                    config.INTERNAL_SECRET_HEADER: "s3cr3t-val",
                    config.INTERNAL_AUTH_SUB_HEADER: "svc-user",
                    config.INTERNAL_AUTH_ROLE_HEADER: "administrator",
                })
            )
        )
    assert exc_disallowed.value.status_code == 403

    # 2. Invalid secret -> 401 (never falls back to cookie)
    with pytest.raises(HTTPException) as exc_bad:
        asyncio.run(
            auth.authenticate_public(
                _raw_request({
                    config.INTERNAL_SECRET_HEADER: "wrong-secret",
                    config.INTERNAL_AUTH_SUB_HEADER: "svc-user",
                    "Cookie": f"{config.AUTH_COOKIE_NAME}=valid-cookie",
                }),
                allow_internal_secret=True,
            )
        )
    assert exc_bad.value.status_code == 401

    # 3. Valid secret but missing sub -> 401
    with pytest.raises(HTTPException) as exc_nosub:
        asyncio.run(
            auth.authenticate_public(
                _raw_request({config.INTERNAL_SECRET_HEADER: "s3cr3t-val"}),
                allow_internal_secret=True,
            )
        )
    assert exc_nosub.value.status_code == 401

    # 4. Empty INTERNAL_SECRET config rejects internal-secret header (fail closed)
    monkeypatch.setattr(config, "INTERNAL_SECRET", "")
    with pytest.raises(HTTPException) as exc_unconf:
        asyncio.run(
            auth.authenticate_public(
                _raw_request({
                    config.INTERNAL_SECRET_HEADER: "anything",
                    config.INTERNAL_AUTH_SUB_HEADER: "svc-user",
                }),
                allow_internal_secret=True,
            )
        )
    assert exc_unconf.value.status_code == 401

    # 5. authenticate_mcp_public NEVER accepts internal-secret header
    monkeypatch.setattr(config, "INTERNAL_SECRET", "s3cr3t-val")
    with pytest.raises(HTTPException) as exc_mcp:
        asyncio.run(
            auth.authenticate_mcp_public(
                _raw_request({
                    config.INTERNAL_SECRET_HEADER: "s3cr3t-val",
                    config.INTERNAL_AUTH_SUB_HEADER: "svc-user",
                })
            )
        )
    assert exc_mcp.value.status_code == 401

    asyncio.run(client.aclose())


def test_internal_secret_allowed_only_on_inference_routes_and_downgrades_admin_role(monkeypatch):
    captured = _install_fake_upstream(monkeypatch)
    monkeypatch.setattr(config, "INTERNAL_SECRET", "s3cr3t-val")
    monkeypatch.setattr(config, "CHAT_SERVER_URL", "http://chat-server.internal:9002")

    internal_admin_headers = {
        config.INTERNAL_SECRET_HEADER: "s3cr3t-val",
        config.INTERNAL_AUTH_SUB_HEADER: "chat-svc",
        config.INTERNAL_AUTH_ROLE_HEADER: "administrator",
    }

    client = TestClient(proxy_app.app)

    # Allowed inference-consumption routes succeed with role pinned to "user".
    for method, path, kwargs in (
        ("POST", "/v1/chat/completions", {"json": {"model": "m1", "messages": []}}),
        ("GET", "/v1/models", {}),
        ("GET", "/models", {}),
    ):
        resp = client.request(method, path, headers=internal_admin_headers, **kwargs)
        assert resp.status_code == 200, f"{method} {path}"
        assert captured[-1]["headers"][config.INTERNAL_AUTH_SUB_HEADER] == "chat-svc"
        assert captured[-1]["headers"][config.INTERNAL_AUTH_ROLE_HEADER] == "user"
        assert config.INTERNAL_SECRET_HEADER not in captured[-1]["headers"]

    # Admin, control-plane, auth, and Chat endpoints reject internal-secret auth with 403.
    for method, path in (
        ("POST", "/restart"),
        ("GET", "/presets"),
        ("PUT", "/presets/p1"),
        ("GET", "/registry"),
        ("GET", "/plugins"),
        ("GET", "/stats/plugins"),
        ("POST", "/models/load"),
        ("POST", "/switch/m1"),
        ("POST", "/stop/m1"),
        ("GET", "/alpha"),
        ("POST", "/ingest"),
        ("GET", "/auth/me"),
        ("GET", "/history"),
    ):
        resp = client.request(method, path, headers=internal_admin_headers)
        assert resp.status_code == 403, f"{method} {path} should reject internal secret with 403"


def test_external_requests_cannot_spoof_internal_headers():
    identity = AuthIdentity("real-user", "r@e.t", "Real", "user", ("chat",))
    headers = proxy_app._manager_headers(
        {
            "Authorization": "Bearer ext-tok",
            "Cookie": f"{config.AUTH_COOKIE_NAME}=sess",
            config.INTERNAL_AUTH_SUB_HEADER: "spoofed-admin",
            config.INTERNAL_AUTH_ROLE_HEADER: "administrator",
            config.INTERNAL_MCP_SESSION_HEADER: "spoofed-session",
            config.INTERNAL_SECRET_HEADER: "spoofed-secret",
            "Content-Type": "application/json",
        },
        identity,
    )
    lowered = {k.lower(): v for k, v in headers.items()}
    assert lowered[config.INTERNAL_AUTH_SUB_HEADER] == "real-user"
    assert lowered[config.INTERNAL_AUTH_ROLE_HEADER] == "user"
    assert config.INTERNAL_MCP_SESSION_HEADER not in lowered
    assert config.INTERNAL_SECRET_HEADER not in lowered
    assert "authorization" not in lowered
    assert "cookie" not in lowered


def test_proxy_forwards_mcp_session_for_chat_run_start_only_with_cookie(monkeypatch):
    captured = _install_fake_upstream(monkeypatch)
    monkeypatch.setattr(config, "CHAT_SERVER_URL", "http://chat-server.internal:9002")

    async def fake_auth(_request):
        return AuthIdentity(sub="user-1", role="user", email="", name="", services=())

    monkeypatch.setattr(proxy_app, "authenticate_public", fake_auth)

    client = TestClient(proxy_app.app, cookies={config.AUTH_COOKIE_NAME: "sess-token-123"})
    r1 = client.post("/history/conv-1/runs", json={"model": "m", "content": "hi"})
    assert r1.status_code == 200
    assert captured[-1]["url"] == "http://chat-server.internal:9002/history/conv-1/runs"
    assert captured[-1]["headers"].get(config.INTERNAL_MCP_SESSION_HEADER) == "sess-token-123"

    r2 = client.post(
        "/history/conv-1/runs",
        headers={"Authorization": "Bearer api-key"},
        json={"model": "m", "content": "hi"},
    )
    assert r2.status_code == 200
    assert config.INTERNAL_MCP_SESSION_HEADER not in captured[-1]["headers"]


@pytest.mark.parametrize(
    ("url", "headers", "exchange"),
    [
        ("https://passage.lost.plus/mcp", {}, True),
        ("https://passage.lost.plus/mcp", {"Authorization": "Bearer explicit"}, False),
        ("https://passage.lost.plus/mcp", {"X-API-Key": "explicit"}, False),
        ("https://passage.lost.plus/", {}, False),
        ("https://sub.passage.lost.plus/mcp", {}, False),
        ("https://vault.lost.plus/mcp", {}, False),
        ("https://mcp.exa.ai/mcp", {}, True),
        ("https://mcp.exa.ai/mcp", {"X-API-Key": "explicit"}, False),
        ("http://mcp.exa.ai/mcp", {}, False),
        ("https://mcp.exa.ai.example.com/mcp", {}, False),
    ],
)
def test_cors_proxy_forwards_session_only_where_chat_server_needs_it(monkeypatch, url, headers, exchange):
    captured = _install_fake_upstream(monkeypatch)
    monkeypatch.setattr(config, "CHAT_SERVER_URL", "http://chat-server.internal:9002")
    user = AuthIdentity("user-1", "", "", "user", ("chat", "passage"))
    monkeypatch.setattr(proxy_app, "authenticate_public", AsyncMock(return_value=user))

    client = TestClient(proxy_app.app, cookies={config.AUTH_COOKIE_NAME: "test-session"})
    result = client.post("/cors-proxy", params={"url": url}, headers=headers)
    assert result.status_code == 200
    forwarded = captured[-1]
    assert forwarded["url"] == "http://chat-server.internal:9002/cors-proxy"
    assert "cookie" not in forwarded["headers"]
    assert forwarded["headers"].get(config.INTERNAL_MCP_SESSION_HEADER) == (
        "test-session" if exchange else None
    )


def test_skill_md_and_h3_reference_are_public():
    client = TestClient(proxy_app.app)
    resp = client.get("/skill.md")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/markdown")
    assert resp.text.startswith("---\nname: chat\n")

    ref = client.get("/references/minimax-h3-image.md")
    prompts = proxy_app._HERE / "minimax_h3_pe"
    assert ref.status_code == 200
    assert (prompts / "edit_task_prompt.txt").read_text().rstrip("\n") in ref.text
    assert "input_text: <USER_REQUEST>" in ref.text
    assert client.get("/references/other.md").status_code == 404


def test_auth_services_proxies_with_browser_cookie_and_rejects_unauth_or_bearer(monkeypatch):
    seen = []

    async def handler(upstream: httpx.Request):
        seen.append((upstream.method, str(upstream.url), dict(upstream.headers)))
        if upstream.url.path == "/api/whoami":
            return httpx.Response(200, json={"sub": "7", "role": "user", "services": ["chat"]})
        if upstream.url.path == "/api/services":
            return httpx.Response(200, json={"services": [{"slug": "shares", "mcp": "https://shares.lost.plus/mcp"}]})
        return httpx.Response(404)

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(auth, "get_proxy_client", lambda: http_client)
    monkeypatch.setattr(proxy_app, "get_proxy_client", lambda: http_client)

    resp = asyncio.run(
        proxy_app.auth_services(_raw_request({"Cookie": "lp_auth=browser-secret"}, path="/auth/services"))
    )
    assert resp.status_code == 200
    assert json.loads(resp.body) == {"services": [{"slug": "shares", "mcp": "https://shares.lost.plus/mcp"}]}
    assert seen[-1][1] == f"{config.AUTH_ORIGIN}/api/services"

    with pytest.raises(HTTPException) as unauth_exc:
        asyncio.run(proxy_app.auth_services(_raw_request(path="/auth/services")))
    assert unauth_exc.value.status_code == 401

    with pytest.raises(HTTPException) as bearer_exc:
        asyncio.run(
            proxy_app.auth_services(
                _raw_request(
                    {"Authorization": "Bearer machine-token", "Cookie": "lp_auth=browser-secret"},
                    path="/auth/services",
                )
            )
        )
    assert bearer_exc.value.status_code == 401
    asyncio.run(http_client.aclose())


def test_http_consumer_abandoned_after_first_chunk_releases_kv_lock_on_asyncgen_finalize(monkeypatch):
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
                yield b'data: {"choices":[{"delta":{"content":"chunk 1"}}]}\n\n'
                yield b'data: {"choices":[{"delta":{"content":"chunk 2"},"finish_reason":"stop"}]}\n\n'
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

        gc.collect()
        for _ in range(50):
            if upstream.closed and not slot_lock.locked() and active.inflight == 0:
                break
            await asyncio.sleep(0.01)

        assert upstream.closed is True
        assert slot_lock.locked() is False
        assert active.inflight == 0

    asyncio.run(scenario())


def test_inkling2_jinja_opens_text_header_only_when_thinking_off_without_tools():
    jinja2 = pytest.importorskip("jinja2")

    template_path = Path(__file__).resolve().parents[1] / "etc/spark/inkling2/inkling2.jinja"
    env = jinja2.Environment()
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
    tpl = env.from_string(template_path.read_text(encoding="utf-8"))
    msgs = [{"role": "user", "content": "Hello"}]
    tools = [{"type": "function", "function": {"name": "ping", "description": "ping", "parameters": {}}}]

    off_no_tools = tpl.render(messages=msgs, enable_thinking=False, add_generation_prompt=True)
    assert "Thinking effort level: 0" in off_no_tools
    assert off_no_tools.endswith("<|message_model|><|content_text|>")

    none_effort = tpl.render(
        messages=msgs, enable_thinking=True, reasoning_effort="none", add_generation_prompt=True
    )
    assert none_effort.endswith("<|message_model|><|content_text|>")

    on_high = tpl.render(
        messages=msgs, enable_thinking=True, reasoning_effort="high", add_generation_prompt=True
    )
    assert "Thinking effort level: 0.9" in on_high
    assert not on_high.endswith("<|message_model|><|content_text|>")

    off_with_tools = tpl.render(
        messages=msgs, tools=tools, enable_thinking=False, add_generation_prompt=True
    )
    assert not off_with_tools.endswith("<|message_model|><|content_text|>")

    no_gen_prompt = tpl.render(messages=msgs, enable_thinking=False, add_generation_prompt=False)
    assert not no_gen_prompt.endswith("<|message_model|><|content_text|>")


def test_inkling2_deferred_names_keep_the_prompt_and_direct_call_history_intact():
    jinja2 = pytest.importorskip("jinja2")
    path = Path(__file__).resolve().parents[1] / "etc/spark/inkling2/inkling2.jinja"
    env = jinja2.Environment()
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
    template = env.from_string(path.read_text(encoding="utf-8"))
    visible = [
        {"type": "function", "function": {"name": "tool_search"}},
        {"type": "function", "function": {"name": "tool_call"}, "defer_loading": False},
    ]
    deferred = [
        {"type": "function", "function": {"name": name}, "defer_loading": True}
        for name in ("local_run_shell", "mcp__demo__lookup")
    ]
    messages = [
        {"role": "user", "content": "Print lime"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "local_run_shell", "arguments": {"command": "printf lime"}},
        }]},
        {"role": "tool", "tool_call_id": "c1", "content": "lime"},
    ]
    rendered = template.render(messages=messages, tools=visible + deferred, add_generation_prompt=True)
    assert rendered == template.render(messages=messages, tools=visible, add_generation_prompt=True)
    declaration = rendered.split("<|end_message|>", 1)[0]
    assert '"name":"tool_search"' in declaration and '"name":"tool_call"' in declaration
    assert "<|message_model|>local_run_shell<|content_invoke_tool_json|>" in rendered
    assert "<|message_tool|>local_run_shell<|content_text|>lime<|end_message|>" in rendered


def test_inkling2_jinja_preserves_key_order_and_puts_tool_call_name_first():
    jinja2 = pytest.importorskip("jinja2")

    template_path = Path(__file__).resolve().parents[1] / "etc/spark/inkling2/inkling2.jinja"
    env = jinja2.Environment()
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
    tpl = env.from_string(template_path.read_text(encoding="utf-8"))

    tools = [
        {
            "type": "function",
            "function": {
                "name": "tool_call",
                "description": "Invoke a deferred tool.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "arguments": {"type": "object"},
                    },
                    "required": ["name"],
                },
            },
        }
    ]
    msgs = [
        {"role": "user", "content": "run ls"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "tool_call",
                        "arguments": {
                            "arguments": {"command": "ls", "timeout_secs": 30},
                            "name": "local_run_shell",
                        },
                    },
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "web_fetch",
                        "arguments": {"url": "https://example.com", "max_chars": 1000},
                    },
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        {"role": "tool", "tool_call_id": "call_2", "content": "ok"},
    ]

    rendered = tpl.render(messages=msgs, tools=tools, enable_thinking=True, add_generation_prompt=True)
    # Schema keeps "name" before "arguments"
    assert '"properties":{"name":{"type":"string"},"arguments":{"type":"object"}}' in rendered
    # Replayed tool_call puts "name" before "arguments" even when history had "arguments" first
    assert (
        '<|message_model|>tool_call<|content_invoke_tool_json|>'
        '{"name":"tool_call","args":{"name":"local_run_shell","arguments":{"command":"ls","timeout_secs":30}}}'
        '<|end_message|>'
    ) in rendered
    # Other tools preserve insertion order ("url" before "max_chars")
    assert (
        '<|message_model|>web_fetch<|content_invoke_tool_json|>'
        '{"name":"web_fetch","args":{"url":"https://example.com","max_chars":1000}}'
        '<|end_message|>'
    ) in rendered


def test_plugin_state_store_migrates_legacy_settings_sqlite(tmp_path):
    import sqlite3
    from grimoire.plugins import PluginStateStore

    legacy_db = tmp_path / "settings.sqlite3"
    conn = sqlite3.connect(str(legacy_db))
    try:
        conn.execute(
            """CREATE TABLE settings (
                user_hash TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_hash, key)
            )"""
        )
        conn.execute(
            "INSERT INTO settings VALUES (?, ?, ?, ?)",
            ("user-a", "plugin.tool-arg-sanitize", "false", "2026-12-01T00:00:00Z"),
        )
        conn.execute(
            "INSERT INTO settings VALUES (?, ?, ?, ?)",
            ("user-a", "plugin.buun-template", "true", "2026-12-01T00:00:00Z"),
        )
        conn.execute(
            "INSERT INTO settings VALUES (?, ?, ?, ?)",
            ("user-b", "plugin.buun-template", "false", "2026-12-02T00:00:00Z"),
        )
        conn.execute(
            "INSERT INTO settings VALUES (?, ?, ?, ?)",
            ("user-a", "theme", '"dark"', "2026-12-01T00:00:00Z"),
        )
        conn.commit()
    finally:
        conn.close()

    json_path = tmp_path / "plugin-states.json"
    store = PluginStateStore(path=str(json_path))
    migrated = store.get_all("user-a")

    assert migrated == {
        "plugin.tool-arg-sanitize": "false",
        "plugin.buun-template": "false",
    }
    assert json_path.is_file()
    persisted = json.loads(json_path.read_text(encoding="utf-8"))
    assert persisted == {
        "tool-arg-sanitize": False,
        "buun-template": False,
    }

