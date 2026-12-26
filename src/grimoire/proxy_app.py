"""Stateless data-plane proxy for the multi-process gateway.

Run under `uvicorn --workers N`. Owns the public port. For the stateless encoder
endpoints (/v1/embeddings, /v1/rerank) it resolves the target model from the
shared route table and round-robins across its replica backends (data
parallelism across GPUs). Everything else — chat (stateful: KV slots,
history), the Responses API, and all admin/management routes — is forwarded to
the single manager process, which owns model lifecycle.

Each worker is an independent process with its own event loop and pooled client,
so throughput scales with --workers past the single-process ceiling.
"""

import asyncio
import contextlib
import copy
import json
import logging
import os
import re
import urllib.parse
import weakref
from pathlib import Path

import anyio
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, Response, StreamingResponse

from grimoire import config
from grimoire.auth import AuthIdentity, authenticate_mcp_public, authenticate_public
from grimoire.proxy.client import init_proxy_client, close_proxy_client, get_proxy_client, send_while_connected
from grimoire.proxy.llama import _backend_request_headers, _backend_response_headers
from grimoire.proxy.routes_table import RouteTableReader
from grimoire.registry import registry
from grimoire.request_log import request_log

logger = logging.getLogger(__name__)

MANAGER_URL = os.environ.get("GRIMOIRE_MANAGER_URL", "http://127.0.0.1:9000").rstrip("/")
# Stateless /v1/* suffixes the proxy workers serve directly; everything else
# (chat/completions, responses, models, props, ...) forwards to the manager.
STATELESS_SUFFIXES = {"embeddings", "rerank", "reranking"}

# Cloudflare drops a proxied response that sends no bytes for ~120s, and a cold
# prefill of a long prompt can stay silent longer than that. Silent event
# streams get a ping this often: Anthropic's own ping event on /v1/messages,
# an SSE comment (which every SSE client ignores) everywhere else.
SSE_KEEPALIVE_SECONDS = 15.0
ANTHROPIC_PING = b'event: ping\ndata: {"type": "ping"}\n\n'
SSE_COMMENT_PING = b": ping\n\n"

app = FastAPI(title="Grimoire Proxy", version="0.1.0")

_routes = RouteTableReader()
_rr: dict[str, int] = {}


@app.on_event("startup")
async def _startup():
    init_proxy_client()


@app.on_event("shutdown")
async def _shutdown():
    await close_proxy_client()


def _next_replica(model: str, replicas: list[dict]) -> dict:
    """Round-robin pick across a model's replica backends (per-worker counter)."""
    i = _rr.get(model, 0)
    _rr[model] = i + 1
    return replicas[i % len(replicas)]


async def _ensure_loaded(client: httpx.AsyncClient, model: str, evict: bool) -> list[dict]:
    """Ask the manager to load a cold model, then re-read the route table."""
    try:
        response = await client.post(f"{MANAGER_URL}/internal/ensure-loaded",
                                     json={"model": model, "evict": evict}, timeout=600.0)
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"manager unavailable: {e}")
    if response.status_code == 409:
        # A deliberate refusal (eviction needs an administrator), not an outage.
        try:
            detail = response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        raise HTTPException(status_code=409, detail=detail or f"Model '{model}' could not be loaded")
    return _routes.replicas(model)


def _manager_headers(headers, identity: AuthIdentity):
    """Forward safe headers plus identity asserted by this loopback proxy."""
    drop = config.HOP_BY_HOP_HEADERS | config.SENSITIVE_PROXY_HEADERS | {"host", "content-length"}
    forwarded = {k: v for k, v in headers.items() if k.lower() not in drop}
    forwarded[config.INTERNAL_AUTH_SUB_HEADER] = identity.sub
    forwarded[config.INTERNAL_AUTH_ROLE_HEADER] = identity.role
    return forwarded


def _enforce_expected_identity(request: Request, identity: AuthIdentity) -> None:
    expected = request.headers.get("x-grimoire-expected-sub")
    if expected is not None and expected != identity.sub:
        raise HTTPException(status_code=409, detail="Browser account changed; reload and retry")


async def _with_sse_keepalive(chunks, ping, interval=SSE_KEEPALIVE_SECONDS):
    """Yield `chunks`, inserting `ping` whenever the stream is silent for `interval`.

    Pings go out only between events, so they never split an upstream event.
    """
    it = chunks.__aiter__()
    pending = None
    tail = b"\n\n"  # last bytes sent; an event may end across two chunks
    try:
        while True:
            if pending is None:
                pending = asyncio.ensure_future(it.__anext__())
            done, _ = await asyncio.wait({pending}, timeout=interval)
            if not done:
                if tail.endswith((b"\n\n", b"\r\n\r\n")):
                    yield ping
                continue
            task, pending = pending, None
            try:
                chunk = task.result()
            except StopAsyncIteration:
                return
            tail = (tail + chunk)[-4:]
            yield chunk
    finally:
        if pending is not None:
            pending.cancel()
            # Shield awaiting the cancelled reader: when Starlette cancels
            # StreamingResponse on client disconnect, an unshielded await
            # exits immediately before httpcore finishes closing the upstream
            # socket, leaving the manager and backend request running.
            with anyio.CancelScope(shield=True):
                with contextlib.suppress(BaseException):
                    await pending


_CHAT_RUN_START_PATH_RE = re.compile(r"^history/[^/]+/runs$")
_INFERENCE_FIRST_SEGMENTS = frozenset({
    "models",
    "registry",
    "presets",
    "plugins",
    "stats",
    "status",
    "props",
    "restart",
    "switch",
    "stop",
    "alpha",
    "ingest",
})


def _is_inference_path(path: str) -> bool:
    """Return True for control-plane paths owned by the Grimoire manager process."""
    first = path.lstrip("/").split("/", 1)[0]
    return first in _INFERENCE_FIRST_SEGMENTS


def _allows_internal_secret(method: str, path: str) -> bool:
    """Return True only for non-/v1 inference-consumption routes permitted to use internal secret."""
    return method == "GET" and path.strip("/") == "models"


async def _forward_to_upstream(
    request: Request,
    path: str,
    body: bytes,
    identity: AuthIdentity,
    *,
    base_url: str,
    inject_internal_secret: bool = False,
) -> StreamingResponse:
    """Proxy an authenticated request to an internal upstream (manager or chat-server)."""
    client = get_proxy_client()
    headers = _manager_headers(request.headers, identity)
    if inject_internal_secret and config.INTERNAL_SECRET:
        headers[config.INTERNAL_SECRET_HEADER] = config.INTERNAL_SECRET
    if path == "cors-proxy":
        session = request.cookies.get(config.AUTH_COOKIE_NAME, "")
        target_url = request.query_params.get("url", "")
        if (
            session
            and "authorization" not in request.headers
            and "x-api-key" not in request.headers
            and target_url
            and config.needs_mcp_session(urllib.parse.urlparse(target_url))
        ):
            headers[config.INTERNAL_MCP_SESSION_HEADER] = session
    elif request.method == "POST" and _CHAT_RUN_START_PATH_RE.match(path):
        session = request.cookies.get(config.AUTH_COOKIE_NAME, "")
        if (
            session
            and "authorization" not in request.headers
            and "x-api-key" not in request.headers
        ):
            headers[config.INTERNAL_MCP_SESSION_HEADER] = session
    req = client.build_request(
        request.method,
        f"{base_url.rstrip('/')}/{path}",
        headers=headers,
        params=request.query_params,
        content=body,
    )
    record = request_log.start(request, path, body, identity)
    try:
        upstream = await send_while_connected(client, req, request)
    except BaseException as exc:
        if record is not None:
            left = isinstance(exc, asyncio.CancelledError) or getattr(exc, "status_code", None) == 499
            record.finish("cancelled" if left else "error", None if left else type(exc).__name__)
        raise
    response_headers = _backend_response_headers(upstream.headers)
    backend = response_headers.pop(config.INTERNAL_BACKEND_HEADER, None)
    if record is not None:
        record.respond(upstream.status_code, upstream.headers, backend)

    chunks = upstream.aiter_raw()
    if upstream.headers.get("content-type", "").startswith("text/event-stream"):
        ping = ANTHROPIC_PING if path.rstrip("/").endswith("v1/messages") else SSE_COMMENT_PING
        chunks = _with_sse_keepalive(chunks, ping)

    async def body_iter():
        try:
            async for chunk in chunks:
                if record is not None:
                    record.feed(chunk)
                yield chunk
            if record is not None:
                record.finish("done")
        except httpx.HTTPError as exc:
            if record is not None:
                record.finish("error", type(exc).__name__)
            raise
        finally:
            if record is not None:
                record.finish("cancelled")
            with anyio.CancelScope(shield=True):
                try:
                    await chunks.aclose()
                finally:
                    await upstream.aclose()

    response = StreamingResponse(body_iter(), status_code=upstream.status_code, headers=response_headers)
    if record is not None:
        # A client that leaves before the first chunk never starts body_iter.
        weakref.finalize(response, record.finish, "cancelled")
    return response


async def _forward_to_manager(
    request: Request, path: str, body: bytes, identity: AuthIdentity
) -> StreamingResponse:
    """Proxy a request verbatim to the manager (chat, responses, admin, ...)."""
    return await _forward_to_upstream(
        request,
        path,
        body,
        identity,
        base_url=MANAGER_URL,
        inject_internal_secret=False,
    )


async def _forward_to_chat_server(
    request: Request, path: str, body: bytes, identity: AuthIdentity
) -> StreamingResponse:
    """Proxy a Chat-owned request to the external chat-server container."""
    chat_url = config.CHAT_SERVER_URL
    if not chat_url:
        raise HTTPException(status_code=503, detail="Chat server unavailable")
    return await _forward_to_upstream(
        request,
        path,
        body,
        identity,
        base_url=chat_url,
        inject_internal_secret=True,
    )


async def _forward_public_to_chat_server(request: Request, path: str) -> StreamingResponse:
    """Forward unauthenticated public PWA asset requests to chat-server."""
    chat_url = config.CHAT_SERVER_URL
    client = get_proxy_client()
    drop = config.HOP_BY_HOP_HEADERS | config.SENSITIVE_PROXY_HEADERS | {"host", "content-length"}
    headers = {k: v for k, v in request.headers.items() if k.lower() not in drop}
    req = client.build_request(
        request.method,
        f"{chat_url.rstrip('/')}/{path}",
        headers=headers,
        params=request.query_params,
    )
    try:
        upstream = await send_while_connected(client, req, request)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="Chat server unavailable") from exc

    async def body_iter():
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            with anyio.CancelScope(shield=True):
                await upstream.aclose()

    return StreamingResponse(
        body_iter(),
        status_code=upstream.status_code,
        headers=_backend_response_headers(upstream.headers),
    )


@app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy_v1(request: Request, path: str):
    identity = await authenticate_public(request, allow_internal_secret=True)
    _enforce_expected_identity(request, identity)
    body = await request.body()

    suffix = path.split("/")[0]
    if suffix not in STATELESS_SUFFIXES:
        # chat/completions, responses, models, ... -> manager (single authority)
        return await _forward_to_manager(request, f"v1/{path}", body, identity)

    # Stateless encoder path: round-robin across replica backends.
    payload = None
    if body and request.headers.get("content-type", "").split(";")[0] == "application/json":
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            payload = None

    model = registry.resolve(payload.get("model")) if isinstance(payload, dict) else None
    if not model:
        raise HTTPException(status_code=404, detail="No target model resolved")

    client = get_proxy_client()
    replicas = _routes.replicas(model)
    if not replicas:
        replicas = await _ensure_loaded(client, model, identity.role == "administrator")
    if not replicas:
        raise HTTPException(status_code=503, detail=f"Model '{model}' not available")

    backend = _next_replica(model, replicas)
    backend_base_url = backend.get("base_url") or f"http://127.0.0.1:{backend['port']}"
    headers = _backend_request_headers(request.headers)
    if isinstance(payload, dict):
        payload = copy.deepcopy(payload)
        payload["model"] = backend.get("backend_model_id") or model
        req = client.build_request("POST", f"{backend_base_url}/v1/{path}",
                                   headers=headers, params=request.query_params, json=payload)
    else:
        req = client.build_request("POST", f"{backend_base_url}/v1/{path}",
                                   headers=headers, params=request.query_params, content=body)
    try:
        upstream = await send_while_connected(client, req, request)
    except httpx.HTTPError as e:
        logger.error(f"backend {backend['port']} unavailable: {e}")
        raise HTTPException(status_code=502, detail="Model server unavailable")

    async def body_iter():
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            with anyio.CancelScope(shield=True):
                await upstream.aclose()

    return StreamingResponse(body_iter(), status_code=upstream.status_code,
                             headers=_backend_response_headers(upstream.headers))


@app.get("/health")
async def health():
    return {"status": "healthy", "pid": os.getpid()}


_MCP_EXPOSED_HEADERS = "mcp-session-id, mcp-protocol-version, content-type, www-authenticate"
_MCP_PREFLIGHT_HEADERS = (
    "authorization, content-type, accept, mcp-session-id, mcp-protocol-version, "
    "mcp-method, mcp-name, last-event-id, x-api-key"
)


def _mcp_cors_headers(request: Request) -> dict[str, str]:
    origin = request.headers.get("origin") or "*"
    headers = {
        "access-control-allow-origin": origin,
        "access-control-expose-headers": _MCP_EXPOSED_HEADERS,
    }
    if origin != "*":
        headers["vary"] = "Origin"
    return headers


def _mcp_bearer_challenge(error: str | None = None) -> str:
    metadata_url = f"{config.PUBLIC_ORIGIN}/.well-known/oauth-protected-resource/mcp"
    challenge = (
        f'Bearer realm="auth.lost.plus", resource_metadata="{metadata_url}", '
        f'scope="{config.AUTH_TOKEN_SERVICE}"'
    )
    return f'{challenge}, error="{error}"' if error else challenge


@app.api_route("/.well-known/oauth-protected-resource/mcp", methods=["GET", "HEAD"])
@app.api_route("/.well-known/oauth-protected-resource", methods=["GET", "HEAD"])
async def oauth_protected_resource_metadata(request: Request):
    """RFC 9728 protected-resource metadata for chat.lost.plus/mcp."""
    payload = {
        "resource": f"{config.PUBLIC_ORIGIN}/mcp",
        "authorization_servers": [config.AUTH_ORIGIN],
        "bearer_methods_supported": ["header"],
        "scopes_supported": [config.AUTH_TOKEN_SERVICE],
    }
    headers = {
        "content-type": "application/json",
        "cache-control": "public, max-age=300",
        **_mcp_cors_headers(request),
    }
    return Response(json.dumps(payload), status_code=200, headers=headers)


@app.api_route("/mcp", methods=["GET", "POST", "DELETE", "OPTIONS"])
async def proxy_mcp(request: Request):
    """Streamable HTTP MCP endpoint fronted by Common Auth bearer/OAuth checks."""
    cors = _mcp_cors_headers(request)
    if request.method == "OPTIONS":
        return Response(
            status_code=204,
            headers={
                **cors,
                "access-control-allow-methods": "GET, POST, DELETE, OPTIONS",
                "access-control-allow-headers": _MCP_PREFLIGHT_HEADERS,
                "access-control-max-age": "86400",
            },
        )
    try:
        identity = await authenticate_mcp_public(request)
    except HTTPException as exc:
        if exc.status_code == 401:
            has_cred = "authorization" in request.headers or "x-api-key" in request.headers
            return Response(
                '{"error":"authentication required"}',
                status_code=401,
                headers={
                    "content-type": "application/json",
                    "www-authenticate": _mcp_bearer_challenge(
                        "invalid_token" if has_cred else None
                    ),
                    **cors,
                },
            )
        if exc.status_code == 403:
            return Response(
                '{"error":"insufficient_scope"}',
                status_code=403,
                headers={
                    "content-type": "application/json",
                    "www-authenticate": _mcp_bearer_challenge("insufficient_scope"),
                    **cors,
                },
            )
        raise

    body = await request.body()
    resp = await _forward_to_chat_server(request, "mcp", body, identity)
    for k, v in cors.items():
        resp.headers[k] = v
    return resp


# The agent skill that fleet's built-in `chat` pointer fetches, and the
# references it links to; public like /health.
_HERE = Path(__file__).parent
SKILL_MD = (_HERE / "skill.md").read_text()


def _h3_reference():
    """The caption-writing guide with MiniMax's official prompts filled in."""
    def prompt(name):
        return (_HERE / "minimax_h3_pe" / name).read_text(encoding="utf-8").rstrip("\n")
    return (_HERE / "references" / "minimax-h3-image.md").read_text(encoding="utf-8").format(
        t2i_system=prompt("t2i_system_prompt.txt"),
        t2i_task=prompt("t2i_task_prompt.txt").format("<USER_REQUEST>"),
        edit_task=prompt("edit_task_prompt.txt"),
    )


SKILL_REFERENCES = {"minimax-h3-image.md": _h3_reference()}


@app.get("/skill.md")
async def skill_md():
    return Response(SKILL_MD, media_type="text/markdown; charset=utf-8")


@app.get("/references/{name}")
async def skill_reference(name: str):
    if name not in SKILL_REFERENCES:
        raise HTTPException(status_code=404, detail="Not found")
    return Response(SKILL_REFERENCES[name], media_type="text/markdown; charset=utf-8")


# Public PWA manifest and app icons. Browsers (especially iOS Safari / SpringBoard
# WebClip) fetch these without session cookies when installing to the home screen.
_PUBLIC_PWA_ROOT_FILES: dict[str, tuple[str, str, str]] = {
    "manifest.webmanifest": ("manifest.webmanifest", "application/manifest+json", "no-cache"),
    "favicon.png": ("favicon.png", "image/png", "public, max-age=3600"),
    "favicon.ico": ("favicon.ico", "image/x-icon", "public, max-age=3600"),
}

_APPLE_TOUCH_ICON_RE = re.compile(
    r"^apple-touch-icon(?:-\d+x\d+)?(?:-precomposed)?\.png$"
)

_PUBLIC_ICON_MEDIA_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".webp": "image/webp",
}


def _serve_public_webui_file(rel_path: str, media_type: str, cache_control: str) -> FileResponse:
    root = Path(config.WEBUI_DIR).resolve()
    target = (root / rel_path).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        raise HTTPException(status_code=404, detail="Not found")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(target, media_type=media_type, headers={"Cache-Control": cache_control})


@app.api_route("/manifest.webmanifest", methods=["GET", "HEAD"])
async def public_manifest(request: Request):
    if config.CHAT_SERVER_URL:
        return await _forward_public_to_chat_server(request, "manifest.webmanifest")
    filename, media_type, cache_control = _PUBLIC_PWA_ROOT_FILES["manifest.webmanifest"]
    return _serve_public_webui_file(filename, media_type, cache_control)


@app.api_route("/.well-known/assetlinks.json", methods=["GET", "HEAD"])
async def android_asset_links(request: Request):
    """Android verifies Chat's signing certificate without a browser session."""
    path = ".well-known/assetlinks.json"
    if config.CHAT_SERVER_URL:
        return await _forward_public_to_chat_server(request, path)
    return _serve_public_webui_file(path, "application/json", "no-cache")


@app.api_route("/favicon.png", methods=["GET", "HEAD"])
async def public_favicon(request: Request):
    if config.CHAT_SERVER_URL:
        return await _forward_public_to_chat_server(request, "favicon.png")
    filename, media_type, cache_control = _PUBLIC_PWA_ROOT_FILES["favicon.png"]
    return _serve_public_webui_file(filename, media_type, cache_control)


@app.api_route("/favicon.ico", methods=["GET", "HEAD"])
async def public_favicon_ico(request: Request):
    if config.CHAT_SERVER_URL:
        return await _forward_public_to_chat_server(request, "favicon.ico")
    filename, media_type, cache_control = _PUBLIC_PWA_ROOT_FILES["favicon.ico"]
    return _serve_public_webui_file(filename, media_type, cache_control)


@app.api_route("/icons/{name}", methods=["GET", "HEAD"])
async def public_pwa_icon(name: str, request: Request):
    if "/" in name or "\\" in name or name in {"", ".", ".."}:
        raise HTTPException(status_code=404, detail="Not found")
    media_type = _PUBLIC_ICON_MEDIA_TYPES.get(Path(name).suffix.lower())
    if not media_type:
        raise HTTPException(status_code=404, detail="Not found")
    if config.CHAT_SERVER_URL:
        return await _forward_public_to_chat_server(request, f"icons/{name}")
    return _serve_public_webui_file(f"icons/{name}", media_type, "public, max-age=3600")


def _return_to(request: Request) -> str:
    path = request.url.path
    if request.url.query:
        path += f"?{request.url.query}"
    return f"{config.PUBLIC_ORIGIN}{path}"


def _login_url(request: Request, return_to: str | None = None) -> str:
    target = return_to or _return_to(request)
    return f"{config.AUTH_ORIGIN}/login?to={urllib.parse.quote(target, safe='')}"


async def _browser_identity(request: Request, *, allow_internal_secret: bool = False):
    try:
        if allow_internal_secret:
            return await authenticate_public(request, allow_internal_secret=True)
        return await authenticate_public(request)
    except HTTPException as exc:
        accepts_html = "text/html" in request.headers.get("accept", "")
        if exc.status_code == 401 and request.method in {"GET", "HEAD"} and accepts_html:
            return RedirectResponse(_login_url(request), status_code=307)
        raise


def _session_headers(request: Request) -> dict[str, str]:
    session = request.cookies.get(config.AUTH_COOKIE_NAME, "")
    if not session:
        raise HTTPException(status_code=401, detail="Browser session required")
    return {"Cookie": f"{config.AUTH_COOKIE_NAME}={session}"}


async def _require_browser_session(request: Request) -> None:
    if "authorization" in request.headers or "x-api-key" in request.headers:
        raise HTTPException(
            status_code=401,
            detail="This endpoint requires browser session authentication only",
        )
    identity = await authenticate_public(request)
    _enforce_expected_identity(request, identity)


async def _auth_management(request: Request, method: str, path: str) -> Response:
    await _require_browser_session(request)
    headers = _session_headers(request)
    kwargs: dict = {"headers": headers, "timeout": config.AUTH_TIMEOUT_S}
    if method != "GET":
        kwargs["content"] = await request.body()
        if request.headers.get("content-type"):
            headers["Content-Type"] = request.headers["content-type"]
    try:
        upstream = await get_proxy_client().request(
            method,
            f"{config.AUTH_ORIGIN}{path}",
            params=request.query_params,
            **kwargs,
        )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail="Authentication service unavailable") from exc
    response_headers = {}
    if upstream.headers.get("content-type"):
        response_headers["content-type"] = upstream.headers["content-type"]
    if upstream.headers.get("cache-control"):
        response_headers["cache-control"] = upstream.headers["cache-control"]
    return Response(upstream.content, status_code=upstream.status_code, headers=response_headers)


@app.get("/login")
async def login(request: Request):
    return RedirectResponse(_login_url(request, f"{config.PUBLIC_ORIGIN}/"), status_code=307)


@app.get("/auth/me")
async def auth_me(request: Request):
    identity = await authenticate_public(request)
    return {
        "sub": identity.sub,
        "email": identity.email,
        "name": identity.name,
        "role": identity.role,
        "services": identity.services,
        "manage_url": config.AUTH_ORIGIN,
        "logout_url": f"{config.AUTH_ORIGIN}/logout",
    }


@app.get("/auth/services")
async def auth_services(request: Request):
    return await _auth_management(request, "GET", "/api/services")


@app.get("/auth/fleet/agents-md")
async def auth_fleet_agents_md(request: Request):
    return await _auth_management(request, "GET", "/api/fleet/agents-md")


@app.get("/auth/fleet/skills")
async def auth_fleet_skills(request: Request):
    return await _auth_management(request, "GET", "/api/fleet/skills/mine")


@app.get("/auth/fleet/skills/files")
async def auth_fleet_skill_files(request: Request):
    return await _auth_management(request, "GET", "/api/fleet/skills/files")


@app.api_route("/auth/tokens", methods=["GET", "POST"])
async def auth_tokens(request: Request):
    return await _auth_management(request, request.method, "/api/tokens")


@app.post("/auth/token-mode")
async def auth_token_mode(request: Request):
    return await _auth_management(request, "POST", "/api/token-mode")


@app.delete("/auth/tokens/{token_id}")
async def auth_token_delete(request: Request, token_id: str):
    # Common auth revokes by immutable token ID in a JSON body.
    await _require_browser_session(request)
    body = json.dumps({"id": token_id}).encode()
    headers = _session_headers(request)
    headers["Content-Type"] = "application/json"
    try:
        upstream = await get_proxy_client().request(
            "DELETE",
            f"{config.AUTH_ORIGIN}/api/tokens",
            headers=headers,
            content=body,
            timeout=config.AUTH_TIMEOUT_S,
        )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail="Authentication service unavailable") from exc
    return Response(
        upstream.content,
        status_code=upstream.status_code,
        headers={"content-type": upstream.headers.get("content-type", "application/json")},
    )


# Catch-all for non-/v1 routes: inference management routes -> manager,
# Chat product endpoints and SPA fallback routes -> chat-server.
@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy_rest(request: Request, path: str):
    if path == "internal" or path.startswith("internal/"):
        raise HTTPException(status_code=404, detail="Not found")
    if request.method in {"GET", "HEAD"} and _APPLE_TOUCH_ICON_RE.match(path):
        if config.CHAT_SERVER_URL:
            return await _forward_public_to_chat_server(request, path)
        return _serve_public_webui_file("apple-touch-icon.png", "image/png", "public, max-age=3600")
    identity = await _browser_identity(
        request,
        allow_internal_secret=_allows_internal_secret(request.method, path),
    )
    if isinstance(identity, Response):
        return identity
    _enforce_expected_identity(request, identity)
    body = await request.body()
    if _is_inference_path(path):
        return await _forward_to_manager(request, path, body, identity)
    return await _forward_to_chat_server(request, path, body, identity)
