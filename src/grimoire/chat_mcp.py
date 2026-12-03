"""Server-side Streamable HTTP MCP client, deferred tool_search, and image handles.

Used by `grimoire.chat_runs` so multi-round web/PWA chat turns can invoke MCP tools
autonomously in the background without relying on a live browser tab or `/cors-proxy`.

Security invariants (DEC-20261123-001):
- Passage (`passage` / `passage.lost.plus`) is unconditionally blocked.
- Every outbound MCP request validates hostname + DNS resolution, pins the resolved
  global IP with SNI/Host preservation, and forbids redirects (matching `/cors-proxy`).
- First-party `*.lost.plus/mcp` endpoints receive short-lived tokens minted via
  `_mint_first_party_mcp_token` only when no explicit auth header is configured.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any

import httpx

from grimoire import config
from grimoire.routes.web_fetch import validate_and_resolve_url

MCP_PROTOCOL_VERSION = "2025-03-26"
MCP_DISCOVERY_TIMEOUT_S = 8.0
MCP_CALL_TIMEOUT_S = 60.0
MCP_TOOLS_CACHE_TTL_S = 30 * 60.0
MAX_LIST_PAGES = 20

TOOL_SEARCH_TOOL_NAME = "tool_search"
MCP_TOOL_DEFER_THRESHOLD = 10
MCP_TOOL_DEFER_CHARS_THRESHOLD = 12_000
TOOL_SEARCH_DEFAULT_LIMIT = 10
TOOL_SEARCH_MAX_LIMIT = 20

_PASSAGE_HOST = "passage.lost.plus"
_BLOCKED_FORWARD_HEADERS = frozenset({
    "accept",
    "accept-encoding",
    "content-length",
    "content-type",
    "cookie",
    "host",
    "origin",
    "referer",
    "x-forwarded-for",
    "x-grimoire-expected-sub",
    config.INTERNAL_AUTH_SUB_HEADER,
    config.INTERNAL_AUTH_ROLE_HEADER,
    config.INTERNAL_MCP_SESSION_HEADER,
})

_ATTACHMENT_URI_PREFIX = "attachment://"
_ATTACHMENT_EXACT_RE = re.compile(r"^attachment://(img_\d+)$", re.IGNORECASE)
_ATTACHMENT_MD_IMAGE_RE = re.compile(
    r'!\[[^\]]*\]\(\s*<?(attachment://img_\d+)>?(?:\s+(?:"[^"]*"|\'[^\']*\'|\([^)]*\)))?\s*\)',
    re.IGNORECASE,
)
_RAW_B64_KEY_RE = re.compile(r"(?:^|[_-])b(?:ase)?64$|b(?:ase)?64$", re.IGNORECASE)
_URL_KEY_RE = re.compile(r"(?:url|uri)$", re.IGNORECASE)
_TOKENIZE_RE = re.compile(r"[^\w]+", re.UNICODE)


def is_blocked_mcp_target(
    *,
    server_id: str | None = None,
    key: str | None = None,
    token_key: str | None = None,
    url: str | None = None,
) -> bool:
    """Return True if the server targets Passage vault (DEC-20261123-001)."""
    for candidate in (server_id, key, token_key):
        if isinstance(candidate, str) and candidate.strip().lower() == "passage":
            return True
    raw_url = (url or "").strip()
    if raw_url:
        try:
            parsed = urllib.parse.urlparse(raw_url)
            host = (parsed.hostname or "").lower().rstrip(".")
            if host == _PASSAGE_HOST or host.endswith(f".{_PASSAGE_HOST}"):
                return True
        except Exception:
            if _PASSAGE_HOST in raw_url.lower():
                return True
    return False


def normalize_mcp_url(raw: str) -> str:
    trimmed = raw.strip()
    if not trimmed:
        return ""
    try:
        parsed = urllib.parse.urlparse(trimmed)
        proto = parsed.scheme.lower()
        host = (parsed.netloc or "").lower()
        path = re.sub(r"/+$", "", parsed.path) or "/"
        query = f"?{parsed.query}" if parsed.query else ""
        return f"{proto}://{host}{path}{query}"
    except Exception:
        return re.sub(r"/+$", "", trimmed).lower()


def _sanitize_identifier_segment(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", raw)


def allocate_namespaced_tool_name(server_key: str, tool_name: str, used_names: set[str]) -> str:
    base = f"mcp__{_sanitize_identifier_segment(server_key)}__{_sanitize_identifier_segment(tool_name)}"
    if base not in used_names:
        used_names.add(base)
        return base
    suffix = 2
    while True:
        candidate = f"{base}_{suffix}"
        if candidate not in used_names:
            used_names.add(candidate)
            return candidate
        suffix += 1


def parse_mcp_sse_envelope(sse_body: str, expected_id: int | None = None) -> dict[str, Any]:
    """Parse Streamable HTTP SSE text and return the matching JSON-RPC envelope."""
    data_lines: list[str] = []
    fallback: dict[str, Any] | None = None

    def check_event() -> dict[str, Any] | None:
        nonlocal fallback
        if not data_lines:
            return None
        payload = "\n".join(data_lines).strip()
        data_lines.clear()
        if not payload or payload == "[DONE]":
            return None
        try:
            env = json.loads(payload)
        except ValueError:
            return None
        if not isinstance(env, dict):
            return None
        if "result" not in env and "error" not in env:
            return None
        if expected_id is not None and env.get("id") == expected_id:
            return env
        if fallback is None:
            fallback = env
        return None

    for raw_line in sse_body.split("\n"):
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if not line:
            matched = check_event()
            if matched is not None:
                return matched
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            rest = line[5:]
            data_lines.append(rest[1:] if rest.startswith(" ") else rest)

    trailing = check_event()
    if trailing is not None:
        return trailing
    if fallback is not None:
        return fallback
    raise RuntimeError("SSE response did not contain a JSON-RPC response message")


class McpHttpError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass
class McpServerConfig:
    id: str
    name: str
    url: str
    headers: dict[str, str] = field(default_factory=dict)


class ServerMcpClient:
    """Server-side Streamable HTTP MCP client with SSRF pinning and first-party auth."""

    def __init__(
        self,
        server: McpServerConfig,
        *,
        user_hash: str,
        mcp_session: str = "",
        tools_cache: dict[tuple[str, str], tuple[list[dict[str, Any]], float]] | None = None,
    ):
        if is_blocked_mcp_target(server_id=server.id, url=server.url):
            raise ValueError("Passage vault is excluded from model-callable MCP tools.")
        self.server = server
        self.user_hash = user_hash
        self.mcp_session = mcp_session
        self._tools_cache = tools_cache
        self._initialized = False
        self._session_id: str | None = None
        self._next_request_id = 1

    def _cache_key(self) -> tuple[str, str]:
        return (self.user_hash, normalize_mcp_url(self.server.url))

    def get_stale_cached_tools(self) -> list[dict[str, Any]] | None:
        if self._tools_cache is None:
            return None
        entry = self._tools_cache.get(self._cache_key())
        return list(entry[0]) if entry else None

    async def initialize(self, *, timeout_s: float = MCP_DISCOVERY_TIMEOUT_S) -> Any:
        result = await self._send_rpc(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "LostPlusChat", "version": "1.4.2"},
            },
            expect_response=True,
            timeout_s=timeout_s,
        )
        try:
            await self._send_rpc(
                "notifications/initialized",
                None,
                expect_response=False,
                timeout_s=timeout_s,
            )
        except Exception:
            pass
        self._initialized = True
        return result

    async def list_tools(
        self,
        *,
        force: bool = False,
        timeout_s: float = MCP_DISCOVERY_TIMEOUT_S,
    ) -> list[dict[str, Any]]:
        key = self._cache_key()
        stale = self.get_stale_cached_tools()
        if not force and self._tools_cache is not None:
            cached = self._tools_cache.get(key)
            if cached and (time.monotonic() - cached[1]) < MCP_TOOLS_CACHE_TTL_S:
                return [dict(t) for t in cached[0]]

        try:
            if not self._initialized:
                await self.initialize(timeout_s=timeout_s)
            all_tools: list[dict[str, Any]] = []
            cursor: str | None = None
            for _ in range(MAX_LIST_PAGES):
                params = {"cursor": cursor} if cursor else None
                result = await self._send_rpc_with_session_retry(
                    "tools/list",
                    params,
                    expect_response=True,
                    timeout_s=timeout_s,
                )
                if not isinstance(result, dict):
                    raise RuntimeError("Empty response to tools/list")
                raw_tools = result.get("tools")
                if isinstance(raw_tools, list):
                    for item in raw_tools:
                        if not isinstance(item, dict):
                            continue
                        name = item.get("name")
                        if not isinstance(name, str) or not name.strip():
                            continue
                        schema = item.get("inputSchema") or item.get("input_schema")
                        if not isinstance(schema, dict):
                            schema = {"type": "object", "properties": {}}
                        all_tools.append({
                            "name": name,
                            "description": item.get("description")
                            if isinstance(item.get("description"), str)
                            else None,
                            "inputSchema": schema,
                        })
                next_cursor = result.get("nextCursor")
                if isinstance(next_cursor, str) and next_cursor.strip():
                    cursor = next_cursor.strip()
                else:
                    break

            if self._tools_cache is not None:
                self._tools_cache[key] = (all_tools, time.monotonic())
            return [dict(t) for t in all_tools]
        except Exception:
            if not force and stale:
                return [dict(t) for t in stale]
            raise

    async def call_tool(
        self,
        name: str,
        args: dict[str, Any],
        *,
        timeout_s: float = MCP_CALL_TIMEOUT_S,
    ) -> dict[str, Any]:
        if not self._initialized:
            await self.initialize(timeout_s=min(timeout_s, MCP_DISCOVERY_TIMEOUT_S))
        result = await self._send_rpc_with_session_retry(
            "tools/call",
            {"name": name, "arguments": args or {}},
            expect_response=True,
            timeout_s=timeout_s,
        )
        if not isinstance(result, dict):
            return {"content": [], "isError": False}
        raw_content = result.get("content")
        content: list[dict[str, Any]] = []
        if isinstance(raw_content, list):
            for item in raw_content:
                if isinstance(item, dict):
                    content.append(item)
        return {
            "content": content,
            "isError": bool(result.get("isError", result.get("is_error", False))),
            "structuredContent": result.get("structuredContent", result.get("structured_content")),
        }

    async def _send_rpc_with_session_retry(
        self,
        method: str,
        params: dict[str, Any] | None,
        *,
        expect_response: bool,
        timeout_s: float,
    ) -> Any:
        try:
            return await self._send_rpc(
                method, params, expect_response=expect_response, timeout_s=timeout_s
            )
        except McpHttpError as exc:
            if exc.status != 404 or not self._session_id:
                raise
            self._initialized = False
            self._session_id = None
            await self.initialize(timeout_s=min(timeout_s, MCP_DISCOVERY_TIMEOUT_S))
            return await self._send_rpc(
                method, params, expect_response=expect_response, timeout_s=timeout_s
            )

    async def _send_rpc(
        self,
        method: str,
        params: dict[str, Any] | None,
        *,
        expect_response: bool,
        timeout_s: float,
    ) -> Any:
        if is_blocked_mcp_target(server_id=self.server.id, url=self.server.url):
            raise ValueError("Passage vault is excluded from model-callable MCP tools.")

        parsed = urllib.parse.urlparse(self.server.url.strip())
        host_header, pinned_url, sni_host = await validate_and_resolve_url(self.server.url.strip())

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Host": host_header,
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id

        for raw_key, raw_val in (self.server.headers or {}).items():
            key = str(raw_key).strip()
            low = key.lower()
            val = str(raw_val).strip() if isinstance(raw_val, str) else ""
            if not key or not val or low in _BLOCKED_FORWARD_HEADERS:
                continue
            headers[key] = val

        from grimoire.entrypoint import _canonical_mcp_resource, _mint_first_party_mcp_token

        has_explicit_auth = any(k.lower() in {"authorization", "x-api-key"} for k in headers)
        minted_resource: str | None = None
        if self.mcp_session and not has_explicit_auth and config.is_first_party_mcp_target(parsed):
            minted_resource = _canonical_mcp_resource(parsed)
            mcp_token = await _mint_first_party_mcp_token(
                self.user_hash, self.mcp_session, minted_resource
            )
            if mcp_token:
                headers["Authorization"] = f"Bearer {mcp_token}"

        request_id: int | None = None
        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if expect_response:
            request_id = self._next_request_id
            self._next_request_id += 1
            body["id"] = request_id
        if params is not None:
            body["params"] = params

        raw_body = json.dumps(body).encode("utf-8")

        async with httpx.AsyncClient(
            timeout=timeout_s, follow_redirects=False, trust_env=False
        ) as client:
            resp = await client.post(
                pinned_url,
                headers=headers,
                content=raw_body,
                extensions={"sni_hostname": sni_host},
            )
            if resp.status_code == 401 and minted_resource and self.mcp_session:
                refreshed = await _mint_first_party_mcp_token(
                    self.user_hash, self.mcp_session, minted_resource, force_refresh=True
                )
                if refreshed:
                    headers["Authorization"] = f"Bearer {refreshed}"
                    resp = await client.post(
                        pinned_url,
                        headers=headers,
                        content=raw_body,
                        extensions={"sni_hostname": sni_host},
                    )

        if 300 <= resp.status_code < 400:
            raise McpHttpError(502, "MCP server must not redirect requests")

        returned_sid = (resp.headers.get("mcp-session-id") or "").strip()
        if returned_sid:
            self._session_id = returned_sid

        if resp.status_code >= 400:
            raise McpHttpError(
                resp.status_code,
                resp.text.strip() or f"MCP server returned HTTP {resp.status_code}",
            )

        if not expect_response:
            return None

        text = resp.text
        if not text.strip():
            raise RuntimeError(f"Empty response to {method}")

        content_type = (resp.headers.get("content-type") or "").lower()
        if "text/event-stream" in content_type:
            envelope = parse_mcp_sse_envelope(text, request_id)
        else:
            envelope = json.loads(text)

        if not isinstance(envelope, dict):
            raise RuntimeError(f"Invalid JSON-RPC response to {method}")
        if envelope.get("error"):
            err = envelope["error"]
            if isinstance(err, dict):
                raise RuntimeError(
                    f"MCP JSON-RPC error ({err.get('code')}): {err.get('message')}"
                )
            raise RuntimeError(f"MCP JSON-RPC error: {err}")
        return envelope.get("result")


# ============================================================================
# Deferred MCP tool_search (exact parity with src/lib/webToolSearch.ts)
# ============================================================================


def should_defer_mcp_tools(mcp_tools: list[dict[str, Any]]) -> bool:
    if not mcp_tools:
        return False
    if len(mcp_tools) > MCP_TOOL_DEFER_THRESHOLD:
        return True
    total_chars = 0
    for entry in mcp_tools:
        try:
            total_chars += len(json.dumps(entry["definition"], separators=(",", ":")))
            if total_chars > MCP_TOOL_DEFER_CHARS_THRESHOLD:
                return True
        except Exception:
            pass
    return False


def build_tool_search_definition(mcp_tools: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for entry in mcp_tools:
        label = (entry.get("serverName") or "").strip() or "MCP"
        counts[label] = counts.get(label, 0) + 1
    summary = ", ".join(f"{srv} ({counts[srv]})" for srv in sorted(counts.keys()))
    if summary:
        desc = (
            "Load deferred MCP tools before calling them. Check here before saying you cannot "
            f"perform an action (such as editing images or querying services). Available MCP "
            f"servers: {summary}. Search by tool name, server name, or purpose keywords (or "
            '"*" to browse). Matching tool schemas are loaded automatically for your next turn.'
        )
    else:
        desc = (
            "Load deferred MCP tools before calling them. Check here before saying you cannot "
            "perform an action (such as editing images or querying services). Search by tool "
            'name, server name, or purpose keywords (or "*" to browse). Matching tool schemas '
            "are loaded automatically for your next turn."
        )
    return {
        "type": "function",
        "function": {
            "name": TOOL_SEARCH_TOOL_NAME,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            'Tool name, MCP server name, keywords describing what you need, '
                            'or "*" to list available tools.'
                        ),
                    },
                    "limit": {
                        "type": "integer",
                        "description": (
                            f"Maximum number of tools to load (default {TOOL_SEARCH_DEFAULT_LIMIT}, "
                            f"max {TOOL_SEARCH_MAX_LIMIT})."
                        ),
                    },
                },
                "required": ["query"],
            },
        },
    }


def _clamp_tool_search_limit(limit: Any) -> int:
    if isinstance(limit, bool) or not isinstance(limit, (int, float)):
        return TOOL_SEARCH_DEFAULT_LIMIT
    return max(1, min(TOOL_SEARCH_MAX_LIMIT, int(limit)))


def parse_tool_search_args(args: dict[str, Any]) -> tuple[str, int | None]:
    query = args.get("query") if isinstance(args.get("query"), str) else "*"
    raw_limit = args.get("limit")
    limit = (
        int(raw_limit)
        if not isinstance(raw_limit, bool) and isinstance(raw_limit, (int, float)) and raw_limit >= 0
        else None
    )
    return query, limit


def search_mcp_tools(
    mcp_tools: list[dict[str, Any]],
    query: str,
    limit: int | None = None,
) -> dict[str, Any]:
    capped = _clamp_tool_search_limit(limit)
    deferred_tools = [e for e in mcp_tools if not is_always_eager_mcp_tool(e)]
    trimmed = query.strip().lower()
    if not trimmed or trimmed == "*":
        ordered = sorted(
            deferred_tools,
            key=lambda e: (e["serverName"], e["definition"]["function"]["name"]),
        )
        return {"matches": ordered[:capped], "totalMatched": len(ordered)}

    terms = [t for t in _TOKENIZE_RE.split(trimmed) if t]
    if not terms:
        return {"matches": [], "totalMatched": 0}

    scored: list[tuple[int, str, dict[str, Any]]] = []
    for entry in deferred_tools:
        fn = entry["definition"]["function"]
        name = fn["name"].lower()
        server = (entry.get("serverName") or "").lower()
        desc = (fn.get("description") or "").lower()
        score = 200 if trimmed == name else 0
        for term in terms:
            if term == name:
                score += 100
            elif term == server:
                score += 15
            elif term in name:
                score += 3
            elif term in server:
                score += 2
            elif term in desc:
                score += 1
        if score > 0:
            scored.append((score, fn["name"], entry))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return {
        "matches": [item[2] for item in scored[:capped]],
        "totalMatched": len(scored),
    }


def format_tool_search_result(result: dict[str, Any]) -> str:
    matches = result["matches"]
    total = result["totalMatched"]
    if not matches:
        return 'No matching MCP tools found. Try different keywords, a server name, or "*" to browse.'
    plural = "" if total == 1 else "es"
    lines = [f"Loaded {len(matches)} tool(s) for the next turn ({total} total match{plural}):"]
    for entry in matches:
        fn = entry["definition"]["function"]
        name = fn["name"]
        raw_desc = fn.get("description") or ""
        single_line = re.sub(r"\s+", " ", raw_desc.strip())
        if len(single_line) > 160:
            single_line = single_line[:157] + "..."
        if single_line:
            lines.append(f"- {name} [{entry['serverName']}]: {single_line}")
        else:
            lines.append(f"- {name} [{entry['serverName']}]")
    lines.append("Their full parameter schemas are now active; call them directly by name.")
    return "\n".join(lines)


def _extract_tool_search_unlocked_names(output: str, names: set[str]) -> None:
    for raw_line in output.split("\n"):
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if not line.startswith("- "):
            continue
        bracket_idx = line.find(" [", 2)
        if bracket_idx <= 2:
            continue
        tool_name = line[2:bracket_idx].strip()
        if tool_name and not any(ch.isspace() for ch in tool_name):
            names.add(tool_name)


def extract_unlocked_tool_names_from_history(path: list[dict[str, Any]]) -> set[str]:
    names: set[str] = set()

    def collect(tc: dict[str, Any]) -> None:
        tc_name = tc.get("name")
        if isinstance(tc_name, str) and tc_name.strip():
            names.add(tc_name)
        if tc_name == TOOL_SEARCH_TOOL_NAME and isinstance(tc.get("output"), str) and tc["output"]:
            _extract_tool_search_unlocked_names(tc["output"], names)

    for node in path:
        if node.get("role") != "assistant":
            continue
        for tc in node.get("toolCalls") or []:
            if isinstance(tc, dict):
                collect(tc)
        for seg in node.get("segments") or []:
            if isinstance(seg, dict) and seg.get("kind") == "activity":
                for tc in seg.get("toolCalls") or []:
                    if isinstance(tc, dict):
                        collect(tc)
    return names


def _extract_mcp_original_tool_name(exposed_name: str) -> str:
    lower = exposed_name.strip().lower()
    if "__" in lower:
        return lower.rsplit("__", 1)[1]
    return lower


def is_always_eager_mcp_tool(entry: dict[str, Any]) -> bool:
    """MCP tools exempt from `tool_search` deferral (web search and tweet fetch)."""
    exposed = str((entry.get("definition") or {}).get("function", {}).get("name") or "")
    orig = _extract_mcp_original_tool_name(exposed)
    if not orig:
        return False
    return (
        "web_search" in orig
        or orig == "search_web"
        or orig == "fetch_tweet"
        or "tweet_fetch" in orig
    )


def select_tools_for_turn(
    direct_tools: list[dict[str, Any]],
    mcp_tools: list[dict[str, Any]],
    loaded_tool_names: set[str],
) -> list[dict[str, Any]]:
    seen: set[str] = set()
    result: list[dict[str, Any]] = []

    def push_unique(tool_def: dict[str, Any]) -> None:
        name = tool_def["function"]["name"]
        if name not in seen:
            seen.add(name)
            result.append(tool_def)

    for tool in direct_tools:
        push_unique(tool)

    sorted_mcp = sorted(mcp_tools, key=lambda e: e["definition"]["function"]["name"])
    if not should_defer_mcp_tools(mcp_tools):
        for entry in sorted_mcp:
            push_unique(entry["definition"])
        return result

    eager_mcp: list[dict[str, Any]] = []
    deferred_mcp: list[dict[str, Any]] = []
    for entry in sorted_mcp:
        if is_always_eager_mcp_tool(entry):
            eager_mcp.append(entry)
        else:
            deferred_mcp.append(entry)

    for entry in eager_mcp:
        push_unique(entry["definition"])

    if not deferred_mcp:
        return result

    push_unique(build_tool_search_definition(deferred_mcp))
    for entry in deferred_mcp:
        if entry["definition"]["function"]["name"] in loaded_tool_names:
            push_unique(entry["definition"])
    return result


# ============================================================================
# Conversation-scoped image attachment registry (parity with imageAttachments.ts)
# ============================================================================


class ConversationImageRegistry:
    def __init__(self) -> None:
        self._next_index = 1
        self._id_to_url: dict[str, str] = {}
        self._url_to_id: dict[str, str] = {}

    def register(self, data_url: str) -> str:
        trimmed = data_url.strip()
        existing = self._url_to_id.get(trimmed)
        if existing:
            return f"{_ATTACHMENT_URI_PREFIX}{existing}"
        img_id = f"img_{self._next_index}"
        self._next_index += 1
        self._id_to_url[img_id] = trimmed
        self._url_to_id[trimmed] = img_id
        return f"{_ATTACHMENT_URI_PREFIX}{img_id}"

    def get_data_url(self, ref_or_id: str) -> str | None:
        trimmed = ref_or_id.strip()
        match = _ATTACHMENT_EXACT_RE.match(trimmed)
        img_id = (match.group(1) if match else trimmed).lower()
        return self._id_to_url.get(img_id)

    def list_refs(self) -> list[str]:
        return [f"{_ATTACHMENT_URI_PREFIX}{img_id}" for img_id in self._id_to_url.keys()]


def format_user_image_attachment_prompt(
    ref: str, name: str | None = None, mime_type: str | None = None
) -> str:
    details = ", ".join(p for p in ((name or "").strip(), (mime_type or "").strip()) if p)
    label = f"{ref} ({details})" if details else ref
    return (
        f"[Attached image: {label} — pass \"{ref}\" to any tool parameter expecting "
        "an image URL or base64 image data]"
    )


def format_tool_visual_output_prompt(tool_name: str, ref: str) -> str:
    return (
        f'Visual output from tool `{tool_name}` ({ref}) — pass "{ref}" to another tool, '
        f"or include ![description]({ref}) in your reply to present this image to the user:"
    )


def extract_raw_base64_from_data_url(data_url: str) -> str:
    comma = data_url.find(",")
    if comma != -1 and ";base64" in data_url[:comma].lower():
        return data_url[comma + 1 :]
    return data_url


def _expects_raw_base64(key_name: str | None, schema_node: dict[str, Any] | None) -> bool:
    if key_name:
        k = key_name.strip()
        if _RAW_B64_KEY_RE.search(k):
            return True
        if _URL_KEY_RE.search(k):
            return False
    desc = schema_node.get("description") if isinstance(schema_node, dict) else None
    if isinstance(desc, str) and re.search(r"base64", desc, re.IGNORECASE):
        if not re.search(r"data[\s-]*url|data:", desc, re.IGNORECASE):
            return True
    return False


def resolve_attachment_tool_args(
    args: dict[str, Any],
    image_registry: ConversationImageRegistry,
    input_schema: dict[str, Any] | None = None,
) -> tuple[bool, dict[str, Any] | str]:
    """Return (True, resolved_args) or (False, error_message) without mutating args."""

    def walk(
        value: Any,
        key_name: str | None,
        schema_node: dict[str, Any] | None,
    ) -> tuple[bool, Any]:
        if isinstance(value, str):
            match = _ATTACHMENT_EXACT_RE.match(value.strip())
            if not match:
                return True, value
            canonical_ref = f"{_ATTACHMENT_URI_PREFIX}{match.group(1).lower()}"
            data_url = image_registry.get_data_url(canonical_ref)
            if not data_url:
                available = image_registry.list_refs()
                hint = (
                    f"Available image references: {', '.join(available)}."
                    if available
                    else "No image attachments are available in this conversation."
                )
                return False, f'Unknown image attachment reference "{canonical_ref}". {hint}'
            resolved = (
                extract_raw_base64_from_data_url(data_url)
                if _expects_raw_base64(key_name, schema_node)
                else data_url
            )
            return True, resolved
        if isinstance(value, list):
            item_schema = (
                schema_node.get("items")
                if isinstance(schema_node, dict) and isinstance(schema_node.get("items"), dict)
                else None
            )
            out_list = []
            for item in value:
                ok, res = walk(item, key_name, item_schema)
                if not ok:
                    return False, res
                out_list.append(res)
            return True, out_list
        if isinstance(value, dict):
            props = (
                schema_node.get("properties")
                if isinstance(schema_node, dict) and isinstance(schema_node.get("properties"), dict)
                else {}
            )
            out_dict: dict[str, Any] = {}
            for k, v in value.items():
                prop_schema = props.get(k) if isinstance(props.get(k), dict) else None
                ok, res = walk(v, k, prop_schema)
                if not ok:
                    return False, res
                out_dict[k] = res
            return True, out_dict
        return True, value

    ok, res = walk(args, None, input_schema)
    return ok, res


def extract_attachment_image_refs(text: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for match in _ATTACHMENT_MD_IMAGE_RE.finditer(text):
        ref = match.group(1).lower()
        if ref not in seen:
            seen.add(ref)
            out.append(ref)
    return out
