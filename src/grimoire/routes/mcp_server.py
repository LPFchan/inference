"""Streamable HTTP MCP server for chat.lost.plus (`/mcp`).

Exposes read-only conversation history tools (`chat_search`, `chat_list`, `chat_read`)
scoped strictly to the authenticated Common Auth account (`user_hash`).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from grimoire.auth import require_api
from grimoire.chat_history_tools import (
    CHAT_HISTORY_TOOL_NAMES,
    ChatHistoryToolError,
    execute_chat_history_tool,
    format_chat_history_tool_result,
    mcp_tool_definitions,
)

router = APIRouter()

_SUPPORTED_PROTOCOL_VERSIONS = (
    "2026-07-28",
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)
_DEFAULT_PROTOCOL_VERSION = "2025-06-18"
_SERVER_INFO = {
    "name": "chat.lost.plus",
    "version": "1.0.0",
}
_SERVER_INSTRUCTIONS = (
    "Read-only access to the user's chat.lost.plus conversation history. "
    "Use `chat_search` to search past chats by title, message text, or artifacts, "
    "`chat_list` to browse recent conversations, and `chat_read` to inspect turns. "
    "When referencing a past conversation in your reply, cite its markdown link `[Title](link)`."
)


def _history_store():
    from grimoire.entrypoint import history_store
    return history_store


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


async def _handle_rpc_message(
    msg: Any,
    user_hash: str,
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """Handle one JSON-RPC 2.0 object.

    Returns `(response_obj_or_none, negotiated_protocol_version, is_tools_list)`.
    """
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        req_id = msg.get("id") if isinstance(msg, dict) else None
        return _jsonrpc_error(req_id, -32600, "Invalid Request"), None, False

    method = msg["method"]
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
    has_id = "id" in msg and msg["id"] is not None
    req_id = msg.get("id")

    # Notifications (no id) require no JSON-RPC response body.
    if not has_id or method.startswith("notifications/"):
        return None, None, False

    if method == "initialize":
        requested = params.get("protocolVersion")
        negotiated = (
            requested
            if isinstance(requested, str) and requested in _SUPPORTED_PROTOCOL_VERSIONS
            else _DEFAULT_PROTOCOL_VERSION
        )
        return (
            _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": negotiated,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": _SERVER_INFO,
                    "instructions": _SERVER_INSTRUCTIONS,
                },
            ),
            negotiated,
            False,
        )

    if method == "ping":
        return _jsonrpc_result(req_id, {}), None, False

    if method == "tools/list":
        return _jsonrpc_result(req_id, {"tools": mcp_tool_definitions()}), None, True

    if method == "tools/call":
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name.strip():
            return _jsonrpc_error(req_id, -32602, "Missing tool name"), None, False
        tool_name = tool_name.strip()
        if tool_name not in CHAT_HISTORY_TOOL_NAMES:
            return _jsonrpc_error(req_id, -32602, f"Unknown tool: {tool_name}"), None, False
        raw_args = params.get("arguments")
        if raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, dict):
            return _jsonrpc_error(req_id, -32602, "Tool arguments must be an object"), None, False
        try:
            payload = await asyncio.to_thread(
                execute_chat_history_tool,
                _history_store(),
                user_hash,
                tool_name,
                raw_args,
            )
            return (
                _jsonrpc_result(
                    req_id,
                    {
                        "content": [
                            {"type": "text", "text": format_chat_history_tool_result(payload)}
                        ],
                        "structuredContent": payload,
                        "isError": False,
                    },
                ),
                None,
                False,
            )
        except ChatHistoryToolError as exc:
            return (
                _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": str(exc)}],
                        "isError": True,
                    },
                ),
                None,
                False,
            )

    if method in ("resources/list", "prompts/list"):
        key = "resources" if method.startswith("resources/") else "prompts"
        return _jsonrpc_result(req_id, {key: []}), None, False

    return _jsonrpc_error(req_id, -32601, f"Method not found: {method}"), None, False


@router.post("/mcp")
async def mcp_post(request: Request):
    """Handle Streamable HTTP JSON-RPC 2.0 MCP requests."""
    _, user_hash = require_api(request)
    raw_body = await request.body()
    try:
        decoded = json.loads(raw_body.decode("utf-8")) if raw_body else None
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JSONResponse(
            _jsonrpc_error(None, -32700, "Parse error"),
            status_code=400,
        )

    header_version = request.headers.get("mcp-protocol-version", "").strip()
    protocol_version = (
        header_version if header_version in _SUPPORTED_PROTOCOL_VERSIONS else _DEFAULT_PROTOCOL_VERSION
    )

    if isinstance(decoded, list):
        if not decoded:
            return JSONResponse(_jsonrpc_error(None, -32600, "Invalid Request"), status_code=400)
        responses = []
        all_tools_list = True
        for item in decoded:
            resp, negotiated, is_list = await _handle_rpc_message(item, user_hash)
            if negotiated:
                protocol_version = negotiated
            if resp is not None:
                responses.append(resp)
                if not is_list:
                    all_tools_list = False
        if not responses:
            return Response(status_code=202, headers={"MCP-Protocol-Version": protocol_version})
        headers = {"MCP-Protocol-Version": protocol_version}
        if all_tools_list:
            headers["Cache-Control"] = "private, max-age=300"
        return JSONResponse(responses, headers=headers)

    resp, negotiated, is_list = await _handle_rpc_message(decoded, user_hash)
    if negotiated:
        protocol_version = negotiated
    if resp is None:
        return Response(status_code=202, headers={"MCP-Protocol-Version": protocol_version})
    headers = {"MCP-Protocol-Version": protocol_version}
    if is_list:
        headers["Cache-Control"] = "private, max-age=300"
    return JSONResponse(resp, headers=headers)


@router.get("/mcp")
async def mcp_get(request: Request):
    """Stateless Streamable HTTP MCP server does not open unsolicited SSE streams."""
    require_api(request)
    return Response(status_code=405, headers={"Allow": "POST, DELETE, OPTIONS"})


@router.delete("/mcp")
async def mcp_delete(request: Request):
    """Stateless session termination acknowledgement."""
    require_api(request)
    return Response(status_code=204)
