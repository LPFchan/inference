"""Read-only chat history tools (`chat_search`, `chat_list`, `chat_read`).

Shared by both Grimoire's in-process Chat agent loop (`chat_runs.py`) and the
Streamable HTTP MCP server (`chat.lost.plus/mcp`) so inside-Chat models and
outside MCP agents share one canonical implementation and output format.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlencode

from grimoire import config
from grimoire.history import HistoryStore, extract_searchable_message_text

CHAT_SEARCH_TOOL_NAME = "chat_search"
CHAT_LIST_TOOL_NAME = "chat_list"
CHAT_READ_TOOL_NAME = "chat_read"

CHAT_HISTORY_TOOL_NAMES = frozenset({
    CHAT_SEARCH_TOOL_NAME,
    CHAT_LIST_TOOL_NAME,
    CHAT_READ_TOOL_NAME,
})

_DEFAULT_SEARCH_LIMIT = 10
_MAX_SEARCH_LIMIT = 30
_DEFAULT_LIST_LIMIT = 20
_MAX_LIST_LIMIT = 50
_DEFAULT_READ_LIMIT = 20
_MAX_READ_LIMIT = 50
_DEFAULT_READ_MAX_CHARS = 16_000
_MAX_READ_MAX_CHARS = 32_000
_DATA_IMAGE_RE = re.compile(r"data:image/[a-zA-Z0-9.+/-]+;base64,[A-Za-z0-9+/=\s]+")


class ChatHistoryToolError(ValueError):
    """Validation or lookup error safe to return to the calling model/client."""


def is_chat_history_tool(name: str) -> bool:
    return name in CHAT_HISTORY_TOOL_NAMES


def conversation_link(conversation_id: str, message_id: str | None = None) -> str:
    params: dict[str, str] = {"chat": conversation_id}
    if message_id:
        params["msg"] = message_id
    return f"{config.PUBLIC_ORIGIN}/?{urlencode(params)}"


def _parse_int_arg(
    args: dict[str, Any],
    key: str,
    default: int,
    *,
    min_value: int,
    max_value: int,
) -> int:
    raw = args.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ChatHistoryToolError(f"{key} must be an integer")
    return max(min_value, min(max_value, int(raw)))


def _parse_optional_int(args: dict[str, Any], key: str) -> int | None:
    raw = args.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ChatHistoryToolError(f"{key} must be an integer")
    return int(raw)


def _parse_optional_time_ms(raw: Any, key: str, *, end_of_day: bool = False) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ChatHistoryToolError(f"{key} must be an ISO date/timestamp string or epoch ms")
    if isinstance(raw, (int, float)):
        val = int(raw)
        # Treat 10-digit unix seconds as seconds; 13-digit as ms.
        return val * 1000 if 0 < val < 10_000_000_000 else val
    if not isinstance(raw, str):
        raise ChatHistoryToolError(f"{key} must be an ISO date/timestamp string")
    text = raw.strip()
    if not text:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        dt = datetime.fromisoformat(text).replace(tzinfo=timezone.utc)
        if end_of_day:
            dt = dt.replace(hour=23, minute=59, second=59, microsecond=999000)
        return int(dt.timestamp() * 1000)
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ChatHistoryToolError(f"{key} must be a valid ISO date or timestamp (e.g. 2026-12-01)") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _sanitize_read_text(raw: Any) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        text = extract_searchable_message_text(raw)
    else:
        stripped = raw.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    text = extract_searchable_message_text(parsed)
                else:
                    text = raw
            except (json.JSONDecodeError, TypeError):
                text = raw
        else:
            text = raw
    return _DATA_IMAGE_RE.sub("[image]", text)


def _format_iso_from_ms(ts_ms: Any, fallback: Any = None) -> str:
    if isinstance(ts_ms, (int, float)) and ts_ms > 0:
        return datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc).isoformat()
    if isinstance(fallback, str) and fallback:
        return fallback
    return ""


def _resolve_active_nodes(conv_raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve the conversation's active branch into chronological logical message nodes."""
    from grimoire.chat_runs import fold_conversation_tree, resolve_path_to_leaf

    nodes, _, default_leaf, _ = fold_conversation_tree(conv_raw)
    if not nodes:
        return []
    curr = conv_raw.get("currNode")
    leaf = curr if isinstance(curr, str) and curr in nodes else default_leaf
    path = resolve_path_to_leaf(nodes, leaf)
    if path:
        return path
    return sorted(
        nodes.values(),
        key=lambda n: (int(n.get("timestamp") or 0), str(n.get("id") or "")),
    )


def _summarize_activity(node: dict[str, Any]) -> dict[str, Any] | None:
    activity: dict[str, Any] = {}
    tool_calls: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _collect_tc(tc: Any) -> None:
        if not isinstance(tc, dict):
            return
        tid = str(tc.get("id") or "")
        if tid and tid in seen_ids:
            return
        if tid:
            seen_ids.add(tid)
        item: dict[str, Any] = {
            "name": str(tc.get("name") or ""),
            "status": str(tc.get("status") or "completed"),
        }
        args = tc.get("args")
        if isinstance(args, dict) and args:
            preview = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
            item["args"] = preview if len(preview) <= 240 else preview[:237] + "..."
        out = tc.get("output")
        if isinstance(out, str) and out:
            clean_out = _DATA_IMAGE_RE.sub("[image]", out).strip()
            item["output"] = clean_out if len(clean_out) <= 400 else clean_out[:397] + "..."
        err = tc.get("error")
        if isinstance(err, str) and err:
            item["error"] = err[:240]
        tool_calls.append(item)

    for seg in node.get("segments") or []:
        if isinstance(seg, dict) and seg.get("kind") == "activity":
            for tc in seg.get("toolCalls") or []:
                _collect_tc(tc)
    for tc in node.get("toolCalls") or []:
        _collect_tc(tc)

    if tool_calls:
        activity["toolCalls"] = tool_calls

    artifacts = []
    for art in node.get("artifacts") or []:
        if not isinstance(art, dict):
            continue
        artifacts.append(
            {
                "artifactId": art.get("artifactId"),
                "name": art.get("name"),
                "mimeType": art.get("mimeType"),
            }
        )
    if artifacts:
        activity["artifacts"] = artifacts

    attachments = []
    for att in node.get("attachments") or []:
        if not isinstance(att, dict):
            continue
        attachments.append(
            {
                "name": att.get("name"),
                "kind": att.get("kind"),
                "mimeType": att.get("mimeType"),
            }
        )
    if attachments:
        activity["attachments"] = attachments

    return activity or None


CHAT_HISTORY_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": CHAT_SEARCH_TOOL_NAME,
            "description": (
                "Search the user's past chat conversations by title, message text, and artifacts. "
                "Use this when the user refers to an earlier chat or topic not in the current thread. "
                "Returns matching conversations with excerpts and clickable links; cite past chats using "
                "their markdown link `[Title](link)`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search keywords or phrase.",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": _MAX_SEARCH_LIMIT,
                        "description": f"Max conversations to return (default {_DEFAULT_SEARCH_LIMIT}).",
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional model name substring filter.",
                    },
                    "after": {
                        "type": "string",
                        "description": "Optional ISO date or timestamp lower bound (e.g. 2026-12-01).",
                    },
                    "before": {
                        "type": "string",
                        "description": "Optional ISO date or timestamp upper bound (e.g. 2026-12-09).",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": CHAT_LIST_TOOL_NAME,
            "description": (
                "List the user's chat conversations newest first. Use `cursor` from a previous "
                "response to page through older conversations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": _MAX_LIST_LIMIT,
                        "description": f"Max conversations to return (default {_DEFAULT_LIST_LIMIT}).",
                    },
                    "cursor": {
                        "type": "string",
                        "description": "Pagination cursor (`nextCursor` from a prior call).",
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional model name substring filter.",
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": CHAT_READ_TOOL_NAME,
            "description": (
                "Read messages from a past chat conversation by `conversation_id`. Returns newest "
                "messages by default; pass `before_index=earlierIndex` for older turns, or "
                "`after_index=-1` to read from the start. For a cut-off message, pass `message_id` "
                "and `text_offset=nextTextOffset`. Set `include_activity=true` to include tool calls "
                "and artifact metadata. When citing a chat, include its `link`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "conversation_id": {
                        "type": "string",
                        "description": "Conversation ID from `chat_search` or `chat_list`.",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": _MAX_READ_LIMIT,
                        "description": f"Max messages to return per page (default {_DEFAULT_READ_LIMIT}).",
                    },
                    "before_index": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Read messages strictly before this 0-based message index.",
                    },
                    "after_index": {
                        "type": "integer",
                        "minimum": -1,
                        "description": "Read messages strictly after this 0-based index (-1 starts at index 0).",
                    },
                    "include_activity": {
                        "type": "boolean",
                        "description": "Include tool calls, artifact metadata, and attachment names (default false).",
                    },
                    "message_id": {
                        "type": "string",
                        "description": "Read one specific message (useful with `text_offset` for cut-off text).",
                    },
                    "text_offset": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Character offset into `message_id`'s text (default 0).",
                    },
                    "max_chars": {
                        "type": "integer",
                        "minimum": 1000,
                        "maximum": _MAX_READ_MAX_CHARS,
                        "description": f"Max total text characters to return (default {_DEFAULT_READ_MAX_CHARS}).",
                    },
                },
                "required": ["conversation_id"],
                "additionalProperties": False,
            },
        },
    },
]


def mcp_tool_definitions() -> list[dict[str, Any]]:
    """Return MCP `tools/list` schema objects with read-only annotations."""
    out: list[dict[str, Any]] = []
    for entry in CHAT_HISTORY_TOOL_DEFINITIONS:
        fn = entry["function"]
        out.append(
            {
                "name": fn["name"],
                "description": fn["description"],
                "inputSchema": fn["parameters"],
                "annotations": {
                    "readOnlyHint": True,
                    "destructiveHint": False,
                    "idempotentHint": True,
                    "openWorldHint": False,
                },
            }
        )
    return out


def run_chat_search(
    store: HistoryStore,
    user_hash: str,
    args: dict[str, Any],
    *,
    current_conversation_id: str | None = None,
) -> dict[str, Any]:
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ChatHistoryToolError("query must be a non-empty string")
    limit = _parse_int_arg(
        args, "limit", _DEFAULT_SEARCH_LIMIT, min_value=1, max_value=_MAX_SEARCH_LIMIT
    )
    model = args.get("model")
    if model is not None and not isinstance(model, str):
        raise ChatHistoryToolError("model must be a string")
    after_ms = _parse_optional_time_ms(args.get("after"), "after", end_of_day=False)
    before_ms = _parse_optional_time_ms(args.get("before"), "before", end_of_day=True)

    raw = store.search_conversations(
        user_hash,
        query,
        limit=limit,
        model=model,
        after_ms=after_ms,
        before_ms=before_ms,
    )
    results = []
    for item in raw["results"]:
        cid = item["conversationId"]
        hit: dict[str, Any] = {
            "conversationId": cid,
            "title": item["title"],
            "model": item["model"],
            "updatedAt": item["updatedAt"],
            "matchedIn": item["matchedIn"],
            "matchCount": item["matchCount"],
            "link": conversation_link(cid, item.get("messageId")),
        }
        if item.get("messageId"):
            hit["messageId"] = item["messageId"]
        if item.get("role"):
            hit["role"] = item["role"]
        if item.get("snippet"):
            hit["snippet"] = item["snippet"]
        if current_conversation_id and cid == current_conversation_id:
            hit["isCurrent"] = True
        results.append(hit)
    return {
        "query": raw["query"],
        "results": results,
        "total": raw["total"],
        "hasMore": raw["hasMore"],
    }


def run_chat_list(
    store: HistoryStore,
    user_hash: str,
    args: dict[str, Any],
    *,
    current_conversation_id: str | None = None,
) -> dict[str, Any]:
    limit = _parse_int_arg(
        args, "limit", _DEFAULT_LIST_LIMIT, min_value=1, max_value=_MAX_LIST_LIMIT
    )
    cursor = args.get("cursor")
    if cursor is not None and not isinstance(cursor, str):
        raise ChatHistoryToolError("cursor must be a string")
    model = args.get("model")
    if model is not None and not isinstance(model, str):
        raise ChatHistoryToolError("model must be a string")
    try:
        raw = store.list_conversations_paged(user_hash, limit=limit, cursor=cursor, model=model)
    except ValueError as exc:
        raise ChatHistoryToolError(str(exc)) from exc

    conversations = []
    for item in raw["conversations"]:
        cid = item["conversationId"]
        entry: dict[str, Any] = {
            "conversationId": cid,
            "title": item["title"],
            "model": item["model"],
            "updatedAt": item["updatedAt"],
            "messageCount": item["messageCount"],
            "link": conversation_link(cid),
        }
        if current_conversation_id and cid == current_conversation_id:
            entry["isCurrent"] = True
        conversations.append(entry)
    return {
        "conversations": conversations,
        "nextCursor": raw["nextCursor"],
        "hasMore": raw["hasMore"],
    }


def run_chat_read(
    store: HistoryStore,
    user_hash: str,
    args: dict[str, Any],
) -> dict[str, Any]:
    conv_id = args.get("conversation_id")
    if not isinstance(conv_id, str) or not conv_id.strip():
        raise ChatHistoryToolError("conversation_id must be a non-empty string")
    conv_id = conv_id.strip()

    limit = _parse_int_arg(
        args, "limit", _DEFAULT_READ_LIMIT, min_value=1, max_value=_MAX_READ_LIMIT
    )
    before_index = _parse_optional_int(args, "before_index")
    after_index = _parse_optional_int(args, "after_index")
    if before_index is not None and after_index is not None:
        raise ChatHistoryToolError("Pass either before_index or after_index, not both")
    include_activity = bool(args.get("include_activity", False))
    message_id = args.get("message_id")
    if message_id is not None and not isinstance(message_id, str):
        raise ChatHistoryToolError("message_id must be a string")
    text_offset = _parse_int_arg(args, "text_offset", 0, min_value=0, max_value=10_000_000)
    max_chars = _parse_int_arg(
        args, "max_chars", _DEFAULT_READ_MAX_CHARS, min_value=1000, max_value=_MAX_READ_MAX_CHARS
    )

    try:
        conv_raw = store.get_conversation_tree(user_hash, conv_id)
    except KeyError as exc:
        raise ChatHistoryToolError(f"Conversation '{conv_id}' not found") from exc

    path = _resolve_active_nodes(conv_raw)
    total = len(path)

    # Single-message read mode (for cut-off text continuation or jumping to a search hit).
    if isinstance(message_id, str) and message_id.strip():
        target_id = message_id.strip()
        target_idx = None
        target_node = None
        for idx, node in enumerate(path):
            if node.get("id") == target_id:
                target_idx = idx
                target_node = node
                break
        if target_node is None:
            # Also search off-branch messages in case the search hit was on an alternate branch.
            for raw_msg in conv_raw.get("messages") or []:
                if raw_msg.get("id") == target_id:
                    target_node = {
                        "id": raw_msg["id"],
                        "role": raw_msg.get("role") or "user",
                        "content": raw_msg.get("content") or "",
                        "timestamp": raw_msg.get("timestamp") or 0,
                        "model": raw_msg.get("model"),
                    }
                    break
        if target_node is None:
            raise ChatHistoryToolError(f"Message '{target_id}' not found in conversation '{conv_id}'")
        full_text = _sanitize_read_text(target_node.get("content"))
        chunk = full_text[text_offset : text_offset + max_chars]
        next_offset = text_offset + len(chunk) if text_offset + len(chunk) < len(full_text) else None
        msg_obj: dict[str, Any] = {
            "index": target_idx,
            "messageId": target_node["id"],
            "role": target_node.get("role"),
            "timestamp": _format_iso_from_ms(target_node.get("timestamp")),
            "content": chunk,
            "totalChars": len(full_text),
            "textOffset": text_offset,
            "truncated": next_offset is not None,
        }
        if next_offset is not None:
            msg_obj["nextTextOffset"] = next_offset
        if target_node.get("model"):
            msg_obj["model"] = target_node["model"]
        if include_activity:
            act = _summarize_activity(target_node)
            if act:
                msg_obj["activity"] = act
        return {
            "conversationId": conv_id,
            "title": conv_raw.get("title") or conv_raw.get("name") or "New chat",
            "model": conv_raw.get("model"),
            "updatedAt": conv_raw.get("updated_at"),
            "link": conversation_link(conv_id, target_id),
            "totalMessages": total,
            "messages": [msg_obj],
        }

    # Paged conversation read mode.
    if total == 0:
        start_idx, end_idx = 0, 0
    elif before_index is not None:
        end_idx = max(0, min(total, before_index))
        start_idx = max(0, end_idx - limit)
    elif after_index is not None:
        start_idx = max(0, min(total, after_index + 1))
        end_idx = min(total, start_idx + limit)
    else:
        end_idx = total
        start_idx = max(0, total - limit)

    page_nodes = path[start_idx:end_idx]
    per_msg_cap = max(600, max_chars // max(1, min(len(page_nodes), 4)))
    remaining_chars = max_chars
    messages_out: list[dict[str, Any]] = []

    for offset_i, node in enumerate(page_nodes):
        idx = start_idx + offset_i
        full_text = _sanitize_read_text(node.get("content"))
        budget = min(per_msg_cap, remaining_chars) if remaining_chars > 0 else 0
        if len(full_text) <= budget:
            shown = full_text
            truncated = False
            next_text_offset = None
        else:
            shown = full_text[:budget]
            truncated = True
            next_text_offset = len(shown)
        remaining_chars = max(0, remaining_chars - len(shown))

        item: dict[str, Any] = {
            "index": idx,
            "messageId": node["id"],
            "role": node.get("role"),
            "timestamp": _format_iso_from_ms(node.get("timestamp")),
            "content": shown,
        }
        if node.get("model"):
            item["model"] = node["model"]
        if truncated:
            item["truncated"] = True
            item["totalChars"] = len(full_text)
            item["nextTextOffset"] = next_text_offset
        if include_activity:
            act = _summarize_activity(node)
            if act:
                item["activity"] = act
        else:
            art_names = [
                str(a.get("name"))
                for a in (node.get("artifacts") or [])
                if isinstance(a, dict) and a.get("name")
            ]
            if art_names:
                item["artifactNames"] = art_names
        messages_out.append(item)

    return {
        "conversationId": conv_id,
        "title": conv_raw.get("title") or conv_raw.get("name") or "New chat",
        "model": conv_raw.get("model"),
        "createdAt": conv_raw.get("created_at"),
        "updatedAt": conv_raw.get("updated_at"),
        "link": conversation_link(conv_id),
        "totalMessages": total,
        "hasMoreBefore": start_idx > 0,
        "hasMoreAfter": end_idx < total,
        "earlierIndex": start_idx if start_idx > 0 else None,
        "nextIndex": (end_idx - 1) if end_idx < total and end_idx > 0 else None,
        "messages": messages_out,
    }


def execute_chat_history_tool(
    store: HistoryStore,
    user_hash: str,
    tool_name: str,
    args: dict[str, Any],
    *,
    current_conversation_id: str | None = None,
) -> dict[str, Any]:
    """Dispatch one read-only chat history tool and return structured JSON result."""
    if not isinstance(args, dict):
        raise ChatHistoryToolError("Tool arguments must be a JSON object")
    if tool_name == CHAT_SEARCH_TOOL_NAME:
        return run_chat_search(
            store, user_hash, args, current_conversation_id=current_conversation_id
        )
    if tool_name == CHAT_LIST_TOOL_NAME:
        return run_chat_list(
            store, user_hash, args, current_conversation_id=current_conversation_id
        )
    if tool_name == CHAT_READ_TOOL_NAME:
        return run_chat_read(store, user_hash, args)
    raise ChatHistoryToolError(f"Unknown chat history tool: {tool_name}")


def format_chat_history_tool_result(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)
