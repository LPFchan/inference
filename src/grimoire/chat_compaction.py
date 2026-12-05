"""Automatic conversation context compaction for server-side web chat turns.

Mirrors `Chat/src/lib/compaction.ts` (and `crates/chat-runtime/src/compaction.rs`) so
token-budget heuristics, atomic tool-call group splitting, summarization prompts, and
KV-cache-friendly system-prompt injection stay identical across desktop and web.
"""

from __future__ import annotations

import json
import math
from typing import Any

AUTO_COMPACT_TRIGGER_RATIO = 0.8
AUTO_COMPACT_KEEP_TAIL_RATIO = 0.25
AUTO_COMPACT_KEEP_TAIL_MAX_TOKENS = 24_000
AUTO_COMPACT_MIN_CONTEXT_LENGTH = 2_048
AUTO_COMPACT_MAX_SUMMARY_TOKENS = 2_048
IMAGE_TOKEN_ESTIMATE = 1_200
MESSAGE_OVERHEAD_TOKENS = 6

_MAX_TRANSCRIPT_ITEM_BYTES = 8_000
_FALLBACK_TRANSCRIPT_MAX_TOKENS = 12_000
_MAX_TRANSCRIPT_TOKENS_CAP = 60_000

COMPACTION_SYSTEM_PROMPT = "\n".join([
    "You are compacting an earlier portion of a conversation so the assistant can continue seamlessly within a smaller context window.",
    "Write a concise, factual handoff summary covering:",
    "1. The user's goal, constraints, and stated preferences.",
    "2. Decisions made, completed work, and key findings.",
    "3. Exact technical details still relevant: file paths, symbols, commands, URLs, IDs, data values, and any `attachment://img_N` image handles.",
    "4. Unresolved issues or next steps.",
    "",
    "Rules:",
    "- Be dense and concrete; omit pleasantries, repetition, and dead ends unless a failed attempt matters.",
    "- Preserve exact identifiers, code snippets, paths, and handles verbatim.",
    "- Match the user's primary language when natural.",
    "- Output only the summary itself with no preamble or meta-commentary.",
])

FALLBACK_TRUNCATION_SUMMARY = (
    "Earlier conversation turns were omitted automatically to stay within the model context window."
)


def estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    raw_bytes = len(text.encode("utf-8"))
    if raw_bytes == 0:
        return 0
    return math.ceil((raw_bytes * 10) / 32)


def estimate_completion_message_tokens(msg: dict[str, Any]) -> int:
    tokens = MESSAGE_OVERHEAD_TOKENS
    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        tokens += estimate_text_tokens(reasoning)
    content = msg.get("content")
    if isinstance(content, str):
        tokens += estimate_text_tokens(content)
    elif isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                tokens += estimate_text_tokens(part["text"])
            elif part.get("type") == "image_url":
                tokens += IMAGE_TOKEN_ESTIMATE
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            tokens += (
                MESSAGE_OVERHEAD_TOKENS
                + estimate_text_tokens(str(fn.get("name") or ""))
                + estimate_text_tokens(str(fn.get("arguments") or ""))
            )
    return tokens


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(estimate_completion_message_tokens(m) for m in messages)


def estimate_tools_tokens(tools: list[dict[str, Any]]) -> int:
    return sum(estimate_text_tokens(json.dumps(t, separators=(",", ":"))) for t in tools)


def compaction_trigger_tokens(context_length: int | None) -> int | None:
    if (
        context_length is None
        or isinstance(context_length, bool)
        or context_length < AUTO_COMPACT_MIN_CONTEXT_LENGTH
    ):
        return None
    return int(math.floor(context_length * AUTO_COMPACT_TRIGGER_RATIO))


def compaction_keep_tail_budget(context_length: int) -> int:
    return min(
        int(math.floor(context_length * AUTO_COMPACT_KEEP_TAIL_RATIO)),
        AUTO_COMPACT_KEEP_TAIL_MAX_TOKENS,
    )


def compaction_summary_max_tokens(context_length: int | None) -> int:
    if context_length is not None and context_length >= AUTO_COMPACT_MIN_CONTEXT_LENGTH:
        return max(512, min(context_length // 8, AUTO_COMPACT_MAX_SUMMARY_TOKENS))
    return AUTO_COMPACT_MAX_SUMMARY_TOKENS


def extract_usage_total_tokens(usage: Any) -> int | None:
    if not isinstance(usage, dict):
        return None
    prompt = usage.get("prompt_tokens")
    if not isinstance(prompt, (int, float)) or isinstance(prompt, bool):
        prompt = usage.get("input_tokens")
    if not isinstance(prompt, (int, float)) or isinstance(prompt, bool):
        prompt = None

    completion = usage.get("completion_tokens")
    if not isinstance(completion, (int, float)) or isinstance(completion, bool):
        completion = usage.get("output_tokens")
    if not isinstance(completion, (int, float)) or isinstance(completion, bool):
        completion = None

    if prompt is not None and completion is not None:
        return int(prompt + completion)
    total = usage.get("total_tokens")
    if isinstance(total, (int, float)) and not isinstance(total, bool):
        return int(total)
    if prompt is not None:
        return int(prompt)
    return None


def is_context_overflow_error(status: int | None, message: str) -> bool:
    if status is not None and status not in (400, 413, 422):
        return False
    lower = message.lower()
    if any(
        needle in lower
        for needle in (
            "exceed_context_size",
            "exceeds the available context",
            "context_length_exceeded",
            "maximum context length",
            "prompt is too long",
            "input is too long",
            "too many tokens",
            "n_ctx",
        )
    ):
        return True
    mentions_context = any(
        needle in lower
        for needle in ("context length", "context window", "context size", "token limit")
    )
    mentions_overflow = any(
        needle in lower
        for needle in ("exceed", "overflow", "too long", "too large", "maximum")
    )
    return mentions_context and mentions_overflow


def find_latest_compaction(path: list[dict[str, Any]]) -> tuple[int, dict[str, Any]] | None:
    for idx in range(len(path) - 1, -1, -1):
        comp = path[idx].get("compaction")
        if not isinstance(comp, dict):
            continue
        summary = comp.get("summary")
        up_to = comp.get("upToMessageId")
        if not isinstance(summary, str) or not summary.strip():
            continue
        if not isinstance(up_to, str) or not up_to.strip():
            continue
        for cand_idx, cand in enumerate(path):
            if cand.get("id") == up_to:
                return cand_idx, comp
    return None


def format_compacted_system_prompt(base_system_prompt: str, compaction: dict[str, Any]) -> str:
    summary = str(compaction.get("summary") or "").strip()
    if not summary:
        return base_system_prompt
    count = int(compaction.get("compactedMessageCount") or 0)
    noun = "message" if count == 1 else "messages"
    if count > 0:
        header = (
            f"## Compacted Conversation Context\n\n"
            f"The earlier {count} {noun} of this conversation were automatically compacted to fit "
            f"the context window. Treat the summary below as authoritative prior context and "
            f"continue seamlessly without mentioning compaction unless asked."
        )
    else:
        header = (
            "## Compacted Conversation Context\n\n"
            "Earlier context from this conversation was automatically compacted to fit the "
            "context window. Treat the summary below as authoritative prior context and "
            "continue seamlessly without mentioning compaction unless asked."
        )
    if not base_system_prompt.strip():
        return f"{header}\n\n{summary}"
    return f"{base_system_prompt}\n\n{header}\n\n{summary}"


def select_pre_turn_compaction_split(
    *,
    path: list[dict[str, Any]],
    active_start_idx: int,
    active_node_tokens: list[int],
    prior_compaction: dict[str, Any] | None,
    context_length: int | None,
    force: bool,
    base_system_tokens: int,
    tools_tokens: int,
) -> dict[str, Any] | None:
    if active_start_idx >= len(path):
        return None
    active_count = len(path) - active_start_idx
    if active_count < 2 or len(active_node_tokens) != active_count:
        return None

    active_total = sum(active_node_tokens)
    prior_summary_tokens = (
        estimate_text_tokens(str(prior_compaction.get("summary") or "")) + 48
        if prior_compaction
        else 0
    )
    total_estimated = base_system_tokens + prior_summary_tokens + tools_tokens + active_total

    if not force:
        trigger = compaction_trigger_tokens(context_length)
        if trigger is None or total_estimated < trigger:
            return None

    if context_length is not None and context_length >= AUTO_COMPACT_MIN_CONTEXT_LENGTH:
        keep_budget = compaction_keep_tail_budget(context_length)
    else:
        keep_budget = min(active_total // 4, AUTO_COMPACT_KEEP_TAIL_MAX_TOKENS)

    rel_kept_start = active_count - 1
    kept_tokens = active_node_tokens[rel_kept_start]
    while rel_kept_start > 1:
        candidate = rel_kept_start - 1
        next_tokens = kept_tokens + active_node_tokens[candidate]
        if next_tokens > keep_budget:
            break
        kept_tokens = next_tokens
        rel_kept_start = candidate

    if (
        path[active_start_idx + rel_kept_start].get("role") != "user"
        and rel_kept_start + 1 < active_count
        and path[active_start_idx + rel_kept_start + 1].get("role") == "user"
    ):
        rel_kept_start += 1

    kept_start_idx = active_start_idx + rel_kept_start
    if kept_start_idx <= active_start_idx or kept_start_idx >= len(path):
        return None
    cutoff_idx = kept_start_idx - 1
    newly_compacted = kept_start_idx - active_start_idx
    prior_count = int((prior_compaction or {}).get("compactedMessageCount") or 0)
    return {
        "cutoffIdx": cutoff_idx,
        "keptStartIdx": kept_start_idx,
        "upToMessageId": path[cutoff_idx]["id"],
        "compactedMessageCount": prior_count + newly_compacted,
    }


def _is_tool_visual_followup(msg: dict[str, Any]) -> bool:
    if str(msg.get("role") or "").lower() != "user":
        return False
    content = msg.get("content")
    if not isinstance(content, list):
        return False
    return any(
        isinstance(p, dict)
        and p.get("type") == "text"
        and isinstance(p.get("text"), str)
        and p["text"].startswith("Visual output from tool `")
        for p in content
    )


def group_completion_messages(messages: list[dict[str, Any]]) -> list[tuple[int, int]]:
    groups: list[tuple[int, int]] = []
    i = 1
    while i < len(messages):
        start = i
        has_tool_calls = (
            str(messages[i].get("role") or "").lower() == "assistant"
            and isinstance(messages[i].get("tool_calls"), list)
            and len(messages[i]["tool_calls"]) > 0
        )
        i += 1
        if has_tool_calls:
            while i < len(messages) and str(messages[i].get("role") or "").lower() == "tool":
                i += 1
            if i < len(messages) and _is_tool_visual_followup(messages[i]):
                i += 1
        groups.append((start, i))
    return groups


def select_mid_turn_compaction_split(
    *,
    messages: list[dict[str, Any]],
    context_length: int | None,
    force: bool,
    tools_tokens: int,
    observed_total_tokens: int | None = None,
) -> int | None:
    if len(messages) < 3:
        return None
    groups = group_completion_messages(messages)
    if len(groups) < 2:
        return None

    estimated_total = estimate_messages_tokens(messages) + tools_tokens
    effective_total = (
        max(observed_total_tokens, estimated_total)
        if observed_total_tokens is not None
        else estimated_total
    )

    if not force:
        trigger = compaction_trigger_tokens(context_length)
        if trigger is None or effective_total < trigger:
            return None

    group_tokens = [estimate_messages_tokens(messages[s:e]) for s, e in groups]
    total_group_tokens = sum(group_tokens)
    if context_length is not None and context_length >= AUTO_COMPACT_MIN_CONTEXT_LENGTH:
        keep_budget = compaction_keep_tail_budget(context_length)
    else:
        keep_budget = min(total_group_tokens // 4, AUTO_COMPACT_KEEP_TAIL_MAX_TOKENS)

    kept_group_start = len(groups) - 1
    kept_tokens = group_tokens[kept_group_start]
    while kept_group_start > 1:
        candidate = kept_group_start - 1
        next_tokens = kept_tokens + group_tokens[candidate]
        if next_tokens > keep_budget:
            break
        kept_tokens = next_tokens
        kept_group_start = candidate

    kept_msg_idx = groups[kept_group_start][0]
    if kept_msg_idx <= 1 or kept_msg_idx >= len(messages):
        return None
    return kept_msg_idx


def _slice_prefix_utf8_bytes(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _slice_suffix_utf8_bytes(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[-max_bytes:].decode("utf-8", errors="ignore")


def _truncate_end_utf8(text: str, max_bytes: int) -> str:
    if len(text.encode("utf-8")) <= max_bytes:
        return text
    suffix = "\n...[truncated]"
    keep = max(0, max_bytes - len(suffix.encode("utf-8")))
    return _slice_prefix_utf8_bytes(text, keep) + suffix


def _truncate_middle_utf8(text: str, max_bytes: int) -> str:
    if len(text.encode("utf-8")) <= max_bytes:
        return text
    marker = "\n\n...[middle omitted to fit compaction prompt]...\n\n"
    avail = max(0, max_bytes - len(marker.encode("utf-8")))
    head_bytes = avail // 2
    tail_bytes = avail - head_bytes
    return (
        _slice_prefix_utf8_bytes(text, head_bytes)
        + marker
        + _slice_suffix_utf8_bytes(text, tail_bytes)
    )


def _format_message_for_transcript(msg: dict[str, Any]) -> str:
    role = str(msg.get("role") or "")
    lower = role.lower()
    role_label = {
        "user": "User",
        "assistant": "Assistant",
        "tool": "Tool Result",
        "system": "System",
    }.get(lower, role)

    parts: list[str] = []
    content = msg.get("content")
    if isinstance(content, str):
        trimmed = content.strip()
        if trimmed:
            parts.append(_truncate_end_utf8(trimmed, _MAX_TRANSCRIPT_ITEM_BYTES))
    elif isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text" and isinstance(item.get("text"), str):
                trimmed = item["text"].strip()
                if trimmed:
                    parts.append(_truncate_end_utf8(trimmed, _MAX_TRANSCRIPT_ITEM_BYTES))
            elif item.get("type") == "image_url":
                parts.append("[image omitted]")

    for tc in msg.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        args = _truncate_end_utf8(str(fn.get("arguments") or "").strip(), 1_000)
        parts.append(f"[Tool call: {fn.get('name', '')}({args})]")

    if not parts:
        return ""
    return f"{role_label}:\n" + "\n".join(parts)


def build_compaction_request_body(
    *,
    model: str,
    prior_summary: str | None,
    older_messages: list[dict[str, Any]],
    context_length: int | None,
) -> dict[str, Any]:
    summary_max_tokens = compaction_summary_max_tokens(context_length)
    system_and_framing = (
        estimate_text_tokens(COMPACTION_SYSTEM_PROMPT) + MESSAGE_OVERHEAD_TOKENS * 2 + 32
    )
    if context_length is not None and context_length >= AUTO_COMPACT_MIN_CONTEXT_LENGTH:
        max_transcript_tokens = max(
            512,
            min(
                int(math.floor(max(0, context_length - summary_max_tokens - system_and_framing) * 0.85)),
                _MAX_TRANSCRIPT_TOKENS_CAP,
            ),
        )
    else:
        max_transcript_tokens = _FALLBACK_TRANSCRIPT_MAX_TOKENS
    max_transcript_bytes = max(1_024, (max_transcript_tokens * 32) // 10)

    sections: list[str] = []
    if isinstance(prior_summary, str) and prior_summary.strip():
        sections.append(f"### Previous Summary\n{prior_summary.strip()}")

    transcript_lines = []
    for msg in older_messages:
        formatted = _format_message_for_transcript(msg)
        if formatted:
            transcript_lines.append(formatted)
    if transcript_lines:
        sections.append("### Conversation Segment To Compact\n" + "\n\n".join(transcript_lines))

    bounded = _truncate_middle_utf8("\n\n".join(sections), max_transcript_bytes)
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": COMPACTION_SYSTEM_PROMPT},
            {"role": "user", "content": bounded},
        ],
        "stream": True,
        "max_tokens": summary_max_tokens,
    }
