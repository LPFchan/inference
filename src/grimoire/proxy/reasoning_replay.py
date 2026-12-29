"""Bounded in-memory cache restoring `reasoning_content` on tool-call continuations.

DeepSeek thinking mode requires each assistant `tool_calls` message in the current
user turn to replay its original `reasoning_content`. Upstream proxies such as
OpenCodex keep a small in-memory fallback cache (e.g. 64 entries / 256 KiB / 1 h)
and substitute a `" "` placeholder once an older tool round expires, mutating
mid-prompt tokens and forcing a cold prefill on every subsequent turn.

Grimoire sees both sides of the wire in the single manager process, so it can
remember `(user, model, tool_call_id) -> reasoning_content` with generous bounds
and restore placeholder or missing values verbatim before forwarding upstream.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable
import time
from typing import Any

DEFAULT_MAX_ENTRIES = 4096
DEFAULT_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_TTL_SECONDS = 24.0 * 60.0 * 60.0
DEFAULT_MAX_RESTORE_BYTES_PER_REQUEST = 4 * 1024 * 1024


class ReasoningReplayCache:
    """LRU + TTL store mapping `(user_hash, model_name, tool_call_id)` to raw reasoning."""

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        max_bytes: int = DEFAULT_MAX_BYTES,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._entries: OrderedDict[tuple[str, str, str], tuple[str, int, float]] = OrderedDict()
        self._total_bytes = 0

    def _evict_expired(self, now: float) -> None:
        cutoff = now - self._ttl_seconds
        expired = [k for k, (_, _, created) in self._entries.items() if created <= cutoff]
        for key in expired:
            _, size, _ = self._entries.pop(key)
            self._total_bytes -= size

    def remember(
        self,
        user_hash: str,
        model_name: str,
        tool_call_ids: Iterable[str],
        reasoning: str,
    ) -> None:
        """Record `reasoning` for each tool call id emitted in the same assistant turn."""
        if not reasoning or not reasoning.strip():
            return
        ids = [tc_id for tc_id in dict.fromkeys(tool_call_ids) if tc_id]
        if not ids:
            return
        size = len(reasoning.encode("utf-8"))
        if size > self._max_bytes:
            return
        now = self._clock()
        self._evict_expired(now)
        for tc_id in ids:
            key = (user_hash, model_name, tc_id)
            prev = self._entries.pop(key, None)
            if prev is not None:
                self._total_bytes -= prev[1]
            self._entries[key] = (reasoning, size, now)
            self._total_bytes += size
        while (
            len(self._entries) > self._max_entries or self._total_bytes > self._max_bytes
        ) and len(self._entries) > 1:
            _, (_, evicted_size, _) = self._entries.popitem(last=False)
            self._total_bytes -= evicted_size

    def lookup(self, user_hash: str, model_name: str, tool_call_id: str) -> str | None:
        """Return cached raw reasoning for a tool call id, or None if missing/expired."""
        key = (user_hash, model_name, tool_call_id)
        entry = self._entries.get(key)
        if entry is None:
            return None
        reasoning, size, created = entry
        if self._clock() - created >= self._ttl_seconds:
            del self._entries[key]
            self._total_bytes -= size
            return None
        self._entries.move_to_end(key)
        return reasoning

    def restore_messages(
        self,
        messages: Any,
        *,
        user_hash: str,
        model_name: str,
        max_restore_bytes: int = DEFAULT_MAX_RESTORE_BYTES_PER_REQUEST,
    ) -> int:
        """Restore placeholder or missing `reasoning_content` on assistant tool-call turns."""
        if not isinstance(messages, list):
            return 0
        restored = 0
        restored_bytes = 0
        seen_ids: set[str] = set()
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            tool_calls = msg.get("tool_calls")
            if not isinstance(tool_calls, list) or not tool_calls:
                continue
            existing = msg.get("reasoning_content")
            if isinstance(existing, str) and existing.strip():
                continue
            if existing is not None and not isinstance(existing, str):
                continue
            recalled: list[str] = []
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                tc_id = tc.get("id")
                if not isinstance(tc_id, str) or not tc_id or tc_id in seen_ids:
                    continue
                seen_ids.add(tc_id)
                text = self.lookup(user_hash, model_name, tc_id)
                if text:
                    recalled.append(text)
            if recalled:
                merged = "\n".join(dict.fromkeys(recalled))
                merged_bytes = len(merged.encode("utf-8"))
                if restored_bytes + merged_bytes > max_restore_bytes:
                    break
                msg["reasoning_content"] = merged
                restored_bytes += merged_bytes
                restored += 1
        return restored

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0


class ReasoningTurnRecorder:
    """Collects per-choice reasoning text and tool call ids from a single response."""

    def __init__(self, cache: ReasoningReplayCache, *, user_hash: str, model_name: str) -> None:
        self._cache = cache
        self._user_hash = user_hash
        self._model_name = model_name
        self._reasoning: dict[int, list[str]] = {}
        self._tool_id_parts: dict[tuple[int, int], list[str]] = {}
        self._committed = False

    def add_reasoning(self, choice_idx: int, text: str) -> None:
        if text:
            self._reasoning.setdefault(choice_idx, []).append(text)

    def add_tool_call_id(self, choice_idx: int, tool_idx: int, part: str) -> None:
        if part:
            self._tool_id_parts.setdefault((choice_idx, tool_idx), []).append(part)

    def commit(self) -> None:
        if self._committed:
            return
        self._committed = True
        for choice_idx, parts in self._reasoning.items():
            reasoning = "".join(parts)
            if not reasoning.strip():
                continue
            call_ids = [
                "".join(id_parts)
                for (c_idx, _), id_parts in self._tool_id_parts.items()
                if c_idx == choice_idx
            ]
            if call_ids:
                self._cache.remember(self._user_hash, self._model_name, call_ids, reasoning)


reasoning_replay_cache = ReasoningReplayCache()
