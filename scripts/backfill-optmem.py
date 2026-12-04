#!/usr/bin/env python3
"""Backfill OptMem persistent memories from Grimoire's SQLite conversation history.

Reads `history.sqlite3` chronologically per `user_hash`, extracts concise high-signal
durable memories from each conversation via Grimoire's OpenAI-compatible API, appends
them into OptMem's fixed-width `LOG.txt`, and builds the full power-of-two `TREE/*`
summary hierarchy using OptMem's compression prompt.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from grimoire.optmem import (  # noqa: E402
    OptMemError,
    OptMemStore,
    _truncate_utf8_bytes,
    build_nap_compression_prompt,
    clean_nap_summary,
)

KST = timezone(timedelta(hours=9))
_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.IGNORECASE | re.DOTALL)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)]|#\d+)\s*")
_DATE_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\s+")
_NORM_TOKEN_RE = re.compile(r"[a-z0-9가-힣]+")


def _note_tokens(text: str) -> set[str]:
    lowered = re.sub(r"^(?:the\s+)?user(?:'s)?\s+", "", text.strip().lower())
    return set(_NORM_TOKEN_RE.findall(lowered))


def _is_duplicate_note(candidate: str, seen_norm: set[str], seen_tokens: list[set[str]]) -> bool:
    norm = re.sub(r"\W+", " ", candidate.lower()).strip()
    if norm in seen_norm:
        return True
    toks = _note_tokens(candidate)
    if not toks:
        return True
    for prev in seen_tokens:
        if not prev:
            continue
        inter = len(toks & prev)
        union = len(toks | prev)
        if union > 0 and (inter / union) >= 0.72:
            return True
        smaller = min(len(toks), len(prev))
        if smaller >= 6 and (inter / smaller) >= 0.88:
            return True
    return False


def _get_auth_token() -> str:
    env_tok = os.environ.get("GRIMOIRE_API_KEY", "").strip()
    if env_tok:
        return env_tok
    try:
        out = subprocess.check_output(["auth", "token", "chat-v1"], text=True, timeout=10).strip()
        if out:
            return out
    except Exception:
        pass
    raise RuntimeError("No API token found; set GRIMOIRE_API_KEY or ensure `auth token chat-v1` works.")


def _extract_text(content_json: str | None) -> str:
    if not content_json:
        return ""
    try:
        val = json.loads(content_json)
    except ValueError:
        val = content_json
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts: list[str] = []
        for item in val:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                if item.get("type") in (None, "text", "input_text") and isinstance(item.get("text"), str):
                    if item["text"].strip():
                        parts.append(item["text"].strip())
                elif item.get("type") == "image_url":
                    parts.append("[image]")
        return "\n".join(parts)
    if isinstance(val, dict) and isinstance(val.get("text"), str):
        return val["text"]
    return ""


def _active_path(messages: list[dict[str, Any]], curr_node: str | None) -> list[dict[str, Any]]:
    if not messages:
        return []
    by_id = {m["id"]: m for m in messages if m.get("id")}
    if curr_node and curr_node in by_id:
        path: list[dict[str, Any]] = []
        visited: set[str] = set()
        cursor: str | None = curr_node
        while cursor and cursor in by_id and cursor not in visited:
            visited.add(cursor)
            node = by_id[cursor]
            path.append(node)
            cursor = node.get("parent_id")
        path.reverse()
        return path
    return messages


def _iso_to_kst_date(raw_ts: str | None) -> str:
    if not raw_ts:
        return datetime.now(KST).strftime("%Y-%m-%d")
    try:
        dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(KST).strftime("%Y-%m-%d")
    except ValueError:
        return datetime.now(KST).strftime("%Y-%m-%d")


def _format_transcript(title: str, path: list[dict[str, Any]], max_chars: int = 18000) -> str:
    lines: list[str] = []
    if title and title.strip() not in ("", "New chat", "New Chat"):
        lines.append(f"Title: {title.strip()}")
    for msg in path:
        role = msg.get("role")
        if role not in ("user", "assistant"):
            continue
        text = _extract_text(msg.get("content_json")).strip()
        if not text:
            continue
        # Clamp individual gigantic messages (e.g. pasted logs/files) keeping head+tail
        if len(text) > 3600:
            text = text[:2400] + "\n...[truncated]...\n" + text[-1000:]
        label = "User" if role == "user" else "Assistant"
        lines.append(f"{label}: {text}")
    joined = "\n\n".join(lines)
    if len(joined) > max_chars:
        head = int(max_chars * 0.65)
        tail = max_chars - head - 30
        joined = joined[:head] + "\n\n...[middle truncated]...\n\n" + joined[-tail:]
    return joined


def _build_extract_prompt(conv_date: str, transcript: str, recent_notes: list[str]) -> str:
    recent_block = ""
    if recent_notes:
        recent_block = (
            "\nRecent memories already recorded (do NOT repeat facts already captured here):\n"
            + "\n".join(f"- {n}" for n in recent_notes[-25:])
            + "\n"
        )
    return (
        "You are backfilling an OptMem permanent memory log from a past chat conversation.\n"
        f"Conversation date (KST): {conv_date}\n"
        "Extract 0 to 4 durable, high-signal memories worth keeping forever across future sessions.\n"
        "What IS worth remembering:\n"
        "- Facts, preferences, habits, personal context, or life events the user revealed (even indirectly)\n"
        "- Hardware, machines, projects, tools, services, or workflows the user owns/uses/built\n"
        "- Important decisions, insights, lessons learned, or ongoing interests/topics\n"
        "What is NOT worth remembering (output NONE):\n"
        "- Test messages, greetings, tool-check probes, one-off trivia lookups, or generic Q&A with no lasting personal/project relevance\n"
        "- Anything already captured in recent memories below\n\n"
        "Strict formatting rules:\n"
        "- Output ONLY the memory lines, one per line, in concise plain English (keep Korean proper nouns/names if relevant).\n"
        "- Each line MUST be <= 260 UTF-8 bytes, self-contained, factual, and invent nothing.\n"
        "- No bullets, no numbering, no dates, no quotes, no markdown, no explanations.\n"
        "- If nothing in this conversation is worth permanently remembering, output ONLY the single word: NONE\n"
        f"{recent_block}\n"
        "--- CONVERSATION ---\n"
        f"{transcript}\n"
        "--- END ---"
    )


def _parse_extracted_lines(raw: str | None, max_bytes: int = 280) -> list[str]:
    if not isinstance(raw, str):
        return []
    text = _THINK_RE.sub("", raw)
    text = _UNCLOSED_THINK_RE.sub("", text).strip()
    if not text:
        return []
    out: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.upper() in ("NONE", "NONE.", "NO MEMORIES", "N/A"):
            return []
        line = _BULLET_PREFIX_RE.sub("", line).strip()
        line = _DATE_PREFIX_RE.sub("", line).strip()
        line = line.strip('"\'`')
        line = re.sub(r"\s+", " ", line).strip()
        if not line or line.upper() == "NONE":
            continue
        if len(line) < 12:
            continue
        if len(line.encode("utf-8")) > max_bytes:
            line = _truncate_utf8_bytes(line, max_bytes)
        if line not in out:
            out.append(line)
        if len(out) >= 4:
            break
    return out


def _call_llm(
    client: httpx.Client,
    origin: str,
    api_key: str,
    model: str,
    prompt: str,
    *,
    fast_no_think: bool = False,
    max_tokens: int = 1024,
) -> str | None:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    if fast_no_think and "step" in model.lower():
        payload["messages"].append({"role": "assistant", "content": ""})
        payload["add_generation_prompt"] = False
        payload["continue_final_message"] = True
        payload["max_tokens"] = max_tokens

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    for attempt in range(3):
        try:
            resp = client.post(
                f"{origin.rstrip('/')}/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=120.0,
            )
            if resp.status_code != 200:
                print(f"  [warn] HTTP {resp.status_code} on attempt {attempt + 1}: {resp.text[:200]}", file=sys.stderr)
                time.sleep(2.0 * (attempt + 1))
                continue
            body = resp.json()
            choice = (body.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = msg.get("content")
            reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            if (
                (not isinstance(content, str) or not content.strip())
                and payload.get("continue_final_message")
                and isinstance(reasoning, str)
                and reasoning.strip()
            ):
                content = reasoning
            if isinstance(content, str) and content.strip():
                return content
            return None
        except httpx.HTTPError as exc:
            print(f"  [warn] HTTP error on attempt {attempt + 1}: {exc}", file=sys.stderr)
            time.sleep(2.0 * (attempt + 1))
    return None


def _load_conversations(history_db: str, only_user_hash: str | None = None) -> dict[str, list[dict[str, Any]]]:
    conn = sqlite3.connect(f"file:{history_db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        where = "WHERE user_hash = ?" if only_user_hash else ""
        params = (only_user_hash,) if only_user_hash else ()
        convs = conn.execute(
            f"""
            SELECT id, user_hash, title, model, created_at, updated_at, curr_node_id
            FROM conversations
            {where}
            ORDER BY created_at ASC, id ASC
            """,
            params,
        ).fetchall()
        grouped: dict[str, list[dict[str, Any]]] = {}
        for c in convs:
            msgs = conn.execute(
                """
                SELECT id, role, content_json, parent_id, type, timestamp_ms, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY COALESCE(timestamp_ms, 0) ASC, created_at ASC
                """,
                (c["id"],),
            ).fetchall()
            path = _active_path([dict(m) for m in msgs], c["curr_node_id"])
            transcript = _format_transcript(c["title"] or "", path)
            if not transcript.strip() or ("User:" not in transcript and "Assistant:" not in transcript):
                continue
            grouped.setdefault(c["user_hash"], []).append({
                "id": c["id"],
                "user_hash": c["user_hash"],
                "title": c["title"] or "",
                "created_at": c["created_at"],
                "date": _iso_to_kst_date(c["created_at"]),
                "transcript": transcript,
            })
        return grouped
    finally:
        conn.close()


def _run_nap_all(
    client: httpx.Client,
    store: OptMemStore,
    user_hash: str,
    origin: str,
    api_key: str,
    model: str,
) -> int:
    cfg = store.get_config(user_hash)
    entry_chars = cfg["ENTRY_CHARS"]
    total_done = 0
    while True:
        todo = store.pending_blocks(user_hash, limit=1)
        if not todo:
            break
        lo, hi = todo[0]
        body = store.get_nap_inputs(user_hash, lo, hi)
        summary: str | None = None
        retry_reason: str | None = None
        for attempt in range(2):
            prompt = build_nap_compression_prompt(
                lo, hi, body, entry_chars=entry_chars, retry_reason=retry_reason
            )
            raw = _call_llm(
                client,
                origin,
                api_key,
                model,
                prompt,
                fast_no_think=True,
                max_tokens=192,
            )
            cleaned = clean_nap_summary(raw)
            if not cleaned:
                retry_reason = "Output was empty."
                continue
            if len(cleaned.encode("utf-8")) <= entry_chars:
                summary = cleaned
                break
            if attempt == 0:
                retry_reason = f"Line was {len(cleaned.encode('utf-8'))} bytes, limit {entry_chars}. Compress further."
            else:
                summary = _truncate_utf8_bytes(cleaned, entry_chars)
        if not summary:
            raise RuntimeError(f"Failed to compress block #{lo}-{hi - 1} for {user_hash[:12]}")
        store.tree_put(user_hash, lo, hi, summary)
        total_done += 1
        print(f"  [nap] #{lo}-{hi - 1} ({len(summary.encode('utf-8'))}B): {summary}")
    return total_done


def main() -> int:
    parser = argparse.ArgumentParser(description="Backfill OptMem from Grimoire history.sqlite3")
    parser.add_argument("--history-db", default=str(REPO_ROOT / "state" / "history.sqlite3"))
    parser.add_argument("--optmem-dir", default=str(REPO_ROOT / "state" / "optmem"))
    parser.add_argument("--origin", default="http://localhost:9001")
    parser.add_argument("--model", default="Step-5-Preview")
    parser.add_argument("--user-hash", default=None, help="Only backfill one user_hash")
    parser.add_argument("--checkpoint", default="/tmp/optmem_backfill_checkpoint.json")
    parser.add_argument("--dry-run", action="store_true", help="Extract and print without writing OptMem store")
    parser.add_argument("--nap-only", action="store_true", help="Skip extraction; only build missing TREE summaries")
    parser.add_argument("--limit", type=int, default=0, help="Limit conversations per user (0 = all)")
    args = parser.parse_args()

    api_key = _get_auth_token()
    store = OptMemStore(args.optmem_dir)

    checkpoint: dict[str, Any] = {}
    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists():
        try:
            checkpoint = json.loads(ckpt_path.read_text(encoding="utf-8"))
        except Exception:
            checkpoint = {}

    def _save_ckpt() -> None:
        tmp = ckpt_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(ckpt_path)

    with httpx.Client() as client:
        if args.nap_only:
            hashes = [args.user_hash] if args.user_hash else store.list_user_hashes()
            for uh in hashes:
                print(f"=== Nap only for {uh[:12]} (pending={store.pending_count(uh)}) ===")
                done = _run_nap_all(client, store, uh, args.origin, api_key, args.model)
                print(f"Compressed {done} blocks; remaining={store.pending_count(uh)}")
            return 0

        grouped = _load_conversations(args.history_db, only_user_hash=args.user_hash)
        print(f"Loaded {sum(len(v) for v in grouped.values())} non-empty conversations across {len(grouped)} user(s).")
        any_failed = False

        for uh, convs in grouped.items():
            if args.limit > 0:
                convs = convs[: args.limit]
            user_ckpt: dict[str, list[str]] = checkpoint.setdefault(uh, {})
            recent_notes: deque[str] = deque(maxlen=30)
            extracted_items: list[tuple[str, str]] = []
            seen_norm: set[str] = set()
            seen_tokens: list[set[str]] = []
            deduped_count = 0
            failed_count = 0
            last_date = "0000-00-00"

            print(f"\n=== User {uh[:12]} ({len(convs)} conversations) ===")
            for idx, conv in enumerate(convs, 1):
                cid = conv["id"]
                conv_date = max(conv["date"], last_date)
                if cid in user_ckpt:
                    notes = user_ckpt[cid]
                else:
                    prompt = _build_extract_prompt(conv_date, conv["transcript"], list(recent_notes))
                    raw = _call_llm(
                        client,
                        args.origin,
                        api_key,
                        args.model,
                        prompt,
                        fast_no_think=True,
                        max_tokens=512,
                    )
                    if raw is None:
                        failed_count += 1
                        print(
                            f"  [{idx}/{len(convs)}] {conv_date} {conv['title'][:45]!r} -> [ERROR] extraction failed; leaving uncheckpointed for retry",
                            file=sys.stderr,
                            flush=True,
                        )
                        continue
                    notes = _parse_extracted_lines(raw)
                    user_ckpt[cid] = notes
                    _save_ckpt()
                    print(
                        f"  [{idx}/{len(convs)}] {conv_date} {conv['title'][:45]!r} -> {len(notes)} note(s)",
                        flush=True,
                    )
                    for n in notes:
                        print(f"      + {n}", flush=True)

                for n in notes:
                    if _is_duplicate_note(n, seen_norm, seen_tokens):
                        deduped_count += 1
                        continue
                    seen_norm.add(re.sub(r"\W+", " ", n.lower()).strip())
                    seen_tokens.append(_note_tokens(n))
                    extracted_items.append((conv_date, n))
                    recent_notes.append(n)
                    last_date = conv_date

            print(
                f"User {uh[:12]}: extracted {len(extracted_items)} unique memories "
                f"(deduped {deduped_count}, failed {failed_count}) from {len(convs)} conversations."
            )
            if failed_count > 0:
                any_failed = True
                print(
                    f"  [defer import] {failed_count} conversation(s) failed extraction for {uh[:12]}; "
                    "re-run to retry failed conversations from checkpoint before importing.",
                    file=sys.stderr,
                )
                continue
            if args.dry_run or not extracted_items:
                continue

            existing = store.log_len(uh)
            if existing > 0:
                print(
                    f"  [skip import] Store for {uh[:12]} already has {existing} memories; "
                    "delete its directory first if you want a clean re-import."
                )
            else:
                res = store.import_entries(uh, extracted_items)
                print(
                    f"  [import] Wrote #{res['firstId']}..#{res['lastId']} "
                    f"({res['imported']} memories, {res['pendingCompressions']} compressions pending)"
                )

            if store.pending_count(uh) > 0:
                print(f"  [nap] Building binary summary tree ({store.pending_count(uh)} blocks)...")
                done = _run_nap_all(client, store, uh, args.origin, api_key, args.model)
                print(f"  [nap] Done: compressed {done} blocks, remaining={store.pending_count(uh)}")

        return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
