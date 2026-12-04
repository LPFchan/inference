"""OptMem persistent memory store, built-in chat tools, and background tree compression.

Binary-compatible with VictorTaelin/OptMem (`LOG.txt` 320-byte fixed-width records,
`TREE/<s>` 288-byte fixed-width power-of-two summary records, and `config` knobs),
scoped per Common Auth `user_hash` under `GRIMOIRE_OPTMEM_DIR`.
"""

from __future__ import annotations

import asyncio
import datetime
import fcntl
import logging
import os
import re
import time
from collections import deque
from threading import RLock
from typing import Any, Iterator

try:
    import regex as _regex_mod
except ImportError:
    _regex_mod = None

import httpx

from grimoire.chat_template import apply_chat_template_kwargs
from grimoire.model_manager import ActiveModel, LoadRefused
from grimoire.proxy.client import get_proxy_client
from grimoire.registry import BACKEND_LLAMA, BACKEND_VLLM_REMOTE

logger = logging.getLogger(__name__)

DEFAULT_OPTMEM_DIR = os.environ.get("GRIMOIRE_OPTMEM_DIR", "/var/lib/grimoire/optmem")
FALLBACK_OPTMEM_DIR = os.path.expanduser("~/.local/share/grimoire/optmem")

KNOBS: dict[str, tuple[int, str]] = {
    "WAKE_LINES": (96, "the memory context: how many lines wake prints"),
    "ENTRY_CHARS": (280, "the longest one memory may be, in bytes"),
    "PART_CHARS": (20000, "output paging: largest part, in bytes"),
    "PART_LINES": (500, "output paging: largest part, in lines"),
}

RAW_MAX = 16  # blocks up to this many memories compress from the raw log
LOG_REC = 320
TREE_REC = 288
MAX_ENTRY_CHARS = min(TREE_REC - 8, LOG_REC - 40)  # 280

MEMORY_NOTE_TOOL_NAME = "memory_note"
MEMORY_RECALL_TOOL_NAME = "memory_recall"
MEMORY_ZOOM_TOOL_NAME = "memory_zoom"
MEMORY_FORGET_TOOL_NAME = "memory_forget"

MEMORY_TOOL_NAMES = frozenset({
    MEMORY_NOTE_TOOL_NAME,
    MEMORY_RECALL_TOOL_NAME,
    MEMORY_ZOOM_TOOL_NAME,
    MEMORY_FORGET_TOOL_NAME,
})

_USER_HASH_RE = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BLOCK_ID_RE = re.compile(r"^#?(\d+)-(\d+)$")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.IGNORECASE | re.DOTALL)
_LEADING_BLOCK_RE = re.compile(r"^#?\d+-\d+\s*[:\-–—]?\s*")
_WRAP_PAIRS = (
    ('"', '"'),
    ("'", "'"),
    ("`", "`"),
    ("\u201c", "\u201d"),
    ("\u2018", "\u2019"),
)

_NAP_TIMEOUT_S = float(os.environ.get("GRIMOIRE_OPTMEM_NAP_TIMEOUT_S", "45"))
_NAP_LOOP_INTERVAL_S = int(os.environ.get("GRIMOIRE_OPTMEM_NAP_INTERVAL_S", "300"))
_NAP_LOOP_INITIAL_DELAY_S = int(os.environ.get("GRIMOIRE_OPTMEM_NAP_INITIAL_DELAY_S", "45"))
_NAP_MAX_BLOCKS_PER_PASS = int(os.environ.get("GRIMOIRE_OPTMEM_NAP_MAX_BLOCKS", "64"))
_NAP_STEP_PAUSE_S = 0.15
_MAX_RECALL_PATTERN_CHARS = 512
_RECALL_TIMEOUT_S = 1.0
_RECALL_PER_LINE_TIMEOUT_S = 0.05


class OptMemError(ValueError):
    """User- or validation-level OptMem error (safe to surface verbatim)."""


def is_memory_tool(name: str) -> bool:
    return name in MEMORY_TOOL_NAMES


OPTMEM_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": MEMORY_NOTE_TOOL_NAME,
            "description": (
                "Record one permanent memory in OptMem (one line, at most 280 UTF-8 bytes). "
                "Call this whenever you learn something new or something worth keeping happens: "
                "facts or preferences the user teaches you, projects, decisions, insights, or "
                "events of lasting effect. Do not record redundant memories or ephemeral small talk."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": (
                            "A single concise line (no newlines, max 280 UTF-8 bytes) capturing "
                            "the durable fact, preference, decision, or event."
                        ),
                    },
                },
                "required": ["text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": MEMORY_RECALL_TOOL_NAME,
            "description": (
                "Search every OptMem memory ever recorded, word for word, using a "
                "case-insensitive regular expression. Returns the newest matching entries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Case-insensitive regex pattern to search in the full memory log.",
                    },
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": MEMORY_ZOOM_TOOL_NAME,
            "description": (
                "Open a compressed OptMem binary-tree summary node (e.g. '16-31' from '#16-31 ...' "
                "in your memory snapshot) into its two halves, navigating down to raw memories."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "block_id": {
                        "type": "string",
                        "description": "Aligned power-of-two block id shown in memory, like '0-15' or '16-31'.",
                    },
                },
                "required": ["block_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": MEMORY_FORGET_TOOL_NAME,
            "description": (
                "Drop a bad or inaccurate OptMem summary node (and summaries built above it) so "
                "it is rebuilt cleanly from the underlying raw log. Raw memories are never deleted."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "block_id": {
                        "type": "string",
                        "description": "Aligned power-of-two block id to drop and rebuild, like '16-31'.",
                    },
                },
                "required": ["block_id"],
                "additionalProperties": False,
            },
        },
    },
]


def format_optmem_system_section(memory_snapshot: str, entry_chars: int = 280) -> str:
    """Format the OptMem system-prompt block injected into chat runs."""
    body = memory_snapshot.strip() if isinstance(memory_snapshot, str) and memory_snapshot.strip() else "(No memories recorded yet.)"
    return (
        "## Memory (OptMem)\n\n"
        "Your persistent memory across conversations is OptMem. It outlives every session, "
        "compaction, and model change.\n\n"
        "### Registering memories\n"
        f"Call `memory_note` with one short line (max {entry_chars} UTF-8 bytes) whenever you learn "
        "something new or something worth keeping happens: a fact or preference the user teaches you, "
        "anything you learn about their life, projects, decisions, or events of lasting effect. "
        "Do not register redundant memories or ephemeral small talk. Tree compression runs automatically "
        "in the background.\n\n"
        "### Searching or navigating older memories\n"
        "- Call `memory_recall` with a regex pattern to search every memory ever recorded, word for word.\n"
        "- Older memories below are compressed into a binary tree (`#a-b` summarizes memories `#a` through `#b`). "
        "Call `memory_zoom` with `a-b` to open any node into its two halves, down to raw memories.\n"
        "- If a summary is inaccurate, call `memory_forget` with `a-b` to rebuild it from the underlying memories.\n\n"
        "### Current memory snapshot\n"
        f"{body}"
    )


# ---------------------------------------------------------------- blocks


def _cover(total: int, alpha: float) -> list[tuple[int, int]]:
    """Tile [0, total) with aligned power-of-two blocks; keep a block whole iff
    its size is at most `alpha` times its age."""
    root = 1
    while root < total:
        root *= 2
    out: list[tuple[int, int]] = []
    stack = [(0, root)]
    while stack:
        lo, hi = stack.pop()
        if lo >= total:
            continue
        size = hi - lo
        if size > 1 and (hi > total or size > alpha * (total - lo)):
            mid = (lo + hi) // 2
            stack.append((mid, hi))
            stack.append((lo, mid))
        else:
            out.append((lo, hi))
    out.sort()
    return out


def cover(total: int, budget: int) -> list[tuple[int, int]]:
    """Blocks `wake` prints: at most `budget` of them, finest near `total`."""
    if total <= 0 or budget <= 0:
        return []
    if total <= budget:
        return [(i, i + 1) for i in range(total)]
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if len(_cover(total, mid)) > budget:
            lo = mid
        else:
            hi = mid
    out = _cover(total, hi)
    while len(out) < budget:
        idx = max((i for i, b in enumerate(out) if b[1] - b[0] > 1), default=None)
        if idx is None:
            break
        lo_, hi_ = out[idx]
        mid = (lo_ + hi_) // 2
        out[idx : idx + 1] = [(lo_, mid), (mid, hi_)]
    return out


# ---------------------------------------------------------------- helpers


def plural(n: int, word: str) -> str:
    if n == 1:
        return f"1 {word}"
    if word.endswith("y"):
        word = word[:-1] + "ie"
    elif word.endswith(("s", "h", "x")):
        word += "e"
    return f"{n} {word}s"


def parse_block_id(raw: str) -> tuple[int, int]:
    """Parse `<lo>-<hi>` (inclusive) into half-open `[lo, hi)` aligned power-of-two range."""
    if not isinstance(raw, str):
        raise OptMemError("block_id must be a string like '16-31'.")
    m = _BLOCK_ID_RE.fullmatch(raw.strip())
    if not m:
        raise OptMemError(f"'{raw}' is not a block id. Copy it from memory, like '16-31'.")
    lo, hi = int(m.group(1)), int(m.group(2)) + 1
    n = hi - lo
    if n < 2 or (n & (n - 1)) or (lo % n):
        raise OptMemError(f"'{raw}' is not a valid OptMem block. Copy an id like '16-31'.")
    return lo, hi


def _validate_knob(k: str, raw_val: Any) -> int:
    s = str(raw_val).strip()
    if not s.isdigit() or int(s) < 1:
        raise OptMemError(f"{k} must be a positive whole number, not '{raw_val}'.")
    val = int(s)
    if k == "ENTRY_CHARS" and val > MAX_ENTRY_CHARS:
        raise OptMemError(
            f"ENTRY_CHARS is at most {MAX_ENTRY_CHARS}: a memory must fit fixed-width records."
        )
    return val


def _validate_text(text: str, entry_chars: int) -> str:
    if not isinstance(text, str):
        raise OptMemError("Memory text must be a string.")
    cleaned = text.strip()
    if not cleaned:
        raise OptMemError("Empty. A memory is one line of text.")
    if "\n" in cleaned or "\r" in cleaned:
        raise OptMemError(
            f"{cleaned.count(chr(10)) + 1} lines. A memory is one line: merge them, or note them separately."
        )
    byte_len = len(cleaned.encode("utf-8"))
    if byte_len > entry_chars:
        raise OptMemError(
            f"Too long: {byte_len} bytes, limit {entry_chars}. Multibyte characters cost 2-3 bytes. Compress it further."
        )
    return cleaned


def _validate_date(date_str: str | None) -> str:
    if not date_str:
        return datetime.date.today().isoformat()
    s = date_str.strip()
    if not _DATE_RE.fullmatch(s):
        raise OptMemError(f"Expected date 'YYYY-MM-DD', got '{date_str}'.")
    try:
        datetime.datetime.strptime(s, "%Y-%m-%d")
    except ValueError as exc:
        raise OptMemError(f"'{date_str}' is not a real date.") from exc
    return s


def _pad_record(text: str, rec: int) -> bytes:
    b = text.encode("utf-8")
    if len(b) > rec - 1:
        raise OptMemError(f"Too long: {len(b)} bytes. The record holds {rec - 1}.")
    return b + b" " * (rec - 1 - len(b)) + b"\n"


def _parse_log_line(line: str) -> tuple[int, str, str]:
    head, _, rest = line.partition(" ")
    date, _, text = rest.partition(" ")
    return int(head[1:]), date, text


def _decode_log_records(buf: bytes) -> list[tuple[int, str, str]]:
    out: list[tuple[int, str, str]] = []
    n = len(buf) // LOG_REC
    for i in range(n):
        raw = buf[i * LOG_REC : (i + 1) * LOG_REC].decode("utf-8", errors="replace").rstrip()
        if raw:
            out.append(_parse_log_line(raw))
    return out


def _truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    """Truncate text cleanly to fit within `max_bytes` UTF-8 bytes."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    if max_bytes <= 3:
        return encoded[:max_bytes].decode("utf-8", errors="ignore")
    budget = max_bytes - 1  # leave room for ellipsis if needed
    # Walk backwards until we find a valid UTF-8 boundary
    cut = encoded[:budget].decode("utf-8", errors="ignore").rstrip()
    # Prefer cutting on a space if it keeps most of the line
    last_space = cut.rfind(" ")
    if last_space >= int(len(cut) * 0.7):
        cut = cut[:last_space].rstrip(" ,;:-")
    candidate = f"{cut}…"
    while len(candidate.encode("utf-8")) > max_bytes and cut:
        cut = cut[:-1]
        candidate = f"{cut}…"
    return candidate


# ---------------------------------------------------------------- store


class OptMemStore:
    """Multi-user OptMem store backed by OptMem's exact fixed-width files."""

    def __init__(self, root_dir: str | None = None):
        self.root_dir = root_dir or DEFAULT_OPTMEM_DIR
        self._meta_lock = RLock()
        self._user_locks: dict[str, RLock] = {}
        try:
            os.makedirs(self.root_dir, exist_ok=True)
        except PermissionError:
            self.root_dir = FALLBACK_OPTMEM_DIR
            os.makedirs(self.root_dir, exist_ok=True)

    def _user_lock(self, user_hash: str) -> RLock:
        with self._meta_lock:
            lock = self._user_locks.get(user_hash)
            if lock is None:
                lock = RLock()
                self._user_locks[user_hash] = lock
            return lock

    def user_dir(self, user_hash: str, *, create: bool = True) -> str:
        if not isinstance(user_hash, str) or not _USER_HASH_RE.fullmatch(user_hash):
            raise OptMemError("Invalid user identity hash.")
        d = os.path.join(self.root_dir, user_hash)
        if create:
            os.makedirs(os.path.join(d, "TREE"), exist_ok=True)
            lp = os.path.join(d, "LOG.txt")
            if not os.path.exists(lp):
                open(lp, "a", encoding="utf-8").close()
        return d

    def list_user_hashes(self) -> list[str]:
        if not os.path.isdir(self.root_dir):
            return []
        out: list[str] = []
        for entry in sorted(os.listdir(self.root_dir)):
            if _USER_HASH_RE.fullmatch(entry) and os.path.isdir(os.path.join(self.root_dir, entry)):
                out.append(entry)
        return out

    @staticmethod
    def _log_path(d: str) -> str:
        return os.path.join(d, "LOG.txt")

    @staticmethod
    def _tree_path(d: str, size: int) -> str:
        return os.path.join(d, "TREE", str(size))

    @staticmethod
    def _count(path: str, rec: int) -> int:
        try:
            return os.path.getsize(path) // rec
        except FileNotFoundError:
            return 0

    @staticmethod
    def _repair(path: str, rec: int) -> None:
        try:
            n = os.path.getsize(path)
        except FileNotFoundError:
            return
        if n % rec:
            with open(path, "r+b") as f:
                f.truncate(n - (n % rec))

    @staticmethod
    def _flock(d: str):
        lock_file = open(os.path.join(d, ".lock"), "a", encoding="utf-8")
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        return lock_file

    def get_config_overrides(self, user_hash: str) -> dict[str, int]:
        d = self.user_dir(user_hash, create=False)
        p = os.path.join(d, "config")
        if not os.path.exists(p):
            return {}
        out: dict[str, int] = {}
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip().upper()
                if k in KNOBS:
                    out[k] = _validate_knob(k, v)
        return out

    def get_config(self, user_hash: str) -> dict[str, int]:
        over = self.get_config_overrides(user_hash)
        return {k: over.get(k, default) for k, (default, _) in KNOBS.items()}

    def set_config(self, user_hash: str, updates: dict[str, int | None]) -> dict[str, int]:
        d = self.user_dir(user_hash, create=True)
        with self._user_lock(user_hash):
            lock = self._flock(d)
            try:
                over = self.get_config_overrides(user_hash)
                for raw_k, raw_v in updates.items():
                    k = str(raw_k).strip().upper()
                    if k not in KNOBS:
                        raise OptMemError(f"Unknown config key '{raw_k}'. Valid: {', '.join(KNOBS)}.")
                    if raw_v is None or str(raw_v).strip() == "":
                        over.pop(k, None)
                    else:
                        over[k] = _validate_knob(k, raw_v)
                lines = [
                    "# OptMem sizes for this memory. A commented line means: follow the",
                    "# tool's default.",
                    "",
                ]
                for k, (default, what) in KNOBS.items():
                    prefix = "" if k in over else "# "
                    lines.append(f"{prefix}{k:<12} = {over.get(k, default):<6d} # {what}")
                with open(os.path.join(d, "config"), "w", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
                return {k: over.get(k, default) for k, (default, _) in KNOBS.items()}
            finally:
                lock.close()

    def log_len(self, user_hash: str) -> int:
        d = self.user_dir(user_hash, create=False)
        return self._count(self._log_path(d), LOG_REC)

    def _log_slice_dir(self, d: str, lo: int, hi: int) -> list[tuple[int, str, str]]:
        if hi <= lo:
            return []
        with open(self._log_path(d), "rb") as f:
            f.seek(lo * LOG_REC)
            return _decode_log_records(f.read((hi - lo) * LOG_REC))

    def _log_get_dir(self, d: str, idx: int) -> tuple[int, str, str]:
        return self._log_slice_dir(d, idx, idx + 1)[0]

    def _log_scan_dir(self, d: str) -> Iterator[tuple[int, str, str]]:
        path = self._log_path(d)
        if not os.path.exists(path):
            return
        with open(path, "rb") as f:
            while True:
                buf = f.read(LOG_REC * 4096)
                if not buf:
                    return
                for item in _decode_log_records(buf):
                    yield item

    def _tree_get_dir(self, d: str, lo: int, hi: int) -> str | None:
        size = hi - lo
        try:
            with open(self._tree_path(d, size), "rb") as f:
                f.seek((lo // size) * TREE_REC)
                rec = f.read(TREE_REC)
        except FileNotFoundError:
            return None
        if not rec:
            return None
        try:
            return rec.decode("utf-8").rstrip() or None
        except UnicodeDecodeError:
            return None

    def pending_blocks(self, user_hash: str, *, total: int | None = None, limit: int | None = None) -> list[tuple[int, int]]:
        d = self.user_dir(user_hash, create=False)
        t = self._count(self._log_path(d), LOG_REC) if total is None else total
        todo: list[tuple[int, int]] = []
        size = 2
        while size <= t:
            have = self._count(self._tree_path(d, size), TREE_REC)
            for k in range(have, t // size):
                todo.append((k * size, (k + 1) * size))
                if limit and len(todo) >= limit:
                    return todo
            size *= 2
        return todo

    def pending_count(self, user_hash: str, *, total: int | None = None) -> int:
        d = self.user_dir(user_hash, create=False)
        t = self._count(self._log_path(d), LOG_REC) if total is None else total
        n = 0
        size = 2
        while size <= t:
            n += max(0, t // size - self._count(self._tree_path(d, size), TREE_REC))
            size *= 2
        return n

    def get_nap_inputs(self, user_hash: str, lo: int, hi: int) -> str:
        """Render the exact OptMem inputs for compressing block `[lo, hi)`."""
        d = self.user_dir(user_hash, create=False)
        if hi - lo <= RAW_MAX:
            return "\n".join(f"  #{i} {date} {text}" for i, date, text in self._log_slice_dir(d, lo, hi))
        mid = (lo + hi) // 2
        halves: list[str] = []
        for a, b in ((lo, mid), (mid, hi)):
            s = self._tree_get_dir(d, a, b)
            if s is None:
                raise OptMemError(f"Summary #{a}-{b - 1} is missing; compress child blocks first.")
            halves.append(f"  #{a}-{b - 1} {s}")
        return "\n".join(halves)

    def note(self, user_hash: str, text: str, date_str: str | None = None) -> dict[str, Any]:
        """Append one memory line to LOG.txt."""
        d = self.user_dir(user_hash, create=True)
        cfg = self.get_config(user_hash)
        cleaned = _validate_text(text, cfg["ENTRY_CHARS"])
        date_iso = _validate_date(date_str)
        with self._user_lock(user_hash):
            lock = self._flock(d)
            try:
                lp = self._log_path(d)
                self._repair(lp, LOG_REC)
                idx = self._count(lp, LOG_REC)
                with open(lp, "ab") as f:
                    f.write(_pad_record(f"#{idx} {date_iso} {cleaned}", LOG_REC))
                    f.flush()
                    os.fsync(f.fileno())
                pending = self.pending_count(user_hash, total=idx + 1)
                return {
                    "id": idx,
                    "date": date_iso,
                    "text": cleaned,
                    "totalMemories": idx + 1,
                    "pendingCompressions": pending,
                }
            finally:
                lock.close()

    def import_entries(self, user_hash: str, items: list[tuple[str, str]]) -> dict[str, Any]:
        """Bulk-append dated memories [(YYYY-MM-DD, text)] with monotonic dates."""
        if not items:
            raise OptMemError("No memories to import.")
        d = self.user_dir(user_hash, create=True)
        cfg = self.get_config(user_hash)
        entry_chars = cfg["ENTRY_CHARS"]
        with self._user_lock(user_hash):
            lock = self._flock(d)
            try:
                lp = self._log_path(d)
                self._repair(lp, LOG_REC)
                base = self._count(lp, LOG_REC)
                last_date = self._log_get_dir(d, base - 1)[1] if base > 0 else "0000-00-00"
                validated: list[tuple[str, str]] = []
                for idx, (raw_date, raw_text) in enumerate(items, 1):
                    date_iso = _validate_date(raw_date)
                    if date_iso < last_date:
                        raise OptMemError(
                            f"Item {idx}: date {date_iso} precedes the previous memory ({last_date})."
                        )
                    cleaned = _validate_text(raw_text, entry_chars)
                    validated.append((date_iso, cleaned))
                    last_date = date_iso
                with open(lp, "ab") as f:
                    for offset, (date_iso, cleaned) in enumerate(validated):
                        f.write(_pad_record(f"#{base + offset} {date_iso} {cleaned}", LOG_REC))
                    f.flush()
                    os.fsync(f.fileno())
                total = base + len(validated)
                return {
                    "imported": len(validated),
                    "firstId": base,
                    "lastId": total - 1,
                    "totalMemories": total,
                    "pendingCompressions": self.pending_count(user_hash, total=total),
                }
            finally:
                lock.close()

    def tree_put(self, user_hash: str, lo: int, hi: int, text: str) -> bool:
        """Append one block summary to TREE/<s> if it is the next expected block."""
        d = self.user_dir(user_hash, create=True)
        cfg = self.get_config(user_hash)
        cleaned = _validate_text(text, cfg["ENTRY_CHARS"])
        size = hi - lo
        with self._user_lock(user_hash):
            lock = self._flock(d)
            try:
                p = self._tree_path(d, size)
                self._repair(p, TREE_REC)
                if self._count(p, TREE_REC) != lo // size:
                    return False
                with open(p, "ab") as f:
                    f.write(_pad_record(cleaned, TREE_REC))
                    f.flush()
                    os.fsync(f.fileno())
                return True
            finally:
                lock.close()

    def forget(self, user_hash: str, block_id: str) -> dict[str, Any]:
        """Drop block summary and all ancestor summaries above it; log is untouched."""
        lo, hi = parse_block_id(block_id)
        d = self.user_dir(user_hash, create=False)
        if not os.path.isdir(d):
            raise OptMemError(f"No summary at {lo}-{hi - 1}.")
        gone: list[tuple[int, int]] = []
        size = hi - lo
        with self._user_lock(user_hash):
            lock = self._flock(d)
            try:
                total = self._count(self._log_path(d), LOG_REC)
                while size <= total:
                    p = self._tree_path(d, size)
                    k = lo // size
                    n = self._count(p, TREE_REC)
                    if n > k:
                        gone.extend((i * size, (i + 1) * size) for i in range(k, n))
                        with open(p, "r+b") as f:
                            f.truncate(k * TREE_REC)
                    size *= 2
            finally:
                lock.close()
        if not gone:
            raise OptMemError(f"No summary at {lo}-{hi - 1}.")
        return {
            "forgottenCount": len(gone),
            "blocks": [f"{a}-{b - 1}" for a, b in gone],
            "pendingCompressions": self.pending_count(user_hash),
        }

    def recall(self, user_hash: str, pattern: str, *, timeout_s: float = _RECALL_TIMEOUT_S) -> dict[str, Any]:
        """Search every memory in LOG.txt with a bounded-time case-insensitive regex."""
        if not isinstance(pattern, str) or not pattern.strip():
            raise OptMemError("Provide a regex pattern to search.")
        if len(pattern) > _MAX_RECALL_PATTERN_CHARS:
            raise OptMemError(
                f"Regex too long ({len(pattern)} chars, limit {_MAX_RECALL_PATTERN_CHARS})."
            )
        if _regex_mod is not None:
            try:
                pat = _regex_mod.compile(pattern, _regex_mod.I)
            except _regex_mod.error as exc:
                raise OptMemError(f"Bad regex: {exc}") from exc
        else:
            try:
                pat = re.compile(pattern, re.I)
            except re.error as exc:
                raise OptMemError(f"Bad regex: {exc}") from exc
        d = self.user_dir(user_hash, create=False)
        if not os.path.isdir(d):
            return {"matches": [], "totalHits": 0, "truncated": False, "text": "No match."}
        cfg = self.get_config(user_hash)
        part_chars = cfg["PART_CHARS"]
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        hits = 0
        out: deque[str] = deque()
        size = 0
        for entry in self._log_scan_dir(d):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise OptMemError("Search timed out; simplify or narrow the regex.")
            line = f"#{entry[0]} {entry[1]} {entry[2]}"
            if _regex_mod is not None:
                try:
                    matched = pat.search(line, timeout=min(_RECALL_PER_LINE_TIMEOUT_S, remaining))
                except TimeoutError as exc:
                    raise OptMemError("Search timed out; simplify or narrow the regex.") from exc
            else:
                matched = pat.search(line)
            if not matched:
                continue
            hits += 1
            out.append(line)
            size += len(line.encode("utf-8")) + 1
            while size > part_chars and out:
                size -= len(out.popleft().encode("utf-8")) + 1
        matches = list(out)
        if not hits:
            return {"matches": [], "totalHits": 0, "truncated": False, "text": "No match."}
        truncated = len(matches) < hits
        footer = (
            f"Newest {len(matches)} of {plural(hits, 'match')}. Narrow the regex."
            if truncated
            else f"{plural(hits, 'match')}."
        )
        return {
            "matches": matches,
            "totalHits": hits,
            "truncated": truncated,
            "text": "\n".join(matches) + "\n" + footer,
        }

    def zoom(self, user_hash: str, block_id: str) -> dict[str, Any]:
        """Open one tree node into its two halves (or raw memories if size == 2)."""
        lo, hi = parse_block_id(block_id)
        d = self.user_dir(user_hash, create=False)
        total = self._count(self._log_path(d), LOG_REC) if os.path.isdir(d) else 0
        if lo >= total:
            raise OptMemError(f"#{lo}-{hi - 1} is beyond memory ({plural(total, 'memory')}).")
        mid = (lo + hi) // 2
        lines: list[str] = []
        for a, b in ((lo, mid), (mid, hi)):
            if a >= total:
                continue
            if b - a == 1:
                lines.append("#%d %s %s" % self._log_get_dir(d, a))
            else:
                s = self._tree_get_dir(d, a, b)
                lines.append(f"#{a}-{b - 1} {s or '(not compressed yet)'}")
        return {"blockId": f"{lo}-{hi - 1}", "lines": lines, "text": "\n".join(lines)}

    def wake(self, user_hash: str, *, budget: int | None = None) -> dict[str, Any]:
        """Render the OptMem wake view. If any covered block is not yet compressed,
        gracefully falls back to available child summaries / raw entries while
        flagging `missingBlocks` so background nap catches up."""
        d = self.user_dir(user_hash, create=False)
        if not os.path.isdir(d):
            return {
                "totalMemories": 0,
                "pendingCompressions": 0,
                "lines": [],
                "missingBlocks": [],
                "text": "",
            }
        cfg = self.get_config(user_hash)
        wake_budget = budget if isinstance(budget, int) and budget > 0 else cfg["WAKE_LINES"]
        total = self._count(self._log_path(d), LOG_REC)
        if total <= 0:
            return {
                "totalMemories": 0,
                "pendingCompressions": 0,
                "lines": [],
                "missingBlocks": [],
                "text": "",
            }

        lines: list[str] = []
        missing: list[str] = []

        def _emit_block(lo: int, hi: int, max_fallback_lines: int) -> None:
            if hi - lo == 1:
                lines.append("#%d %s %s" % self._log_get_dir(d, lo))
                return
            s = self._tree_get_dir(d, lo, hi)
            if s is not None:
                lines.append(f"#{lo}-{hi - 1} {s}")
                return
            missing.append(f"{lo}-{hi - 1}")
            # Expand gracefully without overflowing prompt budget
            if max_fallback_lines <= 1:
                lines.append(f"#{lo}-{hi - 1} (summary pending compression)")
                return
            mid = (lo + hi) // 2
            left_budget = max(1, max_fallback_lines // 2)
            right_budget = max(1, max_fallback_lines - left_budget)
            _emit_block(lo, mid, left_budget)
            if mid < total:
                _emit_block(mid, hi, right_budget)

        blocks = cover(total, wake_budget)
        # Keep fallback expansion strictly bounded so uncompressed bursts stay small
        extra_budget = max(4, min(32, wake_budget))
        for lo, hi in blocks:
            before = len(lines)
            _emit_block(lo, hi, max(1, min(8, extra_budget)))
            added = len(lines) - before
            if added > 1:
                extra_budget = max(1, extra_budget - (added - 1))

        return {
            "totalMemories": total,
            "pendingCompressions": self.pending_count(user_hash, total=total),
            "lines": lines,
            "missingBlocks": missing,
            "text": "\n".join(lines),
        }

    def recent_entries(self, user_hash: str, limit: int = 20) -> list[dict[str, Any]]:
        d = self.user_dir(user_hash, create=False)
        if not os.path.isdir(d):
            return []
        total = self._count(self._log_path(d), LOG_REC)
        if total <= 0:
            return []
        lo = max(0, total - max(1, min(limit, 200)))
        entries = self._log_slice_dir(d, lo, total)
        return [{"id": i, "date": date, "text": text} for i, date, text in reversed(entries)]

    def stats(self, user_hash: str, *, include_wake: bool = True, recent_limit: int = 20) -> dict[str, Any]:
        d = self.user_dir(user_hash, create=False)
        cfg = self.get_config(user_hash)
        total = self._count(self._log_path(d), LOG_REC) if os.path.isdir(d) else 0
        tree_levels: dict[str, int] = {}
        size = 2
        while size <= max(total, 2) and os.path.isdir(d):
            c = self._count(self._tree_path(d, size), TREE_REC)
            if c > 0:
                tree_levels[str(size)] = c
            if size > total:
                break
            size *= 2
        out: dict[str, Any] = {
            "totalMemories": total,
            "pendingCompressions": self.pending_count(user_hash, total=total) if total else 0,
            "treeLevels": tree_levels,
            "config": cfg,
            "recentEntries": self.recent_entries(user_hash, limit=recent_limit),
        }
        if include_wake:
            w = self.wake(user_hash)
            out["wakeLines"] = w["lines"]
            out["wakeText"] = w["text"]
            out["missingBlocks"] = w["missingBlocks"]
        return out


# ---------------------------------------------------------------- built-in tools


def execute_memory_tool(
    store: OptMemStore,
    user_hash: str,
    fn_name: str,
    args: dict[str, Any],
    *,
    local_date: str | None = None,
    schedule_nap_cb=None,
) -> str:
    """Execute one OptMem built-in tool call synchronously and return tool output."""
    if fn_name == MEMORY_NOTE_TOOL_NAME:
        raw_text = args.get("text")
        if not isinstance(raw_text, str):
            raise OptMemError("Missing required string argument 'text'.")
        res = store.note(user_hash, raw_text, date_str=local_date)
        if res["pendingCompressions"] > 0 and callable(schedule_nap_cb):
            schedule_nap_cb(user_hash)
        return f"Saved as #{res['id']}."

    if fn_name == MEMORY_RECALL_TOOL_NAME:
        pattern = args.get("pattern")
        if not isinstance(pattern, str):
            raise OptMemError("Missing required string argument 'pattern'.")
        res = store.recall(user_hash, pattern)
        return res["text"]

    if fn_name == MEMORY_ZOOM_TOOL_NAME:
        block_id = args.get("block_id")
        if not isinstance(block_id, str):
            raise OptMemError("Missing required string argument 'block_id'.")
        res = store.zoom(user_hash, block_id)
        return res["text"]

    if fn_name == MEMORY_FORGET_TOOL_NAME:
        block_id = args.get("block_id")
        if not isinstance(block_id, str):
            raise OptMemError("Missing required string argument 'block_id'.")
        res = store.forget(user_hash, block_id)
        if res["pendingCompressions"] > 0 and callable(schedule_nap_cb):
            schedule_nap_cb(user_hash)
        first_block = res["blocks"][0]
        return f"Forgot {plural(res['forgottenCount'], 'summary')}, from {first_block} up. Background rebuild scheduled."

    raise OptMemError(f"Unknown memory tool '{fn_name}'.")


# ---------------------------------------------------------------- auto-nap LLM


def build_nap_compression_prompt(
    lo: int,
    hi: int,
    body: str,
    entry_chars: int = 280,
    retry_reason: str | None = None,
) -> str:
    prompt = (
        f"Compress memories #{lo}-{hi - 1} into one line of at most {entry_chars} UTF-8 bytes.\n"
        "Keep what has lasting effect, drop what does not. Invent nothing.\n"
        "Output ONLY that single plain-text line: no quotes, no markdown, no '#lo-hi' prefix, no extra commentary.\n\n"
        f"{body}"
    )
    if retry_reason:
        prompt += f"\n\nPrevious attempt failed validation: {retry_reason}"
    return prompt


def clean_nap_summary(raw: str | None) -> str | None:
    """Normalize raw LLM output into a single clean summary line."""
    if not isinstance(raw, str):
        return None
    text = _THINK_BLOCK_RE.sub("", raw)
    text = _UNCLOSED_THINK_RE.sub("", text)
    lines = [part.strip() for part in text.splitlines() if part.strip()]
    if not lines:
        return None
    line = lines[0]
    for _ in range(4):
        prev = line
        line = _LEADING_BLOCK_RE.sub("", line).strip()
        for left, right in _WRAP_PAIRS:
            if len(line) >= len(left) + len(right) and line.startswith(left) and line.endswith(right):
                line = line[len(left) : len(line) - len(right)].strip()
        if line == prev:
            break
    line = re.sub(r"\s+", " ", line).strip()
    return line or None


def _get_manager():
    from grimoire.entrypoint import manager
    return manager


def _get_registry():
    from grimoire.registry import registry
    return registry


def _is_completion_model(model_name: str, reg) -> bool:
    cfg = reg.get(model_name)
    if not isinstance(cfg, dict):
        return False
    caps = cfg.get("capabilities") or []
    return "completion" in caps


def _is_hosted_remote_cfg(cfg: dict[str, Any]) -> bool:
    url = str(cfg.get("remote-url") or "").lower()
    if not url:
        return False
    if url.startswith(("http://127.0.0.1", "http://localhost", "http://maya-", "http://spark")):
        return False
    return ".tail.lost.plus" not in url and url.startswith("https://")


def _select_nap_model(preferred_model: str | None = None) -> str | None:
    """Select an already-runnable completion model for OptMem compression.

    Prefers self-hosted / local active models over hosted paid APIs, and never
    cold-loads or evicts a local GPU.
    """
    reg = _get_registry()
    mgr = _get_manager()

    active_models = [name for name in mgr.list_active() if _is_completion_model(name, reg)]
    self_hosted_active: list[str] = []
    other_active: list[str] = []
    for name in active_models:
        cfg = reg.get(name) or {}
        if _is_hosted_remote_cfg(cfg):
            other_active.append(name)
        else:
            self_hosted_active.append(name)

    if preferred_model:
        resolved = reg.resolve(preferred_model)
        if resolved and resolved in self_hosted_active:
            return resolved

    if self_hosted_active:
        return self_hosted_active[0]

    if preferred_model:
        resolved = reg.resolve(preferred_model)
        if resolved and resolved in other_active:
            return resolved

    if other_active:
        return other_active[0]

    return None


def _active_backend_url(active, path: str) -> str:
    builder = getattr(active, "backend_url", None)
    if builder is not None:
        return builder(path)
    return f"http://127.0.0.1:{active.port}/{path.lstrip('/')}"


def _build_nap_payload(
    backend_model_id: str,
    prompt_text: str,
    cfg: dict[str, Any],
    family_defaults: dict[str, Any] | None,
    is_hosted: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": backend_model_id,
        "messages": [{"role": "user", "content": prompt_text}],
        "stream": False,
        "temperature": 0.2,
    }
    backend_type = cfg.get("backend", BACKEND_LLAMA)
    family = cfg.get("family")
    efforts = list((family_defaults or {}).get("vllm-reasoning-efforts") or [])

    if backend_type == BACKEND_LLAMA:
        payload["max_tokens"] = 160
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload = apply_chat_template_kwargs(payload, cfg, family_defaults)
    elif family == "step" and not is_hosted:
        # Close Step's auto-opened <think> via empty assistant prefill so
        # compression runs quickly in ~1s without burning tokens on CoT.
        payload["messages"].append({"role": "assistant", "content": ""})
        payload["add_generation_prompt"] = False
        payload["continue_final_message"] = True
        payload["max_tokens"] = 160
    elif "none" in efforts or family == "inkling":
        payload["reasoning_effort"] = "none"
        payload["max_tokens"] = 256
    elif "low" in efforts:
        payload["reasoning_effort"] = "low"
        payload["max_tokens"] = 512
    else:
        payload["max_tokens"] = 256
        if not is_hosted:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload = apply_chat_template_kwargs(payload, cfg, family_defaults)
    return payload


async def _resolve_nap_backend(model_name: str, user_hash: str):
    reg = _get_registry()
    mgr = _get_manager()
    cfg = reg.get(model_name) or {}

    active = mgr.get_active(model_name)
    if active is not None:
        return active, cfg

    backend_type = cfg.get("backend", BACKEND_LLAMA)
    fallback = cfg.get("fallback")

    def _make_fallback():
        fb_cfg = {k: v for k, v in cfg.items() if k != "fallback"}
        fb_cfg.update(fallback)
        return ActiveModel(model_name, fb_cfg, port=None, gpu=None), fb_cfg

    if backend_type != BACKEND_VLLM_REMOTE:
        if fallback:
            return _make_fallback()
        return None, cfg

    try:
        replica = mgr.pick_replica(model_name, caller_key=user_hash)
        active = await mgr.start_replica(model_name, replica, evict=False)
        return active, cfg
    except (httpx.HTTPError, TimeoutError, LoadRefused, RuntimeError) as exc:
        if fallback:
            return _make_fallback()
        logger.warning("OptMem nap backend '%s' unavailable: %s", model_name, exc)
        return None, cfg


async def _call_nap_completion(model_name: str, prompt_text: str, user_hash: str) -> str | None:
    active, effective_cfg = await _resolve_nap_backend(model_name, user_hash)
    if active is None:
        return None

    reg = _get_registry()
    family_defaults = reg.get_family_defaults(effective_cfg.get("family"))
    try:
        get_id = getattr(active, "get_backend_model_id", None)
        backend_model_id = await get_id() if callable(get_id) else (active.backend_model_id or model_name)
        remote_headers_fn = getattr(active, "remote_headers", None)
        headers = remote_headers_fn(None, user_hash) if callable(remote_headers_fn) else {}
    except Exception as exc:
        logger.warning("OptMem nap request prep failed for '%s': %s", model_name, exc)
        return None

    payload = _build_nap_payload(
        backend_model_id,
        prompt_text,
        effective_cfg,
        family_defaults,
        bool(getattr(active, "hosted_remote", False)),
    )
    url = _active_backend_url(active, "v1/chat/completions")

    try:
        response = await get_proxy_client().post(
            url,
            headers=headers,
            json=payload,
            timeout=_NAP_TIMEOUT_S,
        )
    except httpx.HTTPError as exc:
        logger.warning("OptMem nap completion failed for '%s': %s", model_name, exc)
        return None

    if response.status_code != 200:
        logger.warning("OptMem nap completion for '%s' returned HTTP %s", model_name, response.status_code)
        return None

    try:
        body = response.json()
        choices = body.get("choices") or []
        choice = choices[0] if choices and isinstance(choices[0], dict) else None
        message = choice.get("message") if isinstance(choice, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
    except (ValueError, AttributeError, IndexError, TypeError) as exc:
        logger.warning("Malformed OptMem nap response from '%s': %s", model_name, exc)
        return None

    finish_reason = choice.get("finish_reason") if isinstance(choice, dict) else None
    reasoning = (
        message.get("reasoning_content") or message.get("reasoning")
        if isinstance(message, dict)
        else None
    )
    if (
        (not isinstance(content, str) or not content.strip())
        and payload.get("continue_final_message")
        and finish_reason != "length"
        and isinstance(reasoning, str)
        and reasoning.strip()
    ):
        content = reasoning

    return content if isinstance(content, str) and content.strip() else None


class OptMemNapCoordinator:
    """Serialized per-user background auto-nap coordinator."""

    def __init__(self, store: OptMemStore):
        self.store = store
        self._locks: dict[str, asyncio.Lock] = {}
        self._tasks: dict[str, asyncio.Task] = {}

    def _lock_for(self, user_hash: str) -> asyncio.Lock:
        lock = self._locks.get(user_hash)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[user_hash] = lock
        return lock

    def schedule_nap(self, user_hash: str, *, preferred_model: str | None = None) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        existing = self._tasks.get(user_hash)
        if existing is not None and not existing.done():
            return

        async def _runner() -> None:
            try:
                await self.run_nap_for_user(user_hash, preferred_model=preferred_model)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("OptMem background nap failed for %s: %s", user_hash[:12], exc)
            finally:
                cur = self._tasks.get(user_hash)
                if cur is asyncio.current_task():
                    self._tasks.pop(user_hash, None)

        self._tasks[user_hash] = loop.create_task(_runner())

    async def run_nap_for_user(
        self,
        user_hash: str,
        *,
        preferred_model: str | None = None,
        max_blocks: int | None = None,
    ) -> dict[str, int]:
        limit = _NAP_MAX_BLOCKS_PER_PASS if max_blocks is None else max_blocks
        stats = {"compressed": 0, "failed": 0, "remaining": 0}
        async with self._lock_for(user_hash):
            model_name = _select_nap_model(preferred_model=preferred_model)
            if not model_name:
                stats["remaining"] = self.store.pending_count(user_hash)
                return stats

            cfg = self.store.get_config(user_hash)
            entry_chars = cfg["ENTRY_CHARS"]

            for _ in range(max(0, limit)):
                todo = self.store.pending_blocks(user_hash, limit=1)
                if not todo:
                    break
                lo, hi = todo[0]
                try:
                    body = self.store.get_nap_inputs(user_hash, lo, hi)
                except OptMemError as exc:
                    logger.warning("OptMem nap skipped #%d-%d: %s", lo, hi - 1, exc)
                    stats["failed"] += 1
                    break

                summary: str | None = None
                retry_reason: str | None = None
                for attempt in range(2):
                    prompt = build_nap_compression_prompt(
                        lo, hi, body, entry_chars=entry_chars, retry_reason=retry_reason
                    )
                    raw = await _call_nap_completion(model_name, prompt, user_hash)
                    cleaned = clean_nap_summary(raw)
                    if not cleaned:
                        retry_reason = "Output was empty."
                        continue
                    byte_len = len(cleaned.encode("utf-8"))
                    if byte_len <= entry_chars:
                        summary = cleaned
                        break
                    if attempt == 0:
                        retry_reason = (
                            f"Line was {byte_len} UTF-8 bytes, over the {entry_chars}-byte limit. "
                            "Make it shorter."
                        )
                    else:
                        summary = _truncate_utf8_bytes(cleaned, entry_chars)

                if not summary:
                    stats["failed"] += 1
                    break

                try:
                    written = self.store.tree_put(user_hash, lo, hi, summary)
                except OptMemError as exc:
                    logger.warning("OptMem tree_put failed #%d-%d: %s", lo, hi - 1, exc)
                    stats["failed"] += 1
                    break

                if written:
                    stats["compressed"] += 1
                if _NAP_STEP_PAUSE_S > 0:
                    await asyncio.sleep(_NAP_STEP_PAUSE_S)

            stats["remaining"] = self.store.pending_count(user_hash)
        return stats

    async def run_nap_all_users(self, *, max_blocks_per_user: int | None = None) -> dict[str, int]:
        totals = {"users": 0, "compressed": 0, "failed": 0, "remaining": 0}
        for user_hash in self.store.list_user_hashes():
            if self.store.pending_count(user_hash) <= 0:
                continue
            totals["users"] += 1
            res = await self.run_nap_for_user(user_hash, max_blocks=max_blocks_per_user)
            totals["compressed"] += res["compressed"]
            totals["failed"] += res["failed"]
            totals["remaining"] += res["remaining"]
        return totals

    async def shutdown(self) -> None:
        tasks = list(self._tasks.values())
        for t in tasks:
            t.cancel()
        for t in tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        self._tasks.clear()


optmem_store = OptMemStore()
optmem_nap_coordinator = OptMemNapCoordinator(optmem_store)


async def optmem_nap_loop(
    *,
    interval_s: int | None = None,
    initial_delay_s: int | None = None,
) -> None:
    """Periodic safety-net loop that drains any pending OptMem tree compressions."""
    interval = _NAP_LOOP_INTERVAL_S if interval_s is None else interval_s
    delay = _NAP_LOOP_INITIAL_DELAY_S if initial_delay_s is None else initial_delay_s
    if interval <= 0:
        logger.info("Periodic OptMem nap disabled (interval=%ss)", interval)
        return

    logger.info("Periodic OptMem nap enabled (every %ss, initial delay %ss)", interval, delay)
    try:
        if delay > 0:
            await asyncio.sleep(delay)
        while True:
            try:
                stats = await optmem_nap_coordinator.run_nap_all_users()
                if stats["compressed"] or stats["failed"]:
                    logger.info(
                        "OptMem nap pass finished: users=%d compressed=%d failed=%d remaining=%d",
                        stats["users"],
                        stats["compressed"],
                        stats["failed"],
                        stats["remaining"],
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("OptMem nap pass failed: %s", exc)
            await asyncio.sleep(interval)
    except asyncio.CancelledError:
        logger.debug("Periodic OptMem nap stopped")
        raise
