"""Server-side per-account conversation history.

Schema supports both the flat append API used by the gateway when recording
chat completions, and the tree-with-branches model used by the stock llama.cpp
webui (parent/children edges, currNode pointer, fork-of relationships).

Tree fields are stored alongside the flat columns; older rows simply have
NULL parent_id / empty children_json and behave as a single linear path.
"""

import base64
import hashlib
import json
import os
import re
import sqlite3
import time
import uuid
from collections import Counter, deque
from datetime import datetime, timezone
from threading import RLock


DEFAULT_HISTORY_PATH = os.environ.get("GRIMOIRE_HISTORY_PATH", "/var/lib/grimoire/history.sqlite3")
FALLBACK_HISTORY_PATH = os.path.expanduser("~/.local/share/grimoire/history.sqlite3")

_SEARCH_MAX_DOC_CHARS = 200_000
_SEARCH_SNIPPET_CHARS = 160
_DATA_URL_RE = re.compile(r"data:[a-zA-Z0-9.+/-]+;base64,[A-Za-z0-9+/=\s]+")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.IGNORECASE | re.DOTALL)
_WHITESPACE_RE = re.compile(r"\s+")
_FTS_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_NON_ASCII_WORD_RE = re.compile(r"[\u1100-\u11ff\u3040-\u30ff\u3130-\u318f\u3400-\u9fff\uac00-\ud7af]")
_TEXTUAL_MIME_PREFIXES = ("text/",)
_TEXTUAL_MIMES = frozenset({
    "application/json",
    "application/javascript",
    "application/typescript",
    "application/xml",
    "application/xhtml+xml",
    "application/yaml",
    "application/x-yaml",
    "application/toml",
    "image/svg+xml",
})


def _strip_noise_text(raw: str) -> str:
    if not raw:
        return ""
    cleaned = _DATA_URL_RE.sub(" ", raw)
    if "<think>" in cleaned.lower():
        cleaned = _THINK_BLOCK_RE.sub(" ", cleaned)
        cleaned = _UNCLOSED_THINK_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) > _SEARCH_MAX_DOC_CHARS:
        cleaned = cleaned[:_SEARCH_MAX_DOC_CHARS]
    return cleaned


def _extract_text_from_content_value(val) -> str:
    if isinstance(val, str):
        stripped = val.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return _extract_text_from_content_value(parsed)
            except (json.JSONDecodeError, TypeError):
                pass
        return _strip_noise_text(val)
    if isinstance(val, list):
        parts: list[str] = []
        for item in val:
            if isinstance(item, str):
                text = _strip_noise_text(item)
                if text:
                    parts.append(text)
            elif isinstance(item, dict):
                kind = str(item.get("type") or "").lower()
                if kind in ("image", "image_url", "input_image", "audio", "video"):
                    continue
                text = item.get("text")
                if isinstance(text, str):
                    cleaned = _strip_noise_text(text)
                    if cleaned:
                        parts.append(cleaned)
        return _WHITESPACE_RE.sub(" ", " ".join(parts)).strip()[:_SEARCH_MAX_DOC_CHARS]
    if isinstance(val, dict):
        text = val.get("text")
        if isinstance(text, str):
            return _strip_noise_text(text)
    return ""


def extract_searchable_message_text(content_json) -> str:
    """Extract clean plain text from a stored message's content_json (skipping base64/images)."""
    if content_json is None:
        return ""
    if isinstance(content_json, str):
        try:
            decoded = json.loads(content_json)
        except (json.JSONDecodeError, TypeError):
            decoded = content_json
    else:
        decoded = content_json
    return _extract_text_from_content_value(decoded)


def _is_textual_mime(mime: str) -> bool:
    low = (mime or "").split(";", 1)[0].strip().lower()
    if not low:
        return True
    return low.startswith(_TEXTUAL_MIME_PREFIXES) or low in _TEXTUAL_MIMES


def extract_searchable_extra(extra_json) -> tuple[str, str]:
    """Return (titles, body) extracted from stored artifacts and attachment names."""
    if not extra_json:
        return "", ""
    if isinstance(extra_json, str):
        try:
            items = json.loads(extra_json)
        except (json.JSONDecodeError, TypeError):
            return "", ""
    else:
        items = extra_json
    if not isinstance(items, list):
        return "", ""

    titles: list[str] = []
    bodies: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("type") or "").lower()
        presentation = str(item.get("presentation") or "").lower()
        if presentation == "artifact" or item_type in ("artifact", "textfile", "context"):
            name = str(item.get("name") or item.get("title") or "").strip()
            if name:
                titles.append(name)
            mime = str(item.get("mimeType") or item.get("mime_type") or "")
            raw_content = item.get("content")
            if isinstance(raw_content, str) and raw_content and _is_textual_mime(mime):
                if not raw_content.lstrip().startswith("data:"):
                    cleaned = _strip_noise_text(raw_content)
                    if cleaned:
                        bodies.append(cleaned)
        elif item_type == "chat_attachment":
            att = item.get("attachment")
            if isinstance(att, dict):
                name = str(att.get("name") or "").strip()
                if name:
                    titles.append(name)
                text_content = att.get("textContent")
                if isinstance(text_content, str) and text_content:
                    cleaned = _strip_noise_text(text_content)
                    if cleaned:
                        bodies.append(cleaned)

    title_str = _WHITESPACE_RE.sub(" ", " ".join(titles)).strip()[:4096]
    body_str = _WHITESPACE_RE.sub(" ", " ".join(bodies)).strip()[:_SEARCH_MAX_DOC_CHARS]
    return title_str, body_str


def _parse_iso_to_ms(value) -> int:
    if not isinstance(value, str) or not value:
        return 0
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return int(dt.timestamp() * 1000)
    except ValueError:
        return 0


def _effective_updated_ms(last_modified_ms, updated_at) -> int:
    if isinstance(last_modified_ms, (int, float)) and last_modified_ms > 0:
        return int(last_modified_ms)
    return _parse_iso_to_ms(updated_at)


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def make_search_snippet(text: str, terms: list[str], max_chars: int = _SEARCH_SNIPPET_CHARS) -> str:
    """Return a concise excerpt centered around the first matching query term."""
    clean = _WHITESPACE_RE.sub(" ", (text or "")).strip()
    if not clean:
        return ""
    if len(clean) <= max_chars:
        return clean
    lower = clean.lower()
    best_pos = -1
    for term in terms:
        t = term.lower()
        if not t:
            continue
        pos = lower.find(t)
        if pos != -1 and (best_pos == -1 or pos < best_pos):
            best_pos = pos
    if best_pos == -1:
        return clean[: max_chars - 1].rstrip() + "…"
    lead = max(24, max_chars // 3)
    start = max(0, best_pos - lead)
    end = min(len(clean), start + max_chars)
    if end == len(clean):
        start = max(0, end - max_chars)
    # Snap start/end gently to nearby word boundaries when possible.
    if start > 0:
        space = clean.find(" ", start, min(len(clean), start + 18))
        if space != -1 and space < best_pos:
            start = space + 1
    if end < len(clean):
        space = clean.rfind(" ", max(start, end - 18), end)
        if space != -1 and space > best_pos:
            end = space
    excerpt = clean[start:end].strip()
    if start > 0:
        excerpt = "…" + excerpt
    if end < len(clean):
        excerpt = excerpt + "…"
    return excerpt


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def now_ms():
    return int(time.time() * 1000)


def identity_hash(token):
    """Hash a stable identity into a non-secret storage key."""
    if not token:
        token = "anonymous"
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class HistoryStore:
    """Small SQLite-backed conversation store keyed by account hash."""

    def __init__(self, path=DEFAULT_HISTORY_PATH):
        self.path = path
        self._lock = RLock()
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
        except PermissionError:
            self.path = FALLBACK_HISTORY_PATH
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.path)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.row_factory = sqlite3.Row
        return conn

    CONV_TREE_COLUMNS = (
        ("curr_node_id", "TEXT"),
        ("forked_from_id", "TEXT"),
        ("mcp_overrides_json", "TEXT"),
        ("last_modified_ms", "INTEGER"),
        ("memory_snapshot", "TEXT"),
    )
    MSG_TREE_COLUMNS = (
        ("parent_id", "TEXT"),
        ("children_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("type", "TEXT"),
        ("timestamp_ms", "INTEGER"),
        ("tool_calls", "TEXT"),
        ("tool_call_id", "TEXT"),
        ("reasoning_content", "TEXT"),
        ("extra_json", "TEXT"),
        ("timings_json", "TEXT"),
        ("model", "TEXT"),
    )

    def _init_db(self):
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_hash TEXT NOT NULL,
                    title TEXT NOT NULL,
                    model TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_conversations_user_updated
                    ON conversations(user_hash, updated_at DESC);

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_messages_conversation_created
                    ON messages(conversation_id, created_at);
                """
            )
            self._migrate_tree_columns(conn)
            self._init_search_index(conn)

    def _init_search_index(self, conn):
        """Idempotently create the external-content FTS5 search index and backfill if empty."""
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS history_fts_docs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_hash TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                message_id TEXT NOT NULL DEFAULT '',
                kind TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL DEFAULT '',
                body TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_history_fts_docs_user_conv
                ON history_fts_docs(user_hash, conversation_id);
            CREATE INDEX IF NOT EXISTS idx_history_fts_docs_conv_msg
                ON history_fts_docs(conversation_id, message_id, kind);

            CREATE VIRTUAL TABLE IF NOT EXISTS history_fts USING fts5(
                title,
                body,
                content='history_fts_docs',
                content_rowid='id',
                tokenize='unicode61 remove_diacritics 2'
            );

            CREATE TRIGGER IF NOT EXISTS history_fts_ai AFTER INSERT ON history_fts_docs BEGIN
                INSERT INTO history_fts(rowid, title, body) VALUES (new.id, new.title, new.body);
            END;
            CREATE TRIGGER IF NOT EXISTS history_fts_ad AFTER DELETE ON history_fts_docs BEGIN
                INSERT INTO history_fts(history_fts, rowid, title, body)
                VALUES('delete', old.id, old.title, old.body);
            END;
            CREATE TRIGGER IF NOT EXISTS history_fts_au AFTER UPDATE ON history_fts_docs BEGIN
                INSERT INTO history_fts(history_fts, rowid, title, body)
                VALUES('delete', old.id, old.title, old.body);
                INSERT INTO history_fts(rowid, title, body) VALUES (new.id, new.title, new.body);
            END;
            """
        )
        has_convs = conn.execute("SELECT 1 FROM conversations LIMIT 1").fetchone()
        has_docs = conn.execute("SELECT 1 FROM history_fts_docs LIMIT 1").fetchone()
        if has_convs and not has_docs:
            self._rebuild_search_index_conn(conn)

    def _rebuild_search_index_conn(self, conn):
        conn.execute("DELETE FROM history_fts_docs")
        conn.execute("INSERT INTO history_fts(history_fts) VALUES('rebuild')")
        conv_rows = conn.execute(
            "SELECT id, user_hash, title FROM conversations"
        ).fetchall()
        user_by_conv: dict[str, str] = {}
        for crow in conv_rows:
            cid = crow["id"]
            uh = crow["user_hash"]
            user_by_conv[cid] = uh
            title = _WHITESPACE_RE.sub(" ", str(crow["title"] or "")).strip()
            if title:
                conn.execute(
                    """
                    INSERT INTO history_fts_docs (user_hash, conversation_id, message_id, kind, role, title, body)
                    VALUES (?, ?, '', 'title', '', ?, '')
                    """,
                    (uh, cid, title),
                )
        msg_rows = conn.execute(
            "SELECT id, conversation_id, role, type, content_json, extra_json FROM messages"
        ).fetchall()
        for mrow in msg_rows:
            cid = mrow["conversation_id"]
            uh = user_by_conv.get(cid)
            if not uh:
                continue
            self._insert_message_search_docs(
                conn,
                uh,
                cid,
                mrow["id"],
                mrow["role"],
                mrow["type"],
                mrow["content_json"],
                mrow["extra_json"],
            )

    def rebuild_search_index(self):
        """Force a full rebuild of the FTS5 search index."""
        with self._lock, self._connect() as conn:
            self._rebuild_search_index_conn(conn)

    @staticmethod
    def _sync_title_search_doc(conn, user_hash: str, conversation_id: str, title: str):
        conn.execute(
            "DELETE FROM history_fts_docs WHERE conversation_id = ? AND kind = 'title'",
            (conversation_id,),
        )
        clean_title = _WHITESPACE_RE.sub(" ", str(title or "")).strip()
        if clean_title:
            conn.execute(
                """
                INSERT INTO history_fts_docs (user_hash, conversation_id, message_id, kind, role, title, body)
                VALUES (?, ?, '', 'title', '', ?, '')
                """,
                (user_hash, conversation_id, clean_title),
            )

    @staticmethod
    def _insert_message_search_docs(
        conn,
        user_hash: str,
        conversation_id: str,
        message_id: str,
        role,
        msg_type,
        content_json,
        extra_json,
    ):
        role_low = str(role or "").strip().lower()
        type_low = str(msg_type or role or "").strip().lower()
        if role_low in ("root", "tool") or type_low == "root":
            return
        body = extract_searchable_message_text(content_json)
        if body:
            conn.execute(
                """
                INSERT INTO history_fts_docs (user_hash, conversation_id, message_id, kind, role, title, body)
                VALUES (?, ?, ?, 'message', ?, '', ?)
                """,
                (user_hash, conversation_id, message_id, role_low or "user", body),
            )
        extra_title, extra_body = extract_searchable_extra(extra_json)
        if extra_title or extra_body:
            conn.execute(
                """
                INSERT INTO history_fts_docs (user_hash, conversation_id, message_id, kind, role, title, body)
                VALUES (?, ?, ?, 'artifact', ?, ?, ?)
                """,
                (user_hash, conversation_id, message_id, role_low or "assistant", extra_title, extra_body),
            )

    def _sync_message_search_docs(self, conn, user_hash: str, conversation_id: str, message_id: str):
        conn.execute(
            "DELETE FROM history_fts_docs WHERE conversation_id = ? AND message_id = ?",
            (conversation_id, message_id),
        )
        row = conn.execute(
            "SELECT role, type, content_json, extra_json FROM messages WHERE id = ? AND conversation_id = ?",
            (message_id, conversation_id),
        ).fetchone()
        if not row:
            return
        self._insert_message_search_docs(
            conn,
            user_hash,
            conversation_id,
            message_id,
            row["role"],
            row["type"],
            row["content_json"],
            row["extra_json"],
        )

    @staticmethod
    def _delete_conversation_search_docs(conn, conversation_ids):
        ids = [cid for cid in conversation_ids if cid]
        if not ids:
            return
        placeholders = ",".join("?" * len(ids))
        conn.execute(
            f"DELETE FROM history_fts_docs WHERE conversation_id IN ({placeholders})",
            ids,
        )

    @staticmethod
    def _delete_message_search_docs(conn, conversation_id: str, message_ids):
        ids = [mid for mid in message_ids if mid]
        if not ids:
            return
        placeholders = ",".join("?" * len(ids))
        conn.execute(
            f"DELETE FROM history_fts_docs WHERE conversation_id = ? AND message_id IN ({placeholders})",
            [conversation_id, *ids],
        )

    def _migrate_tree_columns(self, conn):
        """Idempotently add tree-aware columns. SQLite's ADD COLUMN has no
        IF NOT EXISTS, so we introspect via PRAGMA table_info first."""
        for table, columns in (
            ("conversations", self.CONV_TREE_COLUMNS),
            ("messages", self.MSG_TREE_COLUMNS),
        ):
            existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            for name, decl in columns:
                if name in existing:
                    continue
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_parent ON messages(parent_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_conv_timestamp ON messages(conversation_id, timestamp_ms)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_conversations_forked_from ON conversations(forked_from_id)"
        )

    def _ensure_owner(self, conn, user_hash, conversation_id):
        row = conn.execute(
            "SELECT id FROM conversations WHERE id = ? AND user_hash = ?",
            (conversation_id, user_hash),
        ).fetchone()
        if not row:
            raise KeyError(f"Conversation '{conversation_id}' not found")

    def list_conversations(self, user_hash, limit=100):
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, title, model, created_at, updated_at
                FROM conversations
                WHERE user_hash = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (user_hash, limit),
            ).fetchall()
            return [dict(row) for row in rows]

    def create_conversation(self, user_hash, title="New chat", model=None, messages=None):
        conversation_id = str(uuid.uuid4())
        now = utcnow()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, user_hash, title, model, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (conversation_id, user_hash, title or "New chat", model, now, now),
            )
            self._sync_title_search_doc(conn, user_hash, conversation_id, title or "New chat")
            for message in messages or []:
                self._insert_message(
                    conn,
                    user_hash,
                    conversation_id,
                    message.get("role", "user"),
                    message.get("content"),
                )
        return self.get_conversation(user_hash, conversation_id)

    def get_conversation(self, user_hash, conversation_id):
        with self._lock, self._connect() as conn:
            self._ensure_owner(conn, user_hash, conversation_id)
            conversation = conn.execute(
                """
                SELECT id, title, model, created_at, updated_at
                FROM conversations
                WHERE id = ? AND user_hash = ?
                """,
                (conversation_id, user_hash),
            ).fetchone()
            messages = conn.execute(
                """
                SELECT id, role, content_json, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC
                """,
                (conversation_id,),
            ).fetchall()

            result = dict(conversation)
            result["messages"] = [
                {
                    "id": row["id"],
                    "role": row["role"],
                    "content": json.loads(row["content_json"]),
                    "created_at": row["created_at"],
                }
                for row in messages
            ]
            return result

    def conversation_exists(self, user_hash, conversation_id):
        """Return True if the caller owns the conversation."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND user_hash = ?",
                (conversation_id, user_hash),
            ).fetchone()
        return row is not None

    def replace_conversation(self, user_hash, conversation_id, title=None, model=None, messages=None):
        now = utcnow()
        with self._lock, self._connect() as conn:
            self._ensure_owner(conn, user_hash, conversation_id)
            updates = ["updated_at = ?"]
            values = [now]
            if title is not None:
                updates.append("title = ?")
                values.append(title or "New chat")
            if model is not None:
                updates.append("model = ?")
                values.append(model)
            values.append(conversation_id)
            conn.execute(f"UPDATE conversations SET {', '.join(updates)} WHERE id = ?", values)
            if title is not None:
                self._sync_title_search_doc(conn, user_hash, conversation_id, title or "New chat")

            if messages is not None:
                conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
                conn.execute(
                    "DELETE FROM history_fts_docs WHERE conversation_id = ? AND kind != 'title'",
                    (conversation_id,),
                )
                for message in messages:
                    self._insert_message(
                        conn,
                        user_hash,
                        conversation_id,
                        message.get("role", "user"),
                        message.get("content"),
                    )
        return self.get_conversation(user_hash, conversation_id)

    def delete_conversation(self, user_hash, conversation_id):
        with self._lock, self._connect() as conn:
            self._ensure_owner(conn, user_hash, conversation_id)
            self._delete_conversation_search_docs(conn, [conversation_id])
            conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    def append_message(self, user_hash, conversation_id, role, content, model=None):
        now = utcnow()
        with self._lock, self._connect() as conn:
            self._ensure_owner(conn, user_hash, conversation_id)
            self._insert_message(conn, user_hash, conversation_id, role, content)
            if model is not None:
                conn.execute(
                    "UPDATE conversations SET model = ?, updated_at = ? WHERE id = ?",
                    (model, now, conversation_id),
                )
            else:
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (now, conversation_id),
                )

    def _insert_message(self, conn, user_hash, conversation_id, role, content):
        msg_id = str(uuid.uuid4())
        content_json = json.dumps(content)
        conn.execute(
            """
            INSERT INTO messages (id, conversation_id, role, content_json, created_at, timestamp_ms, children_json)
            VALUES (?, ?, ?, ?, ?, ?, '[]')
            """,
            (msg_id, conversation_id, role, content_json, utcnow(), now_ms()),
        )
        self._insert_message_search_docs(
            conn, user_hash, conversation_id, msg_id, role, role, content_json, None
        )
        return msg_id

    # =====================================================================
    # Tree-aware API used by the stock llama.cpp webui via DatabaseService.
    # Webui supplies its own UUIDs and timestamps; we honor them so the
    # client/server stay in sync without round-trip ID rewrites.
    # =====================================================================

    @staticmethod
    def _row_to_conv_dict(row):
        out = {
            "id": row["id"],
            "name": row["title"],
            "title": row["title"],
            "model": row["model"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "currNode": row["curr_node_id"],
            "lastModified": row["last_modified_ms"] or 0,
            "forkedFromConversationId": row["forked_from_id"],
        }
        overrides = row["mcp_overrides_json"]
        if overrides:
            try:
                out["mcpServerOverrides"] = json.loads(overrides)
            except json.JSONDecodeError:
                pass
        return out

    @staticmethod
    def _row_to_msg_dict(row):
        try:
            content = json.loads(row["content_json"])
        except json.JSONDecodeError:
            content = row["content_json"]
        try:
            children = json.loads(row["children_json"] or "[]")
        except json.JSONDecodeError:
            children = []
        out = {
            "id": row["id"],
            "convId": row["conversation_id"],
            "role": row["role"],
            "content": content if isinstance(content, str) else json.dumps(content),
            "type": row["type"] or row["role"],
            "timestamp": row["timestamp_ms"] or 0,
            "parent": row["parent_id"],
            "children": children,
        }
        for column, key in (
            ("tool_calls", "toolCalls"),
            ("tool_call_id", "toolCallId"),
            ("reasoning_content", "reasoningContent"),
            ("model", "model"),
        ):
            value = row[column]
            if value is not None:
                out[key] = value
        for column, key in (("extra_json", "extra"), ("timings_json", "timings")):
            value = row[column]
            if not value:
                continue
            try:
                out[key] = json.loads(value)
            except json.JSONDecodeError:
                pass
        return out

    def list_conversations_tree(self, user_hash, limit=500):
        """List conversations with tree fields for the webui sidebar."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, user_hash, title, model, created_at, updated_at,
                       curr_node_id, forked_from_id, mcp_overrides_json, last_modified_ms
                FROM conversations
                WHERE user_hash = ?
                ORDER BY COALESCE(last_modified_ms, 0) DESC, updated_at DESC
                LIMIT ?
                """,
                (user_hash, limit),
            ).fetchall()
            return [self._row_to_conv_dict(row) for row in rows]

    def list_conversations_with_messages(self, limit=5000):
        """List conversation headers across all users that contain at least one non-root message."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.user_hash, c.id, c.title, c.model, c.created_at, c.updated_at, c.last_modified_ms
                FROM conversations c
                WHERE EXISTS (
                    SELECT 1 FROM messages m
                    WHERE m.conversation_id = c.id
                      AND COALESCE(m.type, m.role) != 'root'
                )
                ORDER BY COALESCE(c.last_modified_ms, 0) DESC, c.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_conversation_tree(self, user_hash, conversation_id):
        """Return one conversation's metadata + all its messages with tree edges."""
        with self._lock, self._connect() as conn:
            self._ensure_owner(conn, user_hash, conversation_id)
            conv_row = conn.execute(
                """
                SELECT id, title, model, created_at, updated_at,
                       curr_node_id, forked_from_id, mcp_overrides_json, last_modified_ms
                FROM conversations
                WHERE id = ?
                """,
                (conversation_id,),
            ).fetchone()
            msg_rows = conn.execute(
                """
                SELECT id, conversation_id, role, content_json, created_at,
                       parent_id, children_json, type, timestamp_ms,
                       tool_calls, tool_call_id, reasoning_content, extra_json, timings_json, model
                FROM messages
                WHERE conversation_id = ?
                ORDER BY COALESCE(timestamp_ms, 0) ASC, created_at ASC
                """,
                (conversation_id,),
            ).fetchall()
            result = self._row_to_conv_dict(conv_row)
            result["messages"] = [self._row_to_msg_dict(row) for row in msg_rows]
            return result

    def upsert_conversation_tree(self, user_hash, payload):
        """Create or update a conversation using the webui's flat field set."""
        conv_id = payload.get("id") or str(uuid.uuid4())
        now = utcnow()
        last_modified = int(payload.get("lastModified") or now_ms())
        name = payload.get("name") or payload.get("title") or "New chat"
        model = payload.get("model")
        curr_node = payload.get("currNode")
        forked_from = payload.get("forkedFromConversationId")
        mcp_overrides = payload.get("mcpServerOverrides")
        mcp_json = json.dumps(mcp_overrides) if mcp_overrides is not None else None
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT user_hash FROM conversations WHERE id = ?",
                (conv_id,),
            ).fetchone()
            if existing and existing["user_hash"] != user_hash:
                raise PermissionError(f"Conversation '{conv_id}' not owned by caller")
            self._validate_fork_parent(conn, user_hash, conv_id, forked_from)
            if curr_node is not None:
                current_message = conn.execute(
                    "SELECT 1 FROM messages WHERE id = ? AND conversation_id = ?",
                    (curr_node, conv_id),
                ).fetchone()
                if not current_message:
                    raise KeyError(
                        f"Current message '{curr_node}' not found in conversation '{conv_id}'"
                    )
            if existing:
                conn.execute(
                    """
                    UPDATE conversations
                    SET title = ?, model = ?, updated_at = ?, last_modified_ms = ?,
                        curr_node_id = ?, forked_from_id = ?, mcp_overrides_json = ?
                    WHERE id = ?
                    """,
                    (name, model, now, last_modified, curr_node, forked_from, mcp_json, conv_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO conversations
                        (id, user_hash, title, model, created_at, updated_at,
                         last_modified_ms, curr_node_id, forked_from_id, mcp_overrides_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (conv_id, user_hash, name, model, now, now,
                     last_modified, curr_node, forked_from, mcp_json),
                )
            self._sync_title_search_doc(conn, user_hash, conv_id, name)
        return self.get_conversation_tree(user_hash, conv_id)

    def patch_conversation_tree(self, user_hash, conversation_id, updates):
        """Apply a partial update from the webui's updateConversation."""
        if not isinstance(updates, dict):
            raise ValueError("updates must be a JSON object")
        column_map = {
            "name": "title",
            "title": "title",
            "model": "model",
            "currNode": "curr_node_id",
            "forkedFromConversationId": "forked_from_id",
            "lastModified": "last_modified_ms",
        }
        with self._lock, self._connect() as conn:
            self._ensure_owner(conn, user_hash, conversation_id)
            if "forkedFromConversationId" in updates:
                self._validate_fork_parent(
                    conn, user_hash, conversation_id, updates["forkedFromConversationId"]
                )
            if updates.get("currNode") is not None:
                current_message = conn.execute(
                    "SELECT 1 FROM messages WHERE id = ? AND conversation_id = ?",
                    (updates["currNode"], conversation_id),
                ).fetchone()
                if not current_message:
                    raise KeyError(
                        f"Current message '{updates['currNode']}' not found in conversation '{conversation_id}'"
                    )
            sets = ["updated_at = ?"]
            values = [utcnow()]
            for key, value in updates.items():
                if key == "mcpServerOverrides":
                    sets.append("mcp_overrides_json = ?")
                    values.append(json.dumps(value) if value is not None else None)
                    continue
                column = column_map.get(key)
                if not column:
                    continue
                sets.append(f"{column} = ?")
                values.append(value)
            if "lastModified" not in updates:
                sets.append("last_modified_ms = ?")
                values.append(now_ms())
            values.append(conversation_id)
            conn.execute(f"UPDATE conversations SET {', '.join(sets)} WHERE id = ?", values)
            if "name" in updates or "title" in updates:
                new_title = updates.get("name") if "name" in updates else updates.get("title")
                self._sync_title_search_doc(conn, user_hash, conversation_id, new_title or "")
        return self.get_conversation_tree(user_hash, conversation_id)

    def get_conversation_memory_snapshot(self, user_hash, conversation_id):
        """Return the frozen OptMem wake snapshot stored for a conversation, or None."""
        with self._lock, self._connect() as conn:
            self._ensure_owner(conn, user_hash, conversation_id)
            row = conn.execute(
                "SELECT memory_snapshot FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            return row["memory_snapshot"] if row else None

    def set_conversation_memory_snapshot(self, user_hash, conversation_id, snapshot):
        """Persist the frozen OptMem wake snapshot for a conversation without touching lastModified."""
        with self._lock, self._connect() as conn:
            self._ensure_owner(conn, user_hash, conversation_id)
            conn.execute(
                "UPDATE conversations SET memory_snapshot = ? WHERE id = ?",
                (snapshot, conversation_id),
            )

    def delete_conversation_with_options(self, user_hash, conversation_id, delete_with_forks=False):
        """Delete a conversation; optionally cascade through fork descendants."""
        with self._lock, self._connect() as conn:
            self._ensure_owner(conn, user_hash, conversation_id)
            if delete_with_forks:
                to_delete = [conversation_id]
                queue = [conversation_id]
                visited = {conversation_id}
                while queue:
                    parent = queue.pop()
                    children = conn.execute(
                        "SELECT id FROM conversations WHERE forked_from_id = ? AND user_hash = ?",
                        (parent, user_hash),
                    ).fetchall()
                    for child in children:
                        if child["id"] in visited:
                            continue
                        visited.add(child["id"])
                        to_delete.append(child["id"])
                        queue.append(child["id"])
                placeholders = ",".join("?" * len(to_delete))
                self._delete_conversation_search_docs(conn, to_delete)
                conn.execute(
                    f"DELETE FROM conversations WHERE id IN ({placeholders})",
                    to_delete,
                )
            else:
                row = conn.execute(
                    "SELECT forked_from_id FROM conversations WHERE id = ?",
                    (conversation_id,),
                ).fetchone()
                new_parent = row["forked_from_id"] if row else None
                conn.execute(
                    "UPDATE conversations SET forked_from_id = ? WHERE forked_from_id = ? AND user_hash = ?",
                    (new_parent, conversation_id, user_hash),
                )
                self._delete_conversation_search_docs(conn, [conversation_id])
                conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    def create_message_branch(self, user_hash, conversation_id, payload):
        """Create a new message under parent_id and update parent's children + currNode."""
        msg_id = payload.get("id") or str(uuid.uuid4())
        parent_id = payload.get("parent")
        role = payload.get("role") or "user"
        msg_type = payload.get("type") or role
        content = payload.get("content") or ""
        if not isinstance(content, str):
            content = json.dumps(content)
        timestamp_ms = int(payload.get("timestamp") or now_ms())
        with self._lock, self._connect() as conn:
            self._ensure_owner(conn, user_hash, conversation_id)
            if parent_id is not None:
                parent_row = conn.execute(
                    "SELECT children_json FROM messages WHERE id = ? AND conversation_id = ?",
                    (parent_id, conversation_id),
                ).fetchone()
                if not parent_row:
                    raise KeyError(f"Parent message '{parent_id}' not found in conversation '{conversation_id}'")
            conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, role, content_json, created_at,
                    parent_id, children_json, type, timestamp_ms,
                    tool_calls, tool_call_id, reasoning_content, extra_json, timings_json, model
                )
                VALUES (?, ?, ?, ?, ?, ?, '[]', ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id, conversation_id, role, json.dumps(content), utcnow(),
                    parent_id, msg_type, timestamp_ms,
                    payload.get("toolCalls"),
                    payload.get("toolCallId"),
                    payload.get("reasoningContent"),
                    json.dumps(payload["extra"]) if payload.get("extra") is not None else None,
                    json.dumps(payload["timings"]) if payload.get("timings") is not None else None,
                    payload.get("model"),
                ),
            )
            if parent_id is not None:
                self._append_child(conn, conversation_id, parent_id, msg_id)
            conn.execute(
                "UPDATE conversations SET curr_node_id = ?, last_modified_ms = ?, updated_at = ? WHERE id = ?",
                (msg_id, now_ms(), utcnow(), conversation_id),
            )
            self._sync_message_search_docs(conn, user_hash, conversation_id, msg_id)
            row = conn.execute(
                """
                SELECT id, conversation_id, role, content_json, created_at,
                       parent_id, children_json, type, timestamp_ms,
                       tool_calls, tool_call_id, reasoning_content, extra_json, timings_json, model
                FROM messages WHERE id = ?
                """,
                (msg_id,),
            ).fetchone()
        return self._row_to_msg_dict(row)

    def update_message_tree(self, user_hash, conversation_id, message_id, updates):
        """Apply a partial update from the webui's updateMessage."""
        column_map = {
            "role": "role",
            "type": "type",
            "content": "content_json",
            "timestamp": "timestamp_ms",
            "parent": "parent_id",
            "toolCalls": "tool_calls",
            "toolCallId": "tool_call_id",
            "reasoningContent": "reasoning_content",
            "model": "model",
        }
        with self._lock, self._connect() as conn:
            self._ensure_owner(conn, user_hash, conversation_id)
            current = conn.execute(
                "SELECT parent_id FROM messages WHERE id = ? AND conversation_id = ?",
                (message_id, conversation_id),
            ).fetchone()
            if not current:
                raise KeyError(f"Message '{message_id}' not in conversation '{conversation_id}'")
            old_parent_id = current["parent_id"]
            new_parent_id = updates.get("parent", old_parent_id)
            if new_parent_id is not None:
                parent = conn.execute(
                    "SELECT 1 FROM messages WHERE id = ? AND conversation_id = ?",
                    (new_parent_id, conversation_id),
                ).fetchone()
                if not parent:
                    raise KeyError(
                        f"Parent message '{new_parent_id}' not found in conversation '{conversation_id}'"
                    )
                cursor = new_parent_id
                visited = set()
                while cursor is not None:
                    if cursor == message_id or cursor in visited:
                        raise ValueError("Message parent would create a cycle")
                    visited.add(cursor)
                    row = conn.execute(
                        "SELECT parent_id FROM messages WHERE id = ? AND conversation_id = ?",
                        (cursor, conversation_id),
                    ).fetchone()
                    cursor = row["parent_id"] if row else None
            if "children" in updates:
                requested_children = updates["children"] or []
                if (
                    not isinstance(requested_children, list)
                    or any(not isinstance(child, str) for child in requested_children)
                    or len(requested_children) != len(set(requested_children))
                    or message_id in requested_children
                ):
                    raise ValueError("Message children must be unique message IDs and cannot include itself")
                actual_children = {
                    row["id"]
                    for row in conn.execute(
                        "SELECT id FROM messages WHERE parent_id = ? AND conversation_id = ?",
                        (message_id, conversation_id),
                    ).fetchall()
                }
                if set(requested_children) != actual_children:
                    raise ValueError("Message children must match their parent links")
            sets = []
            values = []
            for key, value in updates.items():
                if key == "children":
                    sets.append("children_json = ?")
                    values.append(json.dumps(value or []))
                    continue
                if key == "extra":
                    sets.append("extra_json = ?")
                    values.append(json.dumps(value) if value is not None else None)
                    continue
                if key == "timings":
                    sets.append("timings_json = ?")
                    values.append(json.dumps(value) if value is not None else None)
                    continue
                if key == "content":
                    sets.append("content_json = ?")
                    values.append(json.dumps(value) if not isinstance(value, str) else json.dumps(value))
                    continue
                column = column_map.get(key)
                if not column:
                    continue
                sets.append(f"{column} = ?")
                values.append(value)
            if not sets:
                return
            values.extend([message_id, conversation_id])
            conn.execute(
                f"UPDATE messages SET {', '.join(sets)} WHERE id = ? AND conversation_id = ?",
                values,
            )
            if new_parent_id != old_parent_id:
                if old_parent_id:
                    self._remove_child(conn, conversation_id, old_parent_id, message_id)
                if new_parent_id:
                    self._append_child(conn, conversation_id, new_parent_id, message_id)
            conn.execute(
                "UPDATE conversations SET last_modified_ms = ?, updated_at = ? WHERE id = ?",
                (now_ms(), utcnow(), conversation_id),
            )
            if any(k in updates for k in ("content", "extra", "role", "type")):
                self._sync_message_search_docs(conn, user_hash, conversation_id, message_id)

    def delete_message_tree(self, user_hash, conversation_id, message_id, cascade=False):
        """Delete a single message (unlinking from parent) or the whole subtree."""
        with self._lock, self._connect() as conn:
            self._ensure_owner(conn, user_hash, conversation_id)
            row = conn.execute(
                "SELECT parent_id FROM messages WHERE id = ? AND conversation_id = ?",
                (message_id, conversation_id),
            ).fetchone()
            if not row:
                raise KeyError(f"Message '{message_id}' not in conversation '{conversation_id}'")
            parent_id = row["parent_id"]
            conv_row = conn.execute(
                "SELECT curr_node_id FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            current_node = conv_row["curr_node_id"] if conv_row else None
            if cascade:
                deleted = []
                queue = [message_id]
                visited = set()
                while queue:
                    current = queue.pop()
                    if current in visited:
                        continue
                    visited.add(current)
                    deleted.append(current)
                    child_rows = conn.execute(
                        "SELECT id FROM messages WHERE parent_id = ? AND conversation_id = ?",
                        (current, conversation_id),
                    ).fetchall()
                    queue.extend(child["id"] for child in child_rows)
                placeholders = ",".join("?" * len(deleted))
                self._delete_message_search_docs(conn, conversation_id, deleted)
                conn.execute(
                    f"DELETE FROM messages WHERE id IN ({placeholders})",
                    deleted,
                )
                if parent_id:
                    self._remove_child(conn, conversation_id, parent_id, message_id)
                conn.execute(
                    "UPDATE conversations SET curr_node_id = ?, last_modified_ms = ?, updated_at = ? WHERE id = ?",
                    (None if current_node in deleted else current_node, now_ms(), utcnow(), conversation_id),
                )
                return deleted
            child_rows = conn.execute(
                "SELECT id FROM messages WHERE parent_id = ? AND conversation_id = ?",
                (message_id, conversation_id),
            ).fetchall()
            child_ids = [child["id"] for child in child_rows]
            if child_ids:
                conn.execute(
                    "UPDATE messages SET parent_id = ? WHERE parent_id = ? AND conversation_id = ?",
                    (parent_id, message_id, conversation_id),
                )
            self._delete_message_search_docs(conn, conversation_id, [message_id])
            conn.execute("DELETE FROM messages WHERE id = ?", (message_id,))
            if parent_id:
                self._remove_child(conn, conversation_id, parent_id, message_id)
                for child_id in child_ids:
                    self._append_child(conn, conversation_id, parent_id, child_id)
            conn.execute(
                "UPDATE conversations SET curr_node_id = ?, last_modified_ms = ?, updated_at = ? WHERE id = ?",
                (None if current_node == message_id else current_node, now_ms(), utcnow(), conversation_id),
            )
            return [message_id]

    def fork_conversation(self, user_hash, source_conversation_id, at_message_id, name, include_attachments=True):
        """Create a new conversation containing the path from root to at_message_id."""
        with self._lock, self._connect() as conn:
            self._ensure_owner(conn, user_hash, source_conversation_id)
            target = conn.execute(
                "SELECT id FROM messages WHERE id = ? AND conversation_id = ?",
                (at_message_id, source_conversation_id),
            ).fetchone()
            if not target:
                raise KeyError(f"Message '{at_message_id}' not in conversation '{source_conversation_id}'")

            path_ids = []
            cursor = at_message_id
            visited = set()
            while cursor is not None:
                if cursor in visited:
                    raise ValueError("Conversation contains a cyclic message parent chain")
                visited.add(cursor)
                row = conn.execute(
                    "SELECT parent_id FROM messages WHERE id = ? AND conversation_id = ?",
                    (cursor, source_conversation_id),
                ).fetchone()
                if not row:
                    raise ValueError("Conversation contains a dangling message parent")
                path_ids.append(cursor)
                cursor = row["parent_id"]
            path_ids.reverse()

            placeholders = ",".join("?" * len(path_ids))
            path_rows = conn.execute(
                f"""
                SELECT id, role, content_json, type, timestamp_ms,
                       tool_calls, tool_call_id, reasoning_content, extra_json, timings_json, model
                FROM messages
                WHERE id IN ({placeholders}) AND conversation_id = ?
                """,
                [*path_ids, source_conversation_id],
            ).fetchall()
            by_id = {row["id"]: row for row in path_rows}

            new_conv_id = str(uuid.uuid4())
            now = utcnow()
            now_ms_value = now_ms()
            conn.execute(
                """
                INSERT INTO conversations
                    (id, user_hash, title, model, created_at, updated_at,
                     last_modified_ms, curr_node_id, forked_from_id)
                VALUES (?, ?, ?, NULL, ?, ?, ?, NULL, ?)
                """,
                (new_conv_id, user_hash, name or "Forked chat", now, now, now_ms_value, source_conversation_id),
            )
            self._sync_title_search_doc(conn, user_hash, new_conv_id, name or "Forked chat")

            id_map = {old_id: str(uuid.uuid4()) for old_id in path_ids}
            previous_new_id = None
            for old_id in path_ids:
                row = by_id[old_id]
                new_id = id_map[old_id]
                extra = row["extra_json"] if include_attachments else None
                conn.execute(
                    """
                    INSERT INTO messages (
                        id, conversation_id, role, content_json, created_at,
                        parent_id, children_json, type, timestamp_ms,
                        tool_calls, tool_call_id, reasoning_content, extra_json, timings_json, model
                    )
                    VALUES (?, ?, ?, ?, ?, ?, '[]', ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_id, new_conv_id, row["role"], row["content_json"], now,
                        previous_new_id, row["type"], row["timestamp_ms"],
                        row["tool_calls"], row["tool_call_id"], row["reasoning_content"],
                        extra, row["timings_json"], row["model"],
                    ),
                )
                if previous_new_id:
                    self._append_child(conn, new_conv_id, previous_new_id, new_id)
                self._insert_message_search_docs(
                    conn,
                    user_hash,
                    new_conv_id,
                    new_id,
                    row["role"],
                    row["type"],
                    row["content_json"],
                    extra,
                )
                previous_new_id = new_id

            conn.execute(
                "UPDATE conversations SET curr_node_id = ? WHERE id = ?",
                (previous_new_id, new_conv_id),
            )
        return self.get_conversation_tree(user_hash, new_conv_id)

    def list_referenced_attachment_ids(self) -> set[str]:
        """Return every attachment fileId (`attf_*`) referenced in stored message metadata."""
        referenced: set[str] = set()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT extra_json FROM messages WHERE extra_json LIKE '%attf_%'"
            ).fetchall()
        for row in rows:
            raw = row["extra_json"]
            if not isinstance(raw, str):
                continue
            try:
                items = json.loads(raw)
            except Exception:
                continue
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict) or item.get("type") != "chat_attachment":
                    continue
                att = item.get("attachment")
                if isinstance(att, dict):
                    fid = att.get("fileId")
                    if isinstance(fid, str) and fid.startswith("attf_"):
                        referenced.add(fid)
        return referenced

    def import_conversations_tree(self, user_hash, payload):
        """Bulk import in the webui's exported shape: [{conv, messages}, ...]."""
        imported = 0
        skipped = 0
        with self._lock, self._connect() as conn:
            entries = payload or []
            import_ids = [
                entry.get("conv", {}).get("id")
                for entry in entries
                if isinstance(entry, dict) and isinstance(entry.get("conv"), dict)
            ]
            import_id_counts = Counter(import_ids)
            duplicate_ids = {
                conv_id for conv_id, count in import_id_counts.items() if conv_id and count > 1
            }
            pending_parents = {}
            candidate_entries = {}
            for entry in entries:
                if not isinstance(entry, dict) or not isinstance(entry.get("conv"), dict):
                    continue
                candidate = entry["conv"]
                candidate_id = candidate.get("id")
                if not isinstance(candidate_id, str) or not candidate_id or candidate_id in duplicate_ids:
                    continue
                exists = conn.execute(
                    "SELECT 1 FROM conversations WHERE id = ?", (candidate_id,)
                ).fetchone()
                if not exists:
                    pending_parents[candidate_id] = candidate.get("forkedFromConversationId")
                    candidate_entries[candidate_id] = entry

            ordered_ids = []
            children_by_parent = {}
            incoming = {}
            for candidate_id, parent_id in pending_parents.items():
                incoming[candidate_id] = int(parent_id in pending_parents)
                if parent_id in pending_parents:
                    children_by_parent.setdefault(parent_id, []).append(candidate_id)
            ready = deque(
                candidate_id for candidate_id, count in incoming.items() if count == 0
            )
            while ready:
                candidate_id = ready.popleft()
                ordered_ids.append(candidate_id)
                for child_id in children_by_parent.get(candidate_id, []):
                    incoming[child_id] -= 1
                    if incoming[child_id] == 0:
                        ready.append(child_id)
            cyclic_ids = set(pending_parents) - set(ordered_ids)

            non_candidates = [
                entry
                for entry in entries
                if not isinstance(entry, dict)
                or not isinstance(entry.get("conv"), dict)
                or entry["conv"].get("id") not in candidate_entries
            ]
            entries = non_candidates + [
                candidate_entries[candidate_id]
                for candidate_id in ordered_ids
                if candidate_id not in cyclic_ids
            ]
            skipped += len(cyclic_ids)

            for entry in entries:
                if not isinstance(entry, dict) or not isinstance(entry.get("conv"), dict):
                    skipped += 1
                    continue
                conv = entry.get("conv") or {}
                conv_id = conv.get("id")
                if not isinstance(conv_id, str) or not conv_id or conv_id in duplicate_ids:
                    skipped += 1
                    continue
                row = conn.execute(
                    "SELECT user_hash FROM conversations WHERE id = ?",
                    (conv_id,),
                ).fetchone()
                if row:
                    skipped += 1
                    continue
                forked_from = conv.get("forkedFromConversationId")
                try:
                    self._validate_fork_parent(
                        conn,
                        user_hash,
                        conv_id,
                        forked_from,
                    )
                except (KeyError, PermissionError):
                    # Exported forks are self-contained. If their original
                    # conversation is unavailable to this account, import them
                    # as a detached conversation instead of retaining a dangling
                    # or cross-account relationship.
                    forked_from = None
                except ValueError:
                    skipped += 1
                    continue
                messages = entry.get("messages") or []
                if not isinstance(messages, list) or not all(isinstance(msg, dict) for msg in messages):
                    skipped += 1
                    continue
                if any(msg.get("id") is not None and not isinstance(msg.get("id"), str) for msg in messages):
                    skipped += 1
                    continue
                source_ids = [msg.get("id") or f"__missing_{index}" for index, msg in enumerate(messages)]
                if len(source_ids) != len(set(source_ids)):
                    skipped += 1
                    continue
                id_map = {source_id: str(uuid.uuid4()) for source_id in source_ids}
                references_valid = all(
                    (msg.get("parent") is None or isinstance(msg.get("parent"), str))
                    and isinstance(msg.get("children") or [], list)
                    and all(isinstance(child, str) for child in (msg.get("children") or []))
                    and (msg.get("parent") is None or msg.get("parent") in id_map)
                    and all(child in id_map for child in (msg.get("children") or []))
                    for msg in messages
                )
                if references_valid:
                    parents = {
                        source_id: msg.get("parent")
                        for source_id, msg in zip(source_ids, messages)
                    }
                    for source_id in source_ids:
                        cursor = source_id
                        visited = set()
                        while cursor is not None:
                            if cursor in visited:
                                references_valid = False
                                break
                            visited.add(cursor)
                            cursor = parents.get(cursor)
                        if not references_valid:
                            break
                if references_valid:
                    expected_children = {source_id: [] for source_id in source_ids}
                    for source_id, parent_id in parents.items():
                        if parent_id is not None:
                            expected_children[parent_id].append(source_id)
                    references_valid = all(
                        isinstance(msg.get("children") or [], list)
                        and len(msg.get("children") or []) == len(set(msg.get("children") or []))
                        and set(msg.get("children") or []) == set(expected_children[source_id])
                        for source_id, msg in zip(source_ids, messages)
                    )
                curr_node = conv.get("currNode")
                if not references_valid or (curr_node is not None and curr_node not in id_map):
                    skipped += 1
                    continue
                now = utcnow()
                conn.execute(
                    """
                    INSERT INTO conversations
                        (id, user_hash, title, model, created_at, updated_at,
                         last_modified_ms, curr_node_id, forked_from_id, mcp_overrides_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        conv_id,
                        user_hash,
                        conv.get("name") or "New chat",
                        conv.get("model"),
                        now,
                        now,
                        int(conv.get("lastModified") or now_ms()),
                        id_map.get(curr_node),
                        forked_from,
                        json.dumps(conv["mcpServerOverrides"]) if conv.get("mcpServerOverrides") is not None else None,
                    ),
                )
                self._sync_title_search_doc(conn, user_hash, conv_id, conv.get("name") or "New chat")
                for index, msg in enumerate(messages):
                    source_id = msg.get("id") or f"__missing_{index}"
                    children = [id_map[child] for child in (msg.get("children") or [])]
                    extra = msg.get("extra")
                    timings = msg.get("timings")
                    content = msg.get("content") or ""
                    if not isinstance(content, str):
                        content = json.dumps(content)
                    conn.execute(
                        """
                        INSERT INTO messages (
                            id, conversation_id, role, content_json, created_at,
                            parent_id, children_json, type, timestamp_ms,
                            tool_calls, tool_call_id, reasoning_content, extra_json, timings_json, model
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            id_map[source_id],
                            conv_id,
                            msg.get("role") or "user",
                            json.dumps(content),
                            utcnow(),
                            id_map.get(msg.get("parent")),
                            json.dumps(children),
                            msg.get("type") or msg.get("role") or "user",
                            int(msg.get("timestamp") or now_ms()),
                            msg.get("toolCalls"),
                            msg.get("toolCallId"),
                            msg.get("reasoningContent"),
                            json.dumps(extra) if extra is not None else None,
                            json.dumps(timings) if timings is not None else None,
                            msg.get("model"),
                        ),
                    )
                    self._insert_message_search_docs(
                        conn,
                        user_hash,
                        conv_id,
                        id_map[source_id],
                        msg.get("role") or "user",
                        msg.get("type") or msg.get("role") or "user",
                        json.dumps(content),
                        json.dumps(extra) if extra is not None else None,
                    )
                imported += 1
        return {"imported": imported, "skipped": skipped}

    def find_message_conversation(self, user_hash, message_id):
        """Return the conversation_id that owns this message_id, or None."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT m.conversation_id FROM messages m
                JOIN conversations c ON c.id = m.conversation_id
                WHERE m.id = ? AND c.user_hash = ?
                """,
                (message_id, user_hash),
            ).fetchone()
            return row["conversation_id"] if row else None

    @staticmethod
    def _encode_list_cursor(ms: int, updated_at: str, conv_id: str) -> str:
        raw = json.dumps({"ms": ms, "u": updated_at, "id": conv_id}, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    @staticmethod
    def _decode_list_cursor(cursor: str | None) -> tuple[int, str, str] | None:
        if not isinstance(cursor, str) or not cursor.strip():
            return None
        padded = cursor.strip() + "=" * (-len(cursor.strip()) % 4)
        try:
            data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        except Exception:
            raise ValueError("Invalid pagination cursor")
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("ms"), int)
            or not isinstance(data.get("u"), str)
            or not isinstance(data.get("id"), str)
        ):
            raise ValueError("Invalid pagination cursor")
        return data["ms"], data["u"], data["id"]

    _EFFECTIVE_UPDATED_MS_SQL = (
        "COALESCE(NULLIF(c.last_modified_ms, 0), "
        "CAST(unixepoch(c.updated_at) * 1000 AS INTEGER), 0)"
    )

    def list_conversations_paged(
        self,
        user_hash: str,
        *,
        limit: int = 20,
        cursor: str | None = None,
        model: str | None = None,
    ) -> dict:
        """List conversations newest-first with deterministic cursor pagination."""
        clamped = max(1, min(50, int(limit)))
        decoded = self._decode_list_cursor(cursor)
        eff_sql = self._EFFECTIVE_UPDATED_MS_SQL
        where = ["c.user_hash = ?"]
        params: list = [user_hash]
        if isinstance(model, str) and model.strip():
            where.append("LOWER(COALESCE(c.model, '')) LIKE ? ESCAPE '\\'")
            params.append(f"%{_escape_like(model.strip().lower())}%")
        if decoded is not None:
            c_ms, c_u, c_id = decoded
            where.append(
                f"""(
                    {eff_sql} < ?
                    OR ({eff_sql} = ? AND c.updated_at < ?)
                    OR ({eff_sql} = ? AND c.updated_at = ? AND c.id < ?)
                )"""
            )
            params.extend([c_ms, c_ms, c_u, c_ms, c_u, c_id])
        params.append(clamped + 1)

        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    c.id, c.title, c.model, c.created_at, c.updated_at, c.last_modified_ms,
                    {eff_sql} AS eff_ms,
                    (
                        SELECT COUNT(*) FROM messages m
                        WHERE m.conversation_id = c.id
                          AND COALESCE(m.type, m.role) != 'root'
                          AND LOWER(COALESCE(m.role, '')) != 'tool'
                    ) AS message_count
                FROM conversations c
                WHERE {' AND '.join(where)}
                ORDER BY eff_ms DESC, c.updated_at DESC, c.id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()

        has_more = len(rows) > clamped
        page_rows = rows[:clamped]
        items = []
        for row in page_rows:
            updated_ms = int(row["eff_ms"] or 0) or _effective_updated_ms(
                row["last_modified_ms"], row["updated_at"]
            )
            items.append(
                {
                    "conversationId": row["id"],
                    "title": row["title"],
                    "model": row["model"],
                    "createdAt": row["created_at"],
                    "updatedAt": row["updated_at"],
                    "updatedAtMs": updated_ms,
                    "messageCount": int(row["message_count"] or 0),
                }
            )
        next_cursor = None
        if has_more and page_rows:
            last = page_rows[-1]
            next_cursor = self._encode_list_cursor(
                int(last["eff_ms"] or 0),
                str(last["updated_at"] or ""),
                str(last["id"]),
            )
        return {
            "conversations": items,
            "nextCursor": next_cursor,
            "hasMore": has_more,
        }

    def search_conversations(
        self,
        user_hash: str,
        query: str,
        *,
        limit: int = 20,
        offset: int = 0,
        model: str | None = None,
        after_ms: int | None = None,
        before_ms: int | None = None,
        exclude_conversation_id: str | None = None,
    ) -> dict:
        """Full-text search across titles, message text, and artifacts for one account."""
        clean_query = _WHITESPACE_RE.sub(" ", str(query or "")).strip()
        if not clean_query:
            return {"query": "", "results": [], "total": 0, "hasMore": False}

        clamped_limit = max(1, min(50, int(limit)))
        clamped_offset = max(0, int(offset))
        raw_terms = [t for t in clean_query.split(" ") if t]
        fts_tokens = _FTS_TOKEN_RE.findall(clean_query)
        snippet_terms = raw_terms or fts_tokens

        effective_ms_sql = self._EFFECTIVE_UPDATED_MS_SQL
        conv_filters: list[str] = ["d.user_hash = ?"]
        conv_params: list = [user_hash]
        if isinstance(model, str) and model.strip():
            conv_filters.append("LOWER(COALESCE(c.model, '')) LIKE ? ESCAPE '\\'")
            conv_params.append(f"%{_escape_like(model.strip().lower())}%")
        if isinstance(exclude_conversation_id, str) and exclude_conversation_id.strip():
            conv_filters.append("c.id != ?")
            conv_params.append(exclude_conversation_id.strip())
        if after_ms is not None:
            conv_filters.append(f"{effective_ms_sql} >= ?")
            conv_params.append(int(after_ms))
        if before_ms is not None:
            conv_filters.append(f"{effective_ms_sql} <= ?")
            conv_params.append(int(before_ms))
        filter_sql = " AND ".join(conv_filters)

        # Accumulate grouped matches by conversation_id.
        grouped: dict[str, dict] = {}

        def _record_row(row, rank_score: float, *, kind_count: int = 1):
            cid = row["conversation_id"]
            updated_ms = _effective_updated_ms(row["last_modified_ms"], row["updated_at"])
            if after_ms is not None and updated_ms < after_ms:
                return
            if before_ms is not None and updated_ms > before_ms:
                return
            kind = str(row["kind"] or "message")
            doc_score = rank_score + (6.0 if kind == "title" else (1.5 if kind == "artifact" else 0.0))
            entry = grouped.get(cid)
            if entry is None:
                entry = {
                    "conversationId": cid,
                    "title": row["conv_title"],
                    "model": row["model"],
                    "createdAt": row["created_at"],
                    "updatedAt": row["updated_at"],
                    "updatedAtMs": updated_ms,
                    "matchedIn": [],
                    "messageId": None,
                    "role": None,
                    "snippet": "",
                    "matchCount": 0,
                    "_bestScore": doc_score,
                    "_bestSnippetScore": -1e9,
                    "_kindCounts": {},
                }
                grouped[cid] = entry
            prev_kind_count = entry["_kindCounts"].get(kind, 0)
            new_kind_count = max(prev_kind_count, max(1, int(kind_count)))
            entry["_kindCounts"][kind] = new_kind_count
            entry["matchCount"] = sum(entry["_kindCounts"].values())
            if kind not in entry["matchedIn"]:
                entry["matchedIn"].append(kind)
            if doc_score > entry["_bestScore"]:
                entry["_bestScore"] = doc_score
            if kind != "title":
                snippet_source = row["body"] or row["doc_title"] or ""
                if kind == "artifact" and row["doc_title"] and row["body"]:
                    # Prefer snippet from whichever field actually matched.
                    low_terms = [t.lower() for t in snippet_terms]
                    body_low = row["body"].lower()
                    if any(t in body_low for t in low_terms):
                        snippet_source = f"{row['doc_title']}: {make_search_snippet(row['body'], snippet_terms, 128)}"
                    else:
                        snippet_source = f"{row['doc_title']} — {row['body']}"
                cand_score = rank_score + (0.5 if kind == "message" else 0.25)
                if cand_score > entry["_bestSnippetScore"] and snippet_source:
                    entry["_bestSnippetScore"] = cand_score
                    entry["messageId"] = row["message_id"] or None
                    entry["role"] = row["role"] or None
                    entry["snippet"] = make_search_snippet(snippet_source, snippet_terms)

        with self._lock, self._connect() as conn:
            # 1. Fast FTS5 search with prefix matching.
            # Deduplicate to the top-ranked row per (conversation_id, kind) in SQL after all
            # filters so one long conversation with hundreds of matching turns cannot crowd out
            # other matching conversations.
            if fts_tokens:
                fts_expr = " ".join(f'"{tok.replace(chr(34), "")}"*' for tok in fts_tokens if tok)
                if fts_expr:
                    try:
                        fts_rows = conn.execute(
                            f"""
                            WITH fts_hits AS MATERIALIZED (
                                SELECT
                                    d.id AS doc_id,
                                    d.conversation_id,
                                    d.message_id,
                                    d.kind,
                                    d.role,
                                    d.title AS doc_title,
                                    d.body,
                                    c.title AS conv_title,
                                    c.model,
                                    c.created_at,
                                    c.updated_at,
                                    c.last_modified_ms,
                                    bm25(history_fts, 4.0, 1.0) AS rank
                                FROM history_fts
                                JOIN history_fts_docs d ON d.id = history_fts.rowid
                                JOIN conversations c ON c.id = d.conversation_id
                                WHERE history_fts MATCH ? AND {filter_sql}
                            ),
                            ranked AS (
                                SELECT
                                    conversation_id,
                                    message_id,
                                    kind,
                                    role,
                                    doc_title,
                                    body,
                                    conv_title,
                                    model,
                                    created_at,
                                    updated_at,
                                    last_modified_ms,
                                    rank,
                                    ROW_NUMBER() OVER (
                                        PARTITION BY conversation_id, kind
                                        ORDER BY rank ASC, doc_id DESC
                                    ) AS rn,
                                    COUNT(*) OVER (
                                        PARTITION BY conversation_id, kind
                                    ) AS kind_count
                                FROM fts_hits
                            )
                            SELECT
                                conversation_id, message_id, kind, role, doc_title, body,
                                conv_title, model, created_at, updated_at, last_modified_ms,
                                rank, kind_count
                            FROM ranked
                            WHERE rn = 1
                            """,
                            [fts_expr, *conv_params],
                        ).fetchall()
                        for r in fts_rows:
                            rank_val = float(r["rank"]) if r["rank"] is not None else 0.0
                            _record_row(r, max(0.1, -rank_val), kind_count=r["kind_count"])
                    except sqlite3.OperationalError:
                        pass

            # 2. Substring fallback on clean `history_fts_docs` text so CJK/Korean inflections,
            # mid-word snake_case substrings (e.g. `render` in `html_render`), and punctuation
            # (e.g. `v1.8.1`, `chat.lost.plus`) always match reliably without scanning base64 blobs.
            need_substring = (
                len(grouped) < clamped_limit + clamped_offset + 1
                or bool(_NON_ASCII_WORD_RE.search(clean_query))
                or any(not ch.isalnum() and not ch.isspace() for ch in clean_query)
            )
            if need_substring and raw_terms:
                like_clauses = []
                like_params: list = []
                doc_any_clauses = []
                doc_any_params: list = []
                for term in raw_terms[:6]:
                    pat = f"%{_escape_like(term.lower())}%"
                    like_clauses.append(
                        "(LOWER(d.title) LIKE ? ESCAPE '\\' OR LOWER(d.body) LIKE ? ESCAPE '\\' OR LOWER(c.title) LIKE ? ESCAPE '\\')"
                    )
                    like_params.extend([pat, pat, pat])
                    doc_any_clauses.append(
                        "(LOWER(d.title) LIKE ? ESCAPE '\\' OR LOWER(d.body) LIKE ? ESCAPE '\\')"
                    )
                    doc_any_params.extend([pat, pat])
                like_sql = " AND ".join(like_clauses)
                doc_attr_sql = f"(d.kind = 'title' OR {' OR '.join(doc_any_clauses)})"
                sub_rows = conn.execute(
                    f"""
                    WITH ranked AS (
                        SELECT
                            d.conversation_id,
                            d.message_id,
                            d.kind,
                            d.role,
                            d.title AS doc_title,
                            d.body,
                            c.title AS conv_title,
                            c.model,
                            c.created_at,
                            c.updated_at,
                            c.last_modified_ms,
                            ROW_NUMBER() OVER (
                                PARTITION BY d.conversation_id, d.kind
                                ORDER BY d.id DESC
                            ) AS rn,
                            COUNT(*) OVER (
                                PARTITION BY d.conversation_id, d.kind
                            ) AS kind_count
                        FROM history_fts_docs d
                        JOIN conversations c ON c.id = d.conversation_id
                        WHERE {filter_sql} AND {like_sql} AND {doc_attr_sql}
                    )
                    SELECT
                        conversation_id, message_id, kind, role, doc_title, body,
                        conv_title, model, created_at, updated_at, last_modified_ms,
                        kind_count
                    FROM ranked
                    WHERE rn = 1
                    """,
                    [*conv_params, *like_params, *doc_any_params],
                ).fetchall()
                for r in sub_rows:
                    _record_row(r, 1.0, kind_count=r["kind_count"])

        ordered = sorted(
            grouped.values(),
            key=lambda item: (-item["_bestScore"], -item["updatedAtMs"], item["conversationId"]),
        )
        total = len(ordered)
        page = ordered[clamped_offset : clamped_offset + clamped_limit]
        results = [
            {
                "conversationId": item["conversationId"],
                "title": item["title"],
                "model": item["model"],
                "createdAt": item["createdAt"],
                "updatedAt": item["updatedAt"],
                "updatedAtMs": item["updatedAtMs"],
                "matchedIn": item["matchedIn"],
                "messageId": item["messageId"],
                "role": item["role"],
                "snippet": item["snippet"],
                "matchCount": item["matchCount"],
            }
            for item in page
        ]
        return {
            "query": clean_query,
            "results": results,
            "total": total,
            "hasMore": clamped_offset + len(results) < total,
        }

    @staticmethod
    def _validate_fork_parent(conn, user_hash, conversation_id, parent_id):
        if parent_id is not None and not isinstance(parent_id, str):
            raise ValueError("Fork parent must be a conversation ID")
        cursor = parent_id
        visited = set()
        while cursor is not None:
            if cursor == conversation_id or cursor in visited:
                raise ValueError("Conversation fork parent would create a cycle")
            visited.add(cursor)
            row = conn.execute(
                "SELECT user_hash, forked_from_id FROM conversations WHERE id = ?",
                (cursor,),
            ).fetchone()
            if not row:
                raise KeyError(f"Fork parent conversation '{cursor}' not found")
            if row["user_hash"] != user_hash:
                raise PermissionError(f"Fork parent conversation '{cursor}' not owned by caller")
            cursor = row["forked_from_id"]

    @staticmethod
    def _append_child(conn, conversation_id, parent_id, child_id):
        row = conn.execute(
            "SELECT children_json FROM messages WHERE id = ? AND conversation_id = ?",
            (parent_id, conversation_id),
        ).fetchone()
        if not row:
            raise KeyError(f"Parent message '{parent_id}' not found in conversation '{conversation_id}'")
        try:
            children = json.loads(row["children_json"] or "[]")
        except (json.JSONDecodeError, TypeError):
            children = []
        if child_id not in children:
            children.append(child_id)
        conn.execute(
            "UPDATE messages SET children_json = ? WHERE id = ? AND conversation_id = ?",
            (json.dumps(children), parent_id, conversation_id),
        )

    @staticmethod
    def _remove_child(conn, conversation_id, parent_id, child_id):
        row = conn.execute(
            "SELECT children_json FROM messages WHERE id = ? AND conversation_id = ?",
            (parent_id, conversation_id),
        ).fetchone()
        if not row:
            return
        try:
            children = json.loads(row["children_json"] or "[]")
        except (json.JSONDecodeError, TypeError):
            children = []
        children = [c for c in children if c != child_id]
        conn.execute(
            "UPDATE messages SET children_json = ? WHERE id = ? AND conversation_id = ?",
            (json.dumps(children), parent_id, conversation_id),
        )


history_store = HistoryStore()
