"""Log of the inference requests the Spark boxes serve, read by spark.lost.plus.

The public proxy hands each inference call over as raw bytes and timestamps; one
background thread per worker parses them and writes ``requests.sqlite3``. A
failure here never reaches the caller. Credentials and prompts are not stored:
only counts and a one-way fingerprint from the request, and the reply itself for
``KEEP_DAYS`` days.
"""

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
import urllib.parse
import uuid
from collections import deque
from typing import Any

from grimoire import config
from grimoire.proxy.streaming import SSELineBuffer, extract_sse_data
from grimoire.registry import registry

logger = logging.getLogger(__name__)

DB_PATH = os.environ.get("GRIMOIRE_REQUEST_LOG_PATH", "/var/lib/grimoire/requests.sqlite3")
# Only replies from backends whose URL starts with this are kept.
BACKEND_PREFIX = "http://spark"
PATHS = {"v1/chat/completions", "v1/completions", "v1/responses", "v1/messages"}
KEEP_DAYS = 7
MAX_TEXT = 1024 * 1024
FLUSH_SECONDS = 1.0

COLUMNS = (
    "id", "started_at", "updated_at", "first_token_at", "finished_at", "state", "http_status",
    "path", "model", "backend", "response_id", "sub", "email", "name", "auth_kind",
    "user_agent", "client_ip", "peer_ip", "app", "stream", "requested_effort", "max_tokens",
    "messages", "tools", "prompt_tokens", "cached_tokens", "output_tokens", "finish_reason",
    "reasoning", "content", "tool_calls", "truncated", "error",
    "session", "history",
)


class Record:
    """One request. The event loop appends to it; the writer thread reads it."""

    def __init__(self, request, path, body, identity):
        headers = request.headers
        self.body = body
        self.chunks = deque()
        self.dropped = False
        self.buffer = SSELineBuffer(keepends=False)
        self.sse = False
        self.calls = {}
        self.stored = False
        self.failures = 0
        self.end = None  # (state, time, error), set once
        self.earlier = []  # fingerprints of the conversation before each of its later messages
        referer = urllib.parse.urlsplit(headers.get("http-referer") or headers.get("referer") or "")
        self.row: dict[str, Any] = dict.fromkeys(COLUMNS)
        self.row.update(
            id=uuid.uuid4().hex,
            started_at=time.time(),
            state="running",
            path=path,
            sub=identity.sub,
            email=identity.email,
            name=identity.name,
            auth_kind=_auth_kind(headers),
            user_agent=headers.get("user-agent"),
            client_ip=headers.get("cf-connecting-ip"),
            peer_ip=request.client.host if request.client else None,
            app=headers.get("x-title") or headers.get("x-app") or headers.get("originator")
            or (f"{referer.scheme}://{referer.netloc}" if referer.netloc else None),
            reasoning="", content="", truncated=0,
        )

    def respond(self, status, headers, backend):
        self.sse = headers.get("content-type", "").startswith("text/event-stream")
        self.row["http_status"] = status
        self.row["backend"] = backend  # None when the manager answered itself

    def feed(self, chunk):
        if not self.dropped:
            self.chunks.append((time.time(), chunk))

    def finish(self, state, error=None):
        if self.end is None:
            self.end = (state, time.time(), error)

    # Everything below runs on the writer thread.

    def absorb(self):
        """Parse what arrived since the last call. Returns False if this is not Spark's request."""
        row, ended = self.row, self.end
        if self.body is not None:
            self._read_request(self.body)
            self.body = None
        backend = row["backend"]
        target = backend if backend is not None else self.target
        if not target.startswith(BACKEND_PREFIX):
            return False
        while self.chunks:
            at, chunk = self.chunks.popleft()
            if self.sse:
                for line in self.buffer.feed(chunk):
                    data = extract_sse_data(line, skip_done=False)
                    if data is not None:
                        self._read_event(data, at)
            else:
                self.buffer.append_raw(chunk)
        if ended:
            rest = self.buffer.flush()
            if rest is not None:
                if not self.sse:
                    self._read_event(rest, None)
                else:
                    data = extract_sse_data(rest, skip_done=False)
                    if data is not None:
                        self._read_event(data, ended[1])
            state, row["finished_at"], error = ended
            if state == "cancelled" and row["finish_reason"]:
                state = "done"  # many clients hang up as soon as the reply is complete
            row["error"] = row["error"] or error
            if state == "done" and (row["error"] or (row["http_status"] or 200) >= 400):
                state = "error"
            row["state"] = state
        row["updated_at"] = time.time()
        row["tool_calls"] = json.dumps(list(self.calls.values()), ensure_ascii=False) if self.calls else None
        return True

    def _read_request(self, body):
        self.target = ""
        try:
            data = json.loads(body)
        except ValueError:
            return
        if not isinstance(data, dict):
            return
        row = self.row
        requested = data.get("model")
        name = registry.resolve(requested) if requested else None
        self.target = (registry.get(name) or {}).get("remote-url") or "" if name else ""
        row["model"] = name or requested
        row["stream"] = int(bool(data.get("stream")))
        row["max_tokens"] = _int(data.get("max_completion_tokens") or data.get("max_tokens") or data.get("max_output_tokens"))
        kwargs = _dict(data.get("chat_template_kwargs"))
        effort = (data.get("reasoning_effort") or _dict(data.get("reasoning")).get("effort")
                  or _dict(data.get("output_config")).get("effort") or kwargs.get("reasoning_effort"))
        row["requested_effort"] = str(effort) if effort else None
        turns = data.get("messages", data.get("input"))
        *self.earlier, row["history"] = _fingerprints(row["sub"], turns) or [None]
        row["messages"] = len(turns) if isinstance(turns, list) else None
        row["tools"] = len(data["tools"]) if isinstance(data.get("tools"), list) else 0

    def _read_event(self, raw, at):
        try:
            data = json.loads(raw)
        except ValueError:
            return
        if not isinstance(data, dict):
            return
        row, kind = self.row, data.get("type")
        if isinstance(kind, str) and kind.startswith("response."):
            self._read_responses(data, kind, at)
        elif isinstance(kind, str) and kind in _MESSAGE_EVENTS:
            self._read_messages(data, kind, at)
        else:
            row["response_id"] = row["response_id"] or data.get("id")
            self._usage(data.get("usage"))
            for choice in _dicts(data.get("choices")):
                part = _dict(choice.get("delta") or choice.get("message"))
                self._text("reasoning", part.get("reasoning_content") or part.get("reasoning"), at)
                self._text("content", part.get("content") or choice.get("text"), at)
                for i, call in enumerate(_dicts(part.get("tool_calls"))):
                    fn = _dict(call.get("function"))
                    self._call(call.get("index", i), fn.get("name"), fn.get("arguments"), at)
                row["finish_reason"] = choice.get("finish_reason") or row["finish_reason"]
            if data.get("object") == "response":
                self._read_output(data)
            elif kind == "message":
                self._read_message(data)
        error = data.get("error")
        if error:
            row["error"] = str(_dict(error).get("message") or error)[:2000]
        elif (row["http_status"] or 200) >= 400 and data.get("detail"):
            row["error"] = str(data["detail"])[:2000]

    def _read_responses(self, data, kind, at):
        if kind == "response.output_text.delta":
            self._text("content", data.get("delta"), at)
        elif kind in ("response.reasoning_text.delta", "response.reasoning_summary_text.delta"):
            self._text("reasoning", data.get("delta"), at)
        elif kind == "response.output_item.done":
            item = _dict(data.get("item"))
            if item.get("type") == "function_call":
                self._call(data.get("output_index"), item.get("name"), item.get("arguments"), at)
        response = _dict(data.get("response"))
        if response:
            self.row["response_id"] = response.get("id") or self.row["response_id"]
            self._usage(response.get("usage"))
            if kind in ("response.completed", "response.incomplete", "response.failed"):
                self.row["finish_reason"] = _dict(response.get("incomplete_details")).get("reason") or response.get("status")
            if response.get("error"):
                self.row["error"] = str(_dict(response["error"]).get("message") or response["error"])[:2000]

    def _read_output(self, data):
        for i, item in enumerate(_dicts(data.get("output"))):
            if item.get("type") == "function_call":
                self._call(i, item.get("name"), item.get("arguments"), None)
            field = "reasoning" if item.get("type") == "reasoning" else "content"
            for part in _dicts(item.get("content")):
                self._text(field, part.get("text"), None)
        self.row["finish_reason"] = _dict(data.get("incomplete_details")).get("reason") or data.get("status")

    def _read_messages(self, data, kind, at):
        if kind == "message_start":
            message = _dict(data.get("message"))
            self.row["response_id"] = message.get("id")
            self._usage(message.get("usage"))
        elif kind == "content_block_start":
            block = _dict(data.get("content_block"))
            if block.get("type") == "tool_use":
                self._call(data.get("index"), block.get("name"), "", at)
        elif kind == "content_block_delta":
            delta = _dict(data.get("delta"))
            self._text("content", delta.get("text"), at)
            self._text("reasoning", delta.get("thinking"), at)
            if delta.get("partial_json"):
                self._call(data.get("index"), None, delta["partial_json"], at)
        elif kind == "message_delta":
            self.row["finish_reason"] = _dict(data.get("delta")).get("stop_reason") or self.row["finish_reason"]
            self._usage(data.get("usage"))

    def _read_message(self, data):
        for i, block in enumerate(_dicts(data.get("content"))):
            self._text("content", block.get("text"), None)
            self._text("reasoning", block.get("thinking"), None)
            if block.get("type") == "tool_use":
                self._call(i, block.get("name"), json.dumps(block.get("input"), ensure_ascii=False), None)
        self.row["finish_reason"] = data.get("stop_reason")

    def _usage(self, usage):
        if not isinstance(usage, dict):
            return
        row = self.row
        details = _dict(usage.get("prompt_tokens_details") or usage.get("input_tokens_details"))
        cached = _int(usage.get("cache_read_input_tokens", details.get("cached_tokens", usage.get("cached_tokens"))))
        prompt = _int(usage.get("prompt_tokens", usage.get("input_tokens")))
        if prompt is not None and "cache_read_input_tokens" in usage:
            # Anthropic counts cached and newly cached prompt tokens apart from input_tokens.
            prompt += (cached or 0) + (_int(usage.get("cache_creation_input_tokens")) or 0)
        output = _int(usage.get("completion_tokens", usage.get("output_tokens")))
        for key, value in (("prompt_tokens", prompt), ("cached_tokens", cached), ("output_tokens", output)):
            if value is not None:
                row[key] = value

    def _text(self, field, text, at):
        if not isinstance(text, str) or not text:
            return
        self._first(at)
        room = MAX_TEXT - len(self.row[field])
        if len(text) > room:
            self.row["truncated"] = 1
        self.row[field] += text[:max(room, 0)]

    def _call(self, index, name, arguments, at):
        self._first(at)
        call = self.calls.setdefault(index, {"name": "", "arguments": ""})
        call["name"] = name or call["name"]
        room = MAX_TEXT - len(call["arguments"])
        call["arguments"] += (arguments or "")[:max(room, 0)] if isinstance(arguments, (str, type(None))) else ""

    def _first(self, at):
        if at is not None and self.row["first_token_at"] is None:
            self.row["first_token_at"] = at


_MESSAGE_EVENTS = {"message_start", "content_block_start", "content_block_delta", "content_block_stop",
                   "message_delta", "message_stop", "ping"}


def _fingerprints(sub, turns):
    """A hash of the conversation up to and including each message.

    Clients resend the whole conversation, so a request continues the one whose last
    fingerprint is among its own earlier ones. System messages are left out: they carry
    the date and the like, and change within a conversation.
    """
    if isinstance(turns, str):
        turns = [{"role": "user", "content": turns}]
    hashes, last = [], str(sub)
    for turn in _dicts(turns):
        if turn.get("role") not in ("system", "developer"):
            last = hashlib.sha256((last + json.dumps(_plain(turn), sort_keys=True)).encode()).hexdigest()
            hashes.append(last)
    return hashes


def _plain(value):
    """Without what Claude Code changes on a resent message: its cache marker, and text as a list or a string."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items() if key != "cache_control"}
    if isinstance(value, list):
        value = [_plain(item) for item in value]
        if len(value) == 1 and isinstance(value[0], dict) and value[0].keys() == {"type", "text"}:
            return value[0]["text"]
    return value


def _dict(value):
    return value if isinstance(value, dict) else {}


def _dicts(value):
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _int(value):
    return value if type(value) is int else None


def _auth_kind(headers):
    if config.INTERNAL_SECRET_HEADER in headers:
        return "chat-server"
    if "authorization" in headers:
        return "bearer"
    if "x-api-key" in headers:
        return "x-api-key"
    return "browser session"


class RequestLog:
    """Open records of this worker and the thread that writes them."""

    def __init__(self, path=DB_PATH):
        self.path = path
        self._open = []
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self._pruned = 0.0

    def start(self, request, path, body, identity):
        """Begin logging this call, or return None when it is not an inference call."""
        if (request.method != "POST" or path.rstrip("/") not in PATHS
                or request.headers.get("x-grimoire-cache-warm") == "1"):
            return None
        try:
            record = Record(request, path.rstrip("/"), body, identity)
            with self._lock:
                self._open.append(record)
                if self._thread is None:
                    self._thread = threading.Thread(target=self._run, name="request-log", daemon=True)
                    self._thread.start()
            self._wake.set()
            return record
        except Exception:
            logger.exception("request log: could not start a record")
            return None

    def _run(self):
        conn = None
        while True:
            self._wake.wait()
            self._wake.clear()
            while self._open:
                try:
                    if conn is None:
                        conn = self._connect()
                    self.flush(conn)
                except Exception:
                    logger.exception("request log: write failed")
                    conn = None
                time.sleep(FLUSH_SECONDS)

    def flush(self, conn):
        with self._lock:
            records = list(self._open)
        closed = []
        try:
            for record in records:
                ended = record.end is not None
                try:
                    ours = record.absorb()
                    if ours:
                        self._save(conn, record)
                    elif record.stored:
                        conn.execute("DELETE FROM requests WHERE id = ?", (record.row["id"],))
                        record.stored = False
                except Exception:
                    # Retry a busy database a few times, then let the record go.
                    record.failures += 1
                    logger.exception("request log: record %s", record.row["id"])
                    ended = ended and record.failures > 5
                # A call that names no Spark model may still be routed there ("default"),
                # so it is dropped only once its backend is known.
                elsewhere = not (record.row["backend"] or BACKEND_PREFIX).startswith(BACKEND_PREFIX)
                if ended or elsewhere or record.row["backend"] == "":
                    record.dropped = True
                    record.chunks.clear()
                    closed.append(record)
            if time.time() - self._pruned > 3600:
                self._pruned = time.time()
                conn.execute("DELETE FROM requests WHERE started_at < ?", (time.time() - KEEP_DAYS * 86400,))
        finally:
            with self._lock:
                self._open = [record for record in self._open if record not in closed]

    def _session(self, conn, record):
        """The session of the longest earlier request this one continues, or a new one."""
        row, order = record.row, {history: i for i, history in enumerate(record.earlier)}
        found = conn.execute(f"""SELECT history, started_at, session FROM requests
            WHERE history IN ({','.join('?' * len(order))}) AND started_at < ?""", [*order, row["started_at"]])
        return max(((order[history], at, session) for history, at, session in found), default=(row["id"],))[-1]

    def _save(self, conn, record):
        # Asked again until found: another worker may not have written the earlier request yet.
        if record.row["session"] in (None, record.row["id"]) and record.row["history"]:
            record.row["session"] = self._session(conn, record)
        marks = ",".join("?" * len(COLUMNS))
        conn.execute(f"INSERT OR REPLACE INTO requests ({','.join(COLUMNS)}) VALUES ({marks})",
                     [record.row[column] for column in COLUMNS])
        record.stored = True

    def _connect(self):
        # Replies are private: only the state directory's owner may read them.
        if not os.path.exists(self.path):
            os.close(os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600))
            owner = os.stat(os.path.dirname(self.path))
            if os.geteuid() == 0:
                os.chown(self.path, owner.st_uid, owner.st_gid)
        conn = sqlite3.connect(self.path, timeout=5, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(f"CREATE TABLE IF NOT EXISTS requests ({', '.join(COLUMNS)}, PRIMARY KEY (id))")
        have = {column[1] for column in conn.execute("PRAGMA table_info(requests)")}
        for column in ("session", "history"):
            if column not in have:
                try:
                    conn.execute(f"ALTER TABLE requests ADD COLUMN {column}")
                except sqlite3.OperationalError as error:
                    if "duplicate column" not in str(error):  # another worker added it first
                        raise
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_requests_{column} ON requests({column})")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_requests_started ON requests(started_at)")
        return conn


request_log = RequestLog()
