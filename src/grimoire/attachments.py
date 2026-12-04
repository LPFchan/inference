"""Server-side file attachment storage, conversation file registry, and `attachment_read` tool."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import html.parser
import io
import json
import logging
import os
import re
import shutil
import subprocess
import time
import uuid
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

logger = logging.getLogger(__name__)

DEFAULT_ATTACHMENTS_DIR = os.environ.get("GRIMOIRE_ATTACHMENTS_DIR", "/var/lib/grimoire/attachments")
FALLBACK_ATTACHMENTS_DIR = os.path.expanduser("~/.local/share/grimoire/attachments")

MAX_ATTACHMENT_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MiB
DEFAULT_MIN_FREE_DISK_BYTES = 512 * 1024 * 1024  # 512 MiB reserve on state mount
INLINE_ATTACHMENT_MAX_CHARS = 32_768
MAX_XML_UNCOMPRESSED_BYTES = 50 * 1024 * 1024

DEFAULT_ATTACHMENT_TTL_DAYS = 30.0
ATTACHMENT_ORPHAN_GRACE_SECONDS = 24 * 3600
ATTACHMENT_TMP_STALE_SECONDS = 3600
ATTACHMENT_GC_INITIAL_DELAY_SECONDS = 30.0
ATTACHMENT_GC_INTERVAL_SECONDS = 6 * 3600
_DISK_CHECK_STRIDE_BYTES = 4 * 1024 * 1024


class AttachmentStorageError(ValueError):
    """Raised when an attachment upload violates size or disk-space limits."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _format_size_limit(limit_bytes: int) -> str:
    if limit_bytes >= 1024 * 1024 and limit_bytes % (1024 * 1024) == 0:
        return f"{limit_bytes // (1024 * 1024)} MB"
    if limit_bytes >= 1024 * 1024:
        return f"{limit_bytes / (1024 * 1024):.1f} MB"
    return f"{limit_bytes} bytes"


def configured_max_upload_bytes() -> int:
    raw = os.environ.get("GRIMOIRE_ATTACHMENT_MAX_BYTES", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return MAX_ATTACHMENT_UPLOAD_BYTES


def configured_min_free_disk_bytes() -> int:
    raw = os.environ.get("GRIMOIRE_ATTACHMENT_MIN_FREE_BYTES", "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 0:
                return val
        except ValueError:
            pass
    return DEFAULT_MIN_FREE_DISK_BYTES


def configured_ttl_days() -> float:
    raw = os.environ.get("GRIMOIRE_ATTACHMENT_TTL_DAYS", "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return DEFAULT_ATTACHMENT_TTL_DAYS

ATTACHMENT_READ_TOOL_NAME = "attachment_read"
ATTACHMENT_READ_DEFAULT_LIMIT = 20_000
ATTACHMENT_READ_MAX_LIMIT = 40_000

_FILE_ID_RE = re.compile(r"^attf_[0-9a-f]{32}$")
_SAFE_USER_HASH_RE = re.compile(r"^[0-9a-fA-F_-]{8,128}$")
_RTF_HEADER_RE = re.compile(r"^\s*\ufeff?\{\\rtf(?![a-zA-Z])")
_BRACE_OR_ESC_RE = re.compile(r"[\\{}]")
_RTF_TOKEN_RE = re.compile(
    r"([{}])"
    r"|\\([a-zA-Z]+)(-?\d+)? ?"
    r"|\\'([0-9a-fA-F]{2})"
    r"|\\([\s\S])"
    r"|([^\\{}\r\n]+)"
    r"|([\r\n]+)"
)
_FALLBACK_WORD_RE = re.compile(r"\\[a-zA-Z]+-?\d* ?")
_HEX_ESC_RE = re.compile(r"\\'[0-9a-fA-F]{2}")

_RTF_SKIP_DESTINATIONS = frozenset({
    "fonttbl",
    "colortbl",
    "stylesheet",
    "info",
    "pict",
    "shppict",
    "nonshppict",
    "object",
    "objdata",
    "objclass",
    "objname",
    "listtable",
    "listoverridetable",
    "revtbl",
    "rsidtbl",
    "generator",
    "themedata",
    "colorschememapping",
    "datastore",
    "latentstyles",
    "mmathPr",
    "pgdsctbl",
    "xmlnstbl",
    "header",
    "footer",
    "headerl",
    "headerr",
    "headerf",
    "footerl",
    "footerr",
    "footerf",
    "ftnsep",
    "ftnsepc",
    "aftnsep",
    "aftnsepc",
    "bkmkstart",
    "bkmkend",
    "xe",
    "rxe",
    "tc",
    "fldinst",
    "picprop",
    "blipuid",
    "panose",
    "lsdlockedexcept",
    "datafield",
    "filetbl",
    "pgptbl",
})

_RTF_CODEPAGE_TO_ENCODING: dict[int, str] = {
    874: "cp874",
    932: "cp932",
    936: "cp936",
    949: "cp949",
    950: "cp950",
    1250: "cp1250",
    1251: "cp1251",
    1252: "cp1252",
    1253: "cp1253",
    1254: "cp1254",
    1255: "cp1255",
    1256: "cp1256",
    1257: "cp1257",
    1258: "cp1258",
    10000: "mac_roman",
    65001: "utf-8",
}

_RTF_MIMES = frozenset({"text/rtf", "application/rtf", "application/x-rtf"})

ATTACHMENT_READ_TOOL_DEFINITION: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ATTACHMENT_READ_TOOL_NAME,
        "description": (
            "Read or search the contents of a file attached to this conversation "
            "(referenced by an attachment://file_N handle). Automatically extracts "
            "readable text from rich documents (RTF, DOCX, ODT, HTML, PDF when supported) "
            "and returns paginated slices of large files."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "uri": {
                    "type": "string",
                    "description": "Attachment handle from the conversation, e.g. 'attachment://file_1'.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["text", "raw", "search"],
                    "description": (
                        "'text' (default) extracts readable text; 'raw' reads raw UTF-8 text without "
                        "format extraction; 'search' finds matching lines for 'query'."
                    ),
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "0-based character offset for pagination (default 0).",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": ATTACHMENT_READ_MAX_LIMIT,
                    "description": f"Maximum characters to return (default {ATTACHMENT_READ_DEFAULT_LIMIT}).",
                },
                "query": {
                    "type": "string",
                    "description": "Case-insensitive substring to search for when mode='search'.",
                },
            },
            "required": ["uri"],
            "additionalProperties": False,
        },
    },
}


def is_attachment_read_tool(name: str) -> bool:
    return name == ATTACHMENT_READ_TOOL_NAME


def looks_like_rtf(content: str) -> bool:
    return bool(_RTF_HEADER_RE.match(content[:64]))


def is_rtf_attachment(
    name: str | None,
    mime_type: str | None,
    content: str | None = None,
) -> bool:
    lower_name = (name or "").strip().lower()
    lower_mime = (mime_type or "").strip().lower().split(";", 1)[0].strip()
    is_meta = lower_name.endswith(".rtf") or lower_mime in _RTF_MIMES
    if content is None:
        return is_meta
    return is_meta and looks_like_rtf(content)


def rtf_to_plain_text(src: str) -> str:
    """Extract readable plain text from an RTF document, fast-skipping \\pict/\\objdata hex dumps."""
    if not looks_like_rtf(src):
        return src

    n = len(src)
    i = 0
    uc = 1
    ignorable = False
    at_group_start = False
    encoding = "cp1252"
    pending_high_surrogate: int | None = None

    stack: list[int] = []
    out: list[str] = []
    pending_bytes = bytearray()

    def flush_bytes() -> None:
        if pending_bytes:
            try:
                out.append(pending_bytes.decode(encoding, errors="replace"))
            except LookupError:
                out.append(pending_bytes.decode("cp1252", errors="replace"))
            pending_bytes.clear()

    def skip_current_group() -> None:
        nonlocal i, uc, ignorable, at_group_start, pending_high_surrogate
        flush_bytes()
        pending_high_surrogate = None
        depth = 1
        while i < n and depth > 0:
            m = _BRACE_OR_ESC_RE.search(src, i)
            if not m:
                i = n
                break
            ch = m.group(0)
            i = m.end()
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            else:
                if i < n:
                    if src.startswith("bin", i) and i + 3 < n and (
                        src[i + 3].isdigit() or src[i + 3] == "-"
                    ):
                        j = i + 3
                        if src[j] == "-":
                            j += 1
                        num_start = j
                        while j < n and src[j].isdigit():
                            j += 1
                        if j > num_start:
                            count = int(src[i + 3 : j])
                            if j < n and src[j] == " ":
                                j += 1
                            i = min(n, j + max(0, count))
                            continue
                    i += 1
        if stack:
            uc = stack.pop()
        ignorable = False
        at_group_start = False

    while i < n:
        m = _RTF_TOKEN_RE.match(src, i)
        if not m:
            i += 1
            continue
        i = m.end()
        brace, word, param_str, hexbyte, esc, text, nl = m.groups()

        if brace == "{":
            flush_bytes()
            pending_high_surrogate = None
            stack.append(uc)
            ignorable = False
            at_group_start = True
            continue

        if brace == "}":
            flush_bytes()
            pending_high_surrogate = None
            if stack:
                uc = stack.pop()
            ignorable = False
            at_group_start = False
            continue

        if nl is not None:
            continue

        if word is not None:
            was_group_start = at_group_start
            was_ignorable = ignorable
            ignorable = False
            at_group_start = False

            if was_ignorable or (was_group_start and word in _RTF_SKIP_DESTINATIONS):
                skip_current_group()
                continue

            if word == "u" and param_str is not None:
                flush_bytes()
                cp = int(param_str)
                if cp < 0:
                    cp += 65536
                if 0xD800 <= cp <= 0xDBFF:
                    pending_high_surrogate = cp
                elif 0xDC00 <= cp <= 0xDFFF:
                    if pending_high_surrogate is not None:
                        combined = (
                            0x10000
                            + ((pending_high_surrogate - 0xD800) << 10)
                            + (cp - 0xDC00)
                        )
                        out.append(chr(combined))
                        pending_high_surrogate = None
                elif 0 <= cp <= 0x10FFFF:
                    pending_high_surrogate = None
                    out.append(chr(cp))
                else:
                    pending_high_surrogate = None

                rem = uc
                while rem > 0 and i < n:
                    ch = src[i]
                    if ch in ("\r", "\n"):
                        i += 1
                        continue
                    if ch in ("{", "}"):
                        break
                    if ch == "\\":
                        hm = _HEX_ESC_RE.match(src, i)
                        if hm:
                            i = hm.end()
                        else:
                            wm = _FALLBACK_WORD_RE.match(src, i)
                            if wm:
                                i = wm.end()
                            else:
                                i = min(n, i + 2)
                    else:
                        i += 1
                    rem -= 1
                continue

            pending_high_surrogate = None
            if word == "ansicpg" and param_str is not None:
                mapped = _RTF_CODEPAGE_TO_ENCODING.get(int(param_str))
                if mapped:
                    encoding = mapped
            elif word == "mac":
                encoding = "mac_roman"
            elif word == "uc" and param_str is not None:
                uc = max(0, int(param_str))
            elif word == "bin" and param_str is not None:
                i = min(n, i + max(0, int(param_str)))
            elif word in ("par", "line", "row"):
                flush_bytes()
                out.append("\n")
            elif word in ("sect", "page"):
                flush_bytes()
                out.append("\n\n")
            elif word in ("tab", "cell"):
                flush_bytes()
                out.append("\t")
            elif word == "emdash":
                flush_bytes()
                out.append("\u2014")
            elif word == "endash":
                flush_bytes()
                out.append("\u2013")
            elif word == "lquote":
                flush_bytes()
                out.append("\u2018")
            elif word == "rquote":
                flush_bytes()
                out.append("\u2019")
            elif word == "ldblquote":
                flush_bytes()
                out.append("\u201c")
            elif word == "rdblquote":
                flush_bytes()
                out.append("\u201d")
            elif word == "bullet":
                flush_bytes()
                out.append("\u2022")
            elif word in ("enspace", "emspace", "qmspace"):
                flush_bytes()
                out.append(" ")
            continue

        if hexbyte is not None:
            pending_high_surrogate = None
            pending_bytes.append(int(hexbyte, 16))
            ignorable = False
            at_group_start = False
            continue

        if esc is not None:
            pending_high_surrogate = None
            if esc == "*":
                ignorable = True
            elif esc in ("\\", "{", "}"):
                flush_bytes()
                out.append(esc)
                ignorable = False
                at_group_start = False
            elif esc == "~":
                flush_bytes()
                out.append("\u00a0")
                ignorable = False
                at_group_start = False
            elif esc == "_":
                flush_bytes()
                out.append("-")
                ignorable = False
                at_group_start = False
            elif esc in ("\r", "\n"):
                if esc == "\r" and i < n and src[i] == "\n":
                    i += 1
                flush_bytes()
                out.append("\n")
                ignorable = False
                at_group_start = False
            else:
                ignorable = False
                at_group_start = False
            continue

        if text is not None:
            pending_high_surrogate = None
            if ignorable:
                skip_current_group()
                continue
            flush_bytes()
            at_group_start = False
            out.append(text)

    flush_bytes()
    return "".join(out).strip()


class _HtmlTextExtractor(html.parser.HTMLParser):
    _SKIP_TAGS = frozenset({"script", "style", "noscript"})
    _BLOCK_TAGS = frozenset({
        "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
        "section", "article", "blockquote", "pre", "hr",
    })

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in self._SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and lower == "br":
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and lower in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [line.strip() for line in raw.splitlines()]
        collapsed: list[str] = []
        blank = False
        for line in lines:
            if not line:
                if not blank and collapsed:
                    collapsed.append("")
                blank = True
            else:
                collapsed.append(line)
                blank = False
        return "\n".join(collapsed).strip()


def _extract_docx_text(raw_bytes: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        info = zf.getinfo("word/document.xml")
        if info.file_size > MAX_XML_UNCOMPRESSED_BYTES:
            raise ValueError("DOCX document.xml exceeds size limit")
        xml_bytes = zf.read(info)
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag != "p":
            continue
        runs: list[str] = []
        for child in elem.iter():
            ctag = child.tag.rsplit("}", 1)[-1]
            if ctag == "t" and child.text:
                runs.append(child.text)
            elif ctag == "tab":
                runs.append("\t")
            elif ctag in ("br", "cr"):
                runs.append("\n")
        line = "".join(runs).strip()
        if line:
            paragraphs.append(line)
    return "\n\n".join(paragraphs)


def _extract_odt_text(raw_bytes: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        info = zf.getinfo("content.xml")
        if info.file_size > MAX_XML_UNCOMPRESSED_BYTES:
            raise ValueError("ODT content.xml exceeds size limit")
        xml_bytes = zf.read(info)
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag in ("p", "h"):
            text = "".join(elem.itertext()).strip()
            if text:
                paragraphs.append(text)
    return "\n\n".join(paragraphs)


def _extract_pdf_text(raw_bytes: bytes) -> str | None:
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        proc = subprocess.run(
            [pdftotext, "-layout", "-", "-"],
            input=raw_bytes,
            capture_output=True,
            timeout=20,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.decode("utf-8", errors="replace").strip()
    return None


def extract_readable_text(raw_bytes: bytes, *, name: str, mime_type: str) -> tuple[str, str]:
    """Return `(extracted_text, note)` from raw attachment bytes."""
    lower_name = name.strip().lower()
    lower_mime = mime_type.strip().lower().split(";", 1)[0].strip()

    if lower_name.endswith(".rtf") or lower_mime in _RTF_MIMES or raw_bytes.lstrip()[:5] == b"{\\rtf":
        decoded = raw_bytes.decode("latin-1", errors="replace")
        if looks_like_rtf(decoded):
            return rtf_to_plain_text(decoded), "extracted from RTF"

    if lower_name.endswith(".docx") or lower_mime == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        try:
            return _extract_docx_text(raw_bytes), "extracted from DOCX"
        except Exception as exc:
            return f"[Could not extract text from DOCX '{name}': {exc}]", "error"

    if lower_name.endswith(".odt") or lower_mime == "application/vnd.oasis.opendocument.text":
        try:
            return _extract_odt_text(raw_bytes), "extracted from ODT"
        except Exception as exc:
            return f"[Could not extract text from ODT '{name}': {exc}]", "error"

    if lower_name.endswith(".pdf") or lower_mime == "application/pdf" or raw_bytes[:5] == b"%PDF-":
        extracted = _extract_pdf_text(raw_bytes)
        if extracted is not None:
            return extracted, "extracted from PDF"
        return (
            f"[Binary PDF file '{name}' ({len(raw_bytes):,} bytes): server-side PDF text extraction "
            "is unavailable in this environment.]",
            "binary",
        )

    if lower_name.endswith((".html", ".htm")) or lower_mime in ("text/html", "application/xhtml+xml"):
        parser = _HtmlTextExtractor()
        parser.feed(raw_bytes.decode("utf-8", errors="replace"))
        return parser.get_text(), "extracted from HTML"

    # Reject obvious binary payloads instead of returning replacement-char garbage.
    sample = raw_bytes[:8192]
    if b"\x00" in sample:
        return (
            f"[Binary file '{name}' ({len(raw_bytes):,} bytes, mime='{mime_type}') cannot be read as plain text.]",
            "binary",
        )

    return raw_bytes.decode("utf-8", errors="replace"), "plain text"


def sanitize_filename(name: str | None) -> str:
    cleaned = os.path.basename((name or "").replace("\\", "/")).strip()
    cleaned = "".join(ch for ch in cleaned if ch >= " " and ch != "\x7f")
    return cleaned[:255] or "attachment"


def _safe_user_bucket(user_hash: str) -> str:
    trimmed = (user_hash or "").strip()
    if _SAFE_USER_HASH_RE.fullmatch(trimmed):
        return trimmed
    return hashlib.sha256(trimmed.encode("utf-8")).hexdigest()


def _validate_file_id(file_id: str) -> bool:
    return bool(isinstance(file_id, str) and _FILE_ID_RE.fullmatch(file_id))


class AttachmentStore:
    """Per-user on-disk storage for linked file attachments."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self._explicit_dir = Path(base_dir) if base_dir is not None else None
        self._resolved_dir: Path | None = None

    @property
    def base_dir(self) -> Path:
        if self._resolved_dir is not None:
            return self._resolved_dir
        if self._explicit_dir is not None:
            self._explicit_dir.mkdir(parents=True, exist_ok=True)
            self._resolved_dir = self._explicit_dir
            return self._resolved_dir
        for candidate in (Path(DEFAULT_ATTACHMENTS_DIR), Path(FALLBACK_ATTACHMENTS_DIR)):
            try:
                candidate.mkdir(parents=True, exist_ok=True)
                self._resolved_dir = candidate
                return candidate
            except OSError:
                continue
        raise RuntimeError("No writable directory available for attachment storage")

    def _user_dir(self, user_hash: str) -> Path:
        d = self.base_dir / _safe_user_bucket(user_hash)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _paths(self, user_hash: str, file_id: str) -> tuple[Path, Path]:
        if not _validate_file_id(file_id):
            raise ValueError("Invalid attachment fileId")
        d = self._user_dir(user_hash)
        return d / f"{file_id}.bin", d / f"{file_id}.json"

    def check_space_for(self, user_dir: Path, required_bytes: int) -> None:
        min_free = configured_min_free_disk_bytes()
        try:
            free = shutil.disk_usage(user_dir).free
        except OSError:
            return
        if required_bytes > free or (free - required_bytes) < min_free:
            free_mib = free / (1024 * 1024)
            raise AttachmentStorageError(
                f"Not enough free disk space to store attachment ({free_mib:.0f} MiB free).",
                status_code=507,
            )

    def _build_meta(self, file_id: str, name: str, mime_type: str, size_bytes: int) -> dict[str, Any]:
        created_at = int(time.time() * 1000)
        ttl_days = configured_ttl_days()
        meta: dict[str, Any] = {
            "fileId": file_id,
            "name": sanitize_filename(name),
            "mimeType": (mime_type or "application/octet-stream").strip() or "application/octet-stream",
            "sizeBytes": size_bytes,
            "createdAt": created_at,
        }
        if ttl_days > 0:
            meta["retentionDays"] = int(ttl_days) if ttl_days.is_integer() else ttl_days
            meta["expiresAt"] = created_at + int(ttl_days * 86400 * 1000)
        return meta

    def save_bytes(
        self,
        user_hash: str,
        *,
        name: str,
        mime_type: str,
        data: bytes,
    ) -> dict[str, Any]:
        max_bytes = configured_max_upload_bytes()
        if len(data) > max_bytes:
            raise AttachmentStorageError(
                f"Attachment exceeds maximum size of {_format_size_limit(max_bytes)}",
                status_code=413,
            )
        file_id = f"attf_{uuid.uuid4().hex}"
        bin_path, meta_path = self._paths(user_hash, file_id)
        self.check_space_for(bin_path.parent, len(data))
        meta = self._build_meta(file_id, name, mime_type, len(data))
        tmp_bin = bin_path.with_suffix(".bin.tmp")
        tmp_meta = meta_path.with_suffix(".json.tmp")
        try:
            tmp_bin.write_bytes(data)
            tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
            os.replace(tmp_bin, bin_path)
            os.replace(tmp_meta, meta_path)
        except OSError as exc:
            tmp_bin.unlink(missing_ok=True)
            tmp_meta.unlink(missing_ok=True)
            if exc.errno == errno.ENOSPC:
                raise AttachmentStorageError(
                    "Not enough free disk space to store attachment.",
                    status_code=507,
                ) from exc
            raise
        except Exception:
            tmp_bin.unlink(missing_ok=True)
            tmp_meta.unlink(missing_ok=True)
            raise
        return meta

    async def save_async_stream(
        self,
        user_hash: str,
        *,
        name: str,
        mime_type: str,
        chunks: AsyncIterator[bytes],
        expected_bytes: int | None = None,
    ) -> dict[str, Any]:
        max_bytes = configured_max_upload_bytes()
        if expected_bytes is not None and expected_bytes > max_bytes:
            raise AttachmentStorageError(
                f"Attachment exceeds maximum size of {_format_size_limit(max_bytes)}",
                status_code=413,
            )
        file_id = f"attf_{uuid.uuid4().hex}"
        bin_path, meta_path = self._paths(user_hash, file_id)
        self.check_space_for(bin_path.parent, max(0, expected_bytes or 0))
        tmp_bin = bin_path.with_suffix(".bin.tmp")
        tmp_meta = meta_path.with_suffix(".json.tmp")
        total = 0
        next_disk_check = _DISK_CHECK_STRIDE_BYTES
        try:
            with tmp_bin.open("wb") as fh:
                async for chunk in chunks:
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_bytes:
                        raise AttachmentStorageError(
                            f"Attachment exceeds maximum size of {_format_size_limit(max_bytes)}",
                            status_code=413,
                        )
                    if total >= next_disk_check:
                        self.check_space_for(bin_path.parent, 0)
                        next_disk_check = total + _DISK_CHECK_STRIDE_BYTES
                    fh.write(chunk)
            self.check_space_for(bin_path.parent, 0)
            meta = self._build_meta(file_id, name, mime_type, total)
            tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
            os.replace(tmp_bin, bin_path)
            os.replace(tmp_meta, meta_path)
            return meta
        except OSError as exc:
            tmp_bin.unlink(missing_ok=True)
            tmp_meta.unlink(missing_ok=True)
            if exc.errno == errno.ENOSPC:
                raise AttachmentStorageError(
                    "Not enough free disk space to store attachment.",
                    status_code=507,
                ) from exc
            raise
        except Exception:
            tmp_bin.unlink(missing_ok=True)
            tmp_meta.unlink(missing_ok=True)
            raise

    def save_text(
        self,
        user_hash: str,
        *,
        name: str,
        mime_type: str,
        text: str,
    ) -> dict[str, Any]:
        return self.save_bytes(
            user_hash,
            name=name,
            mime_type=mime_type,
            data=text.encode("utf-8"),
        )

    def get_meta(self, user_hash: str, file_id: str) -> dict[str, Any] | None:
        if not _validate_file_id(file_id):
            return None
        bin_path, meta_path = self._paths(user_hash, file_id)
        if not bin_path.is_file() or not meta_path.is_file():
            return None
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def get_file_path(self, user_hash: str, file_id: str) -> tuple[Path, dict[str, Any]] | None:
        meta = self.get_meta(user_hash, file_id)
        if meta is None:
            return None
        bin_path, _ = self._paths(user_hash, file_id)
        return bin_path, meta

    def read_bytes(self, user_hash: str, file_id: str) -> tuple[dict[str, Any], bytes] | None:
        found = self.get_file_path(user_hash, file_id)
        if found is None:
            return None
        bin_path, meta = found
        return meta, bin_path.read_bytes()

    def _existing_base_dir(self) -> Path | None:
        if self._resolved_dir is not None:
            return self._resolved_dir if self._resolved_dir.is_dir() else None
        if self._explicit_dir is not None:
            return self._explicit_dir if self._explicit_dir.is_dir() else None
        for candidate in (Path(DEFAULT_ATTACHMENTS_DIR), Path(FALLBACK_ATTACHMENTS_DIR)):
            if candidate.is_dir():
                return candidate
        return None

    def prune(
        self,
        *,
        referenced_ids: set[str] | None = None,
        ttl_days: float | None = None,
        orphan_grace_seconds: float = ATTACHMENT_ORPHAN_GRACE_SECONDS,
        now_s: float | None = None,
    ) -> dict[str, int]:
        """Reclaim expired attachments (TTL), unreferenced orphans, and stale temp uploads."""
        stats = {
            "deletedExpired": 0,
            "deletedOrphans": 0,
            "deletedTmp": 0,
            "freedBytes": 0,
        }
        root = self._existing_base_dir()
        if root is None:
            return stats

        now = time.time() if now_s is None else float(now_s)
        if ttl_days is None:
            ttl_days = configured_ttl_days()
        ttl_seconds = max(0.0, float(ttl_days)) * 86400.0

        def _unlink_with_size(p: Path) -> int:
            try:
                size = p.stat().st_size
            except OSError:
                size = 0
            try:
                p.unlink(missing_ok=True)
                return size
            except OSError:
                return 0

        try:
            user_dirs = [entry for entry in root.iterdir() if entry.is_dir()]
        except OSError:
            return stats

        for user_dir in user_dirs:
            file_ids: set[str] = set()
            try:
                entries = list(user_dir.iterdir())
            except OSError:
                continue

            for entry in entries:
                if not entry.is_file():
                    continue
                name = entry.name
                if name.endswith(".tmp"):
                    try:
                        age = max(0.0, now - entry.stat().st_mtime)
                    except OSError:
                        continue
                    if age >= ATTACHMENT_TMP_STALE_SECONDS:
                        stats["freedBytes"] += _unlink_with_size(entry)
                        stats["deletedTmp"] += 1
                    continue
                if name.endswith(".bin") or name.endswith(".json"):
                    stem = name.rsplit(".", 1)[0]
                    if _validate_file_id(stem):
                        file_ids.add(stem)

            for file_id in file_ids:
                bin_path = user_dir / f"{file_id}.bin"
                meta_path = user_dir / f"{file_id}.json"
                has_bin = bin_path.is_file()
                has_meta = meta_path.is_file()

                created_s: float | None = None
                if has_meta:
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        raw_created = meta.get("createdAt")
                        if isinstance(raw_created, (int, float)) and not isinstance(raw_created, bool):
                            created_s = float(raw_created) / 1000.0
                    except Exception:
                        created_s = None
                if created_s is None:
                    ref_path = bin_path if has_bin else meta_path
                    try:
                        created_s = ref_path.stat().st_mtime
                    except OSError:
                        continue

                age_s = max(0.0, now - created_s)
                if not (has_bin and has_meta):
                    if age_s >= ATTACHMENT_TMP_STALE_SECONDS:
                        stats["freedBytes"] += _unlink_with_size(bin_path) + _unlink_with_size(meta_path)
                        stats["deletedOrphans"] += 1
                    continue

                if ttl_seconds > 0.0 and age_s >= ttl_seconds:
                    stats["freedBytes"] += _unlink_with_size(bin_path) + _unlink_with_size(meta_path)
                    stats["deletedExpired"] += 1
                elif (
                    referenced_ids is not None
                    and file_id not in referenced_ids
                    and age_s >= orphan_grace_seconds
                ):
                    stats["freedBytes"] += _unlink_with_size(bin_path) + _unlink_with_size(meta_path)
                    stats["deletedOrphans"] += 1

            try:
                if not any(user_dir.iterdir()):
                    user_dir.rmdir()
            except OSError:
                pass

        total_deleted = stats["deletedExpired"] + stats["deletedOrphans"] + stats["deletedTmp"]
        if total_deleted > 0:
            logger.info(
                "Pruned %d attachment(s) (%d expired, %d orphan, %d stale tmp; freed %.2f MiB)",
                total_deleted,
                stats["deletedExpired"],
                stats["deletedOrphans"],
                stats["deletedTmp"],
                stats["freedBytes"] / (1024 * 1024),
            )
        return stats


attachment_store = AttachmentStore()


async def attachment_gc_loop() -> None:
    """Periodically prune expired (30-day TTL) and orphaned (>24h unreferenced) attachments."""
    from grimoire.entrypoint import history_store

    await asyncio.sleep(ATTACHMENT_GC_INITIAL_DELAY_SECONDS)
    while True:
        try:
            referenced_ids: set[str] | None = None
            try:
                referenced_ids = await asyncio.to_thread(
                    history_store.list_referenced_attachment_ids
                )
            except Exception as exc:
                logger.warning("Failed listing referenced attachments; skipping orphan sweep: %s", exc)
            await asyncio.to_thread(attachment_store.prune, referenced_ids=referenced_ids)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Attachment GC sweep failed: %s", exc)
        await asyncio.sleep(ATTACHMENT_GC_INTERVAL_SECONDS)


@dataclass
class _RegisteredFile:
    uri: str
    name: str
    mime_type: str
    size_bytes: int | None
    user_hash: str
    file_id: str | None = None
    inline_text: str | None = None
    extracted_cache: tuple[str, str] | None = None
    raw_cache: str | None = None


class ConversationFileRegistry:
    """Per-conversation registry mapping linked file attachments to `attachment://file_N` handles."""

    def __init__(self, store: AttachmentStore | None = None) -> None:
        self._store = store or attachment_store
        self._by_key: dict[str, str] = {}
        self._by_uri: dict[str, _RegisteredFile] = {}

    def __len__(self) -> int:
        return len(self._by_uri)

    def register_stored(
        self,
        *,
        user_hash: str,
        file_id: str,
        name: str,
        mime_type: str,
        size_bytes: int | None = None,
    ) -> str:
        key = f"file:{file_id}"
        existing = self._by_key.get(key)
        if existing:
            return existing
        uri = f"attachment://file_{len(self._by_uri) + 1}"
        self._by_key[key] = uri
        self._by_uri[uri] = _RegisteredFile(
            uri=uri,
            name=name or "file",
            mime_type=mime_type or "application/octet-stream",
            size_bytes=size_bytes,
            user_hash=user_hash,
            file_id=file_id,
        )
        return uri

    def register_inline(
        self,
        *,
        key_hint: str,
        text: str,
        name: str,
        mime_type: str,
        size_bytes: int | None = None,
    ) -> str:
        key = f"inline:{key_hint}"
        existing = self._by_key.get(key)
        if existing:
            return existing
        uri = f"attachment://file_{len(self._by_uri) + 1}"
        self._by_key[key] = uri
        self._by_uri[uri] = _RegisteredFile(
            uri=uri,
            name=name or "file",
            mime_type=mime_type or "text/plain",
            size_bytes=size_bytes if size_bytes is not None else len(text.encode("utf-8")),
            user_hash="",
            inline_text=text,
        )
        return uri

    def _load_text(self, entry: _RegisteredFile, *, raw: bool) -> tuple[str, str]:
        if raw:
            if entry.raw_cache is not None:
                return entry.raw_cache, "raw"
            if entry.inline_text is not None:
                entry.raw_cache = entry.inline_text
                return entry.raw_cache, "raw"
            if entry.file_id:
                loaded = self._store.read_bytes(entry.user_hash, entry.file_id)
                if loaded is None:
                    raise FileNotFoundError(f"Attachment {entry.uri} is no longer available on disk")
                _, data = loaded
                entry.raw_cache = data.decode("utf-8", errors="replace")
                return entry.raw_cache, "raw"
            raise FileNotFoundError(f"Attachment {entry.uri} has no backing content")

        if entry.extracted_cache is not None:
            return entry.extracted_cache

        if entry.inline_text is not None:
            raw_bytes = entry.inline_text.encode("utf-8", errors="replace")
            extracted = extract_readable_text(raw_bytes, name=entry.name, mime_type=entry.mime_type)
            entry.extracted_cache = extracted
            return extracted

        if entry.file_id:
            loaded = self._store.read_bytes(entry.user_hash, entry.file_id)
            if loaded is None:
                raise FileNotFoundError(f"Attachment {entry.uri} is no longer available on disk")
            _, data = loaded
            extracted = extract_readable_text(data, name=entry.name, mime_type=entry.mime_type)
            entry.extracted_cache = extracted
            return extracted

        raise FileNotFoundError(f"Attachment {entry.uri} has no backing content")

    def read_attachment(self, args: dict[str, Any]) -> str:
        uri = str(args.get("uri") or "").strip()
        if not uri:
            raise ValueError("Missing required parameter 'uri'")
        entry = self._by_uri.get(uri)
        if entry is None:
            available = ", ".join(self._by_uri.keys()) or "(none)"
            raise ValueError(f"Unknown attachment '{uri}'. Available: {available}")

        mode = str(args.get("mode") or "text").strip().lower()
        if mode not in ("text", "raw", "search"):
            raise ValueError("Parameter 'mode' must be one of 'text', 'raw', or 'search'")

        raw_offset = args.get("offset", 0)
        offset = max(0, int(raw_offset)) if isinstance(raw_offset, (int, float)) and not isinstance(raw_offset, bool) else 0
        raw_limit = args.get("limit", ATTACHMENT_READ_DEFAULT_LIMIT)
        limit = (
            max(1, min(ATTACHMENT_READ_MAX_LIMIT, int(raw_limit)))
            if isinstance(raw_limit, (int, float)) and not isinstance(raw_limit, bool)
            else ATTACHMENT_READ_DEFAULT_LIMIT
        )

        text, note = self._load_text(entry, raw=(mode == "raw"))

        if mode == "search":
            query = str(args.get("query") or "").strip()
            if not query:
                raise ValueError("Parameter 'query' is required when mode='search'")
            needle = query.lower()
            lines = text.splitlines()
            matches: list[str] = []
            total_matches = 0
            chars = 0
            for idx, line in enumerate(lines, start=1):
                match_pos = line.lower().find(needle)
                if match_pos < 0:
                    continue
                total_matches += 1
                prefix = f"L{idx}: "
                remaining = limit - chars - (1 if matches else 0)
                if remaining <= len(prefix) + 8:
                    continue
                max_body = remaining - len(prefix)
                if len(line) <= max_body:
                    body = line
                else:
                    # Center a bounded excerpt around the first match on oversized lines.
                    excerpt_len = max(len(needle), min(max_body, max(400, len(needle) + 200)))
                    half = max(0, (excerpt_len - len(needle)) // 2)
                    start = max(0, match_pos - half)
                    end = min(len(line), start + excerpt_len)
                    if end - start < excerpt_len:
                        start = max(0, end - excerpt_len)
                    lead = "..." if start > 0 else ""
                    trail = "..." if end < len(line) else ""
                    avail = max(1, max_body - len(lead) - len(trail))
                    if end - start > avail:
                        end = min(len(line), start + avail)
                        if match_pos + len(needle) > end:
                            end = min(len(line), match_pos + len(needle))
                            start = max(0, end - avail)
                            lead = "..." if start > 0 else ""
                            trail = "..." if end < len(line) else ""
                            avail = max(1, max_body - len(lead) - len(trail))
                            end = min(len(line), start + avail)
                    body = f"{lead}{line[start:end]}{trail}"
                formatted = f"{prefix}{body}"
                matches.append(formatted)
                chars += len(formatted) + (1 if len(matches) > 1 else 0)
            header = (
                f"[{entry.uri} | name={entry.name!r} | {note} | "
                f"search={query!r}: {total_matches} matching line(s)]"
            )
            if total_matches == 0:
                return f"{header}\n(no matches)"
            suffix = ""
            if len(matches) < total_matches:
                suffix = f"\n... ({total_matches - len(matches)} more matching lines omitted)"
            return f"{header}\n" + "\n".join(matches) + suffix

        total = len(text)
        if offset >= total and total > 0:
            return (
                f"[{entry.uri} | name={entry.name!r} | {note} | "
                f"offset {offset} is past end of content ({total} chars)]"
            )
        end = min(total, offset + limit)
        chunk = text[offset:end]
        status = "EOF" if end >= total else f"more available: pass offset={end}"
        header = (
            f"[{entry.uri} | name={entry.name!r} | {note} | "
            f"chars {offset}..{end} of {total} ({status})]"
        )
        return f"{header}\n{chunk}"


def should_link_text_attachment(name: str | None, mime_type: str | None, text: str) -> bool:
    """Return True when an inline text attachment should be linked via attachment://file_N instead of inlined."""
    if len(text) > INLINE_ATTACHMENT_MAX_CHARS:
        return True
    if is_rtf_attachment(name, mime_type, text):
        return True
    return False


def format_linked_file_prompt(
    *,
    name: str,
    mime_type: str,
    size_bytes: int | None,
    file_uri: str | None = None,
    local_path: str | None = None,
    has_local_tools: bool = False,
) -> str:
    size_part = f", size={size_bytes:,} bytes" if isinstance(size_bytes, int) and size_bytes >= 0 else ""
    meta = f'name="{name}", mime="{mime_type}"{size_part}'
    if local_path and has_local_tools and file_uri:
        return (
            f"[Attached file: {file_uri} | local path: {local_path} ({meta}) — "
            "use local_read_file / local_run_shell or attachment_read to inspect its contents]"
        )
    if local_path and has_local_tools:
        return (
            f"[Attached local file: {local_path} ({meta}) — "
            "use local_read_file or local_run_shell to inspect its contents]"
        )
    if file_uri:
        return (
            f"[Attached file: {file_uri} ({meta}) — "
            "use attachment_read to inspect its contents]"
        )
    if local_path:
        return (
            f"[Attached local file: {local_path} ({meta}) — "
            "stored on the desktop device; local file tools are not active in this session]"
        )
    return f"[Attached file: {meta}]"


def spill_oversized_attachments(
    user_hash: str,
    attachments: list[dict[str, Any]] | None,
    *,
    store: AttachmentStore | None = None,
) -> list[dict[str, Any]] | None:
    """Spill large/RTF inline textContent payloads into AttachmentStore before DB persistence.

    Preserves `kind` (e.g. 'text') so older desktop clients that only know 'image'|'text'
    can still deserialize the returned user message without error.
    """
    if not attachments:
        return attachments
    target_store = store or attachment_store
    out: list[dict[str, Any]] = []
    for att in attachments:
        if not isinstance(att, dict):
            continue
        text = att.get("textContent")
        if (
            att.get("kind") in ("text", "file")
            and isinstance(text, str)
            and not att.get("fileId")
            and not att.get("localPath")
            and should_link_text_attachment(att.get("name"), att.get("mimeType"), text)
        ):
            saved = target_store.save_text(
                user_hash,
                name=str(att.get("name") or "file"),
                mime_type=str(att.get("mimeType") or "text/plain"),
                text=text,
            )
            cleaned = {k: v for k, v in att.items() if k != "textContent"}
            cleaned["fileId"] = saved["fileId"]
            cleaned["sizeBytes"] = att.get("sizeBytes") or saved["sizeBytes"]
            out.append(cleaned)
        else:
            out.append(att)
    return out
