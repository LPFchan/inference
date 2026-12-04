"""Tests for server-side file attachment storage, routes, and attachment_read tool."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from grimoire.attachments import (
    INLINE_ATTACHMENT_MAX_CHARS,
    AttachmentStore,
    ConversationFileRegistry,
    extract_readable_text,
    rtf_to_plain_text,
    spill_oversized_attachments,
)
from grimoire.chat_runs import build_completion_context
from grimoire.entrypoint import app


def _make_docx(paragraphs: list[str]) -> bytes:
    buf = io.BytesIO()
    body = "".join(
        f'<w:p><w:r><w:t>{p}</w:t></w:r></w:p>' for p in paragraphs
    )
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", xml)
    return buf.getvalue()


def _make_odt(paragraphs: list[str]) -> bytes:
    buf = io.BytesIO()
    body = "".join(f"<text:p>{p}</text:p>" for p in paragraphs)
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
        f"<office:body><office:text>{body}</office:text></office:body></office:document-content>"
    )
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("content.xml", xml)
    return buf.getvalue()


def test_rtf_extraction_strips_pict_hex_and_decodes_unicode_and_codepages():
    fake_hex = "89504e470d0a1a0a" * 5000
    rtf = (
        r"{\rtf1\ansi\ansicpg1252\uc0"
        r"{\fonttbl{\f0\fnil Helvetica;}}"
        r"{\colortbl;\red0\green0\blue0;}"
        r"{\*\generator macOS TextEdit;}"
        r"{\*\shppict{\pict\pngblip{\*\blipuid deadbeef}" + fake_hex + r"}}"
        r"{\nonshppict{\pict\wmetafile8 " + fake_hex + r"}}"
        r"Chapter 1\par "
        r"{\rtlch Caf\'e9 \emdash  \u-10179\u-8704\par}"
        r"{\field{\*\fldinst HYPERLINK \"https://example.com\"}{\fldrslt Click}}"
        r"{\pict\bin6 }}}{{{ ignored}"
        r"}"
    )
    plain = rtf_to_plain_text(rtf)
    assert plain == "Chapter 1\nCafé — 😀\nClick"
    # UTF-8 encode must succeed (no lone UTF-16 surrogates).
    plain.encode("utf-8")

    # Multi-byte CP949 hex bytes ("가나" = b0 a1 b3 aa)
    cp949 = r"{\rtf1\ansi\ansicpg949 \'b0\'a1\'b3\'aa}"
    assert rtf_to_plain_text(cp949) == "가나"


def test_extract_readable_text_formats():
    docx_bytes = _make_docx(["Hello world", "Second paragraph"])
    text, note = extract_readable_text(docx_bytes, name="story.docx", mime_type="application/octet-stream")
    assert note == "extracted from DOCX"
    assert text == "Hello world\n\nSecond paragraph"

    odt_bytes = _make_odt(["First", "Second"])
    text, note = extract_readable_text(odt_bytes, name="notes.odt", mime_type="application/octet-stream")
    assert note == "extracted from ODT"
    assert text == "First\n\nSecond"

    html_text, note = extract_readable_text(
        b"<html><head><style>body{color:red}</style></head><body><h1>Title</h1><p>Body text</p></body></html>",
        name="page.html",
        mime_type="text/html",
    )
    assert note == "extracted from HTML"
    assert "Title" in html_text and "Body text" in html_text and "color:red" not in html_text

    bin_text, note = extract_readable_text(b"\x00\x01\x02\x03binary", name="blob.bin", mime_type="application/octet-stream")
    assert note == "binary"
    assert "cannot be read as plain text" in bin_text


def test_attachment_store_and_conversation_file_registry(tmp_path: Path):
    store = AttachmentStore(tmp_path / "attachments")
    rtf = (
        r"{\rtf1\ansi\ansicpg1252\uc0"
        r"{\pict\jpegblip " + ("ffd8" * 2000) + r"}"
        r"Line 1: Molly walked home.\par Line 2: The rain stopped.\par Line 3: Fin."
        r"}"
    )
    meta = store.save_bytes("user_a_12345678", name="Molly..rtf", mime_type="text/rtf", data=rtf.encode("utf-8"))
    assert meta["fileId"].startswith("attf_")
    assert meta["name"] == "Molly..rtf"

    # Cross-user isolation and path traversal protection
    assert store.get_meta("user_b_87654321", meta["fileId"]) is None
    assert store.get_meta("user_a_12345678", "../etc/passwd") is None

    reg = ConversationFileRegistry(store=store)
    uri = reg.register_stored(
        user_hash="user_a_12345678",
        file_id=meta["fileId"],
        name=meta["name"],
        mime_type=meta["mimeType"],
        size_bytes=meta["sizeBytes"],
    )
    assert uri == "attachment://file_1"

    out = reg.read_attachment({"uri": uri, "limit": 30})
    assert "extracted from RTF" in out
    assert "more available: pass offset=30" in out
    assert "Line 1: Molly walked home." in out

    out2 = reg.read_attachment({"uri": uri, "offset": 30, "limit": 200})
    assert "(EOF)" in out2
    assert "Fin." in out2

    search_out = reg.read_attachment({"uri": uri, "mode": "search", "query": "rain"})
    assert "1 matching line(s)" in search_out
    assert "L2: Line 2: The rain stopped." in search_out

    # Oversized single-line file (> 40k chars) returns a bounded excerpt around the match
    minified = ("a" * 25_000) + "target_token_here" + ("b" * 25_000)
    min_meta = store.save_text("user_a_12345678", name="huge.json", mime_type="application/json", text=minified)
    min_uri = reg.register_stored(
        user_hash="user_a_12345678",
        file_id=min_meta["fileId"],
        name=min_meta["name"],
        mime_type=min_meta["mimeType"],
        size_bytes=min_meta["sizeBytes"],
    )
    min_search = reg.read_attachment({"uri": min_uri, "mode": "search", "query": "target_token_here", "limit": 500})
    assert "1 matching line(s)" in min_search
    assert "(no matches)" not in min_search
    assert "target_token_here" in min_search
    assert len(min_search) < 1000


def test_build_completion_context_links_local_uploaded_and_legacy_oversized_files(tmp_path: Path):
    store = AttachmentStore(tmp_path / "attachments")
    uploaded = store.save_text("user_a_12345678", name="report.txt", mime_type="text/plain", text="hello report")
    huge_legacy_text = "x" * (INLINE_ATTACHMENT_MAX_CHARS + 500)

    path = [
        {
            "id": "u1",
            "role": "user",
            "content": "Inspect these files",
            "attachments": [
                {
                    "id": "att_small",
                    "kind": "text",
                    "name": "tiny.txt",
                    "mimeType": "text/plain",
                    "textContent": "small note",
                },
                {
                    "id": "att_local",
                    "kind": "file",
                    "name": "Molly..rtf",
                    "mimeType": "text/rtf",
                    "localPath": "/Users/yeowool/Documents/Molly..rtf",
                    "sizeBytes": 94_822_768,
                },
                {
                    "id": "att_uploaded",
                    "kind": "file",
                    "name": "report.txt",
                    "mimeType": "text/plain",
                    "fileId": uploaded["fileId"],
                    "sizeBytes": uploaded["sizeBytes"],
                },
                {
                    "id": "att_legacy",
                    "kind": "text",
                    "name": "old.log",
                    "mimeType": "text/plain",
                    "textContent": huge_legacy_text,
                    "sizeBytes": len(huge_legacy_text),
                },
            ],
        }
    ]

    reg = ConversationFileRegistry(store=store)
    messages, _, _, _ = build_completion_context(
        path,
        file_registry=reg,
        user_hash="user_a_12345678",
        has_local_tools=True,
    )
    assert len(messages) == 1
    content = messages[0]["content"]
    assert "[Attachment: tiny.txt]\nsmall note" in content
    assert "[Attached local file: /Users/yeowool/Documents/Molly..rtf" in content
    assert "local_read_file or local_run_shell" in content
    assert "[Attached file: attachment://file_1" in content
    assert "[Attached file: attachment://file_2" in content
    assert huge_legacy_text not in content
    assert len(reg) == 2
    assert "hello report" in reg.read_attachment({"uri": "attachment://file_1"})
    assert "chars 0..100" in reg.read_attachment({"uri": "attachment://file_2", "limit": 100})


def test_compaction_rebuild_preserves_uploaded_files_and_numbering(tmp_path: Path):
    from grimoire.chat_runs import build_completion_messages_from_index

    store = AttachmentStore(tmp_path / "attachments")
    first = store.save_text("user_a_12345678", name="early.txt", mime_type="text/plain", text="early doc")
    second = store.save_text("user_a_12345678", name="kept.txt", mime_type="text/plain", text="kept doc")
    path = [
        {
            "id": "u1",
            "role": "user",
            "content": "older turn",
            "attachments": [
                {"id": "a1", "kind": "file", "name": "early.txt", "mimeType": "text/plain", "fileId": first["fileId"]},
            ],
        },
        {"id": "a1", "role": "assistant", "content": "ok"},
        {
            "id": "u2",
            "role": "user",
            "content": "retained turn",
            "attachments": [
                {"id": "a2", "kind": "file", "name": "kept.txt", "mimeType": "text/plain", "fileId": second["fileId"]},
            ],
        },
    ]
    reg = ConversationFileRegistry(store=store)
    rebuilt, _ = build_completion_messages_from_index(
        path, 2, file_registry=reg, user_hash="user_a_12345678", has_local_tools=False
    )
    assert len(rebuilt) == 1
    assert "attachment://file_2" in rebuilt[0]["content"]
    assert "early doc" in reg.read_attachment({"uri": "attachment://file_1"})
    assert "kept doc" in reg.read_attachment({"uri": "attachment://file_2"})


def test_spill_oversized_attachments_preserves_legacy_kind(tmp_path: Path):
    store = AttachmentStore(tmp_path / "attachments")
    rtf = r"{\rtf1\ansi Hello world}"
    spilled = spill_oversized_attachments(
        "user_a_12345678",
        [
            {
                "id": "att_1",
                "kind": "text",
                "name": "Molly..rtf",
                "mimeType": "text/rtf",
                "textContent": rtf,
                "sizeBytes": len(rtf),
            }
        ],
        store=store,
    )
    assert spilled is not None and len(spilled) == 1
    assert spilled[0]["kind"] == "text"
    assert "textContent" not in spilled[0]
    assert spilled[0]["fileId"].startswith("attf_")


def test_attachment_upload_and_download_routes(monkeypatch, tmp_path: Path):
    from grimoire.routes import attachments as att_routes

    test_store = AttachmentStore(tmp_path / "route_attachments")
    monkeypatch.setattr(att_routes, "attachment_store", test_store)
    monkeypatch.setattr(att_routes, "require_api", lambda req: ("sub_a", "user_route_12345678"))

    client = TestClient(app)

    # Raw upload with X-Filename header
    resp = client.post(
        "/history/attachments",
        content=b"{\\rtf1\\ansi Hello route}",
        headers={"Content-Type": "text/rtf", "X-Filename": "Molly..rtf"},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["fileId"].startswith("attf_")
    assert data["name"] == "Molly..rtf"
    assert data["mimeType"] == "text/rtf"
    assert data["sizeBytes"] == len(b"{\\rtf1\\ansi Hello route}")

    # Download by owning user
    dl = client.get(f"/history/attachments/{data['fileId']}")
    assert dl.status_code == 200
    assert dl.content == b"{\\rtf1\\ansi Hello route}"
    assert dl.headers.get("x-content-type-options") == "nosniff"

    # Multipart upload
    mp = client.post(
        "/history/attachments",
        files={"file": ("notes.txt", b"multipart body", "text/plain")},
    )
    assert mp.status_code == 201
    assert mp.json()["name"] == "notes.txt"

    # Different user cannot download
    monkeypatch.setattr(att_routes, "require_api", lambda req: ("sub_b", "user_other_87654321"))
    denied = client.get(f"/history/attachments/{data['fileId']}")
    assert denied.status_code == 404


def test_attachment_prune_enforces_30_day_ttl_orphan_grace_and_stale_tmp(tmp_path: Path):
    import os
    import time

    from grimoire.history import HistoryStore

    store = AttachmentStore(tmp_path / "attachments")
    history = HistoryStore(str(tmp_path / "history.sqlite3"))
    user = "user_gc_12345678"

    now = time.time()
    kept_active = store.save_bytes(user, name="recent.txt", mime_type="text/plain", data=b"recent")
    expired_active = store.save_bytes(user, name="old.txt", mime_type="text/plain", data=b"expired-data")
    fresh_orphan = store.save_bytes(user, name="draft.txt", mime_type="text/plain", data=b"fresh-draft")
    stale_orphan = store.save_bytes(user, name="deleted.txt", mime_type="text/plain", data=b"stale-orphan")

    # Reference kept_active and expired_active in an active conversation.
    conv = history.create_conversation(user, "Test", "m1")
    history.create_message_branch(
        user,
        conv["id"],
        {
            "id": "m1",
            "role": "user",
            "type": "text",
            "content": "hello",
            "parent": None,
            "timestamp": int(now * 1000),
            "extra": [
                {"type": "chat_attachment", "attachment": {"id": "a1", "kind": "file", "fileId": kept_active["fileId"]}},
                {"type": "chat_attachment", "attachment": {"id": "a2", "kind": "file", "fileId": expired_active["fileId"]}},
            ],
        },
    )
    referenced = history.list_referenced_attachment_ids()
    assert referenced == {kept_active["fileId"], expired_active["fileId"]}

    # Backdate expired_active (31 days), stale_orphan (25 hours), and create a stale .tmp upload.
    def _set_created(fid: str, ts_s: float) -> None:
        _, meta_path = store._paths(user, fid)
        meta = store.get_meta(user, fid)
        assert meta is not None
        meta["createdAt"] = int(ts_s * 1000)
        meta_path.write_text(__import__("json").dumps(meta), encoding="utf-8")

    _set_created(expired_active["fileId"], now - 31 * 86400)
    _set_created(stale_orphan["fileId"], now - 25 * 3600)
    _set_created(fresh_orphan["fileId"], now - 2 * 3600)

    stale_tmp = store._user_dir(user) / "attf_deadbeef.bin.tmp"
    stale_tmp.write_bytes(b"aborted")
    os.utime(stale_tmp, (now - 7200, now - 7200))

    stats = store.prune(referenced_ids=referenced, ttl_days=30, now_s=now)
    assert stats["deletedExpired"] == 1
    assert stats["deletedOrphans"] == 1
    assert stats["deletedTmp"] == 1
    assert stats["freedBytes"] > 0

    assert store.get_meta(user, kept_active["fileId"]) is not None
    assert store.get_meta(user, fresh_orphan["fileId"]) is not None
    assert store.get_meta(user, expired_active["fileId"]) is None
    assert store.get_meta(user, stale_orphan["fileId"]) is None
    assert not stale_tmp.exists()

    # Deleting the conversation stops referencing kept_active so it gets reclaimed after grace.
    history.delete_conversation(user, conv["id"])
    assert history.list_referenced_attachment_ids() == set()
    stats2 = store.prune(referenced_ids=set(), ttl_days=30, now_s=now + 25 * 3600)
    assert stats2["deletedOrphans"] == 2
    assert store.get_meta(user, kept_active["fileId"]) is None
    assert not (tmp_path / "attachments" / user).exists()


def test_upload_enforces_size_limit_free_disk_space_and_returns_retention(monkeypatch, tmp_path: Path):
    from collections import namedtuple
    from grimoire import attachments as att_mod
    from grimoire.routes import attachments as att_routes

    test_store = AttachmentStore(tmp_path / "guard_attachments")
    monkeypatch.setattr(att_routes, "attachment_store", test_store)
    monkeypatch.setattr(att_routes, "require_api", lambda req: ("sub_a", "user_guard_12345678"))
    monkeypatch.setenv("GRIMOIRE_ATTACHMENT_MAX_BYTES", "1024")
    monkeypatch.setenv("GRIMOIRE_ATTACHMENT_TTL_DAYS", "30")

    client = TestClient(app)

    # Under size limit -> 201 with retentionDays & expiresAt
    ok = client.post(
        "/history/attachments",
        content=b"hello world",
        headers={"Content-Type": "text/plain", "X-Filename": "ok.txt"},
    )
    assert ok.status_code == 201
    body = ok.json()
    assert body["retentionDays"] == 30
    assert body["expiresAt"] > body["createdAt"]

    # Over size limit -> 413 Payload Too Large
    too_big = client.post(
        "/history/attachments",
        content=b"x" * 2048,
        headers={"Content-Type": "text/plain", "X-Filename": "big.txt"},
    )
    assert too_big.status_code == 413

    # Insufficient free disk space -> 507 Insufficient Storage
    Usage = namedtuple("Usage", ["total", "used", "free"])
    monkeypatch.setattr(att_mod.shutil, "disk_usage", lambda _p: Usage(10**9, 10**9 - 1000, 1000))
    no_space = client.post(
        "/history/attachments",
        content=b"hello",
        headers={"Content-Type": "text/plain", "X-Filename": "nospace.txt"},
    )
    assert no_space.status_code == 507
    assert "free disk space" in no_space.json()["detail"].lower()
