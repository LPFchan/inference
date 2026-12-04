"""Authenticated file attachment upload/download routes (/history/attachments*)."""

from __future__ import annotations

import urllib.parse
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from grimoire.attachments import (
    MAX_ATTACHMENT_UPLOAD_BYTES,
    attachment_store,
    sanitize_filename,
)
from grimoire.auth import require_api

router = APIRouter()

_UPLOAD_CHUNK_BYTES = 256 * 1024


async def _iter_upload_file(upload: object) -> AsyncIterator[bytes]:
    while True:
        chunk = await upload.read(_UPLOAD_CHUNK_BYTES)  # type: ignore[attr-defined]
        if not chunk:
            break
        yield chunk


@router.post("/history/attachments", status_code=201)
async def upload_attachment(request: Request):
    """Upload a raw file attachment scoped to the authenticated user."""
    _, user_hash = require_api(request)
    content_type = (request.headers.get("content-type") or "").lower()
    raw_len = request.headers.get("content-length")
    if raw_len:
        try:
            if int(raw_len) > MAX_ATTACHMENT_UPLOAD_BYTES + 1024 * 1024:
                raise HTTPException(
                    status_code=413,
                    detail=f"Attachment exceeds maximum size of {MAX_ATTACHMENT_UPLOAD_BYTES // (1024 * 1024)} MB",
                )
        except ValueError:
            pass

    try:
        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(status_code=400, detail="Missing 'file' upload field")
            name = sanitize_filename(getattr(upload, "filename", None))
            mime = getattr(upload, "content_type", None) or "application/octet-stream"
            meta = await attachment_store.save_async_stream(
                user_hash,
                name=name,
                mime_type=mime,
                chunks=_iter_upload_file(upload),
            )
            return meta

        raw_name = request.headers.get("x-filename") or ""
        name = sanitize_filename(urllib.parse.unquote(raw_name))
        mime = content_type.split(";", 1)[0].strip() or "application/octet-stream"
        meta = await attachment_store.save_async_stream(
            user_hash,
            name=name,
            mime_type=mime,
            chunks=request.stream(),
        )
        return meta
    except HTTPException:
        raise
    except ValueError as exc:
        msg = str(exc)
        status = 413 if "maximum size" in msg.lower() else 400
        raise HTTPException(status_code=status, detail=msg) from exc


@router.get("/history/attachments/{file_id}")
async def download_attachment(file_id: str, request: Request):
    """Download a previously uploaded attachment owned by the authenticated user."""
    _, user_hash = require_api(request)
    found = attachment_store.get_file_path(user_hash, file_id)
    if found is None:
        raise HTTPException(status_code=404, detail="Attachment not found")
    path, meta = found
    safe_name = sanitize_filename(meta.get("name"))
    return FileResponse(
        path=str(path),
        media_type=meta.get("mimeType") or "application/octet-stream",
        filename=safe_name,
        headers={"X-Content-Type-Options": "nosniff"},
    )
