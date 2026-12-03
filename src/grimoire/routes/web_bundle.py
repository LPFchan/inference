"""Authenticated live web-bundle endpoints for Chat.app hot-syncing.

Serves a deterministic `.tar.gz` snapshot of `config.WEBUI_DIR` (`state/chat-web`)
plus a JSON manifest with its SHA-256 digest so desktop `Chat.app` automatically
tracks every web deployment without requiring a native binary rebuild.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import tarfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from grimoire import config
from grimoire.auth import require_api

router = APIRouter()


@dataclass(frozen=True)
class _BundleSnapshot:
    fingerprint: tuple[tuple[str, int, int], ...]
    sha256: str
    archive_bytes: bytes
    file_count: int
    updated_at: str


_cached_snapshot: _BundleSnapshot | None = None


def _scan_webui_files(root: Path) -> tuple[list[tuple[str, Path, int, int]], float]:
    if not root.is_dir():
        raise HTTPException(status_code=404, detail="Web bundle directory not found")

    entries: list[tuple[str, Path, int, int]] = []
    latest_mtime = 0.0
    has_index = False

    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        rel_posix = rel.as_posix()
        st = path.stat()
        entries.append((rel_posix, path, st.st_size, st.st_mtime_ns))
        if st.st_mtime > latest_mtime:
            latest_mtime = st.st_mtime
        if rel_posix == "index.html":
            has_index = True

    if not has_index:
        raise HTTPException(status_code=404, detail="Web bundle index.html not found")

    entries.sort(key=lambda item: item[0])
    return entries, latest_mtime


def _build_snapshot(root: Path) -> _BundleSnapshot:
    global _cached_snapshot

    entries, latest_mtime = _scan_webui_files(root)
    fingerprint = tuple((rel, size, mtime_ns) for rel, _, size, mtime_ns in entries)

    cached = _cached_snapshot
    if cached is not None and cached.fingerprint == fingerprint:
        return cached

    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tf:
            for rel_posix, full_path, _, _ in entries:
                raw = full_path.read_bytes()
                info = tarfile.TarInfo(name=rel_posix)
                info.size = len(raw)
                info.mtime = 0
                info.mode = 0o644
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                tf.addfile(info, io.BytesIO(raw))

    archive_bytes = buf.getvalue()
    sha256 = hashlib.sha256(archive_bytes).hexdigest()
    updated_at = datetime.fromtimestamp(latest_mtime, tz=timezone.utc).isoformat()
    snapshot = _BundleSnapshot(
        fingerprint=fingerprint,
        sha256=sha256,
        archive_bytes=archive_bytes,
        file_count=len(entries),
        updated_at=updated_at,
    )
    _cached_snapshot = snapshot
    return snapshot


@router.get("/web-bundle/manifest.json")
async def get_web_bundle_manifest(request: Request):
    """Return metadata and SHA-256 digest for the live chat-web SPA bundle."""
    require_api(request)
    snap = _build_snapshot(Path(config.WEBUI_DIR).resolve())
    return {
        "sha256": snap.sha256,
        "size": len(snap.archive_bytes),
        "fileCount": snap.file_count,
        "updatedAt": snap.updated_at,
    }


@router.get("/web-bundle/archive.tar.gz")
async def get_web_bundle_archive(request: Request):
    """Return the gzipped tar archive of the live chat-web SPA bundle."""
    require_api(request)
    snap = _build_snapshot(Path(config.WEBUI_DIR).resolve())
    return Response(
        content=snap.archive_bytes,
        media_type="application/gzip",
        headers={
            "ETag": f'"{snap.sha256}"',
            "X-Bundle-Sha256": snap.sha256,
            "Cache-Control": "no-store",
        },
    )
