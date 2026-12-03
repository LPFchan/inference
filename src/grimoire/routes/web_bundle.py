"""Authenticated live web-bundle endpoints for Chat.app hot-syncing.

Serves a deterministic `.tar.gz` snapshot of `config.WEBUI_DIR` (`state/chat-web`)
plus a JSON manifest with its SHA-256 digest so desktop `Chat.app` automatically
tracks every web deployment without requiring a native binary rebuild.

When `scripts/sync-chat-web.sh` publishes an atomic prebuilt `.bundle.tar.gz` +
`.bundle.manifest.json`, those are served directly (zero mixed-release window).
Otherwise, dynamic packaging re-verifies the directory fingerprint before and
after reading files and caches recent digests so `?sha256=<digest>` requests
return the exact archive promised by `/manifest.json` (or `409 Conflict`).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import tarfile
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from grimoire import config
from grimoire.auth import require_api

router = APIRouter()

_PREBUILT_MANIFEST_NAME = ".bundle.manifest.json"
_PREBUILT_ARCHIVE_NAME = ".bundle.tar.gz"
_SYNCING_SENTINEL_NAME = ".bundle.syncing"
_MAX_CACHED_DIGESTS = 2


@dataclass(frozen=True)
class _BundleSnapshot:
    fingerprint: tuple[tuple[str, int, int], ...]
    sha256: str
    archive_bytes: bytes
    file_count: int
    updated_at: str


_cached_snapshot: _BundleSnapshot | None = None
_snapshots_by_sha: OrderedDict[str, _BundleSnapshot] = OrderedDict()


def _remember_snapshot(snap: _BundleSnapshot) -> _BundleSnapshot:
    global _cached_snapshot
    _cached_snapshot = snap
    _snapshots_by_sha[snap.sha256] = snap
    _snapshots_by_sha.move_to_end(snap.sha256)
    while len(_snapshots_by_sha) > _MAX_CACHED_DIGESTS:
        _snapshots_by_sha.popitem(last=False)
    return snap


def _try_load_prebuilt(root: Path) -> _BundleSnapshot | None:
    manifest_path = root / _PREBUILT_MANIFEST_NAME
    archive_path = root / _PREBUILT_ARCHIVE_NAME
    if not manifest_path.is_file() or not archive_path.is_file():
        return None
    try:
        m_st = manifest_path.stat()
        a_st = archive_path.stat()
        fp = (
            (_PREBUILT_MANIFEST_NAME, m_st.st_size, m_st.st_mtime_ns),
            (_PREBUILT_ARCHIVE_NAME, a_st.st_size, a_st.st_mtime_ns),
        )
        cached = _cached_snapshot
        if cached is not None and cached.fingerprint == fp:
            return cached

        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_sha = str(meta.get("sha256") or "").strip().lower()
        if len(expected_sha) != 64:
            return None
        archive_bytes = archive_path.read_bytes()
        actual_sha = hashlib.sha256(archive_bytes).hexdigest()
        if actual_sha != expected_sha:
            return None

        snap = _BundleSnapshot(
            fingerprint=fp,
            sha256=actual_sha,
            archive_bytes=archive_bytes,
            file_count=int(meta.get("fileCount") or 0),
            updated_at=str(
                meta.get("updatedAt")
                or datetime.fromtimestamp(a_st.st_mtime, tz=timezone.utc).isoformat()
            ),
        )
        return _remember_snapshot(snap)
    except Exception:
        return None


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
    if (root / _SYNCING_SENTINEL_NAME).exists():
        raise HTTPException(
            status_code=503,
            detail="Web bundle is currently being updated; retry shortly",
        )

    prebuilt = _try_load_prebuilt(root)
    if prebuilt is not None:
        return prebuilt

    for _attempt in range(3):
        entries, latest_mtime = _scan_webui_files(root)
        fingerprint = tuple((rel, size, mtime_ns) for rel, _, size, mtime_ns in entries)

        cached = _cached_snapshot
        if cached is not None and cached.fingerprint == fingerprint:
            return cached

        buf = io.BytesIO()
        try:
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
        except OSError:
            continue

        # Re-verify directory state after reading all files so a concurrent rsync
        # never produces a valid digest for a mixed release.
        after_entries, _ = _scan_webui_files(root)
        after_fp = tuple((rel, size, mtime_ns) for rel, _, size, mtime_ns in after_entries)
        if after_fp != fingerprint:
            continue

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
        return _remember_snapshot(snapshot)

    raise HTTPException(
        status_code=503,
        detail="Web bundle is currently being updated; retry shortly",
    )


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
    """Return the gzipped tar archive of the live chat-web SPA bundle.

    Optionally accepts `?sha256=<digest>` to pin the download to the exact
    manifest digest previously fetched, returning `409 Conflict` if superseded.
    """
    require_api(request)
    snap = _build_snapshot(Path(config.WEBUI_DIR).resolve())
    requested_sha = (request.query_params.get("sha256") or "").strip().lower()
    if requested_sha:
        pinned = _snapshots_by_sha.get(requested_sha)
        if pinned is None:
            raise HTTPException(
                status_code=409,
                detail="Requested web bundle digest is no longer current; re-fetch manifest",
            )
        snap = pinned

    return Response(
        content=snap.archive_bytes,
        media_type="application/gzip",
        headers={
            "ETag": f'"{snap.sha256}"',
            "X-Bundle-Sha256": snap.sha256,
            "Cache-Control": "no-store",
        },
    )
