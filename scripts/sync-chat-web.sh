#!/usr/bin/env bash
# Sync LPFchan/Chat's built web SPA (dist/) into ./state/chat-web/ in place.
# Uses rsync with trailing slashes so ./state/chat-web's own directory inode
# is never unlinked or replaced while bind-mounted into the grimoire container.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CHAT_REPO="${CHAT_REPO:-$REPO_ROOT/../Chat}"
DEST="$REPO_ROOT/state/chat-web"

BUILD=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [--build]

Sync LPFchan/Chat's built web assets into state/chat-web/ in place.

Options:
  --build      Run 'npm run build' in \$CHAT_REPO before syncing
  -h, --help   Show this help message

Environment:
  CHAT_REPO    Path to LPFchan/Chat checkout (default: \$REPO_ROOT/../Chat)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build)
      BUILD=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! command -v rsync >/dev/null 2>&1; then
  echo "error: rsync is required but not found in PATH" >&2
  exit 1
fi

if [[ ! -d "$CHAT_REPO" ]]; then
  echo "error: CHAT_REPO directory not found: $CHAT_REPO" >&2
  exit 1
fi

mkdir -p "$DEST"
if [[ ! -w "$DEST" ]]; then
  echo "error: destination directory is not writable: $DEST" >&2
  echo "hint: if Docker created $DEST as root, fix ownership before syncing." >&2
  exit 1
fi

# Serialize concurrent builds and syncs before modifying $CHAT_REPO/dist or $DEST.
if command -v flock >/dev/null 2>&1; then
  exec 9>"$DEST/.bundle.lock"
  flock 9
fi

if [[ "$BUILD" -eq 1 ]]; then
  if ! command -v npm >/dev/null 2>&1; then
    echo "error: npm is required for --build but not found in PATH" >&2
    exit 1
  fi
  echo "Building Chat web SPA in $CHAT_REPO..."
  (cd "$CHAT_REPO" && npm run build)
fi

SRC="$CHAT_REPO/dist"
if [[ ! -f "$SRC/index.html" ]]; then
  echo "error: built Chat web SPA not found at $SRC/index.html" >&2
  echo "hint: run with --build or run 'npm run build' in $CHAT_REPO first." >&2
  exit 1
fi

# Pre-build a deterministic .bundle.tar.gz from immutable $SRC before updating $DEST
# so Grimoire's /web-bundle/* never serves a partial release.
BUNDLE_TMP="$DEST/.bundle.tar.gz.tmp.$$"
MANIFEST_TMP="$DEST/.bundle.manifest.json.tmp.$$"
SYNC_LOCK="$DEST/.bundle.syncing"
SYNC_OK=0
cleanup_sync() {
  rm -f "$BUNDLE_TMP" "$MANIFEST_TMP"
  if [[ "$SYNC_OK" -eq 1 ]]; then
    rm -f "$SYNC_LOCK"
  fi
}
trap cleanup_sync EXIT
python3 - "$SRC" "$BUNDLE_TMP" "$MANIFEST_TMP" <<'PY'
import gzip, hashlib, io, json, sys, tarfile
from datetime import datetime, timezone
from pathlib import Path

src = Path(sys.argv[1]).resolve()
bundle_tmp = Path(sys.argv[2])
manifest_tmp = Path(sys.argv[3])

entries = []
latest_mtime = 0.0
for p in sorted(src.rglob("*")):
    if p.is_symlink() or not p.is_file():
        continue
    rel = p.relative_to(src)
    if any(part.startswith(".") for part in rel.parts):
        continue
    st = p.stat()
    latest_mtime = max(latest_mtime, st.st_mtime)
    entries.append((rel.as_posix(), p))
entries.sort(key=lambda x: x[0])

buf = io.BytesIO()
with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz:
    with tarfile.open(fileobj=gz, mode="w") as tf:
        for rel_posix, full_path in entries:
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
bundle_tmp.write_bytes(archive_bytes)
manifest_tmp.write_text(
    json.dumps({
        "sha256": sha256,
        "size": len(archive_bytes),
        "fileCount": len(entries),
        "updatedAt": datetime.fromtimestamp(latest_mtime, tz=timezone.utc).isoformat(),
    }),
    encoding="utf-8",
)
PY

# Trailing slashes keep $DEST's own directory inode intact for live bind mounts;
# --delete-after transfers new assets and index.html before pruning old hashed files;
# .bundle.syncing tells /web-bundle/* to return 503 until rsync and atomic swap complete.
touch "$SYNC_LOCK"
rsync -a --delete --delete-after --filter='P .bundle.*' "$SRC/" "$DEST/"
mv -f "$BUNDLE_TMP" "$DEST/.bundle.tar.gz"
mv -f "$MANIFEST_TMP" "$DEST/.bundle.manifest.json"
SYNC_OK=1
rm -f "$SYNC_LOCK"

FILE_COUNT="$(find "$DEST" -type f | wc -l | tr -d ' ')"
INDEX_BYTES="$(wc -c < "$DEST/index.html" | tr -d ' ')"
echo "Synced $FILE_COUNT files to $DEST (index.html: ${INDEX_BYTES} bytes)"
