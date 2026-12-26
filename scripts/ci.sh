#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

resolve_python() {
    if [[ -n "${GRIMOIRE_PYTHON:-}" ]]; then
        printf '%s\n' "$GRIMOIRE_PYTHON"
        return
    fi
    if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
        printf '%s\n' "$REPO_ROOT/.venv/bin/python"
        return
    fi
    if command -v git >/dev/null 2>&1; then
        local common_dir
        if common_dir="$(git rev-parse --git-common-dir 2>/dev/null)"; then
            local common_root
            common_root="$(cd "$(dirname "$common_dir")" && pwd)"
            if [[ -x "$common_root/.venv/bin/python" ]]; then
                printf '%s\n' "$common_root/.venv/bin/python"
                return
            fi
        fi
    fi
    command -v python3
}

PYTHON_BIN="$(resolve_python)"
VENV_BIN="$(dirname "$PYTHON_BIN")"

run_tool() {
    local tool="$1"
    shift
    if [[ -x "$VENV_BIN/$tool" ]]; then
        "$VENV_BIN/$tool" "$@"
    elif command -v "$tool" >/dev/null 2>&1; then
        "$tool" "$@"
    elif command -v uvx >/dev/null 2>&1; then
        uvx "$tool" "$@"
    else
        echo "error: '$tool' not found in $VENV_BIN, PATH, or via uvx" >&2
        return 127
    fi
}

echo "==> syntax check (SyntaxWarning as error)"
"$PYTHON_BIN" -W error::SyntaxWarning -m compileall -q src/grimoire

echo "==> ruff check"
run_tool ruff check src/grimoire tests

echo "==> pyright"
run_tool pyright --pythonpath "$PYTHON_BIN"

echo "==> pytest"
SKIP_E2E=1 "$PYTHON_BIN" -m pytest "$@"
