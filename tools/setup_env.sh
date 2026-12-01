#!/bin/bash
# Install a pinned, locally patched upstream into an isolated project environment.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UP="$ROOT/upstream"
VENV="${LTX_VENV_DIR:-$ROOT/.venv}"
REV="a95ab856bf29407b6b066ede0abe1846050db56c"
PATCH="$ROOT/patches/0004-complete-working-tree.patch"

if [ ! -d "$UP" ]; then
    git clone https://github.com/Lightricks/LTX-2.git "$UP"
    git -C "$UP" checkout --detach "$REV"
fi
if [ "$(git -C "$UP" rev-parse HEAD)" != "$REV" ]; then
    echo "upstream is not at the pinned revision; refusing to overwrite it" >&2
    exit 1
fi
if git -C "$UP" apply --reverse --check "$PATCH" 2>/dev/null; then
    echo "Cumulative upstream patch is already applied."
elif git -C "$UP" apply --check "$PATCH"; then
    git -C "$UP" apply "$PATCH"
else
    echo "upstream has incompatible edits; preserve them and use a fresh checkout" >&2
    exit 1
fi

if [ ! -x "$VENV/bin/python" ]; then
    uv venv --python 3.12 "$VENV"
fi
uv pip install --python "$VENV/bin/python" \
    -e "$UP/packages/ltx-core" -e "$UP/packages/ltx-pipelines" -e "$ROOT" 'pytest~=8.0'
printf 'Environment ready. Python: %s/bin/python\n' "$VENV"
