#!/usr/bin/env bash
# setup_acados.sh
# ===============
# Clones acados from source, builds it, installs the Python interface into
# the active venv, and appends the required environment variables to the
# venv's activate script so they are set automatically on every activation.
#
# Usage:
#   python3 -m venv .venv
#   source .venv/bin/activate
#   bash setup_acados.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACADOS_ROOT="$REPO_ROOT/acados"

# ── 1. Check we are inside a venv ────────────────────────────────────────────
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    echo "ERROR: No active virtual environment detected."
    echo "       Please run:  source <your_venv>/bin/activate"
    exit 1
fi

ACTIVATE_SCRIPT="$VIRTUAL_ENV/bin/activate"
echo "Using venv: $VIRTUAL_ENV"

# ── 2. Clone acados ───────────────────────────────────────────────────────────
if [[ -d "$ACADOS_ROOT/.git" ]]; then
    echo ""
    echo "==> acados already cloned — skipping clone."
else
    echo ""
    echo "==> Cloning acados..."
    git clone https://github.com/acados/acados.git "$ACADOS_ROOT"
fi

echo "==> Updating submodules..."
git -C "$ACADOS_ROOT" submodule update --recursive --init

# ── 3. Build acados ───────────────────────────────────────────────────────────
echo ""
echo "==> Building acados..."
mkdir -p "$ACADOS_ROOT/build"
cmake \
    -S "$ACADOS_ROOT" \
    -B "$ACADOS_ROOT/build" \
    -DACADOS_WITH_QPOASES=ON

cmake --build "$ACADOS_ROOT/build" --target install --parallel "$(nproc)"

echo "==> acados build complete."

# ── 4. Install Python interface ───────────────────────────────────────────────
echo ""
echo "==> Installing acados Python interface..."
pip install --quiet -e "$ACADOS_ROOT/interfaces/acados_template"
echo "==> Python interface installed."

# ── 5. Patch the venv activate script ────────────────────────────────────────
MARKER="# >>> acados env vars >>>"

if grep -q "$MARKER" "$ACTIVATE_SCRIPT"; then
    echo ""
    echo "==> acados env vars already present in activate script — skipping."
else
    echo ""
    echo "==> Appending env vars to $ACTIVATE_SCRIPT ..."
    cat >> "$ACTIVATE_SCRIPT" << EOF

$MARKER
export ACADOS_SOURCE_DIR="$ACADOS_ROOT"
export LD_LIBRARY_PATH="\${LD_LIBRARY_PATH:-}:$ACADOS_ROOT/lib"
# <<< acados env vars <<<
EOF
    echo "==> Done."
fi

# ── 6. Apply to the current shell session ────────────────────────────────────
export ACADOS_SOURCE_DIR="$ACADOS_ROOT"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$ACADOS_ROOT/lib"

# ── 7. Summary ────────────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  acados setup complete"
echo "============================================================"
echo "  ACADOS_SOURCE_DIR = $ACADOS_SOURCE_DIR"
echo "  LD_LIBRARY_PATH   = $LD_LIBRARY_PATH"
echo ""
echo "  These variables are now baked into:"
echo "  $ACTIVATE_SCRIPT"
echo "  and will be set automatically on every 'source activate'."
echo "============================================================"
