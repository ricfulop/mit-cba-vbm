#!/usr/bin/env bash
# Build native Lean 4.37.1 VBM v9 verifier binaries on macOS arm64 or Linux aarch64 (DGX Spark).
# Usage: ./scripts/build_lean_daemons.sh [OUT_BIN_DIR] [WORK_PARENT_DIR]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
if [[ -d "$RELEASE_ROOT/lean_v8" ]]; then
  LEAN_SRC="$RELEASE_ROOT/lean_v8"
elif [[ -d "$RELEASE_ROOT/lean" ]]; then
  LEAN_SRC="$RELEASE_ROOT/lean"
else
  echo "ERROR: Lean source directory not found under $RELEASE_ROOT" >&2
  exit 1
fi

OUT_BIN="${1:-${VBM_V9_BIN_DIR:-$HOME/.local/share/vbm/v9-bin}}"
WORK_PARENT="${2:-${TMPDIR:-/tmp}}"
LEAN_SYSROOT="${VBM_V9_SYSROOT:-${LEAN_SYSROOT:-$HOME/.elan/toolchains/leanprover--lean4---v4.37.1}}"
EXPECTED_LEAN_COMMIT="6be762c4573d467cf3159beda61a8e74cc269a36"

if [[ ! -d "$LEAN_SYSROOT" || ! -x "$LEAN_SYSROOT/bin/lean" || ! -x "$LEAN_SYSROOT/bin/lake" ]]; then
  echo "ERROR: Lean 4.37.1 binaries not found at $LEAN_SYSROOT/bin" >&2
  exit 1
fi
LEAN_SYSROOT="$(cd "$LEAN_SYSROOT" && pwd)"

export LEAN_SYSROOT
export PATH="$LEAN_SYSROOT/bin:$PATH"
LEAN_VERSION_OUT="$("$LEAN_SYSROOT/bin/lean" --version)"
echo "Toolchain: $LEAN_VERSION_OUT"
if [[ "$LEAN_VERSION_OUT" != *"commit $EXPECTED_LEAN_COMMIT"* ]]; then
  echo "ERROR: expected Lean commit $EXPECTED_LEAN_COMMIT, got: $LEAN_VERSION_OUT" >&2
  exit 1
fi

mkdir -p "$OUT_BIN" "$WORK_PARENT"
OUT_BIN="$(cd "$OUT_BIN" && pwd)"
WORK_PARENT="$(cd "$WORK_PARENT" && pwd)"

WORK_DIR="$(mktemp -d "${WORK_PARENT%/}/vbm-v9-lean-build-XXXXXX")"
cleanup() {
  if [[ -n "${WORK_DIR:-}" && -d "$WORK_DIR" ]]; then
    rm -rf "$WORK_DIR"
  fi
}
trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup EXIT

cp -R "$LEAN_SRC/"* "$WORK_DIR/"

cd "$WORK_DIR"
lake build vbm-probe-daemon vbm-audit-daemon vbm-recheck

for bin in vbm-probe-daemon vbm-audit-daemon vbm-recheck; do
  tmp_bin="$OUT_BIN/.${bin}.tmp.$$"
  cp ".lake/build/bin/$bin" "$tmp_bin"
  chmod 0755 "$tmp_bin"
  mv -f "$tmp_bin" "$OUT_BIN/$bin"
done

echo "Built VBM v9 binaries in $OUT_BIN:"
if command -v shasum >/dev/null 2>&1; then
  shasum -a 256 "$OUT_BIN/vbm-probe-daemon" "$OUT_BIN/vbm-audit-daemon" "$OUT_BIN/vbm-recheck"
else
  sha256sum "$OUT_BIN/vbm-probe-daemon" "$OUT_BIN/vbm-audit-daemon" "$OUT_BIN/vbm-recheck"
fi
