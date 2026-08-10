#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/tinychain_revisions.sh"

VENV_DIR="${VENV_DIR:-.venv}"
if [[ "$VENV_DIR" = /* ]]; then
  VENV_PATH="$VENV_DIR"
else
  VENV_PATH="$ROOT/$VENV_DIR"
fi
PYTHON_BIN="${VENV_PATH}/bin/python"
PIP_BIN="${VENV_PATH}/bin/pip"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "error: Python virtualenv not found at $VENV_DIR; run ./scripts/bootstrap_and_test.sh first" >&2
  exit 1
fi

if "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1
import tinychain as tc
try:
    _ = tc.KernelHandle.local
except Exception:
    raise SystemExit(1)
PY
then
  echo "tinychain-local already available"
  exit 0
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "error: cargo is required to build tinychain-local" >&2
  echo "hint: install Rust toolchain and re-run" >&2
  exit 1
fi

"$PIP_BIN" install maturin

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

clone_framework_repo() {
  local name="$1"
  local revision="$2"
  local destination="$3"

  git init -q "$destination"
  git -C "$destination" remote add origin "https://github.com/TinyChain-Inc/$name.git"
  git -C "$destination" fetch -q --depth 1 origin "$revision"
  git -C "$destination" checkout -q --detach FETCH_HEAD
}

# Keep this revision set aligned with the validated TinyChain submodules in the
# parent ILC repository. Independent repository heads are not a release unit.
clone_framework_repo client "$TINYCHAIN_CLIENT_REV" "$TMP_DIR/client"
clone_framework_repo tc-server "$TINYCHAIN_SERVER_REV" "$TMP_DIR/tc-server"
clone_framework_repo tc-ir "$TINYCHAIN_IR_REV" "$TMP_DIR/tc-ir"
clone_framework_repo tc-state "$TINYCHAIN_STATE_REV" "$TMP_DIR/tc-state"
clone_framework_repo tc-value "$TINYCHAIN_VALUE_REV" "$TMP_DIR/tc-value"
clone_framework_repo tc-wasm "$TINYCHAIN_WASM_REV" "$TMP_DIR/tc-wasm"

mkdir -p "$TMP_DIR/deps"
clone_framework_repo pathlink "$PATHLINK_REV" "$TMP_DIR/deps/pathlink"
clone_framework_repo rjwt "$RJWT_REV" "$TMP_DIR/deps/rjwt"

(
  cd "$TMP_DIR/client/rust"
  VIRTUAL_ENV="$VENV_PATH" PATH="$VENV_PATH/bin:$PATH" "$VENV_PATH/bin/maturin" develop --release
)

"$PYTHON_BIN" - <<'PY'
import tinychain as tc
_ = tc.KernelHandle.local
print("tinychain-local installed")
PY
