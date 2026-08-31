#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/tinychain_revisions.sh"

VENV_DIR="${VENV_DIR:-.venv}"
SERVER="${ILC_INTEGRATION_SERVER:-}"
TOKEN="${TC_BEARER_TOKEN:-}"
INSTALL_TOKEN="${TC_INSTALL_BEARER_TOKEN:-}"
PUBKEY="${TC_PUBLIC_KEY_B64:-}"
TOKEN_HOST="${TC_TOKEN_HOST:-/lib/applied-physics/ilc_server/0.1.0}"
WASM_SHA256="${ILC_CLIENT_WASM_SHA256:-}"

if [[ -z "$SERVER" ]]; then
  echo "error: ILC_INTEGRATION_SERVER is required" >&2
  exit 1
fi

if [[ -z "$TOKEN" ]]; then
  echo "error: TC_BEARER_TOKEN is required" >&2
  exit 1
fi

if [[ -z "$INSTALL_TOKEN" ]]; then
  echo "error: TC_INSTALL_BEARER_TOKEN is required" >&2
  echo "  It must authorize installing /lib/applied-physics/ilc_client/0.1.0 into the local TinyChain kernel." >&2
  echo "  Do not reuse TC_BEARER_TOKEN unless that token was minted with the client-library install claim." >&2
  exit 1
fi

if [[ -z "$PUBKEY" ]]; then
  echo "error: TC_PUBLIC_KEY_B64 is required" >&2
  exit 1
fi

if [[ -z "$WASM_SHA256" ]]; then
  echo "error: ILC_CLIENT_WASM_SHA256 is required" >&2
  exit 1
fi

WASM_PATH="${ILC_WASM_PATH:-$ROOT/artifacts/cipher_wasm.wasm}"
mkdir -p "$(dirname "$WASM_PATH")"
DOWNLOADED_WASM=""
cleanup_download() {
  if [[ -n "$DOWNLOADED_WASM" && -f "$DOWNLOADED_WASM" ]]; then
    rm -f -- "$DOWNLOADED_WASM"
  fi
}
trap cleanup_download EXIT

if [[ ! -f "$WASM_PATH" ]]; then
  DOWNLOADED_WASM="$(mktemp "${WASM_PATH}.download.XXXXXX")"
  if [[ -n "${ILC_CLIENT_WASM_B64:-}" ]]; then
    printf '%s' "$ILC_CLIENT_WASM_B64" | base64 -d > "$DOWNLOADED_WASM"
  elif [[ -n "${ILC_CLIENT_WASM_URL:-}" ]]; then
    curl --fail --silent --show-error --location \
      --proto '=https' --proto-redir '=https' --max-redirs 3 \
      "$ILC_CLIENT_WASM_URL" -o "$DOWNLOADED_WASM"
  else
    echo "error: provide ILC_WASM_PATH or one of ILC_CLIENT_WASM_B64 / ILC_CLIENT_WASM_URL" >&2
    exit 1
  fi
fi

VERIFY_PATH="${DOWNLOADED_WASM:-$WASM_PATH}"

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_SHA256="$(sha256sum "$VERIFY_PATH" | awk '{print tolower($1)}')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL_SHA256="$(shasum -a 256 "$VERIFY_PATH" | awk '{print tolower($1)}')"
else
  echo "error: need sha256sum or shasum to verify wasm integrity" >&2
  exit 1
fi

EXPECTED_SHA256="$(printf '%s' "$WASM_SHA256" | tr '[:upper:]' '[:lower:]')"
if [[ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]]; then
  echo "error: wasm sha256 mismatch" >&2
  echo "  expected: $EXPECTED_SHA256" >&2
  echo "  actual:   $ACTUAL_SHA256" >&2
  exit 1
fi

if [[ -n "$DOWNLOADED_WASM" ]]; then
  chmod 600 "$DOWNLOADED_WASM"
  if ! ln -- "$DOWNLOADED_WASM" "$WASM_PATH"; then
    echo "error: refusing to replace an evaluator artifact created during verification" >&2
    exit 1
  fi
  rm -f -- "$DOWNLOADED_WASM"
  DOWNLOADED_WASM=""
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  "$VENV_DIR/bin/pip" install "$TINYCHAIN_PY_SPEC"
  "$VENV_DIR/bin/pip" install -e .
fi

./scripts/install_tinychain_local.sh

export TC_BEARER_TOKEN="$TOKEN"
export TC_INSTALL_BEARER_TOKEN="$INSTALL_TOKEN"
export TC_PUBLIC_KEY_B64="$PUBKEY"
export TC_TOKEN_HOST="$TOKEN_HOST"
export ILC_INTEGRATION_SERVER="$SERVER"
export ILC_WASM_PATH="$WASM_PATH"

if [[ -z "${ILC_LOCAL_DATA_DIR:-}" ]]; then
  ILC_LOCAL_DATA_DIR="$(mktemp -d)"
  trap 'rm -rf "$ILC_LOCAL_DATA_DIR"' EXIT
fi
export ILC_LOCAL_DATA_DIR

"$VENV_DIR/bin/python" examples/abc.py \
  --server "$SERVER" \
  --wasm-path "$WASM_PATH" \
  --json
