#!/usr/bin/env bash
set -euo pipefail
set +x

REPO="NerdsWithAttitudes/ilc-client"
RUN_ID="${RUN_ID:-28011743887}"

ACTOR_ID="ilc-ci-bot"
TOKEN_HOST="/lib/applied-physics/ilc_server/0.1.0"
SERVER_LIB="/lib/applied-physics/ilc_server/0.1.0"
CLIENT_LIB="/lib/applied-physics/ilc_client/0.1.0"
TTL_SECS="${TTL_SECS:-604800}"

SECRET_KEY_FILE="ilc-client-public/.secrets/ilc_falcon512_secret_key.b64"
PUBLIC_KEY_FILE="ilc-client-public/.secrets/ilc_public_key.b64"

if [[ ! -f "$SECRET_KEY_FILE" || ! -f "$PUBLIC_KEY_FILE" ]]; then
  echo "missing Falcon key files under ilc-client-public/.secrets" >&2
  exit 1
fi

SECRET_KEY_B64="$(tr -d '[:space:]' < "$SECRET_KEY_FILE")"
PUBLIC_KEY_B64="$(tr -d '[:space:]' < "$PUBLIC_KEY_FILE")"

mint_token() {
  cargo run --quiet --locked --manifest-path tc-server/Cargo.toml \
    --example rjwt_install_token -- \
    --host "$TOKEN_HOST" \
    --actor "$ACTOR_ID" \
    --ttl-secs "$TTL_SECS" \
    --secret-key-b64 "$SECRET_KEY_B64" \
    --alg falcon512 \
    "$@"
}

echo "minting fresh Falcon-512 runtime token..."
RUNTIME_OUT="$(mint_token --mode 700 --lib "$SERVER_LIB" --lib "$CLIENT_LIB")"
RUNTIME_TOKEN="$(printf '%s\n' "$RUNTIME_OUT" | sed -n 's/^bearer_token: //p')"

echo "minting fresh Falcon-512 install token..."
INSTALL_OUT="$(mint_token --lib "$SERVER_LIB" --lib "$CLIENT_LIB")"
INSTALL_TOKEN="$(printf '%s\n' "$INSTALL_OUT" | sed -n 's/^bearer_token: //p')"

if [[ -z "$RUNTIME_TOKEN" || -z "$INSTALL_TOKEN" ]]; then
  echo "failed to parse minted bearer tokens" >&2
  exit 1
fi

echo "updating GitHub variables..."
gh variable set TC_ACTOR_ID --repo "$REPO" --body "$ACTOR_ID"
gh variable set TC_TOKEN_HOST --repo "$REPO" --body "$TOKEN_HOST"
gh variable set ILC_ENABLE_LIVE_SMOKE --repo "$REPO" --body "1"

echo "updating GitHub secrets..."
gh secret set TC_PUBLIC_KEY_B64 --repo "$REPO" --body "$PUBLIC_KEY_B64"
gh secret set TC_BEARER_TOKEN --repo "$REPO" --body "$RUNTIME_TOKEN"
gh secret set TC_INSTALL_BEARER_TOKEN --repo "$REPO" --body "$INSTALL_TOKEN"

echo "rerunning failed jobs for run $RUN_ID..."
gh run rerun "$RUN_ID" --repo "$REPO" --failed

echo "done. Watch with:"
echo "gh run watch $RUN_ID --repo $REPO"
