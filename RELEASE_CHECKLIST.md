# Release Checklist

This checklist defines how to provision a released ILC client WASM artifact and
validate it through `ilc-client-public` CI. This repository does not compile or
publish the proprietary artifact.

## 1) Provision a released WASM artifact

Obtain these values from the artifact publisher:

1. An immutable, versioned artifact URL (or the artifact bytes for CI secret
   provisioning).
2. Its digest:
   - `sha256sum cipher_wasm.wasm`
3. A release record containing:
   - artifact URL
   - SHA-256
   - source commit/tag

Artifact compilation and publication are outside the scope of this public
repository.

## 2) Provision CI test identity

1. Generate a dedicated CI keypair.
2. Add CI public key to ILC server allowlist.
3. Mint a test token for CI actor with least-privilege route scope and short TTL.
4. Confirm token audience/host aligns with:
   - `/lib/applied-physics/ilc_server/0.1.0`
   - `/lib/applied-physics/ilc_client/0.1.0`

## 3) Configure `ilc-client-public` GitHub repo

Repository variables:

- `ILC_ENABLE_LIVE_SMOKE=1`
- `ILC_INTEGRATION_SERVER=https://<cloud-run-url>`
- `TC_TOKEN_HOST=/lib/applied-physics/ilc_server/0.1.0`
- `TC_ACTOR_ID=ilc-ci-bot`
- `TC_TOKEN_TTL_SECS=3600`
- `ILC_CLIENT_WASM_SHA256=<sha256-hex>`

Repository secrets:

- `TC_FALCON512_SECRET_KEY_B64=<ci Falcon-512 private key b64>`
- `TC_PUBLIC_KEY_B64=<ci public key b64>`
- one of:
  - `ILC_CLIENT_WASM_URL=<immutable versioned URL>`
  - `ILC_CLIENT_WASM_B64=<base64 wasm>`

Provision repository variables and secrets through the
organization-approved administrator process. The public client repository does
not contain or prescribe a command that mutates GitHub repository settings.
Place signing material in the protected `live-smoke` GitHub Environment and
require administrator approval before its jobs can access secrets.

Do not store static `TC_BEARER_TOKEN` or `TC_INSTALL_BEARER_TOKEN` secrets.
The workflows mint fresh short-lived tokens at job runtime.

## 4) Local parity check before push

Run public package checks from `ilc-client-public`:

```bash
./scripts/bootstrap_and_test.sh
```

With a prebuilt artifact and configured live service, run:

```bash
ILC_WASM_PATH=/absolute/path/to/cipher_wasm.wasm \
ILC_CLIENT_WASM_SHA256="<sha256-hex>" \
./scripts/ci_live_smoke.sh
```

The remaining service, identity, and token variables listed in
`DEVELOPMENT.md` must also be configured. This check consumes and verifies the
artifact; it does not compile it or start a service.

## 5) CI pass criteria

- `Contract Tests` passes.
- `Live ABC Smoke` preflight step passes (no missing config).
- `Live ABC Smoke` run passes end-to-end against deployed server.

## 6) Drift guard

- Public repo workflow `.github/workflows/preflight.yml` runs scheduled preflight
  checks for required live-smoke variables/secrets.
