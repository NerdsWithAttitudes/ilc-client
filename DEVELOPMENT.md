# Development

Maintainer reference for the public `ilc` package.

## Local setup

```bash
./scripts/bootstrap_and_test.sh
```

This script creates `.venv`, installs TinyChain from Git, installs TinyChain's
`rjwt-py` Falcon-512 bindings, installs `ilc` in editable mode, and runs the
package test suite with `pytest`.

## Baseline checks

```bash
./.venv/bin/python -m pytest -q
./.venv/bin/python examples/abc.py --dry-run --json
./.venv/bin/python -m ilc.executable.benchmark --workload add_chain --provider plaintext --repeat 3 --output-format json
```

## Local integration check

Use this when a local or private ILC server is available:

```bash
ILC_INTEGRATION_SERVER=http://127.0.0.1:8700 ./scripts/integration_smoke.sh
```

## Prebuilt WASM integration

This repository consumes a prebuilt evaluator WASM artifact; it does not contain
the source code or toolchain needed to compile one. Provision the artifact with
`ILC_WASM_PATH` (or place it at the ignored default path
`artifacts/cipher_wasm.wasm`) and set `ILC_CLIENT_WASM_SHA256` to verify it before
installation. Artifact compilation and publication occur outside this
repository.

The public `scripts/ci_live_smoke.sh` script validates a provisioned artifact
against a configured service. It does not build the artifact or start the
service.

## GitHub Actions live integration check

Workflow: `.github/workflows/ci.yml`

- `Contract Tests` always runs (`pytest` + `examples/abc.py --dry-run --json`).
- `Live ABC Smoke` runs only when repository variable `ILC_ENABLE_LIVE_SMOKE=1`.
- Scheduled config drift check: `.github/workflows/preflight.yml`.

`Live ABC Smoke` validates the public client against the deployed/live backend.
It is expected to fail until that backend has been updated to the route
contract expected by this client branch and trusts the configured Falcon-512
CI public key. Keep `ILC_ENABLE_LIVE_SMOKE=0` for this PR unless the live
backend has already been upgraded.

Required repository configuration for `Live ABC Smoke`:

- Variables:
  - `ILC_INTEGRATION_SERVER` (for example `https://<cloud-run-url>`)
  - `TC_TOKEN_HOST` (for example `/lib/applied-physics/ilc_server/0.1.0`)
  - `TC_ACTOR_ID` (for example `ilc-ci-bot`; Falcon-512 actor IDs must not contain `/`)
  - `TC_TOKEN_TTL_SECS` (optional; defaults to `3600`)
  - `ILC_CLIENT_WASM_SHA256` (hex sha256 of `cipher_wasm.wasm`)
- Secrets:
  - `TC_FALCON512_SECRET_KEY_B64`
  - `TC_PUBLIC_KEY_B64`
  - one of:
    - `ILC_CLIENT_WASM_B64` (base64-encoded wasm), or
    - `ILC_CLIENT_WASM_URL` (download URL for wasm)

Configure the token-minting secrets and variables from a local Falcon keypair:

```bash
./scripts/configure_github_live_smoke.sh
```

Do not store `TC_BEARER_TOKEN` or `TC_INSTALL_BEARER_TOKEN` as GitHub secrets.
The workflows mint those short-lived tokens inside each job from
`TC_FALCON512_SECRET_KEY_B64`, which avoids scheduled/live-smoke failures from
expired static bearer tokens.

Local equivalent before push:

```bash
export ILC_CLIENT_WASM_SHA256="$(sha256sum /absolute/path/to/cipher_wasm.wasm | awk '{print $1}')"
```

Runtime requirements for local WASM check:
- Rust toolchain (`cargo`) available
- `maturin` (installed automatically by `scripts/install_tinychain_local.sh`)
- TinyChain `rjwt-py` installed from
  `https://github.com/TinyChain-Inc/rjwt.git#subdirectory=rjwt-py`
- network access to clone TinyChain public repos:
  - `https://github.com/TinyChain-Inc/client.git`
  - `https://github.com/TinyChain-Inc/tc-server.git`
  - `https://github.com/TinyChain-Inc/tc-ir.git`
  - `https://github.com/TinyChain-Inc/tc-state.git`
  - `https://github.com/TinyChain-Inc/tc-value.git`

Release governance checklist:
- `RELEASE_CHECKLIST.md`

Framework-gap tracking:
- `FRAMEWORK_GAPS.md`

## Executable benchmark checks

Baseline executable benchmark checks require no OpenFHE, WASM, or live ILC
service:

```bash
./.venv/bin/python -m pytest -q
./.venv/bin/python -m ilc.executable.benchmark \
  --workload add_chain \
  --provider plaintext \
  --repeat 3 \
  --output-format json
```

CKKS checks require optional OpenFHE Python and are skipped or fail with a
public missing-dependency error when OpenFHE is unavailable:

```bash
./.venv/bin/python -m pytest -q -m "ckks"
./.venv/bin/python -m ilc.executable.benchmark \
  --workload mnist_linear_v1_b1 \
  --provider ckks \
  --repeat 1 \
  --output-format json
```

Use `repeat=1` only as a smoke check. For reportable benchmark numbers, run a
larger repeat count and archive the JSON/CSV output outside Git.

ILC executable benchmark checks require the same externally provisioned WASM,
live service, credentials, and opaque provider configuration as the ABC smoke:

```bash
ILC_OFFLINE_CONFIG_JSON='<deployment-provided JSON>' \
./.venv/bin/python -m ilc.executable.benchmark \
  --workload add_chain \
  --provider ilc \
  --allow-experimental-ilc \
  --repeat 1 \
  --output-format json
```

Use `repeat=1` only as a smoke check. Store reportable output under the ignored
`benchmark-results/` directory or another external results archive.

## Scope reminder

- Keep this repo limited to public Python wrapper code and examples.
- Do not commit WASM artifacts.
- Do not add proprietary Rust source, private credentials, or internal runbooks.
