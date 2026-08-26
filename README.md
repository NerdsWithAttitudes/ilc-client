# ilc

Python integration package for Infinite Lattice Cryptography (ILC).

## Service and data-use disclaimer

- The public ILC Server currently has no service-level agreement (SLA).
- The ILC Server and this `ilc` client package are under active development.
  Interfaces and behavior may change, regress, or break without prior notice.
- Do not upload sensitive data to the ILC Server, including personally
  identifiable information (PII), protected health information (PHI), financial
  account data, regulated data, or confidential production data.

## Scope

This repository provides Python integration wrappers only:
- remote server calls for authenticated `encrypt` and `decrypt`
- local WASM calls for evaluator-side `add`, `mul`, and `gemm`
- provider-neutral executable-encryption benchmark contracts and CLI
- one reference demonstration script: `a + b - c`

This repository does not contain proprietary implementation internals.

`ILCClient` is ciphertext-domain only. Its evaluator methods operate on
ciphertext payloads and do not expose separate exact-vs-approx client classes.

## Package map

- Server route wrapper: `ILCServer` in `src/ilc/library.py`
- Client route wrapper: `ILCClient` in `src/ilc/library.py`
- Runtime helpers: `build_local_kernel` and `wasm_install` in `src/ilc/runtime.py`
- Executable benchmark contracts/runtime: `src/ilc/executable/`
- Executable benchmark protocol and measurement status: `BENCHMARK_RESULTS.md`
- Transport/auth execution: TinyChain built-ins (`tc.execute`, `tc.backend`,
  bearer-token flow in TinyChain client runtime)
- Demonstration script: [`examples/abc.py`](examples/abc.py)

## API surface

- Ciphertext evaluator ops: `add`, `mul`, `gemm`
- Route methods return `OpRef`; execute with `tc.execute(op)` inside
  `with tc.backend(...):`.
- The `a + b - c` script is a demonstration wrapper over these ciphertext ops.
- Executable benchmark CLI: `python -m ilc.executable.benchmark`.

### Reviewer-Facing Capability Split

The public API keeps one server wrapper and one client wrapper:

- `ILCServer`: `setup`, `encrypt`, `decrypt`
- `ILCClient`: `add`, `mul`, `gemm`, plus evaluator-internal `select_batch`

Construct each wrapper with one immutable `ILCMode`; callers never select a
route or mode per operation. `ILCServer.setup` returns the configured context.
`encrypt` and `decrypt` take that context explicitly. `ILCClient` evaluator ops
consume opaque ciphertext payloads and the same public context. The standard
mode is the default; offline mode is experimental and requires explicit opt-in
at setup.

### Operation Dependency Matrix

- `setup`: server-side; creates the public encryption context from deployment
  configuration and server-held secret state.
- `encrypt`: server-side; requires the configured context, shaped plaintext payload,
  and optional budget.
- `decrypt`: server-side; requires the configured context, ciphertext, and any opaque
  ciphertext handle.
- `add`: local evaluator-side; requires context and ciphertexts.
- `mul`: local evaluator-side; requires context, ciphertexts, and any
  evaluation data returned by the configured service.
- `gemm`: local evaluator-side; requires context, ciphertexts, and any
  evaluation data returned by the configured service.

Deployment-specific setup parameters and ciphertext bodies are opaque to this
package. Applications obtain them from the configured service and pass them
back through the typed public wrappers without inspecting their representation.

## Default configuration constants

- server authority: `https://api.tctest.net`
- server library root: `/lib/applied-physics/ilc_server/0.1.0`
- client library root: `/lib/applied-physics/ilc_client/0.1.0`
- default local authority: `http://127.0.0.1:8700`
- default WASM path: `artifacts/cipher_wasm.wasm` (not committed)
- local compute defaults: `ilc.DEFAULT_COMPUTE` (`metric`)

These are exposed from `ilc.config` and can be overridden.

## Installation

```bash
pip install "tinychain @ git+https://github.com/TinyChain-Inc/client.git#subdirectory=py"
pip install -e .
```

The package metadata installs the required pinned Falcon-512 `rjwt-py`
binding; authentication support is not an optional extra.

## Reproducible run (`a + b - c`)

```bash
# 1) Install dependencies and run the local contract suite
./scripts/bootstrap_and_test.sh

# 2) Generate a local keypair (public key only is shared)
./scripts/generate_keypair.sh

# 3) Register the public key with the service administrator:
#    email the service administrator with:
#    - actor id (e.g. ilc-ci-bot; Falcon-512 actor IDs must not contain `/`)
#    - contents of .secrets/ilc_public_key.b64

# 4) Set the non-secret runtime configuration
export TC_PUBLIC_KEY_B64="$(cat .secrets/ilc_public_key.b64)"
export TC_ACTOR_ID="ilc-ci-bot"
export TC_TOKEN_HOST="/lib/applied-physics/ilc_server/0.1.0"
# optional but recommended: enforce WASM integrity at runtime
export ILC_CLIENT_WASM_SHA256="<sha256 hex of cipher_wasm.wasm>"

# 5) Verify configuration
python examples/abc.py --dry-run

# 6) Mint short-lived scoped tokens locally and run the demonstration without
#    printing or persisting those tokens (requires prebuilt client WASM)
TC_FALCON512_SECRET_KEY_B64="$(cat .secrets/ilc_falcon512_secret_key.b64)" \
python scripts/mint_ci_tokens.py --exec python examples/abc.py \
  --server https://api.tctest.net \
  --wasm-path /path/to/cipher_wasm.wasm \
  --a 7 --b 5 --c 3

```

Use `--json` for machine-readable output in automation.

If `ILC_CLIENT_WASM_SHA256` is set, runtime installation enforces that hash
before loading the WASM artifact.

For GitHub CI, do not store runtime, install, or evaluator bearer tokens as
long-lived secrets. Repository administrators provision the Falcon key through
the organization-approved secrets-management process; CI mints fresh
short-lived tokens inside each live-smoke job. This repository does not mutate
GitHub repository secrets or variables.

The service administrator authorizes an actor by registering its public key.
The actor retains its private key and mints its own short-lived bearer tokens;
the administrator does not issue per-session bearer tokens.

## TinyChain execution model

- Normal mode: call route methods inside
  `with tc.backend(kernel, bearer_token=...):`.
- Deferred mode: use `with tc.backend(..., auto_execute=False)` (or
  `mode="deferred"` where available), then call `tc.execute(opref)` explicitly.
- No package-local HTTP transport wrappers or custom response-envelope parsers
  are used.
- Client operation payloads in this package include only domain inputs.
- Active framework-gap candidates (if any) are tracked in `FRAMEWORK_GAPS.md`.

## Executable encryption benchmark

The executable benchmark compares provider-neutral encrypted execution across
deterministic workloads. Its evaluator threat model, declared leakage,
incidence-privacy game, and testable noninterference obligations are specified
in [`EXECUTABLE_SECURITY_MODEL.md`](EXECUTABLE_SECURITY_MODEL.md). It times:

```text
input encryption + program encryption
-> node-by-node encrypted execution
-> output decryption
-> tolerance validation against plaintext reference
```

Provider comparisons use `comparison_time_s`, defined as client-local
encrypted-program execution only. It is identical to `execution_time_s` and
excludes setup, compilation, trusted encryption/decryption, and protocol
transport. `total_time_s` remains the complete lifecycle measurement and must
not be used as the cryptographic execution comparison when providers have
different trust and transport boundaries.

`BENCHMARK_RESULTS.md` defines the matched measurement protocol and reports its
current bounded observation with an explicit claim boundary. Smoke-test output
is not a reportable measurement.

The compiler embeds each program into an `ExecutableProfile` with fixed
input-shape and typed-operation quotas by public execution stage. Real rows are
placed into profile slots and all unused slots become nonce rows. It randomizes
row order within each stage and encodes the augmented graph in an `(M, 2M)`
adjacency `Tensor`, with left and right operand halves. Opcodes, operand type
signatures, stages, and tensor shapes remain public because the runtime needs
them for typed dispatch. Adjacency, including conditional branch choices, and input/output incidence are encrypted
with each provider's ordinary tensor-encryption API. No evaluator artifact
retains their plaintext values or aggregate real/nonce counts.

Profiles used for cross-program confidentiality must be chosen independently of
the protected program. The benchmark's automatically derived profile is a
performance convenience and does not hide that workload's operation histogram.

CKKS and experimental offline ILC consume the same logical compiled nonce
graph, but each provider uses its native ciphertext representation. For each
public row, the shared interpreter homomorphically selects operands from all
earlier shape-compatible rows using encrypted adjacency entries, dispatches the
public opcode, and uses encrypted output incidence to recover the requested
outputs. Rows at the same public dependency stage batch their encrypted
selections into one provider invocation; `SELECT` scans both adjacency halves as
one selection and performs no additional ciphertext arithmetic. Execution
remains entirely client-local. The current dense traversal is quadratic in
augmented node count; a future sparse `Tensor` layout can change storage and
selection cost without changing the compiler or executor API.

Conditional control flow uses a public `SELECT` opcode whose chosen dependency
is encoded directly in encrypted adjacency. Exactly one edge is active across
the row's two candidate halves. Both candidate subgraphs execute on the fixed
public schedule; encrypted incidence chooses the logical result. Nonce `SELECT`
rows receive random active edges, so their logical behavior is unrelated to the
protected program while remaining shape-valid. This hides static program branch
choices without an observable data-dependent physical jump. Runtime-data
predicates are not part of the current contract.

Reviewer model:

```text
PlainProgram
-> ProgramEncoding tensors
   - public opcode/type/level schedule
   - plaintext adjacency, including branch incidence, and I/O incidence, visible only before encryption
-> provider-native encrypted program artifact
   - encrypted adjacency, input-selector, and output-selector Tensors
   - no plaintext edge or route copy
-> provider.execute_program(encrypted_program, encrypted_inputs)
-> encrypted outputs
-> decrypt and validate
```

Neither artifact labels rows as real or nonce or reports aggregate real/nonce
counts. Both benchmarks deliberately leak the execution-profile identifier,
augmented size/order, typed opcode/shape schedule, public stages, and external
port identifiers. They do not expose graph edges, row-to-input routes, or
row-to-output routes. Fixed-profile nonce augmentation provides structural
obfuscation under this leakage model; it is not presented as a general
private-function-evaluation proof.

This benchmark targets confidentiality under an actively controlled evaluator,
not execution integrity. The device owner may modify public opcodes and
homomorphic ciphertexts, but receives no decryption, validity decision, or
plaintext-result feedback. Under the selected provider's ciphertext-security
assumption, such manipulation is adversarial post-processing and must not reveal
hidden incidence or plaintext values beyond the declared public profile. It may
still corrupt the result or prevent completion.

Execution is dispatched through an evaluator-only provider view. The CKKS view
contains no secret key or decrypt API. The ILC view contains no server object,
decrypt context, or server bearer token and requires a separately scoped local
`TC_EVALUATOR_BEARER_TOKEN`. This credential must authorize only the local
installed evaluator library, not hosted encryption or decryption routes; the
TinyChain local kernel verifies its Falcon-512 signature and route claims.

The benchmark orchestrator still holds the owner provider in order to encrypt
inputs and validate decrypted outputs. A deployment claiming protection from a
physically controlled evaluator must provision only the evaluator view on that
device; benchmark-process co-location is not that deployment boundary.

| Provider | Program tensors encrypted? | Executor sees plaintext graph? | Status |
| --- | --- | --- | --- |
| `ckks` | Adjacency, I/O incidence, and packed data | Public opcode/type/level schedule | CKKS-native SIMD baseline |
| `ilc` | Adjacency, I/O incidence, and encrypted data | Public opcode/type/level schedule | Experimental offline mode; no IND-CPA claim |
| `plaintext` | No | Yes | Reference baseline only |

### CKKS GEMM adapter

The CKKS provider's GEMM implementation is provider-specific benchmark code,
not part of the shared executable-graph format or the ILC evaluator. OpenFHE
provides the underlying CKKS operations, including encrypted multiplication,
rotation, inner product, and key switching, but not one operation matching this
client's general packed rank-2/rank-3 tensor `gemm` contract. The adapter in
`src/ilc/executable/providers/ckks.py` therefore owns CKKS packing, batched shape
handling, inner-product reduction, and output-slot placement. The ILC provider
implements the same public `gemm` contract through its local evaluator WASM.

For ILC, the trusted server performs setup plus shaped encryption
and decryption. Program encoding is client-side, and encrypted-graph execution
uses only local WASM routes. No server request occurs during `execute_program`.

TFHE is intentionally not included in the executable-encryption benchmark
surface. Its bit-level ciphertext model is a poor fit for this quantitative
tensor benchmark, where CKKS-style approximate arithmetic evaluates real-valued
matrix/tensor workloads directly. A second approximate or arithmetic FHE backend
would be the right next portability check.

Plaintext smoke benchmark:

```bash
python -m ilc.executable.benchmark \
  --workload add_chain_v2 \
  --provider plaintext \
  --repeat 3 \
  --output-format json
```

Optional CKKS support requires OpenFHE Python:

```bash
pip install -e ".[ckks]"
python -m ilc.executable.benchmark \
  --workload mnist_linear_v1_b1 \
  --provider ckks \
  --repeat 1 \
  --output-format json
```

`--repeat 1` is a smoke-test setting. Use a larger repeat count for reported
benchmark numbers so setup/runtime noise is averaged. The CKKS config uses
SIMD packing and `scaling_technique="openfhe-auto"`; each fresh benchmark
process derives a sufficient multiplicative-depth and slot budget for its one
selected workload.
This records OpenFHE Python 1.5.x CKKS execution using the provider's standard
automatic scaling and level-management behavior.

Generated JSON benchmark output is written to the requested `--output-path`.

The ILC provider uses only public `ILCServer`, `ILCClient`, TinyChain
execution, and WASM-install surfaces. Live ILC execution requires server
credentials and local WASM runtime prerequisites. In CI, the live executable
benchmark smoke runs only when the live-smoke gate is enabled.

The deployment supplies the validated offline configuration through
`ILC_OFFLINE_CONFIG_JSON`. Its contents are intentionally opaque to the public
client and are not included in benchmark reports.

Select the experimental mode for fully offline local evaluation:

```python
from ilc import ILCMode
from ilc.executable.providers.ilc import ILCConfig, ILCProvider

provider = ILCProvider.from_environment(
    ILCConfig(
        mode=ILCMode.OFFLINE,
        allow_experimental=True,
    )
)
```

For a reportable adapter comparison, install OpenFHE, configure the live ILC
environment, commit the exact code to measure, and use the matched protocol.
It creates fresh workload-specific processes, randomizes provider order, pins
threading and CPU affinity, retains every raw sample, validates all receipts,
and produces bootstrap confidence intervals.

```bash
python -m ilc.executable.benchmark \
  --matched --acknowledge-adapter-scope \
  --provider ilc --provider ckks \
  --workload add_chain_v2 \
  --workload mul_chain \
  --workload gemm_chain_small \
  --workload mnist_linear_v1_b1 \
  --workload mnist_linear_v1_b16 \
  --process-blocks 1 --repeat 1 \
  --matched-wall-clock-seconds 3300 \
  --output-path benchmark-results/matched-<commit-sha>
```

The CLI rejects dirty tracked worktrees, reused output directories, missing or
invalid receipts, mismatched profiles/fidelity/capacity, and environment drift.
See `BENCHMARK_RESULTS.md` for the frozen protocol and claim boundary.

ILC encryption crosses the trusted-server route while CKKS encryption runs in
the local OpenFHE process. End-to-end encryption time therefore includes ILC
request handling and protocol encoding. Benchmark receipts identify each
provider's encryption boundary and make `comparison_scope` explicit so report
tooling cannot silently substitute lifecycle latency for execution latency.

The default ILC mode remains the production configuration. The experimental
offline mode supports local add, multiply, and approximate rank-2/rank-3
batched GEMM, but has **no IND-CPA claim**. The selected encryption setting does
not change this mode-level limitation.

The ILC tensor provider is a live integration adapter over the canonical route
contract. It encrypts the adjacency tensor and nonce inputs through ordinary
trusted-server tensor routes and evaluates the resulting program locally.
Benchmark reports identify graph dimensions and interpreter work separately
from logical circuit work and always label this mode
`experimental; no IND-CPA claim`.

## Maintenance

Development workflow and validation commands are in `DEVELOPMENT.md`.
CI configuration (including optional live integration checks against a deployed server) is also
documented there.
Contribution guidelines are in `CONTRIBUTING.md`.
Planned future work is tracked in `ROADMAP.md`.
