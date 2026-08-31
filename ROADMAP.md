# Roadmap

This document tracks planned, public-facing directions for the `ilc` client
package and related ecosystem dependencies.

## Planned examples

1. Encrypted neural-network inference example (MNIST)
- Add a reference example demonstrating encrypted inference on the MNIST dataset.
- Target: reviewer-friendly, reproducible workflow using the public Python
  client surface (`ILCClient`, `ILCServer`) and the documented setup path.

## Planned executable-encryption benchmark improvements

The provider-neutral executable benchmark is implemented in
`src/ilc/executable/`, with usage and validation documented in `README.md` and
`DEVELOPMENT.md`.

### Shaped encryption prerequisite and client-side executable encryption

Before claiming patent-shaped executable-program encryption, the canonical ILC
encrypt/decrypt contract should support **general shaped payloads**. Matrices,
tensors, and executable-program encodings are all ordinary shaped payloads.
Executable encryption itself remains a **client-side feature**.

Target model:

```text
shape + flattened integer/fixed-point payload + declared scale/budget
-> existing server encryption method
-> ciphertext body + opaque handle + tensor metadata
```

This should support matrices and tensors generally, including executable-program
encoding tensors such as adjacency matrices, opcode vectors, shape tables, and
input/output index maps. The server does not receive or understand an
executable-program object.

Canonical route policy:

- keep a single server encryption route;
- keep a single server decryption route;
- generalize the encrypt/decrypt payload contract to include shape metadata;
- do not add tensor-specific route names;
- do not add executable-program server endpoints or server-side executable
  program types.

Expected request/response contracts:

- opaque public encryption context;
- payload `shape`;
- flattened `payload`;
- declared `scale_bits` and/or `budget_log2`;
- encrypted tensor wrapper containing ciphertext, handle, shape, and scale.

Implementation rules:

- Reuse the existing encrypt/decrypt service boundary for the flattened
  payload.
- Treat missing shape as a flat payload with shape `[payload.len()]`.
- Validate `product(shape) == payload.len()`.
- Validate rank, dimensions, and payload capacity before encryption.
- Keep shape/scale metadata public and payload encryption generic.
- Do not add an executable-program-specific backend primitive, backend type, or
  route.
- Do not multiply endpoint concepts for scalar, vector, matrix, tensor, or
  executable-program payloads; these are all shaped payloads under the same
  encrypt/decrypt surface.
- Keep server ownership limited to setup, shaped-payload encryption, and
  shaped-payload decryption.
- Keep executable-program encoding and execution entirely out of the server.

Validation gates:

- tensor round-trip for vectors, matrices, and rank-3 tensors;
- shape mismatch rejects before encryption;
- decrypted payload preserves original shape and scale metadata;
- scalar/vector encryption remains valid under the generalized shaped-payload
  contract;
- executable benchmark can use shaped-payload encryption for non-data tensors
  without adding server knowledge of executable programs.

Patent-shaped executable-program encryption is layered as:

```text
PlainProgram
-> client-side graph/tensor encoding
-> provider-specific artifact:
   CKKS and offline ILC execute the same logical compiled nonce graph
-> encrypted program artifact
-> provider-owned encrypted-program execution path
```

The benchmark runtime validates public program metadata, then delegates to the
provider's typed `execute_program(encrypted_program, encrypted_inputs)` method.
It does not provide a plaintext graph-walk fallback for executable-encryption
claims. Both providers execute the same logical nonce graph: offline ILC and
CKKS encrypt adjacency (including branch incidence) plus input/output incidence, select operands without a
plaintext edge map, and then dispatch the public typed operation.
The server must not execute the encrypted program or receive the operation DAG
during evaluation.

Required end-state workflow:

```text
client encodes PlainProgram as graph/tensor payloads
-> selected provider encrypts program material and input tensors
-> client/WASM executes encrypted program over encrypted inputs
-> selected provider decrypts encrypted outputs
```

Server responsibilities:

- setup;
- shaped-payload encryption for data tensors and program-encoding tensors;
- shaped-payload decryption for outputs.

Server non-responsibilities:

- no executable-program route;
- no executable-program request/response type;
- no adjacency-matrix, opcode, or graph semantics;
- no operation DAG during evaluation;
- no client-side evaluation or online per-node executable-program assistance.

Client/WASM responsibilities:

- fixed-profile `PlainProgram` embedding with randomized rows inside public stages;
- encryption orchestration using the ordinary server encryption method;
- local ciphertext-domain `add`, `mul`, and `gemm`;
- encrypted-program execution over encrypted inputs;
- output orchestration using the ordinary server decryption method;
- no setup, encrypt, decrypt, auth, or secret-metric handling in the WASM
  evaluator artifact.

Client-side executable engineering procedure:

1. Program encoding
- `ProgramEncoding` is defined in the public client layer.
- Compile `PlainProgram` into a randomized nonce graph and encode shaped tensors:
  - fixed public execution-profile identifier and typed operation/stage quotas;
  - `(M, 2M)` adjacency matrix with left and right halves;
  - input selector matrix;
  - output selector matrix;
  - shape/lane metadata.
- Keep this encoding out of `ilc-types`, `ilc-server`, and `ilc-core`.

2. Program encryption
- `ILCProvider.encrypt_program` encodes `PlainProgram` locally.
- It calls the selected provider's ordinary encryption route for the adjacency
  tensor using the same context as input-data encryption.
- It returns a provider-owned encrypted artifact containing that tensor and
  encrypted branch incidence and input/output incidence, plus only the public opcode/type/level
  schedule from the validated `ProgramEncoding`.
- CKKS and offline ILC retain the same logical adjacency tensor layout but
  use provider-native ciphertext storage and arithmetic.

3. Client-side execution
- Require a provider-owned `execute_program` implementation for executable
  encryption.
- Both providers receive encrypted program material and encrypted input
  tensors, then execute entirely client-side without real/nonce row labels or
  plaintext graph edges.
- Both providers select operands through encrypted adjacency and select outputs
  through encrypted incidence. Each provider uses its native encrypted
  representation.
- This remains entirely client-side and must not require additional Rust backend
  or server API changes.

4. Runtime dispatch
- The public runtime requires a typed `execute_program` provider capability.
- Use it for ILC patented executable-encryption benchmarks.
- Encrypted adjacency is load-bearing in both provider representations.
- CKKS benchmarks executable-encryption semantics using its native SIMD
  representation rather than reproducing another provider's physical layout.
- Plaintext remains the public-DAG reference baseline.

Client-side validation gates:

- deterministic program encoding under an injected test RNG;
- traversal reads coordinates from the validated adjacency tensor without a
  second schedule representation;
- encrypted program tensors and encrypted data tensors use one context;
- no executable-program types or routes are added to `ilc-server`;
- no executable-program types are added to `ilc-types`;
- CKKS and offline ILC execution consume the same logical compiled graph;
- no server calls occur during encrypted-program execution;
- CKKS encrypted-program execution decrypts to the same outputs as plaintext DAG
  execution for encrypted-selector smoke workloads.
- ILC executable-program encryption produces a typed provider artifact carrying
  the encrypted adjacency tensor.
- ILC execution uses only local generic tensor and encrypted-selection routes.

Follow-up work:

1. Common fixed-profile nonce-graph adjacency model (completed)
- Encrypt adjacency, input/output selectors, and nonce-input values; encode static
  branch choice as active encrypted incidence; expose the augmented
  typed topology as declared benchmark leakage.
- Validate staged rows and execute encrypted weighted selection without
  inspecting selector coordinates.
- Use only `ILCClient` homomorphic operations during execution.
- Use `ILCServer` only for ordinary setup, shaped encryption, and
  shaped decryption at the trust boundary.
- Do not add graph-specific backend routes, server API endpoints, server-side
  executable types, or setup/decrypt logic in the evaluator.
- Validate the same arithmetic smoke workloads as CKKS while keeping the
  provider-specific leakage statements distinct.

2. CKKS execution correctness (completed; matched measurement pending)
- Use the provider's native tensor representation and arithmetic operations.
- Remeasure both providers under the matched equal-workload protocol before
  recording results with explicit machine, leakage, and OpenFHE metadata.

3. Deployment-owned offline configuration (completed)
- Keep private representation and tuning parameters outside the public client.
- Load validated settings from deployment configuration.
- Record only public capability, timing, accuracy, and security metadata.

4. Larger executable benchmark fixtures
- Add reviewer-scale MNIST or similar inference fixtures that remain
  deterministic and package-resident.
- Keep fixture generation reproducible from checked-in scripts and avoid
  network downloads during benchmark execution.

5. Optional provider capabilities
- Add future operations through optional capability protocols or explicit
  capability discovery, not by growing the required provider protocol without a
  separate design note.

## Planned security upgrades

1. Post-quantum upgrade path for token signing/verification
- Track and adopt post-quantum security support in `rjwt`.
- Reference issue: https://github.com/TinyChain-Inc/rjwt/issues/4
- Goal: maintain clear migration guidance while adopting PQ-ready auth.

## Planned performance work

1. Memory and accelerator improvements in `ha-ndarray`
- Optimize memory usage to improve runtime efficiency for ILC workloads.
- Add explicit automatic GPU support where available.
- Goal: reduce memory pressure and improve throughput for evaluator operations.
