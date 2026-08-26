# Executable-Encryption Benchmark Protocol

Status: one bounded matched measurement was collected on 2026-08-26. It is a
validated descriptive observation, not an inferential performance claim.

## Claim boundary

This benchmark measures the current ILC and OpenFHE CKKS encrypted-incidence
interpreter adapters, not primitive ILC and CKKS addition or multiplication
kernels. It does not establish a general HE performance advantage or a
security-equivalent cryptosystem comparison. Earlier numbers used unmatched
provider sizing and are not part of the current evidence set.

Publish a result only when both provider receipts validate and use the same
workload, useful outputs, leakage contract, fidelity target, batch, hardware,
and amortization rule. Each provider/workload receipt must run in a fresh
process with a fresh workload-specific profile and minimum workload-specific
layout capacity. The ILC private carrier profile remains deployment supplied;
only its public payload layout is minimized per workload. Exact carrier
parameters and tuning values are outside this public report. The adapter
rejects inputs outside the deployment-declared admission range before
measurement.

## Required receipt fields

`benchmark_result_v8` records provider setup, compilation, encryption,
encrypted-incidence execution, decryption, total time, validation error,
interpreter operation counts, logical and augmented node counts, ciphertext
counts exposed by the provider, layout/packing metadata, provider configuration,
every individual timed iteration, the untimed warmup count, CPU affinity,
thread limits, machine and runtime information, exact package versions, the
public benchmark profile, and per-iteration commitments to the exact correlated program
encoding executed by both providers.

`matched_benchmark_v1` is the reportable orchestration protocol. The bounded
profile runs one fresh process and one fresh workload-minimal provider context
per provider/workload pair. Every child also receives an isolated persisted-data
directory, preventing profile hydration from a preceding workload. Each process performs one untimed warmup followed
by one retained iteration. Provider order alternates deterministically across
the workload sequence; both provider children and the local ILC server are
pinned to the same CPU and inherit single-thread limits. No timing outliers are
removed, and any skip,
validation failure, missing sample, capacity mismatch, profile mismatch,
environment drift, or dirty tracked worktree fails the run.

The runner enforces a predeclared 3,300-second wall-clock budget for all timed
provider children. This profile is intentionally a validated single-shot
measurement designed to finish within one hour on the reference host. It
prioritizes a reproducible equal-interface measurement over repeated-sample
inference.

Process means are the independent statistical samples. The summary reports
the observed process time and paired CKKS/ILC ratio. Standard deviation,
coefficient of variation, and bootstrap intervals are `null` rather than
manufactured from one sample.
Setup is reported separately, as a cold `setup + lifecycle` value, and amortized
over the predeclared one-iteration horizon; it is never silently omitted from
lifecycle accounting. The summary emits observed CKKS/ILC ratios for setup,
compilation, encryption, execution, decryption, total lifecycle, cold lifecycle,
and amortized lifecycle so that no single favorable timing phase stands in for
the complete result.
One process block does not authorize a statistically resolved advantage. The
summary reports the observed paired direction, but sets both
resolved-advantage flags to false. A later high-powered run requires
at least five process blocks and may use the same protocol with a separately
approved runtime budget.

## Bounded matched observation — 2026-08-26

The complete protocol finished in 12 minutes 57 seconds. All ten child receipts
and every output validation passed. Times below are seconds; ratios are the
observed `CKKS / ILC` values from the single paired process block.

| Workload | ILC execution | CKKS execution | Execution ratio | ILC cold lifecycle | CKKS cold lifecycle | Cold ratio | ILC max error | CKKS max error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `add_chain_v2` | 0.890 | 138.829 | 155.93 | 1.782 | 140.831 | 79.01 | 1.53e-6 | 1.58e-11 |
| `mul_chain` | 0.134 | 38.193 | 285.57 | 0.742 | 39.793 | 53.65 | 1.62e-6 | 1.54e-12 |
| `gemm_chain_small` | 0.133 | 61.120 | 461.05 | 0.747 | 63.480 | 85.03 | 1.44e-6 | 1.76e-12 |
| `mnist_linear_v1_b1` | 0.383 | 42.625 | 111.23 | 1.724 | 47.804 | 27.73 | 0 | 1.42e-11 |
| `mnist_linear_v1_b16` | 0.634 | 77.344 | 122.03 | 3.219 | 83.796 | 26.03 | 0 | 2.85e-11 |

Measurement identity:

- public benchmark profile: `matched-profile-v1`;
- Python 3.12.14, TinyChain 0.17.0, OpenFHE 1.5.1.0.24.4;
- AMD Ryzen 7 7840HS, CPU 0 pinned for both provider children and the ILC
  server, with library thread counts fixed to one;
- OpenFHE `HEStd_128_classic`, generated ring dimension 32768, 50-bit scaling
  moduli and 60-bit first modulus; workload-minimal depths 6–9 and packed
  capacities 128–2048;
- ILC used a deployment-supplied profile with workload-minimal public layout
  capacities.

These numbers measure the current encrypted-incidence interpreter adapters.
They do not establish a general ILC/CKKS or primitive-kernel speedup: there is
one process sample and the security properties are unequal. Accordingly the
machine-readable result sets confidence intervals to `null` and all
resolved-advantage flags to `false`.

## CKKS matrix-multiplication baseline

OpenFHE exposes CKKS arithmetic, rotations, packing, and key-management
primitives; it does not prescribe one canonical encrypted GEMM operation.
Encrypted matrix multiplication is a representation-design problem, and
published approaches make different tradeoffs among slot count, rotations,
plaintext masks, multiplicative depth, output layout, and whether outputs can
be consumed recursively. A benchmark must therefore name and justify the
concrete CKKS matrix representation it measures.

This protocol uses a recursive blocked SIMD row-product. It was selected
because both matrix operands are encrypted, it supports rank-2 and batched
rank-3 inputs, its outputs can feed subsequent supported operations, and it
fits the declared OpenFHE depth and slot limits for every measured workload.
It is neither a scalar triple loop nor a diagonal/BSGS matrix method. For an
`m x k` by `k x n` product, each encrypted left row is expanded across column
lanes and the encrypted right matrix is blocked by its `k` rows. Each output
row uses one ciphertext-ciphertext product, exact block reductions, and one
counted plaintext output mask. The native row-product count is therefore `m`
per batch rather than `mkn` ciphertext products.

When a public schedule can feed a GEMM output to another operation, the
provider constructs both recursively usable matrix roles and charges every
plaintext mask used by that layout conversion. When no later public operation
can consume the row, public liveness analysis omits those unused layouts;
terminal output selection carries only the canonical packed matrix. This
decision uses shapes, levels, and opcode signatures already in the declared
leakage and never inspects encrypted incidence.

Replication decomposes every requested width into disjoint power-of-two
chunks, covering exactly the requested slots for non-power-of-two blocks.
Receipts expose row ciphertext products, output plaintext masks,
recursive-layout plaintext masks, and recursive versus terminal GEMM counts.
Those counters describe the selected GEMM kernel rather than every native
OpenFHE addition, rotation, or key switch; wall-clock timings include every
operation actually executed.

### Why this is a reasonable comparison

The selected implementation is a complete, validated CKKS realization of the
same interpreter workload, not a deliberately scalar or functionally weaker
stand-in. The benchmark includes reusable-output conversion where the workload
requires it and avoids only work that public liveness analysis proves dead.
Rank-2, batched rank-3, chained GEMM, selection, malformed layouts, and output
validation are covered by the executable test suite.

Other legitimate CKKS layouts may perform differently. Row-packed inner
products, replicated or gapped layouts, coefficient-domain matrix products,
and compiler-synthesized schedules are useful precedents; see, for example,
[Lu et al.](https://eprint.iacr.org/2019/145.pdf),
[Jiang et al.](https://yongsoosong.github.io/files/papers/matrix.pdf),
[Mishra et al.](https://eprint.iacr.org/2018/663.pdf),
[Viaduct-HE](https://arxiv.org/abs/2311.06142), and
[HECO](https://arxiv.org/abs/2202.01649). None is a single OpenFHE GEMM API that
can be substituted without changing the representation and whole-interpreter
schedule. The existence of alternatives limits generalization; it does not
invalidate measurements of the fully specified implementation used here.

The receipt field `optimized_ckks_selector_included=false` records that a
separate experimental packed-row *selector* was not used. It is not a status
judgment on GEMM and does not mark the benchmark as blocked. The reportable
claim remains the observed performance of these two concrete, validated
encrypted-incidence adapters under the stated protocol.

## Reproduction

First inspect the frozen plan. Dry-run constructs no provider and performs no
timed work:

```bash
python -m ilc.executable.benchmark \
  --matched --dry-run --acknowledge-adapter-scope \
  --provider ilc --provider ckks \
  --workload add_chain_v2 \
  --workload mul_chain \
  --workload gemm_chain_small \
  --workload mnist_linear_v1_b1 \
  --workload mnist_linear_v1_b16
```

After committing the exact code to measure, run the protocol once on an idle
Linux host with the live ILC environment and OpenFHE 1.5.x installed. The output
path must name a new directory:

```bash
ILC_OFFLINE_CONFIG_JSON='<deployment-provided JSON>' \
TC_EVALUATOR_BEARER_TOKEN='<local-evaluator-only token>' \
ILC_WASM_PATH='<path to the exact local evaluator WASM>' \
ILC_CLIENT_WASM_SHA256='<verified 64-character hex digest>' \
python -m ilc.executable.benchmark \
  --matched --acknowledge-adapter-scope \
  --provider ilc --provider ckks \
  --workload add_chain_v2 \
  --workload mul_chain \
  --workload gemm_chain_small \
  --workload mnist_linear_v1_b1 \
  --workload mnist_linear_v1_b16 \
  --process-blocks 1 \
  --repeat 1 \
  --matched-wall-clock-seconds 3300 \
  --matched-order-seed 20260826 \
  --bootstrap-resamples 10000 \
  --output-path benchmark-results/matched-<commit-sha>
```

The command fails rather than deleting or overwriting an existing output
directory. Use a new output path for each measurement.

The experimental offline permutation carrier remains explicitly non-IND-CPA;
the CKKS baseline has a stronger established security basis. Security and
performance are reported separately. The summary therefore labels ratios as
adapter-specific and sets `security_equivalent`,
`optimized_ckks_selector_included`, and `general_he_advantage_authorized` to
false. The selector flag identifies a separate experimental design that was not
part of the measured baseline; it is not an admission condition. Broader CKKS
generalization would require statistically powered measurements and sensitivity
analysis across other defensible layout choices, since CKKS has no single
canonical encrypted-GEMM representation.
