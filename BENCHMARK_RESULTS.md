# Executable-Encryption Benchmark Results

Status: measured 2026-08-10

## Comparison Contract

The comparison uses `benchmark_result_v7` and reports
`comparison_time_s`: client-local execution of an already-encrypted program.
It excludes provider setup, compilation, trusted encryption/decryption, and
protocol transport. This prevents ILC's trusted-server serialization from
being charged to cryptographic execution while retaining those costs in the
separate lifecycle fields of the raw receipt.

Both providers must execute the same deterministic nonce-augmented graph and
workload inputs. Reportable results use one warm-up followed by three measured
repetitions. Each provider uses its native encrypted representation, and no
application-level thread cap is applied.

Receipts include `execution_profile_id`, the full canonical profile commitment,
and `execution_profile_scope`. The bundled performance workloads use
`program-derived` profiles, so these receipts do not evidence operation-histogram
privacy. A cross-program incidence-privacy experiment must instead predeclare a
`fixed-family` profile independently of the challenge program.

## Results

Measured on an AMD Ryzen 7 7840HS (8 cores/16 threads), 32 GiB RAM, Linux
7.0.0, and Python 3.12.3. CKKS used OpenFHE Python 1.5.x. Workloads ran
sequentially with no application-level thread cap. Each value is the mean of
three measured repetitions after one warm-up.

The comparison column measures client-local execution of an already-encrypted
program. Lower is better.

| Workload | ILC execution (s) | CKKS execution (s) | ILC/CKKS speedup |
| --- | ---: | ---: | ---: |
| `add_chain` | 0.980 +/- 0.013 | 110.610 +/- 12.505 | 112.9x |
| `mul_chain` | 0.147 +/- 0.005 | 22.970 +/- 0.535 | 155.8x |
| `gemm_chain_small` | 0.147 +/- 0.006 | 34.068 +/- 0.204 | 231.9x |
| `mnist_linear_v1_b1` | 0.366 +/- 0.004 | 9.963 +/- 0.061 | 27.2x |
| `mnist_linear_v1_b16` | 0.781 +/- 0.002 | 30.526 +/- 0.711 | 39.1x |

All completed runs passed output validation. Maximum absolute error was
`4.28e-6` for ILC and `2.23e-11` for CKKS.

Lifecycle phases remain separate because ILC encryption uses the trusted
service while CKKS encryption is in-process:

| Workload | Provider | Setup (s) | Encrypt (s) | Execute (s) | Decrypt (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| `add_chain` | ILC | 0.165 | 0.387 | 0.980 | 0.013 |
| `add_chain` | CKKS | 0.498 | 0.233 | 110.610 | 0.008 |
| `mul_chain` | ILC | 0.162 | 0.065 | 0.147 | 0.006 |
| `mul_chain` | CKKS | 0.353 | 0.171 | 22.970 | 0.008 |
| `gemm_chain_small` | ILC | 0.150 | 0.065 | 0.147 | 0.006 |
| `gemm_chain_small` | CKKS | 0.436 | 0.509 | 34.068 | 0.006 |
| `mnist_linear_v1_b1` | ILC | 0.154 | 0.809 | 0.366 | 0.017 |
| `mnist_linear_v1_b1` | CKKS | 0.404 | 0.270 | 9.963 | 0.007 |
| `mnist_linear_v1_b16` | ILC | 0.143 | 2.038 | 0.781 | 0.030 |
| `mnist_linear_v1_b16` | CKKS | 0.447 | 0.962 | 30.526 | 0.006 |

`add_chain` contains four additions over five vector inputs. Its augmented
graph has 14 nodes and a `14 x 28` adjacency tensor. This replaces the former
eight-add stress workload, whose depth-11 CKKS context exceeded the resources
of this host. The smaller workload retains chained execution while keeping the
standard comparison reproducible on a development machine.

The current implementation uses load-bearing encrypted adjacency, encrypted
branch incidence, and encrypted input/output routing. The evaluator sees the
declared public opcode/type/stage schedule, tensor shapes, and identifiers.

The experimental offline ILC mode continues to make **no IND-CPA claim**; the
CKKS baseline has a stronger established security basis. Performance and
security must be reported as separate dimensions. Raw receipts belong under
the ignored `benchmark-results/` directory and should be archived with any
published report. The receipts for this run are `ilc-offline-aes256.json` and
the five `ckks-*-repeat3.json` files.

## Reproduction

Run the ILC receipt with a separately provisioned evaluator WASM, configured
service credentials, and deployment-provided opaque configuration:

```bash
ILC_OFFLINE_CONFIG_JSON='<deployment-provided JSON>' \
TC_EVALUATOR_BEARER_TOKEN='<local-evaluator-only token>' \
PYTHONPATH=src .venv/bin/python -m ilc.executable.benchmark \
  --workload add_chain \
  --provider ilc \
  --allow-experimental-ilc \
  --repeat 3 \
  --output-format json \
  --output-path benchmark-results/ilc-add-chain.json
```

Run each CKKS workload in a fresh process so OpenFHE contexts do not accumulate:

```bash
cd ilc-client-public
PYTHONPATH=src .venv/bin/python -m ilc.executable.benchmark \
  --workload mnist_linear_v1_b16 \
  --provider ckks \
  --repeat 3 \
  --output-format json \
  --output-path benchmark-results/ckks-mnist-b16-repeat3.json
```

Repeat the command for `add_chain`, `mul_chain`, `gemm_chain_small`, and
`mnist_linear_v1_b1`. Do not run concurrent CKKS benchmark processes on a
development host.
