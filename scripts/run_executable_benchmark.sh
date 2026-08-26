#!/usr/bin/env bash
# Run the executable-encryption benchmark for a provider/workload set and fail
# unless every produced result reports passed_validation=true.
#
# This runner is correctness-gating: a benchmark whose
# decrypted outputs drift outside the provider tolerance, or that produces no
# results, exits non-zero.
#
# Configuration (environment variables):
#   PYTHON_BIN                 python interpreter to use (default: python3)
#   ILC_EXECUTABLE_PROVIDER    comma-separated provider ids (default: plaintext)
#   ILC_EXECUTABLE_WORKLOAD    workload id(s); encrypted providers require one
#                              (default: add_chain_v2)
#   ILC_EXECUTABLE_REPEAT      repeat count per provider/workload (default: 1)
#   ILC_EXECUTABLE_OUTPUT_PATH optional persistent JSON receipt path
#   ILC_EXECUTABLE_ALLOW_EXPERIMENTAL_ILC  set to 1 for the non-IND-CPA offline
#                                          ILC research provider
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PROVIDER="${ILC_EXECUTABLE_PROVIDER:-plaintext}"
WORKLOAD="${ILC_EXECUTABLE_WORKLOAD:-add_chain_v2}"
REPEAT="${ILC_EXECUTABLE_REPEAT:-1}"
ALLOW_EXPERIMENTAL_ILC="${ILC_EXECUTABLE_ALLOW_EXPERIMENTAL_ILC:-0}"

if [[ -n "${ILC_EXECUTABLE_OUTPUT_PATH:-}" ]]; then
  OUT_FILE="$ILC_EXECUTABLE_OUTPUT_PATH"
else
  OUT_DIR="$(mktemp -d)"
  trap 'rm -rf "$OUT_DIR"' EXIT
  OUT_FILE="$OUT_DIR/benchmark.json"
fi

echo "executable benchmark: provider=${PROVIDER} workload=${WORKLOAD} repeat=${REPEAT}"

ARGS=(
  -m ilc.executable.benchmark
  --provider "$PROVIDER"
  --workload "$WORKLOAD"
  --repeat "$REPEAT"
  --output-format json
  --output-path "$OUT_FILE"
)
if [[ "$ALLOW_EXPERIMENTAL_ILC" == "1" ]]; then
  ARGS+=(--allow-experimental-ilc)
fi
"$PYTHON_BIN" "${ARGS[@]}"

"$PYTHON_BIN" - "$OUT_FILE" "$REPEAT" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    report = json.load(stream)
expected_repeat = int(sys.argv[2])

if report.get("schema_version") != "benchmark_result_v8":
    print("ERROR: benchmark receipt has an unexpected schema", file=sys.stderr)
    sys.exit(1)

if report.get("skipped"):
    reason = report.get("reason", "unknown reason")
    print(f"ERROR: benchmark skipped: {reason}", file=sys.stderr)
    sys.exit(1)

results = report.get("results") or []
if not results:
    print("ERROR: benchmark produced no results", file=sys.stderr)
    sys.exit(1)

failures = []
for result in results:
    label = f"{result.get('workload_instance_id')}/{result.get('provider_id')}"
    samples = result.get("samples")
    samples_valid = (
        isinstance(samples, list)
        and len(samples) == expected_repeat
        and all(
            isinstance(sample, dict) and sample.get("passed_validation", False)
            for sample in samples
        )
    )
    environment_present = isinstance(result.get("environment_metadata"), dict)
    if result.get("passed_validation", False) and samples_valid and environment_present:
        print(
            f"OK   {label}: max_absolute_error={result.get('max_absolute_error')} "
            f"total_time_s={result.get('total_time_s')}"
        )
    else:
        failures.append(
            f"{label}: passed_validation=false "
            f"(max_absolute_error={result.get('max_absolute_error')}, "
            f"abs_tol={result.get('absolute_tolerance')}, "
            f"rel_tol={result.get('relative_tolerance')}, "
            f"raw_samples_valid={samples_valid}, "
            f"environment_present={environment_present})"
        )

if failures:
    print("ERROR: executable benchmark validation failed:", file=sys.stderr)
    for failure in failures:
        print(f"  - {failure}", file=sys.stderr)
    sys.exit(1)

print(f"All {len(results)} executable benchmark result(s) passed validation.")
PY
