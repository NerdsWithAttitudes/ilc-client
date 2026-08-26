"""Process-isolated, matched executable-interpreter measurement protocol."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import BenchmarkConfigurationError
from .metrics import SCHEMA_VERSION

MATCHED_SCHEMA_VERSION = "matched_benchmark_v1"
MATCHED_CLAIM_SCOPE = (
    "current ILC and OpenFHE CKKS encrypted-incidence interpreter adapters; "
    "not primitive arithmetic kernels, not a general HE performance claim, "
    "and not a security-equivalent cryptosystem comparison"
)
_PROVIDERS = ("ilc", "ckks")
_THREAD_LIMITS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
_MATCHED_ENVIRONMENT_FIELDS = (
    "benchmark_commit_sha",
    "python_version",
    "python_implementation",
    "platform",
    "machine",
    "cpu_model",
    "logical_cpu_count",
    "cpu_affinity",
    "ilc_server_cpu_affinity",
    "physical_memory_bytes",
    "thread_limits",
    "package_versions",
    "client_wasm_sha256",
)
_PHASE_FIELDS = (
    "provider_setup_time_s",
    "compilation_time_s",
    "encryption_time_s",
    "execution_time_s",
    "decryption_time_s",
    "total_time_s",
)


@dataclass(frozen=True)
class MatchedBenchmarkPlan:
    workloads: tuple[str, ...]
    process_blocks: int = 1
    iterations_per_process: int = 1
    order_seed: int = 20260826
    bootstrap_resamples: int = 10_000
    wall_clock_budget_s: int = 3_300

    def __post_init__(self) -> None:
        if not self.workloads or len(set(self.workloads)) != len(self.workloads):
            raise BenchmarkConfigurationError(
                "matched workloads must be non-empty and unique"
            )
        for name in ("process_blocks", "iterations_per_process"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise BenchmarkConfigurationError(
                    f"{name} must be a positive integer"
                )
        if self.bootstrap_resamples < 1_000:
            raise BenchmarkConfigurationError(
                "bootstrap_resamples must be at least 1000"
            )
        if (
            not isinstance(self.wall_clock_budget_s, int)
            or isinstance(self.wall_clock_budget_s, bool)
            or not 300 <= self.wall_clock_budget_s <= 3_300
        ):
            raise BenchmarkConfigurationError(
                "wall_clock_budget_s must be between 300 and 3300 seconds"
            )

    def to_json_dict(self) -> dict[str, object]:
        return {
            "schema_version": MATCHED_SCHEMA_VERSION,
            "workloads": list(self.workloads),
            "providers": list(_PROVIDERS),
            "process_blocks": self.process_blocks,
            "iterations_per_process": self.iterations_per_process,
            "setup_amortization_horizon": self.iterations_per_process,
            "untimed_warmups_per_process": 1,
            "order_seed": self.order_seed,
            "bootstrap_resamples": self.bootstrap_resamples,
            "wall_clock_budget_s": self.wall_clock_budget_s,
            "thread_count_per_process": 1,
            "outlier_policy": "no timing outliers removed",
            "failed_sample_policy": "any skip, invalid output, or mismatched receipt invalidates the run",
            "claim_scope": MATCHED_CLAIM_SCOPE,
            "optimized_ckks_selector_included": False,
            "general_he_advantage_authorized": False,
            "security_equivalent": False,
            "inferential_advantage_authorized": self.process_blocks >= 5,
            "sampling_status": (
                "inferential process-level sampling"
                if self.process_blocks >= 5
                else "descriptive process sampling; no inferential claim"
            ),
        }


def matched_dry_run(plan: MatchedBenchmarkPlan) -> dict[str, object]:
    """Return the complete plan without constructing providers or timing work."""

    orders = {
        workload: [list(_provider_order(plan, workload, block)) for block in range(plan.process_blocks)]
        for workload in plan.workloads
    }
    return {**plan.to_json_dict(), "provider_orders": orders}


def run_matched_protocol(
    plan: MatchedBenchmarkPlan,
    output_directory: str | Path,
    *,
    python_executable: str = sys.executable,
) -> Path:
    """Run and aggregate the predeclared protocol; fail closed on any drift."""

    root = Path(__file__).resolve().parents[3]
    commit_sha = _require_clean_commit(root)
    _require_measurement_environment(root)
    pinned_cpu = _pin_current_process()
    try:
        server_cpu = int(os.environ["ILC_BENCHMARK_SERVER_CPU"])
    except ValueError as exc:
        raise BenchmarkConfigurationError(
            "ILC_BENCHMARK_SERVER_CPU must be an integer CPU identifier"
        ) from exc
    if server_cpu != pinned_cpu:
        raise BenchmarkConfigurationError(
            "ILC server and benchmark children must be pinned to the same CPU"
        )
    output = Path(output_directory).expanduser().resolve()
    if output.exists():
        raise BenchmarkConfigurationError(
            f"matched output directory must not already exist: {output}"
        )
    receipts_dir = output / "receipts"
    receipts_dir.mkdir(parents=True)
    manifest = {
        **matched_dry_run(plan),
        "status": "started",
        "commit_sha": commit_sha,
        "pinned_cpu": pinned_cpu,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(output / "protocol-manifest.json", manifest)
    deadline = time.monotonic() + plan.wall_clock_budget_s

    receipt_records: list[dict[str, object]] = []
    for workload in plan.workloads:
        for block in range(plan.process_blocks):
            order = _provider_order(plan, workload, block)
            for order_index, provider in enumerate(order):
                receipt_path = receipts_dir / f"{workload}-block-{block:02d}-{provider}.json"
                environment = os.environ.copy()
                environment.update({key: "1" for key in _THREAD_LIMITS})
                environment.update(
                    {
                        "PYTHONHASHSEED": "0",
                        "ILC_BENCHMARK_COMMIT_SHA": commit_sha,
                        "ILC_BENCHMARK_BLOCK": str(block),
                        "ILC_BENCHMARK_PROVIDER_ORDER": str(order_index),
                    }
                )
                data_root = environment.get("ILC_EXECUTABLE_DATA_DIR", "").strip()
                if not data_root:
                    raise BenchmarkConfigurationError(
                        "matched measurement requires ILC_EXECUTABLE_DATA_DIR"
                    )
                environment["ILC_EXECUTABLE_DATA_DIR"] = str(
                    _child_data_directory(data_root, workload, block, provider)
                )
                command = [
                    python_executable,
                    "-m",
                    "ilc.executable.benchmark",
                    "--workload",
                    workload,
                    "--provider",
                    provider,
                    "--repeat",
                    str(plan.iterations_per_process),
                    "--output-format",
                    "json",
                    "--output-path",
                    str(receipt_path),
                ]
                if provider == "ilc":
                    command.append("--allow-experimental-ilc")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise BenchmarkConfigurationError(
                        "matched benchmark exceeded its predeclared wall-clock budget"
                    )
                try:
                    completed = subprocess.run(
                        command,
                        cwd=root,
                        env=environment,
                        text=True,
                        capture_output=True,
                        check=False,
                        timeout=remaining,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise BenchmarkConfigurationError(
                        "matched benchmark exceeded its predeclared wall-clock budget "
                        f"during {workload}/{provider}/block {block}"
                    ) from exc
                if completed.returncode != 0:
                    raise BenchmarkConfigurationError(
                        f"matched child failed for {workload}/{provider}/block {block}: "
                        f"{completed.stderr.strip() or completed.stdout.strip()}"
                    )
                result = _load_single_result(receipt_path)
                _validate_result(
                    result,
                    workload=workload,
                    provider=provider,
                    block=block,
                    order_index=order_index,
                    plan=plan,
                    commit_sha=commit_sha,
                )
                receipt_records.append(
                    {
                        "workload": workload,
                        "block": block,
                        "provider": provider,
                        "order_index": order_index,
                        "path": str(receipt_path.relative_to(output)),
                        "result": result,
                    }
                )

    summary = _summarize(plan, receipt_records, commit_sha, pinned_cpu)
    summary_path = output / "matched-summary.json"
    _write_json(summary_path, summary)
    manifest["status"] = "complete"
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["summary"] = summary_path.name
    _write_json(output / "protocol-manifest.json", manifest)
    return summary_path


def _provider_order(
    plan: MatchedBenchmarkPlan, workload: str, block: int
) -> tuple[str, str]:
    if plan.process_blocks == 1:
        workload_index = plan.workloads.index(workload)
        first = _PROVIDERS[(workload_index + plan.order_seed) % len(_PROVIDERS)]
        second = "ckks" if first == "ilc" else "ilc"
        return first, second
    seed = hashlib.sha256(
        f"matched-order-v1:{plan.order_seed}:{workload}".encode("utf-8")
    ).digest()
    first_providers = [
        _PROVIDERS[index % len(_PROVIDERS)] for index in range(plan.process_blocks)
    ]
    random.Random(int.from_bytes(seed, "big")).shuffle(first_providers)
    first = first_providers[block]
    second = "ckks" if first == "ilc" else "ilc"
    return first, second


def _child_data_directory(
    data_root: str, workload: str, block: int, provider: str
) -> Path:
    return Path(data_root).expanduser().resolve() / (
        f"{workload}-block-{block:02d}-{provider}"
    )


def _require_clean_commit(root: Path) -> str:
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=root,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    if status:
        raise BenchmarkConfigurationError(
            "reportable matched measurement requires a clean worktree, including no "
            "untracked non-ignored files"
        )
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()


def _require_measurement_environment(root: Path) -> None:
    required = (
        "ILC_OFFLINE_CONFIG_JSON",
        "TC_EVALUATOR_BEARER_TOKEN",
        "ILC_CLIENT_WASM_SHA256",
        "ILC_BENCHMARK_SERVER_CPU",
    )
    missing = [key for key in required if not os.environ.get(key, "").strip()]
    if missing:
        raise BenchmarkConfigurationError(
            f"matched measurement environment is missing: {', '.join(missing)}"
        )
    wasm_hash = os.environ["ILC_CLIENT_WASM_SHA256"].strip().lower()
    if len(wasm_hash) != 64 or any(
        character not in "0123456789abcdef" for character in wasm_hash
    ):
        raise BenchmarkConfigurationError(
            "ILC_CLIENT_WASM_SHA256 must be a 64-character hexadecimal digest"
        )
    configured_path = (
        os.environ.get("ILC_WASM_PATH")
        or os.environ.get("ILC_CLIENT_WASM_PATH")
        or "artifacts/cipher_wasm.wasm"
    )
    wasm_path = Path(configured_path).expanduser()
    if not wasm_path.is_absolute():
        wasm_path = root / wasm_path
    if not wasm_path.is_file():
        raise BenchmarkConfigurationError(
            f"matched measurement requires the local WASM artifact at {wasm_path}"
        )
    actual_hash = hashlib.sha256(wasm_path.read_bytes()).hexdigest()
    if actual_hash != wasm_hash:
        raise BenchmarkConfigurationError(
            "ILC_CLIENT_WASM_SHA256 does not match the configured local WASM artifact"
        )


def _pin_current_process() -> int:
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        raise BenchmarkConfigurationError(
            "reportable matched measurement requires OS CPU-affinity support"
        )
    available = sorted(os.sched_getaffinity(0))
    if not available:
        raise BenchmarkConfigurationError("no CPU is available for benchmark affinity")
    selected = available[0]
    os.sched_setaffinity(0, {selected})
    return selected


def _load_single_result(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkConfigurationError(f"invalid benchmark receipt {path}: {exc}") from exc
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise BenchmarkConfigurationError(f"unexpected receipt schema in {path}")
    results = payload.get("results")
    if not isinstance(results, list) or len(results) != 1 or not isinstance(results[0], dict):
        raise BenchmarkConfigurationError(f"receipt {path} must contain exactly one result")
    return results[0]


def _validate_result(
    result: Mapping[str, Any],
    *,
    workload: str,
    provider: str,
    block: int,
    order_index: int,
    plan: MatchedBenchmarkPlan,
    commit_sha: str,
) -> None:
    if result.get("workload_instance_id") != workload or result.get("provider_id") != provider:
        raise BenchmarkConfigurationError("receipt workload/provider mismatch")
    if result.get("repeat") != plan.iterations_per_process:
        raise BenchmarkConfigurationError("receipt iteration count mismatch")
    samples = result.get("samples")
    if not isinstance(samples, list) or len(samples) != plan.iterations_per_process:
        raise BenchmarkConfigurationError("receipt does not contain every raw timing sample")
    if not result.get("passed_validation") or any(
        not isinstance(sample, dict) or not sample.get("passed_validation")
        for sample in samples
    ):
        raise BenchmarkConfigurationError("receipt contains a failed output validation")
    environment = result.get("environment_metadata")
    if not isinstance(environment, dict):
        raise BenchmarkConfigurationError("receipt is missing environment metadata")
    expected = {
        "benchmark_commit_sha": commit_sha,
        "measurement_block": str(block),
        "provider_order_index": str(order_index),
    }
    if any(environment.get(key) != value for key, value in expected.items()):
        raise BenchmarkConfigurationError("receipt measurement identity mismatch")
    if any(
        environment.get("thread_limits", {}).get(key) != "1"
        for key in _THREAD_LIMITS
    ):
        raise BenchmarkConfigurationError("receipt thread limits are not pinned to one")
    _validate_minimum_capacity(result, workload, provider)


def _validate_minimum_capacity(
    result: Mapping[str, Any], workload: str, provider: str
) -> None:
    from .benchmark import (
        _next_power_of_two,
        _required_ckks_slots,
        _required_payload_slots,
    )
    from .providers.ckks import required_encrypted_graph_depth
    from .workloads import WORKLOAD_REGISTRY

    metadata = result.get("provider_metadata")
    if not isinstance(metadata, dict):
        raise BenchmarkConfigurationError("receipt is missing provider metadata")
    if provider == "ilc":
        expected_slots = _required_payload_slots((workload,))
        if metadata.get("layout_capacity") != expected_slots:
            raise BenchmarkConfigurationError(
                "ILC receipt does not use minimum workload-specific payload capacity"
            )
    else:
        expected_slots = _next_power_of_two(_required_ckks_slots((workload,)))
        expected_depth = required_encrypted_graph_depth(
            WORKLOAD_REGISTRY[workload].program
        )
        if metadata.get("batch_size") != expected_slots:
            raise BenchmarkConfigurationError(
                "CKKS receipt does not use minimum workload-specific packed capacity"
            )
        if metadata.get("multiplicative_depth") != expected_depth:
            raise BenchmarkConfigurationError(
                "CKKS receipt does not use minimum workload-specific depth"
            )


def _summarize(
    plan: MatchedBenchmarkPlan,
    records: Sequence[Mapping[str, object]],
    commit_sha: str,
    pinned_cpu: int,
) -> dict[str, object]:
    _validate_global_environment(records)
    workloads: dict[str, object] = {}
    for workload in plan.workloads:
        by_block: dict[int, dict[str, Mapping[str, Any]]] = {}
        relevant = [record for record in records if record["workload"] == workload]
        for record in relevant:
            by_block.setdefault(int(record["block"]), {})[str(record["provider"])] = record[
                "result"
            ]
        if set(by_block) != set(range(plan.process_blocks)) or any(
            set(pair) != set(_PROVIDERS) for pair in by_block.values()
        ):
            raise BenchmarkConfigurationError("matched receipt matrix is incomplete")
        _validate_pair_invariants(workload, by_block, plan)
        ilc_values = [
            float(by_block[block]["ilc"]["comparison_time_s"])
            for block in range(plan.process_blocks)
        ]
        ckks_values = [
            float(by_block[block]["ckks"]["comparison_time_s"])
            for block in range(plan.process_blocks)
        ]
        ratios = [ckks / ilc for ilc, ckks in zip(ilc_values, ckks_values, strict=True)]
        inferential_advantage_authorized = plan.process_blocks >= 5
        ratio_ci = (
            _bootstrap_geometric_mean_ci(
                ratios,
                plan.bootstrap_resamples,
                seed=_statistics_seed(plan, workload, "ratio"),
            )
            if len(ratios) >= 2
            else None
        )
        phase_statistics: dict[str, object] = {}
        for provider in _PROVIDERS:
            provider_phases: dict[str, object] = {}
            for field in _PHASE_FIELDS:
                values = [
                    float(by_block[block][provider][field])
                    for block in range(plan.process_blocks)
                ]
                provider_phases[field] = _process_summary(
                    values,
                    plan.bootstrap_resamples,
                    _statistics_seed(plan, workload, f"{provider}:{field}"),
                )
            cold_lifecycle_values = [
                float(by_block[block][provider]["provider_setup_time_s"])
                + float(by_block[block][provider]["total_time_s"])
                for block in range(plan.process_blocks)
            ]
            provider_phases["cold_lifecycle_with_setup_time_s"] = _process_summary(
                cold_lifecycle_values,
                plan.bootstrap_resamples,
                _statistics_seed(plan, workload, f"{provider}:cold-lifecycle"),
            )
            amortized_lifecycle_values = [
                float(by_block[block][provider]["provider_setup_time_s"])
                / plan.iterations_per_process
                + float(by_block[block][provider]["total_time_s"])
                for block in range(plan.process_blocks)
            ]
            provider_phases["amortized_lifecycle_time_s"] = _process_summary(
                amortized_lifecycle_values,
                plan.bootstrap_resamples,
                _statistics_seed(plan, workload, f"{provider}:amortized-lifecycle"),
            )
            phase_statistics[provider] = provider_phases
        observed_ratios = {
            field: _paired_geometric_mean_ratio(
                [
                    float(by_block[block]["ckks"][field])
                    for block in range(plan.process_blocks)
                ],
                [
                    float(by_block[block]["ilc"][field])
                    for block in range(plan.process_blocks)
                ],
            )
            for field in _PHASE_FIELDS
        }
        observed_ratios["cold_lifecycle_with_setup_time_s"] = (
            _paired_geometric_mean_ratio(
                [
                    float(by_block[block]["ckks"]["provider_setup_time_s"])
                    + float(by_block[block]["ckks"]["total_time_s"])
                    for block in range(plan.process_blocks)
                ],
                [
                    float(by_block[block]["ilc"]["provider_setup_time_s"])
                    + float(by_block[block]["ilc"]["total_time_s"])
                    for block in range(plan.process_blocks)
                ],
            )
        )
        observed_ratios["amortized_lifecycle_time_s"] = (
            _paired_geometric_mean_ratio(
                [
                    float(by_block[block]["ckks"]["provider_setup_time_s"])
                    / plan.iterations_per_process
                    + float(by_block[block]["ckks"]["total_time_s"])
                    for block in range(plan.process_blocks)
                ],
                [
                    float(by_block[block]["ilc"]["provider_setup_time_s"])
                    / plan.iterations_per_process
                    + float(by_block[block]["ilc"]["total_time_s"])
                    for block in range(plan.process_blocks)
                ],
            )
        )
        workloads[workload] = {
            "ilc_process_means_s": ilc_values,
            "ckks_process_means_s": ckks_values,
            "ilc": _process_summary(
                ilc_values,
                plan.bootstrap_resamples,
                _statistics_seed(plan, workload, "ilc"),
            ),
            "ckks": _process_summary(
                ckks_values,
                plan.bootstrap_resamples,
                _statistics_seed(plan, workload, "ckks"),
            ),
            "ckks_over_ilc_geometric_mean_ratio": math.exp(
                statistics.fmean(math.log(value) for value in ratios)
            ),
            "observed_ckks_over_ilc_ratios_by_scope": observed_ratios,
            "ckks_over_ilc_ratio_95pct_bootstrap_ci": (
                list(ratio_ci) if ratio_ci is not None else None
            ),
            "all_paired_process_ratios_above_one": all(value > 1.0 for value in ratios),
            "all_paired_process_ratios_below_one": all(value < 1.0 for value in ratios),
            "adapter_specific_ilc_advantage_resolved": (
                inferential_advantage_authorized
                and ratio_ci is not None
                and ratio_ci[0] > 1.0
            ),
            "adapter_specific_ckks_advantage_resolved": (
                inferential_advantage_authorized
                and ratio_ci is not None
                and ratio_ci[1] < 1.0
            ),
            "no_resolved_difference": (
                not inferential_advantage_authorized
                or ratio_ci is None
                or ratio_ci[0] <= 1.0 <= ratio_ci[1]
            ),
            "inference_note": (
                "process-level interval may support an adapter-specific directional claim"
                if inferential_advantage_authorized
                else "single-shot bounded measurement; no advantage is statistically resolved"
            ),
            "phase_statistics": phase_statistics,
        }
    return {
        "schema_version": MATCHED_SCHEMA_VERSION,
        "status": "complete",
        "commit_sha": commit_sha,
        "pinned_cpu": pinned_cpu,
        "claim_scope": MATCHED_CLAIM_SCOPE,
        "security_equivalent": False,
        "optimized_ckks_selector_included": False,
        "general_he_advantage_authorized": False,
        "plan": plan.to_json_dict(),
        "workloads": workloads,
        "receipts": [
            {
                key: record[key]
                for key in ("workload", "block", "provider", "order_index", "path")
            }
            for record in records
        ],
    }


def _validate_global_environment(
    records: Sequence[Mapping[str, object]],
) -> None:
    reference: Mapping[str, Any] | None = None
    for record in records:
        result = record["result"]
        environment = result["environment_metadata"]
        comparable = {key: environment.get(key) for key in _MATCHED_ENVIRONMENT_FIELDS}
        if reference is None:
            reference = comparable
        elif comparable != reference:
            raise BenchmarkConfigurationError(
                "hardware/software environment changed during matched measurement"
            )


def _validate_pair_invariants(
    workload: str,
    by_block: Mapping[int, Mapping[str, Mapping[str, Any]]],
    plan: MatchedBenchmarkPlan,
) -> None:
    reference_environment: Mapping[str, Any] | None = None
    reference_contract: tuple[object, ...] | None = None
    for block in range(plan.process_blocks):
        pair = by_block[block]
        left, right = pair["ilc"], pair["ckks"]
        contract_left = (
            left.get("execution_profile_id"),
            left.get("execution_profile_scope"),
            left.get("adjacency_shape"),
            left.get("output_shapes"),
            left.get("logical_operation_count"),
            left.get("real_node_count"),
            left.get("nonce_node_count"),
            left.get("augmented_node_count"),
            left.get("absolute_tolerance"),
            left.get("relative_tolerance"),
        )
        contract_right = (
            right.get("execution_profile_id"),
            right.get("execution_profile_scope"),
            right.get("adjacency_shape"),
            right.get("output_shapes"),
            right.get("logical_operation_count"),
            right.get("real_node_count"),
            right.get("nonce_node_count"),
            right.get("augmented_node_count"),
            right.get("absolute_tolerance"),
            right.get("relative_tolerance"),
        )
        if contract_left != contract_right:
            raise BenchmarkConfigurationError(
                f"{workload} provider receipts do not share one workload/fidelity contract"
            )
        left_fingerprints = [
            sample.get("encoding_fingerprint") for sample in left.get("samples", ())
        ]
        right_fingerprints = [
            sample.get("encoding_fingerprint") for sample in right.get("samples", ())
        ]
        if (
            len(left_fingerprints) != plan.iterations_per_process
            or left_fingerprints != right_fingerprints
            or any(
                not isinstance(value, str) or len(value) != 64
                for value in left_fingerprints
            )
        ):
            raise BenchmarkConfigurationError(
                f"{workload} provider receipts did not execute identical correlated encodings"
            )
        if reference_contract is None:
            reference_contract = contract_left
        elif contract_left != reference_contract:
            raise BenchmarkConfigurationError(
                f"{workload} contract changed between process blocks"
            )
        for result in pair.values():
            environment = result["environment_metadata"]
            comparable = {key: environment.get(key) for key in _MATCHED_ENVIRONMENT_FIELDS}
            if reference_environment is None:
                reference_environment = comparable
            elif comparable != reference_environment:
                raise BenchmarkConfigurationError(
                    f"{workload} hardware/software environment changed during measurement"
                )


def _process_summary(values: Sequence[float], resamples: int, seed: int) -> dict[str, object]:
    mean = statistics.fmean(values)
    mean_ci = _bootstrap_mean_ci(values, resamples, seed) if len(values) >= 2 else None
    deviation = statistics.stdev(values) if len(values) >= 2 else None
    return {
        "process_count": len(values),
        "mean_s": mean,
        "median_s": statistics.median(values),
        "p95_s": _percentile(values, 0.95),
        "standard_deviation_s": deviation,
        "coefficient_of_variation": (
            deviation / mean if deviation is not None and mean else None
        ),
        "mean_95pct_bootstrap_ci_s": list(mean_ci) if mean_ci is not None else None,
    }


def _paired_geometric_mean_ratio(
    numerators: Sequence[float], denominators: Sequence[float]
) -> float | None:
    if len(numerators) != len(denominators) or not numerators:
        raise BenchmarkConfigurationError("paired timing vectors must be non-empty and equal")
    ratios = [
        numerator / denominator
        for numerator, denominator in zip(numerators, denominators, strict=True)
        if numerator > 0.0 and denominator > 0.0
    ]
    if len(ratios) != len(numerators):
        return None
    return math.exp(statistics.fmean(math.log(value) for value in ratios))


def _bootstrap_mean_ci(
    values: Sequence[float], resamples: int, seed: int
) -> tuple[float, float]:
    if len(values) < 2 or any(value < 0 for value in values):
        raise BenchmarkConfigurationError(
            "bootstrap requires at least two non-negative samples"
        )
    rng = random.Random(seed)
    means = sorted(
        statistics.fmean(rng.choice(values) for _ in values) for _ in range(resamples)
    )
    return _percentile(means, 0.025), _percentile(means, 0.975)


def _bootstrap_geometric_mean_ci(
    ratios: Sequence[float], resamples: int, seed: int
) -> tuple[float, float]:
    if any(value <= 0 for value in ratios):
        raise BenchmarkConfigurationError("ratio bootstrap requires positive samples")
    logs = [math.log(value) for value in ratios]
    low, high = _bootstrap_mean_ci_logs(logs, resamples, seed)
    return math.exp(low), math.exp(high)


def _bootstrap_mean_ci_logs(
    values: Sequence[float], resamples: int, seed: int
) -> tuple[float, float]:
    if len(values) < 2:
        raise BenchmarkConfigurationError("bootstrap requires at least two samples")
    rng = random.Random(seed)
    means = sorted(
        statistics.fmean(rng.choice(values) for _ in values) for _ in range(resamples)
    )
    return _percentile(means, 0.025), _percentile(means, 0.975)


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def _statistics_seed(plan: MatchedBenchmarkPlan, workload: str, label: str) -> int:
    digest = hashlib.sha256(
        f"matched-statistics-v1:{plan.order_seed}:{workload}:{label}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest, "big")


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
