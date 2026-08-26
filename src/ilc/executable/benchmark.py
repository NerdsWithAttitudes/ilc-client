"""Executable-encryption benchmark runner and CLI."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import hashlib
import os
import platform
import random
import statistics
import sys
import time
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Mapping, Sequence

from ..library import ILCMode
from .encoding import ExecutableProfile, ProgramEncoding, compile_nonce_graph
from .errors import BenchmarkConfigurationError
from .metrics import BenchmarkResult, BenchmarkSample, write_csv, write_json, write_stdout
from .program import ProgramOp
from .protocol import ExecutableEncryptionProvider
from .providers.plaintext import PlaintextProvider
from .runtime import ExecutableGraphRuntime
from .tensors import PlainTensor
from .validation import compare_outputs
from .workloads import WORKLOAD_REGISTRY, WorkloadInstance

_OUTPUT_FORMATS = frozenset({"json", "csv", "stdout"})
_SAFE_CKKS_PACKED_SLOT_LIMIT = 4096
# Depth 11 exhausted the local 32 GiB benchmark host before producing a receipt.
# Reject deeper contexts rather than exposing an unsafe CLI bypass.
_SAFE_CKKS_DEPTH_LIMIT = 10
_ENV_ILC_OFFLINE_CONFIG = "ILC_OFFLINE_CONFIG_JSON"
_COMPARISON_SCOPE = (
    "client-local encrypted-program execution only; excludes provider setup, "
    "compilation, trusted encryption/decryption, and protocol transport"
)
_THREAD_ENVIRONMENT_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


@dataclass(frozen=True)
class ILCBenchmarkSettings:
    """Deployment-supplied settings for experimental offline execution."""

    setup_params: Mapping[str, object]
    value_bound: int


@dataclass(frozen=True)
class BenchmarkConfig:
    workload_instance_ids: tuple[str, ...]
    provider_ids: tuple[str, ...]
    repeat: int = 1
    output_format: str = "json"
    output_path: str | None = None

    def __post_init__(self) -> None:
        workload_ids = tuple(self.workload_instance_ids)
        provider_ids = tuple(self.provider_ids)
        object.__setattr__(self, "workload_instance_ids", workload_ids)
        object.__setattr__(self, "provider_ids", provider_ids)
        if not workload_ids:
            raise BenchmarkConfigurationError("workload_instance_ids must be non-empty")
        if len(set(workload_ids)) != len(workload_ids):
            raise BenchmarkConfigurationError("workload_instance_ids must not contain duplicates")
        unknown = [value for value in workload_ids if value not in WORKLOAD_REGISTRY]
        if unknown:
            raise BenchmarkConfigurationError(f"unknown workloads: {unknown!r}")
        if not provider_ids:
            raise BenchmarkConfigurationError("provider_ids must be non-empty")
        if len(set(provider_ids)) != len(provider_ids):
            raise BenchmarkConfigurationError("provider_ids must not contain duplicates")
        if not isinstance(self.repeat, int) or isinstance(self.repeat, bool) or self.repeat <= 0:
            raise BenchmarkConfigurationError("repeat must be a positive integer")
        if self.output_format not in _OUTPUT_FORMATS:
            raise BenchmarkConfigurationError(f"invalid output_format {self.output_format!r}")
        if self.output_path is not None and not Path(self.output_path).expanduser().parent.is_dir():
            raise BenchmarkConfigurationError("output_path parent directory does not exist")
        if any(value in {"ilc", "ckks"} for value in provider_ids) and (
            len(workload_ids) != 1 or len(provider_ids) != 1
        ):
            raise BenchmarkConfigurationError(
                "encrypted benchmark receipts require one provider and one workload per process"
            )


def run_benchmark(
    config: BenchmarkConfig,
    providers: Mapping[str, ExecutableEncryptionProvider],
    runtime: ExecutableGraphRuntime | None = None,
    provider_setup_times: Mapping[str, float] | None = None,
) -> list[BenchmarkResult]:
    missing = [provider_id for provider_id in config.provider_ids if provider_id not in providers]
    if missing:
        raise BenchmarkConfigurationError(f"missing providers: {missing!r}")
    graph_runtime = runtime or ExecutableGraphRuntime()
    results: list[BenchmarkResult] = []
    for workload_id in config.workload_instance_ids:
        workload = WORKLOAD_REGISTRY[workload_id]
        reference = _reference_outputs(workload, graph_runtime)
        compiled_runs = [
            _compile_for_benchmark(workload, repeat_index)
            for repeat_index in range(config.repeat)
        ]
        warmup = _compile_for_benchmark(workload, -1).encoding
        for provider_id in config.provider_ids:
            provider = providers[provider_id]
            provider.validate_program(workload.program)
            _run_once(workload, provider, graph_runtime, warmup)
            timings = [
                _run_once(workload, provider, graph_runtime, compiled.encoding)
                for compiled in compiled_runs
            ]
            comparisons = [
                compare_outputs(
                    timing.outputs,
                    reference,
                    absolute_tolerance=provider.absolute_tolerance,
                    relative_tolerance=provider.relative_tolerance,
                )
                for timing in timings
            ]
            encryption_times = [timing.encryption_time_s for timing in timings]
            execution_times = [timing.execution_time_s for timing in timings]
            decryption_times = [timing.decryption_time_s for timing in timings]
            compilation_times = [compiled.elapsed_s for compiled in compiled_runs]
            samples = tuple(
                BenchmarkSample(
                    compilation_time_s=compiled.elapsed_s,
                    encryption_time_s=timing.encryption_time_s,
                    execution_time_s=timing.execution_time_s,
                    decryption_time_s=timing.decryption_time_s,
                    total_time_s=(
                        compiled.elapsed_s
                        + timing.encryption_time_s
                        + timing.execution_time_s
                        + timing.decryption_time_s
                    ),
                    passed_validation=comparison.passed,
                    max_absolute_error=comparison.max_absolute_error,
                    encoding_fingerprint=compiled.encoding_fingerprint,
                )
                for compiled, timing, comparison in zip(
                    compiled_runs, timings, comparisons, strict=True
                )
            )
            encryption_mean = statistics.fmean(encryption_times)
            execution_mean = statistics.fmean(execution_times)
            decryption_mean = statistics.fmean(decryption_times)
            results.append(
                BenchmarkResult(
                    workload_instance_id=workload.workload_instance_id,
                    workload_id=workload.workload_id,
                    provider_id=provider.provider_id,
                    session_id=provider.session.session_id,
                    config_fingerprint=provider.session.config_fingerprint,
                    representation_type=timings[-1].representation_type,
                    execution_profile_id=compiled_runs[-1].encoding.profile_id,
                    execution_profile_scope=compiled_runs[-1].encoding.profile.scope,
                    provider_setup_time_s=float((provider_setup_times or {}).get(provider_id, 0.0)),
                    compilation_time_s=statistics.fmean(compilation_times),
                    encryption_time_s=encryption_mean,
                    execution_time_s=execution_mean,
                    comparison_time_s=execution_mean,
                    comparison_time_std_s=_std(execution_times),
                    comparison_scope=_COMPARISON_SCOPE,
                    decryption_time_s=decryption_mean,
                    total_time_s=statistics.fmean(compilation_times) + encryption_mean + execution_mean + decryption_mean,
                    encryption_time_std_s=_std(encryption_times),
                    execution_time_std_s=_std(execution_times),
                    decryption_time_std_s=_std(decryption_times),
                    compilation_time_std_s=_std(compilation_times),
                    passed_validation=all(comparison.passed for comparison in comparisons),
                    max_absolute_error=max(comparison.max_absolute_error for comparison in comparisons),
                    absolute_tolerance=provider.absolute_tolerance,
                    relative_tolerance=provider.relative_tolerance,
                    required_multiplicative_depth=workload.required_multiplicative_depth,
                    repeat=config.repeat,
                    logical_operation_count=sum(1 for node in workload.program.nodes if node.op != ProgramOp.INPUT),
                    real_node_count=compiled_runs[-1].encoding.real_node_count,
                    nonce_node_count=compiled_runs[-1].encoding.nonce_node_count,
                    augmented_node_count=len(compiled_runs[-1].encoding.row_ids),
                    adjacency_shape=compiled_runs[-1].encoding.tensors["adjacency"].shape,
                    output_shapes={key: value.shape for key, value in timings[-1].outputs.items()},
                    primitive_operation_count_estimate=_primitive_counts(workload),
                    interpreter_operation_count=provider.interpreter_operation_count(
                        compiled_runs[-1].encoding
                    ),
                    provider_metadata=provider.benchmark_metadata,
                    operation_count_scope=str(
                        provider.benchmark_metadata.get(
                            "operation_count_scope",
                            "logical circuit and provider-declared interpreter counts",
                        )
                    ),
                    samples=samples,
                    environment_metadata=_benchmark_environment_metadata(),
                )
            )
    return results


@dataclass(frozen=True)
class _RunTiming:
    encryption_time_s: float
    execution_time_s: float
    decryption_time_s: float
    outputs: dict[str, PlainTensor]
    representation_type: str


@dataclass(frozen=True)
class _CompiledRun:
    encoding: ProgramEncoding
    elapsed_s: float
    encoding_fingerprint: str


def _run_once(
    workload: WorkloadInstance,
    provider: ExecutableEncryptionProvider,
    runtime: ExecutableGraphRuntime,
    encoding: ProgramEncoding | None = None,
) -> _RunTiming:
    start = time.perf_counter()
    encrypted_program = provider.encrypt_program(
        workload.program,
        assume_validated=True,
        encoding=encoding,
    )
    encrypted_inputs = {
        input_id: provider.encrypt_tensor(tensor)
        for input_id, tensor in workload.plain_inputs.items()
    }
    encryption_time = time.perf_counter() - start

    start = time.perf_counter()
    artifact = runtime.execute(
        provider,
        encrypted_program,
        encrypted_inputs,
    )
    execution_time = time.perf_counter() - start

    start = time.perf_counter()
    outputs = {output_id: provider.decrypt_tensor(tensor) for output_id, tensor in artifact.outputs.items()}
    decryption_time = time.perf_counter() - start
    return _RunTiming(encryption_time, execution_time, decryption_time, outputs, encrypted_program.representation_type)


def _reference_outputs(workload: WorkloadInstance, runtime: ExecutableGraphRuntime) -> dict[str, PlainTensor]:
    provider = PlaintextProvider()
    return _run_once(workload, provider, runtime).outputs


def _compile_for_benchmark(workload: WorkloadInstance, repeat_index: int) -> _CompiledRun:
    seed = hashlib.sha256(
        f"ilc-executable-benchmark-v2:{workload.workload_instance_id}:{repeat_index}".encode()
    ).digest()
    start = time.perf_counter()
    profile = ExecutableProfile.derive_for_program(workload.program)
    encoding = compile_nonce_graph(
        workload.program,
        rng=random.Random(int.from_bytes(seed, "big")),
        profile=profile,
    )
    return _CompiledRun(
        encoding=encoding,
        elapsed_s=time.perf_counter() - start,
        encoding_fingerprint=_encoding_measurement_fingerprint(encoding),
    )


def _encoding_measurement_fingerprint(encoding: ProgramEncoding) -> str:
    """Commit a receipt to the exact correlated benchmark encoding."""

    payload = {
        "profile_id": encoding.profile_id,
        "row_ids": list(encoding.row_ids),
        "input_ids": list(encoding.input_ids),
        "output_ids": list(encoding.output_ids),
        "node_shapes": [list(shape) for shape in encoding.node_shapes],
        "node_levels": list(encoding.node_levels),
        "operations": [operation.value for operation in encoding.operations],
        "tensors": {
            name: {"shape": list(tensor.shape), "values": list(tensor.values)}
            for name, tensor in sorted(encoding.tensors.items())
        },
        "nonce_inputs": [
            {"shape": list(tensor.shape), "values": list(tensor.values)}
            for tensor in encoding.nonce_inputs
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _primitive_counts(workload: WorkloadInstance) -> dict[str, int]:
    counts = {"ciphertext_add": 0, "ciphertext_mul": 0}
    shapes: dict[str, tuple[int, ...]] = {}
    for node in workload.program.nodes:
        if node.op == ProgramOp.ADD:
            counts["ciphertext_add"] += 1
        elif node.op == ProgramOp.MUL:
            counts["ciphertext_mul"] += 1
        elif node.op == ProgramOp.GEMM:
            lhs = shapes[node.inputs[0]]
            rhs = shapes[node.inputs[1]]
            m, k = lhs
            _, n = rhs
            counts["ciphertext_mul"] += m * k * n
            counts["ciphertext_add"] += m * n * max(k - 1, 0)
        elif node.op == ProgramOp.SELECT:
            pass
        shapes[node.id] = node.output_shape
    return counts


def _std(values: list[float]) -> float | None:
    return None if len(values) == 1 else float(statistics.stdev(values))


def _benchmark_environment_metadata() -> dict[str, object]:
    """Capture public reproduction metadata without serializing credentials."""

    affinity: list[int] | None = None
    if hasattr(os, "sched_getaffinity"):
        affinity = sorted(os.sched_getaffinity(0))
    memory_bytes: int | None = None
    if hasattr(os, "sysconf"):
        try:
            memory_bytes = int(os.sysconf("SC_PHYS_PAGES")) * int(
                os.sysconf("SC_PAGE_SIZE")
            )
        except (OSError, TypeError, ValueError):
            memory_bytes = None
    cpu_model = platform.processor().strip()
    cpuinfo = Path("/proc/cpuinfo")
    if not cpu_model and cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                cpu_model = line.split(":", 1)[1].strip()
                break

    package_versions: dict[str, str] = {}
    for distribution in ("ilc", "tinychain", "openfhe"):
        try:
            package_versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            package_versions[distribution] = "not-installed"
    server_cpu = os.environ.get("ILC_BENCHMARK_SERVER_CPU")
    return {
        "benchmark_commit_sha": os.environ.get(
            "ILC_BENCHMARK_COMMIT_SHA", "unrecorded"
        ),
        "measurement_block": os.environ.get("ILC_BENCHMARK_BLOCK", "unrecorded"),
        "provider_order_index": os.environ.get(
            "ILC_BENCHMARK_PROVIDER_ORDER", "unrecorded"
        ),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model or "unknown",
        "logical_cpu_count": os.cpu_count(),
        "cpu_affinity": affinity,
        "ilc_server_cpu_affinity": int(server_cpu) if server_cpu else None,
        "physical_memory_bytes": memory_bytes,
        "thread_limits": {
            key: os.environ.get(key, "unset") for key in _THREAD_ENVIRONMENT_KEYS
        },
        "package_versions": package_versions,
        "client_wasm_sha256": os.environ.get(
            "ILC_CLIENT_WASM_SHA256", "unrecorded"
        ),
    }


def _load_ilc_benchmark_settings() -> ILCBenchmarkSettings:
    raw = os.environ.get(_ENV_ILC_OFFLINE_CONFIG)
    if not raw:
        raise BenchmarkConfigurationError(
            f"ILC benchmark requires the deployment-supplied {_ENV_ILC_OFFLINE_CONFIG}"
        )
    try:
        config = json.loads(raw)
        setup_params = config["setup_params"]
        value_bound = int(config["value_bound"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as cause:
        raise BenchmarkConfigurationError(
            f"invalid {_ENV_ILC_OFFLINE_CONFIG}"
        ) from cause
    if not isinstance(setup_params, dict) or not setup_params or value_bound <= 0:
        raise BenchmarkConfigurationError(
            f"invalid {_ENV_ILC_OFFLINE_CONFIG}"
        )
    return ILCBenchmarkSettings(
        setup_params=setup_params,
        value_bound=value_bound,
    )


def _provider_factories(
    provider_ids: Sequence[str],
    workload_ids: Sequence[str],
    *,
    allow_experimental_ilc: bool,
    ilc_scale_bits: int,
) -> tuple[dict[str, ExecutableEncryptionProvider], dict[str, float]]:
    providers: dict[str, ExecutableEncryptionProvider] = {}
    setup_times: dict[str, float] = {}
    for provider_id in provider_ids:
        start = time.perf_counter()
        if provider_id == "plaintext":
            providers[provider_id] = PlaintextProvider()
        elif provider_id == "ckks":
            from .providers.ckks import CKKSConfig, CKKSProvider, required_encrypted_graph_depth

            depth = max(required_encrypted_graph_depth(WORKLOAD_REGISTRY[value].program) for value in workload_ids)
            packed_slots = _required_ckks_slots(workload_ids)
            if (
                depth > _SAFE_CKKS_DEPTH_LIMIT
                or packed_slots > _SAFE_CKKS_PACKED_SLOT_LIMIT
            ):
                raise BenchmarkConfigurationError(
                    "packed CKKS resource preflight rejected the selected workloads: "
                    f"depth={depth}, packed_slots={packed_slots}"
                )
            providers[provider_id] = CKKSProvider(
                CKKSConfig(
                    multiplicative_depth=depth,
                    batch_size=_next_power_of_two(packed_slots),
                )
            )
        elif provider_id == "ilc":
            from .providers.ilc import ILCConfig, ILCProvider

            if not allow_experimental_ilc:
                raise BenchmarkConfigurationError(
                    "--provider ilc requires --allow-experimental-ilc; "
                    "the experimental offline mode has no IND-CPA claim"
                )
            settings = _load_ilc_benchmark_settings()
            providers[provider_id] = ILCProvider.from_environment(
                ILCConfig(
                    scale_bits=ilc_scale_bits,
                    mode=ILCMode.OFFLINE,
                    allow_experimental=True,
                    metric_encryption="aes256",
                    payload_dims=_required_payload_slots(workload_ids),
                    value_bound=settings.value_bound,
                    setup_params=dict(settings.setup_params),
                )
            )
        else:
            raise BenchmarkConfigurationError(f"unknown provider {provider_id!r}")
        setup_times[provider_id] = time.perf_counter() - start
    return providers, setup_times


def _required_payload_slots(workload_ids: Sequence[str]) -> int:
    required = 1
    for workload_id in workload_ids:
        workload = WORKLOAD_REGISTRY[workload_id]
        encoding = compile_nonce_graph(
            workload.program,
            profile=ExecutableProfile.derive_for_program(workload.program),
        )
        required = max(required, prod(encoding.tensors["adjacency"].shape))
        required = max(required, *(prod(shape) for shape in encoding.node_shapes))
    return required


def _required_ckks_slots(workload_ids: Sequence[str]) -> int:
    required = max(
        1,
        *(
            prod(node.output_shape)
            for workload_id in workload_ids
            for node in WORKLOAD_REGISTRY[workload_id].program.nodes
        ),
    )
    for workload_id in workload_ids:
        program = WORKLOAD_REGISTRY[workload_id].program
        encoding = compile_nonce_graph(
            program,
            profile=ExecutableProfile.derive_for_program(program),
        )
        required = max(required, prod(encoding.tensors["adjacency"].shape))
    return required


def _next_power_of_two(value: int) -> int:
    return 1 << max(0, value - 1).bit_length()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run executable-encryption benchmark workloads")
    parser.add_argument("--workload", action="append", required=True, dest="workloads")
    parser.add_argument("--provider", action="append", required=True, dest="providers")
    parser.add_argument("--repeat", type=int, default=None)
    parser.add_argument("--output-format", choices=sorted(_OUTPUT_FORMATS), default="json")
    parser.add_argument("--output-path", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-experimental-ilc", action="store_true")
    parser.add_argument(
        "--matched",
        action="store_true",
        help="run the process-isolated matched ILC/CKKS measurement protocol",
    )
    parser.add_argument("--process-blocks", type=int, default=1)
    parser.add_argument("--matched-order-seed", type=int, default=20260826)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--matched-wall-clock-seconds", type=int, default=3_300)
    parser.add_argument(
        "--acknowledge-adapter-scope",
        action="store_true",
        help="acknowledge that matched ratios describe these adapters, not HE generally",
    )
    # Eighteen fraction bits keep the executable benchmark within the provider's
    # tolerance while remaining inside the deployment's validated settings.
    parser.add_argument("--ilc-scale-bits", type=int, default=18)
    args = parser.parse_args(argv)

    workload_ids = tuple(_split_csv(args.workloads))
    provider_ids = tuple(_split_csv(args.providers))
    if args.matched:
        from .matched import MatchedBenchmarkPlan, matched_dry_run, run_matched_protocol

        if set(provider_ids) != {"ilc", "ckks"} or len(provider_ids) != 2:
            parser.error("--matched requires exactly --provider ilc --provider ckks")
        if not args.acknowledge_adapter_scope:
            parser.error("--matched requires --acknowledge-adapter-scope")
        if args.output_format != "json":
            parser.error("--matched supports only JSON output")
        if not args.output_path and not args.dry_run:
            parser.error("--matched requires --output-path naming a new output directory")
        unknown = [value for value in workload_ids if value not in WORKLOAD_REGISTRY]
        if unknown:
            parser.error(f"unknown workloads: {unknown!r}")
        try:
            plan = MatchedBenchmarkPlan(
                workloads=workload_ids,
                process_blocks=args.process_blocks,
                iterations_per_process=(1 if args.repeat is None else args.repeat),
                order_seed=args.matched_order_seed,
                bootstrap_resamples=args.bootstrap_resamples,
                wall_clock_budget_s=args.matched_wall_clock_seconds,
            )
            if args.dry_run:
                sys.stdout.write(
                    json.dumps(matched_dry_run(plan), indent=2, sort_keys=True) + "\n"
                )
                return 0
            summary_path = run_matched_protocol(plan, args.output_path)
        except BenchmarkConfigurationError as exc:
            sys.stderr.write(f"matched benchmark configuration error: {exc}\n")
            return 2
        sys.stdout.write(f"matched benchmark complete: {summary_path}\n")
        return 0

    config = BenchmarkConfig(
        workload_instance_ids=workload_ids,
        provider_ids=provider_ids,
        repeat=1 if args.repeat is None else args.repeat,
        output_format=args.output_format,
        output_path=args.output_path,
    )
    if args.dry_run:
        message = (
            f"dry-run OK: workloads={list(config.workload_instance_ids)} "
            f"providers={list(config.provider_ids)} repeat={config.repeat}"
        )
        _write_output(message + "\n", config.output_path)
        return 0
    try:
        providers, setup_times = _provider_factories(
            config.provider_ids,
            config.workload_instance_ids,
            allow_experimental_ilc=args.allow_experimental_ilc,
            ilc_scale_bits=args.ilc_scale_bits,
        )
    except BenchmarkConfigurationError as exc:
        sys.stderr.write(f"benchmark configuration error: {exc}\n")
        return 2
    results = run_benchmark(config, providers, provider_setup_times=setup_times)
    destination = Path(config.output_path) if config.output_path else sys.stdout
    if config.output_format == "json":
        write_json(results, destination)
    elif config.output_format == "csv":
        write_csv(results, destination)
    else:
        write_stdout(results, destination)
    return 0


def _split_csv(values: Sequence[str]) -> list[str]:
    return [part.strip() for value in values for part in value.split(",") if part.strip()]


def _write_output(text: str, output_path: str | None) -> None:
    if output_path:
        Path(output_path).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    raise SystemExit(main())
