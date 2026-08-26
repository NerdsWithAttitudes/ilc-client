from __future__ import annotations

import importlib
import hashlib
import json
import os
import random
from collections import Counter
from math import prod
from pathlib import Path
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from ilc.executable import (
    ACTIVE_EVALUATOR_MODEL,
    BenchmarkConfigurationError,
    DepthBudgetError,
    ENCRYPTED_GRAPH_TENSOR_NAMES,
    ExecutableProfile,
    ExecutableGraphRuntime,
    EvaluatorEvent,
    ExecutableAdversaryModel,
    FeedbackBoundary,
    MissingDependencyError,
    PlainProgram,
    PlainTensor,
    ProgramNode,
    ProgramOp,
    ProgramValidationError,
    ProviderConfigurationError,
    UnsupportedOperationError,
    compare_outputs,
    compile_nonce_graph,
    declared_leakage,
    incidence_challenge_contract,
    validate_incidence_challenge,
    validate_evaluator_transcript,
)
from ilc.executable.benchmark import (
    _SAFE_CKKS_DEPTH_LIMIT,
    _SAFE_CKKS_PACKED_SLOT_LIMIT,
    _required_ckks_slots,
    BenchmarkConfig,
    run_benchmark,
)
from ilc.executable.encrypted_interpreter import execute_encrypted_incidence
from ilc.executable.metrics import SCHEMA_VERSION
from ilc.executable.matched import (
    MATCHED_CLAIM_SCOPE,
    MatchedBenchmarkPlan,
    _bootstrap_mean_ci,
    _child_data_directory,
    _require_clean_commit,
    _require_measurement_environment,
    _summarize,
    matched_dry_run,
)
from ilc.executable.providers.ilc import ILCConfig, ILCProvider
from ilc.executable.providers.ilc import _ciphertext_dict
from ilc.executable.providers.plaintext import PlaintextProvider
from ilc.executable.workloads import WORKLOAD_REGISTRY, load_mnist_fixture


def _input(node_id: str, shape: tuple[int, ...]) -> ProgramNode:
    return ProgramNode(id=node_id, op=ProgramOp.INPUT, inputs=(), output_shape=shape)


def _op(node_id: str, op: ProgramOp, inputs: tuple[str, str], shape: tuple[int, ...]) -> ProgramNode:
    return ProgramNode(id=node_id, op=op, inputs=inputs, output_shape=shape)


def _select(
    node_id: str,
    inputs: tuple[str, str],
    shape: tuple[int, ...],
    *,
    branch: bool,
) -> ProgramNode:
    return ProgramNode(
        id=node_id,
        op=ProgramOp.SELECT,
        inputs=inputs,
        output_shape=shape,
        attrs={"branch": branch},
    )


def _derived_profile(program: PlainProgram) -> ExecutableProfile:
    return ExecutableProfile.derive_for_program(program)


def test_import_executable_does_not_import_openfhe() -> None:
    script = (
        "import sys, importlib; "
        "sys.modules.pop('openfhe', None); "
        "import ilc; import ilc.executable; "
        "assert 'openfhe' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_active_evaluator_model_declares_tampering_and_no_feedback() -> None:
    model = ACTIVE_EVALUATOR_MODEL
    model.validate()

    assert model.capabilities.copy_replace_reorder_ciphertexts
    assert model.capabilities.apply_supported_operations
    assert model.capabilities.alter_public_opcodes
    assert "adjacency and branch incidence" in model.hidden_state
    assert "execution integrity" in model.exclusions
    assert model.reduction.bound.startswith("Adv_incidence <=")

    allowed = (
        EvaluatorEvent.ARTIFACT_OBSERVATION,
        EvaluatorEvent.CIPHERTEXT_TAMPERING,
        EvaluatorEvent.OPCODE_TAMPERING,
        EvaluatorEvent.LOCAL_EVALUATION,
        EvaluatorEvent.CIPHERTEXT_OUTPUT,
    )
    assert validate_evaluator_transcript(allowed) == allowed


@pytest.mark.parametrize(
    "event",
    (
        EvaluatorEvent.SERVER_REQUEST,
        EvaluatorEvent.DECRYPTION,
        EvaluatorEvent.VALIDITY_FEEDBACK,
        EvaluatorEvent.PLAINTEXT_OUTPUT,
        EvaluatorEvent.OWNER_RESPONSE,
    ),
)
def test_active_evaluator_model_rejects_feedback(event: EvaluatorEvent) -> None:
    with pytest.raises(ValueError, match="feedback boundary"):
        validate_evaluator_transcript((event,))

    field = {
        EvaluatorEvent.SERVER_REQUEST: "server_requests",
        EvaluatorEvent.DECRYPTION: "decryptions",
        EvaluatorEvent.VALIDITY_FEEDBACK: "validity_feedback",
        EvaluatorEvent.PLAINTEXT_OUTPUT: "plaintext_outputs",
        EvaluatorEvent.OWNER_RESPONSE: "owner_responses",
    }[event]
    permissive = ExecutableAdversaryModel(
        feedback=FeedbackBoundary(**{field: True}),
    )
    with pytest.raises(ValueError, match="no-feedback"):
        permissive.validate()


def test_plaintext_provider_runtime_add_mul_gemm() -> None:
    program = PlainProgram(
        id="program",
        nodes=(
            _input("a", (2, 2)),
            _input("b", (2, 2)),
            _op("g", ProgramOp.GEMM, ("a", "b"), (2, 2)),
        ),
        input_ids=("a", "b"),
        output_ids=("g",),
    )
    provider = PlaintextProvider()
    inputs = {
        "a": provider.encrypt_tensor(PlainTensor((1, 2, 3, 4), (2, 2))),
        "b": provider.encrypt_tensor(PlainTensor((5, 6, 7, 8), (2, 2))),
    }
    artifact = ExecutableGraphRuntime().execute(provider, provider.encrypt_program(program), inputs)
    out = provider.decrypt_tensor(artifact.outputs["g"])
    assert out.values == pytest.approx((19, 22, 43, 50))


def test_plaintext_provider_executes_static_select() -> None:
    program = PlainProgram(
        id="plaintext-select",
        nodes=(
            _input("when_true", (2,)),
            _input("when_false", (2,)),
            _select("result", ("when_true", "when_false"), (2,), branch=False),
        ),
        input_ids=("when_true", "when_false"),
        output_ids=("result",),
    )
    provider = PlaintextProvider()
    inputs = {
        "when_true": provider.encrypt_tensor(PlainTensor((1.0, 2.0), (2,))),
        "when_false": provider.encrypt_tensor(PlainTensor((3.0, 4.0), (2,))),
    }

    encrypted = provider.encrypt_program(program)
    output = provider.decrypt_tensor(provider.execute_program(encrypted, inputs)["result"])

    assert output == PlainTensor((3.0, 4.0), (2,))


def test_runtime_requires_provider_execute_program() -> None:
    provider = PlaintextProvider()
    program = WORKLOAD_REGISTRY["add_chain_v2"].program
    encrypted_program = provider.encrypt_program(program)
    inputs = {
        input_id: provider.encrypt_tensor(tensor)
        for input_id, tensor in WORKLOAD_REGISTRY["add_chain_v2"].plain_inputs.items()
    }
    provider.execute_program = None  # type: ignore[method-assign]
    with pytest.raises(TypeError):
        ExecutableGraphRuntime().execute(provider, encrypted_program, inputs)


def test_program_encoding_contains_adjacency_opcode_and_selectors() -> None:
    program = PlainProgram(
        id="program",
        nodes=(
            _input("a", (2,)),
            _input("b", (2,)),
            _op("sum", ProgramOp.ADD, ("a", "b"), (2,)),
        ),
        input_ids=("a", "b"),
        output_ids=("sum",),
    )
    encoding = compile_nonce_graph(program, rng=random.Random(7), profile=_derived_profile(program))

    assert encoding.version == "program_dense_nonce_graph_encoding_v5"
    assert encoding.real_node_count == 3
    assert encoding.nonce_node_count == 2
    assert len(set(encoding.row_ids)) == 5
    assert not {"a", "b", "sum"}.intersection(encoding.row_ids)
    assert set(encoding.tensors) == set(ENCRYPTED_GRAPH_TENSOR_NAMES)
    assert len(encoding.operations) == 5
    assert set(encoding.operations) == {ProgramOp.INPUT, ProgramOp.ADD}
    assert encoding.tensors["adjacency"].shape == (5, 10)
    assert encoding.tensors["input_selector"].shape == (5, 3)
    assert encoding.tensors["output_selector"].shape == (1, 5)
    assert len(encoding.nonce_inputs) == 1
    assert sum(encoding.tensors["output_selector"].values) == 1


def test_encrypted_branch_choice_is_hidden_incidence_and_load_bearing() -> None:
    class PlainAlgebra:
        def __init__(self) -> None:
            self.trace: list[tuple[object, ...]] = []

        def _select(
            self,
            selector: PlainTensor,
            selector_slots: tuple[int, ...] | list[int],
            candidates: tuple[PlainTensor, ...] | list[PlainTensor],
            shape: tuple[int, ...],
        ) -> PlainTensor:
            self.trace.append(("select", selector.shape, tuple(selector_slots), shape))
            return PlainTensor(
                tuple(
                    sum(
                        selector.values[slot] * candidate.values[index]
                        for slot, candidate in zip(selector_slots, candidates)
                    )
                    for index in range(prod(shape))
                ),
                shape,
            )

        def select_batch(
            self,
            selector: PlainTensor,
            selections: list[tuple[list[int], list[PlainTensor], tuple[int, ...]]],
            *,
            retain_layouts: bool = True,
        ) -> tuple[PlainTensor, ...]:
            self.trace.append(("select_batch", selector.shape, len(selections)))
            return tuple(
                self._select(selector, slots, candidates, shape)
                for slots, candidates, shape in selections
            )

        def add(self, lhs: PlainTensor, rhs: PlainTensor) -> PlainTensor:
            self.trace.append(("add", lhs.shape, rhs.shape))
            return PlainTensor(tuple(a + b for a, b in zip(lhs.values, rhs.values)), lhs.shape)

        def mul(self, lhs: PlainTensor, rhs: PlainTensor) -> PlainTensor:
            self.trace.append(("mul", lhs.shape, rhs.shape))
            return PlainTensor(tuple(a * b for a, b in zip(lhs.values, rhs.values)), lhs.shape)

        def gemm(self, lhs: PlainTensor, rhs: PlainTensor) -> PlainTensor:
            raise AssertionError("branch challenge does not contain GEMM")

    def branch_program(branch: bool) -> PlainProgram:
        return PlainProgram(
            id="encrypted-branch-challenge",
            nodes=(
                _input("when_true", (2,)),
                _input("when_false", (2,)),
                _select(
                    "result",
                    ("when_true", "when_false"),
                    (2,),
                    branch=branch,
                ),
            ),
            input_ids=("when_true", "when_false"),
            output_ids=("result",),
        )

    true_program = branch_program(True)
    false_program = branch_program(False)
    profile = ExecutableProfile.for_programs((true_program, false_program))
    true_encoding = compile_nonce_graph(
        true_program,
        rng=random.Random(401),
        profile=profile,
    )
    false_encoding = compile_nonce_graph(
        false_program,
        rng=random.Random(401),
        profile=profile,
    )

    assert validate_incidence_challenge(
        true_encoding, false_encoding
    ) == incidence_challenge_contract(true_encoding)
    assert true_encoding.tensors["adjacency"] != false_encoding.tensors["adjacency"]

    select_row = true_encoding.operations.index(ProgramOp.SELECT)
    adjacency = true_encoding.tensors["adjacency"]
    row_width = adjacency.shape[1]
    missing_branch_values = list(adjacency.values)
    missing_branch_values[select_row * row_width:(select_row + 1) * row_width] = (
        [0.0] * row_width
    )
    with pytest.raises(ProgramValidationError, match="active encrypted edge"):
        replace(
            true_encoding,
            tensors={
                **true_encoding.tensors,
                "adjacency": PlainTensor(tuple(missing_branch_values), adjacency.shape),
            },
        )

    duplicate_branch_values = list(adjacency.values)
    select_offset = select_row * row_width
    active_offset = next(
        offset
        for offset, value in enumerate(
            duplicate_branch_values[select_offset:select_offset + row_width]
        )
        if value == 1.0
    )
    inactive_half = row_width // 2 if active_offset < row_width // 2 else 0
    duplicate_branch_values[select_offset + inactive_half] = 1.0
    with pytest.raises(ProgramValidationError, match="active encrypted edge"):
        replace(
            true_encoding,
            tensors={
                **true_encoding.tensors,
                "adjacency": PlainTensor(tuple(duplicate_branch_values), adjacency.shape),
            },
        )

    def executable(encoding: Any) -> SimpleNamespace:
        return SimpleNamespace(
            input_ids=encoding.input_ids,
            output_ids=encoding.output_ids,
            input_shapes=encoding.input_shapes,
            output_shapes=encoding.output_shapes,
            node_shapes=encoding.node_shapes,
            node_levels=encoding.node_levels,
            operations=encoding.operations,
            operand_shapes=encoding.operand_shapes,
            adjacency=encoding.tensors["adjacency"],
            input_selector=encoding.tensors["input_selector"],
            output_selector=encoding.tensors["output_selector"],
            encrypted_nonce_inputs=encoding.nonce_inputs,
        )

    inputs = {
        "when_true": PlainTensor((3.0, 5.0), (2,)),
        "when_false": PlainTensor((7.0, 11.0), (2,)),
    }
    true_algebra = PlainAlgebra()
    false_algebra = PlainAlgebra()
    true_output = execute_encrypted_incidence(true_algebra, executable(true_encoding), inputs)
    false_output = execute_encrypted_incidence(false_algebra, executable(false_encoding), inputs)

    assert true_algebra.trace == false_algebra.trace
    assert not any(entry[0] == "add" for entry in true_algebra.trace)
    assert true_output["result"] == inputs["when_true"]
    assert false_output["result"] == inputs["when_false"]

    rerandomized_encoding = compile_nonce_graph(
        true_program,
        rng=random.Random(403),
        profile=profile,
    )
    assert rerandomized_encoding.tensors["adjacency"] != true_encoding.tensors["adjacency"]
    rerandomized_algebra = PlainAlgebra()
    rerandomized_output = execute_encrypted_incidence(
        rerandomized_algebra,
        executable(rerandomized_encoding),
        inputs,
    )
    assert rerandomized_output["result"] == inputs["when_true"]


def test_nonce_graph_requires_an_explicit_profile() -> None:
    program = WORKLOAD_REGISTRY["add_chain_v2"].program

    with pytest.raises(ProgramValidationError, match="explicit execution profile"):
        compile_nonce_graph(program)


def test_profile_commitment_is_canonical_and_schedule_is_load_bearing() -> None:
    program = WORKLOAD_REGISTRY["add_chain_v2"].program
    profile = _derived_profile(program)
    equivalent = _derived_profile(program)
    encoding = compile_nonce_graph(program, rng=random.Random(19), profile=profile)

    assert profile.profile_id == equivalent.profile_id
    assert profile.profile_id.startswith("profile-sha256-")

    changed_operations = tuple(
        ProgramOp.MUL if operation == ProgramOp.ADD else operation
        for operation in encoding.operations
    )
    with pytest.raises(ProgramValidationError, match="committed profile"):
        replace(encoding, operations=changed_operations)

    object.__setattr__(profile, "profile_id", "profile-sha256-forged")
    with pytest.raises(ProgramValidationError, match="commitment mismatch"):
        replace(encoding)


def test_nonce_graph_randomization_preserves_public_contract() -> None:
    program = WORKLOAD_REGISTRY["mul_chain"].program
    profile = _derived_profile(program)
    left = compile_nonce_graph(program, rng=random.Random(1), profile=profile)
    right = compile_nonce_graph(program, rng=random.Random(2), profile=profile)
    assert left.row_ids != right.row_ids
    assert left.tensors["adjacency"].values != right.tensors["adjacency"].values
    assert Counter(left.node_shapes) == Counter(right.node_shapes)
    assert left.real_node_count == right.real_node_count == len(program.nodes)

    with pytest.raises(ValueError, match="fixed-family"):
        validate_incidence_challenge(left, left)


def test_nonce_graph_randomizes_public_opcode_schedule() -> None:
    program = PlainProgram(
        id="mixed_schedule",
        nodes=(
            _input("a", (2, 2)),
            _input("b", (2, 2)),
            _op("sum", ProgramOp.ADD, ("a", "b"), (2, 2)),
            _op("product", ProgramOp.MUL, ("a", "b"), (2, 2)),
            _op("result", ProgramOp.GEMM, ("sum", "product"), (2, 2)),
        ),
        input_ids=("a", "b"),
        output_ids=("result",),
    )
    profile = _derived_profile(program)
    left = compile_nonce_graph(program, rng=random.Random(1), profile=profile)
    right = compile_nonce_graph(program, rng=random.Random(2), profile=profile)

    assert left.operations != right.operations
    assert sorted(operation.value for operation in left.operations) == sorted(
        operation.value for operation in right.operations
    )


def test_active_incidence_tampering_changes_semantics_without_changing_trace() -> None:
    """Exercise active selector manipulation in the incidence-privacy game."""

    class RecordingPlainAlgebra:
        def __init__(self) -> None:
            self.trace: list[tuple[object, ...]] = []

        def _select(
            self,
            selector: PlainTensor,
            selector_slots: list[int],
            candidates: list[PlainTensor],
            shape: tuple[int, ...],
        ) -> PlainTensor:
            self.trace.append(("select", selector.shape, tuple(selector_slots), shape))
            return PlainTensor(
                tuple(
                    sum(
                        selector.values[slot] * candidate.values[index]
                        for slot, candidate in zip(selector_slots, candidates)
                    )
                    for index in range(prod(shape))
                ),
                shape,
            )

        def select_batch(
            self,
            selector: PlainTensor,
            selections: list[tuple[list[int], list[PlainTensor], tuple[int, ...]]],
            *,
            retain_layouts: bool = True,
        ) -> tuple[PlainTensor, ...]:
            self.trace.append(("select_batch", selector.shape, len(selections)))
            return tuple(
                self._select(selector, slots, candidates, shape)
                for slots, candidates, shape in selections
            )

        def add(self, lhs: PlainTensor, rhs: PlainTensor) -> PlainTensor:
            self.trace.append(("add", lhs.shape, rhs.shape))
            return PlainTensor(tuple(a + b for a, b in zip(lhs.values, rhs.values)), lhs.shape)

        def mul(self, lhs: PlainTensor, rhs: PlainTensor) -> PlainTensor:
            self.trace.append(("mul", lhs.shape, rhs.shape))
            return PlainTensor(tuple(a * b for a, b in zip(lhs.values, rhs.values)), lhs.shape)

        def gemm(self, lhs: PlainTensor, rhs: PlainTensor) -> PlainTensor:
            raise AssertionError("this challenge program does not contain GEMM")

    left_program = PlainProgram(
        id="equal-leakage-incidence-challenge",
        nodes=(
            _input("a", (2,)),
            _input("b", (2,)),
            _op("result", ProgramOp.MUL, ("a", "a"), (2,)),
        ),
        input_ids=("a", "b"),
        output_ids=("result",),
    )
    right_program = PlainProgram(
        id="equal-leakage-incidence-challenge",
        nodes=(
            _input("a", (2,)),
            _input("b", (2,)),
            _op("result", ProgramOp.MUL, ("b", "b"), (2,)),
        ),
        input_ids=("a", "b"),
        output_ids=("result",),
    )
    profile = ExecutableProfile.for_programs((left_program, right_program))
    left = compile_nonce_graph(left_program, rng=random.Random(91), profile=profile)
    right = compile_nonce_graph(right_program, rng=random.Random(91), profile=profile)

    assert validate_incidence_challenge(left, right) == incidence_challenge_contract(left)
    assert left.tensors["adjacency"] != right.tensors["adjacency"]

    def executable(encoding: Any) -> SimpleNamespace:
        return SimpleNamespace(
            input_ids=encoding.input_ids,
            output_ids=encoding.output_ids,
            input_shapes=encoding.input_shapes,
            output_shapes=encoding.output_shapes,
            node_shapes=encoding.node_shapes,
            node_levels=encoding.node_levels,
            operations=encoding.operations,
            operand_shapes=encoding.operand_shapes,
            adjacency=encoding.tensors["adjacency"],
            input_selector=encoding.tensors["input_selector"],
            output_selector=encoding.tensors["output_selector"],
            encrypted_nonce_inputs=encoding.nonce_inputs,
        )

    inputs = {
        "a": PlainTensor((2.0, 3.0), (2,)),
        "b": PlainTensor((5.0, 7.0), (2,)),
    }
    left_algebra = RecordingPlainAlgebra()
    right_algebra = RecordingPlainAlgebra()
    left_output = execute_encrypted_incidence(left_algebra, executable(left), inputs)
    right_output = execute_encrypted_incidence(right_algebra, executable(right), inputs)

    validate_evaluator_transcript((
        EvaluatorEvent.ARTIFACT_OBSERVATION,
        EvaluatorEvent.CIPHERTEXT_TAMPERING,
        EvaluatorEvent.LOCAL_EVALUATION,
        EvaluatorEvent.CIPHERTEXT_OUTPUT,
    ))
    assert left_algebra.trace == right_algebra.trace
    assert left_output["result"] == PlainTensor((4.0, 9.0), (2,))
    assert right_output["result"] == PlainTensor((25.0, 49.0), (2,))


def test_fixed_profile_hides_which_public_operation_rows_are_semantic() -> None:
    left_program = PlainProgram(
        id="equal-profile-operation-challenge",
        nodes=(
            _input("a", (2,)),
            _input("b", (2,)),
            _op("result", ProgramOp.ADD, ("a", "b"), (2,)),
        ),
        input_ids=("a", "b"),
        output_ids=("result",),
    )
    right_program = PlainProgram(
        id="equal-profile-operation-challenge",
        nodes=(
            _input("a", (2,)),
            _input("b", (2,)),
            _op("result", ProgramOp.MUL, ("a", "b"), (2,)),
        ),
        input_ids=("a", "b"),
        output_ids=("result",),
    )
    profile = ExecutableProfile.for_programs((left_program, right_program))

    derived_left = compile_nonce_graph(
        left_program,
        rng=random.Random(104),
        profile=_derived_profile(left_program),
    )
    derived_right = compile_nonce_graph(
        right_program,
        rng=random.Random(104),
        profile=_derived_profile(right_program),
    )
    with pytest.raises(ValueError, match="same frozen contract"):
        validate_incidence_challenge(derived_left, derived_right)

    left = compile_nonce_graph(left_program, rng=random.Random(104), profile=profile)
    right = compile_nonce_graph(right_program, rng=random.Random(104), profile=profile)

    assert validate_incidence_challenge(left, right) == incidence_challenge_contract(left)
    assert Counter(left.operations) == Counter(right.operations)
    assert left.tensors["output_selector"] != right.tensors["output_selector"]


def test_fixed_profile_challenge_contract_is_seed_independent() -> None:
    left_program = PlainProgram(
        id="randomized-fixed-profile-challenge",
        nodes=(
            _input("a", (2,)),
            _input("b", (2,)),
            _op("result", ProgramOp.ADD, ("a", "b"), (2,)),
        ),
        input_ids=("a", "b"),
        output_ids=("result",),
    )
    right_program = PlainProgram(
        id="randomized-fixed-profile-challenge",
        nodes=(
            _input("a", (2,)),
            _input("b", (2,)),
            _op("result", ProgramOp.MUL, ("a", "b"), (2,)),
        ),
        input_ids=("a", "b"),
        output_ids=("result",),
    )
    profile = ExecutableProfile.for_programs((left_program, right_program))

    for trial in range(32):
        compiler_seed = 2 * trial
        left = compile_nonce_graph(
            left_program,
            rng=random.Random(compiler_seed),
            profile=profile,
        )
        right = compile_nonce_graph(
            right_program,
            rng=random.Random(compiler_seed),
            profile=profile,
        )
        assert validate_incidence_challenge(left, right) == incidence_challenge_contract(left)


def test_fixed_profile_admits_unequal_operation_counts_without_identity_coupling() -> None:
    left_program = PlainProgram(
        id="unequal-count-challenge",
        nodes=(
            _input("a", (2,)),
            _input("b", (2,)),
            _op("hidden_mul", ProgramOp.MUL, ("a", "b"), (2,)),
            _op("result", ProgramOp.ADD, ("a", "b"), (2,)),
        ),
        input_ids=("a", "b"),
        output_ids=("result",),
    )
    right_program = PlainProgram(
        id="unequal-count-challenge",
        nodes=(
            _input("a", (2,)),
            _input("b", (2,)),
            _op("result", ProgramOp.ADD, ("a", "b"), (2,)),
        ),
        input_ids=("a", "b"),
        output_ids=("result",),
    )
    profile = ExecutableProfile.for_programs((left_program, right_program))
    realized_difference = False
    for seed in range(64):
        left = compile_nonce_graph(left_program, rng=random.Random(seed), profile=profile)
        right = compile_nonce_graph(right_program, rng=random.Random(seed), profile=profile)
        validate_incidence_challenge(left, right)
        realized_difference |= left.operations != right.operations
        assert declared_leakage(left) != declared_leakage(right)
    assert realized_difference


def test_workload_registry_and_fixture() -> None:
    assert set(WORKLOAD_REGISTRY) == {
        "add_chain_v2",
        "mul_chain",
        "gemm_chain_small",
        "mnist_linear_v1_b1",
        "mnist_linear_v1_b16",
    }
    fixture = load_mnist_fixture()
    assert len(fixture["images"]) == 16
    assert len(fixture["images"][0]) == 65
    assert len(fixture["weights"]) == 65
    assert len(fixture["weights"][0]) == 10


def test_run_benchmark_plaintext_schema() -> None:
    result = run_benchmark(
        BenchmarkConfig(("add_chain_v2", "gemm_chain_small"), ("plaintext",), repeat=1),
        {"plaintext": PlaintextProvider()},
    )
    assert [item.schema_version for item in result] == [SCHEMA_VERSION, SCHEMA_VERSION]
    assert all(item.passed_validation for item in result)
    assert all(item.comparison_time_s == item.execution_time_s for item in result)
    assert all("excludes" in item.comparison_scope for item in result)
    assert all(item.warmup_count == 1 for item in result)
    assert all(len(item.samples) == 1 for item in result)
    assert all(item.samples[0].passed_validation for item in result)
    assert all(item.environment_metadata for item in result)
    assert all(
        item.operation_count_scope == "logical plaintext node dispatches only"
        for item in result
    )
    assert result[0].primitive_operation_count_estimate == {"ciphertext_add": 4, "ciphertext_mul": 0}
    for item in result:
        counts = item.interpreter_operation_count
        assert counts is not None
        assert counts["logical_node_dispatches"] == item.real_node_count


def test_encrypted_benchmark_requires_one_workload_and_provider_per_process() -> None:
    with pytest.raises(BenchmarkConfigurationError, match="one provider and one workload"):
        BenchmarkConfig(("add_chain_v2", "mul_chain"), ("ckks",), repeat=1)
    with pytest.raises(BenchmarkConfigurationError, match="one provider and one workload"):
        BenchmarkConfig(("add_chain_v2",), ("ilc", "ckks"), repeat=1)


def test_matched_protocol_plan_is_predeclared_without_running_providers() -> None:
    plan = MatchedBenchmarkPlan(
        workloads=("add_chain_v2", "mul_chain"),
        process_blocks=5,
        iterations_per_process=5,
        order_seed=17,
        bootstrap_resamples=1_000,
    )
    manifest = matched_dry_run(plan)
    assert manifest["claim_scope"] == MATCHED_CLAIM_SCOPE
    assert manifest["outlier_policy"] == "no timing outliers removed"
    assert manifest["optimized_ckks_selector_included"] is False
    assert manifest["general_he_advantage_authorized"] is False
    assert manifest["security_equivalent"] is False
    assert len(manifest["provider_orders"]["add_chain_v2"]) == 5
    assert all(
        sorted(order) == ["ckks", "ilc"]
        for orders in manifest["provider_orders"].values()
        for order in orders
    )
    for orders in manifest["provider_orders"].values():
        first = [order[0] for order in orders]
        assert abs(first.count("ilc") - first.count("ckks")) <= 1
    assert matched_dry_run(plan) == manifest


def test_matched_protocol_rejects_empty_sampling_and_has_stable_ci() -> None:
    with pytest.raises(BenchmarkConfigurationError, match="positive integer"):
        MatchedBenchmarkPlan(
            workloads=("add_chain_v2",),
            process_blocks=0,
            iterations_per_process=1,
        )
    assert _bootstrap_mean_ci((1.0, 2.0, 3.0, 4.0, 5.0), 1_000, 7) == (
        1.8,
        4.0,
    )


def test_matched_children_use_isolated_persisted_data_directories(tmp_path: Path) -> None:
    directories = {
        _child_data_directory(str(tmp_path), workload, 0, provider)
        for workload in ("add_chain_v2", "mul_chain")
        for provider in ("ilc", "ckks")
    }
    assert len(directories) == 4
    assert all(path.parent == tmp_path.resolve() for path in directories)


def test_matched_protocol_rejects_untracked_source_files(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "config", "user.email", "benchmark@example.invalid"],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Benchmark Test"],
        cwd=tmp_path,
        check=True,
    )
    tracked = tmp_path / "tracked.txt"
    tracked.write_text("committed\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.txt"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "fixture"], cwd=tmp_path, check=True)
    assert len(_require_clean_commit(tmp_path)) == 40

    (tmp_path / "untracked.py").write_text("value = 1\n", encoding="utf-8")
    with pytest.raises(BenchmarkConfigurationError, match="untracked"):
        _require_clean_commit(tmp_path)


def test_matched_protocol_binds_declared_hash_to_actual_wasm(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    wasm = tmp_path / "cipher.wasm"
    wasm.write_bytes(b"\0asm-benchmark-fixture")
    digest = hashlib.sha256(wasm.read_bytes()).hexdigest()
    monkeypatch.setenv("ILC_OFFLINE_CONFIG_JSON", '{"configured":true}')
    monkeypatch.setenv("TC_EVALUATOR_BEARER_TOKEN", "evaluator-token")
    monkeypatch.setenv("ILC_BENCHMARK_SERVER_CPU", "3")
    monkeypatch.setenv("ILC_WASM_PATH", str(wasm))
    monkeypatch.setenv("ILC_CLIENT_WASM_SHA256", digest)
    _require_measurement_environment(tmp_path)

    monkeypatch.setenv("ILC_CLIENT_WASM_SHA256", "0" * 64)
    with pytest.raises(BenchmarkConfigurationError, match="does not match"):
        _require_measurement_environment(tmp_path)

    wasm.unlink()
    with pytest.raises(BenchmarkConfigurationError, match="local WASM artifact"):
        _require_measurement_environment(tmp_path)


def test_matched_cli_dry_run_constructs_plan_without_measurement() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "ilc.executable.benchmark",
            "--matched",
            "--dry-run",
            "--acknowledge-adapter-scope",
            "--workload",
            "add_chain_v2",
            "--provider",
            "ilc",
            "--provider",
            "ckks",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    manifest = json.loads(completed.stdout)
    assert manifest["process_blocks"] == 1
    assert manifest["iterations_per_process"] == 1
    assert manifest["wall_clock_budget_s"] == 3_300
    assert manifest["inferential_advantage_authorized"] is False
    assert manifest["claim_scope"] == MATCHED_CLAIM_SCOPE


def test_matched_summary_uses_process_means_and_preserves_claim_boundary() -> None:
    plan = MatchedBenchmarkPlan(
        workloads=("add_chain_v2",),
        process_blocks=5,
        iterations_per_process=5,
        bootstrap_resamples=1_000,
    )
    environment = {
        "benchmark_commit_sha": "a" * 40,
        "python_version": "3.12.0",
        "python_implementation": "CPython",
        "platform": "test-platform",
        "machine": "x86_64",
        "cpu_model": "test-cpu",
        "logical_cpu_count": 1,
        "cpu_affinity": [3],
        "ilc_server_cpu_affinity": 3,
        "physical_memory_bytes": 1024,
        "thread_limits": {"OMP_NUM_THREADS": "1"},
        "package_versions": {"ilc": "0.1.0", "openfhe": "1.5.0"},
        "client_wasm_sha256": "b" * 64,
    }
    records = []
    for block in range(5):
        for order_index, provider in enumerate(("ilc", "ckks")):
            execution = float(block + 1) * (1.0 if provider == "ilc" else 2.0)
            result = {
                "execution_profile_id": "profile",
                "execution_profile_scope": "fixed-family",
                "adjacency_shape": [14, 28],
                "output_shapes": {"result": [8]},
                "logical_operation_count": 4,
                "real_node_count": 9,
                "nonce_node_count": 5,
                "augmented_node_count": 14,
                "absolute_tolerance": 1e-6,
                "relative_tolerance": 1e-3,
                "environment_metadata": dict(environment),
                "samples": [
                    {"encoding_fingerprint": f"{iteration:064x}"}
                    for iteration in range(5)
                ],
                "provider_setup_time_s": 0.5,
                "compilation_time_s": 0.1,
                "encryption_time_s": 0.2,
                "execution_time_s": execution,
                "comparison_time_s": execution,
                "decryption_time_s": 0.3,
                "total_time_s": execution + 0.6,
            }
            records.append(
                {
                    "workload": "add_chain_v2",
                    "block": block,
                    "provider": provider,
                    "order_index": order_index,
                    "path": f"receipt-{block}-{provider}.json",
                    "result": result,
                }
            )
    summary = _summarize(plan, records, "a" * 40, 3)
    workload = summary["workloads"]["add_chain_v2"]
    assert workload["ckks_over_ilc_geometric_mean_ratio"] == pytest.approx(2.0)
    assert workload["observed_ckks_over_ilc_ratios_by_scope"][
        "execution_time_s"
    ] == pytest.approx(2.0)
    assert workload["adapter_specific_ilc_advantage_resolved"] is True
    assert workload["phase_statistics"]["ilc"]["execution_time_s"]["process_count"] == 5
    assert summary["general_he_advantage_authorized"] is False
    assert summary["security_equivalent"] is False


def test_single_shot_matched_summary_does_not_manufacture_inference() -> None:
    plan = MatchedBenchmarkPlan(
        workloads=("add_chain_v2",),
        process_blocks=1,
        iterations_per_process=1,
        bootstrap_resamples=1_000,
    )
    environment = {
        "benchmark_commit_sha": "a" * 40,
        "python_version": "3.12.0",
        "python_implementation": "CPython",
        "platform": "test-platform",
        "machine": "x86_64",
        "cpu_model": "test-cpu",
        "logical_cpu_count": 1,
        "cpu_affinity": [3],
        "ilc_server_cpu_affinity": 3,
        "physical_memory_bytes": 1024,
        "thread_limits": {"OMP_NUM_THREADS": "1"},
        "package_versions": {"ilc": "0.1.0", "openfhe": "1.5.0"},
        "client_wasm_sha256": "b" * 64,
    }
    records = []
    for order_index, provider in enumerate(("ilc", "ckks")):
        execution = 1.0 if provider == "ilc" else 2.0
        records.append(
            {
                "workload": "add_chain_v2",
                "block": 0,
                "provider": provider,
                "order_index": order_index,
                "path": f"receipt-{provider}.json",
                "result": {
                    "execution_profile_id": "profile",
                    "execution_profile_scope": "fixed-family",
                    "adjacency_shape": [14, 28],
                    "output_shapes": {"result": [8]},
                    "logical_operation_count": 4,
                    "real_node_count": 9,
                    "nonce_node_count": 5,
                    "augmented_node_count": 14,
                    "absolute_tolerance": 1e-6,
                    "relative_tolerance": 1e-3,
                    "environment_metadata": dict(environment),
                    "samples": [{"encoding_fingerprint": "0" * 64}],
                    "provider_setup_time_s": 0.5,
                    "compilation_time_s": 0.1,
                    "encryption_time_s": 0.2,
                    "execution_time_s": execution,
                    "comparison_time_s": execution,
                    "decryption_time_s": 0.3,
                    "total_time_s": execution + 0.6,
                },
            }
        )

    summary = _summarize(plan, records, "a" * 40, 3)
    workload = summary["workloads"]["add_chain_v2"]
    assert workload["ckks_over_ilc_geometric_mean_ratio"] == pytest.approx(2.0)
    assert workload["ckks_over_ilc_ratio_95pct_bootstrap_ci"] is None
    assert workload["observed_ckks_over_ilc_ratios_by_scope"][
        "cold_lifecycle_with_setup_time_s"
    ] == pytest.approx((2.0 + 1.1) / (1.0 + 1.1))
    assert workload["adapter_specific_ilc_advantage_resolved"] is False
    assert workload["adapter_specific_ckks_advantage_resolved"] is False
    assert workload["no_resolved_difference"] is True
    for provider in ("ilc", "ckks"):
        process = workload["phase_statistics"][provider]["execution_time_s"]
        assert process["process_count"] == 1
        assert process["standard_deviation_s"] is None
        assert process["coefficient_of_variation"] is None
        assert process["mean_95pct_bootstrap_ci_s"] is None


def test_output_validation_mismatches_return_failed_result() -> None:
    expected = {"out": PlainTensor((1.0, 2.0), (2,))}
    assert not compare_outputs(
        {"other": PlainTensor((1.0, 2.0), (2,))},
        expected,
        absolute_tolerance=0.0,
        relative_tolerance=0.0,
    ).passed
    assert not compare_outputs(
        {"out": PlainTensor((1.0, 2.0), (1, 2))},
        expected,
        absolute_tolerance=0.0,
        relative_tolerance=0.0,
    ).passed


def test_benchmark_cli_plaintext_json() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "ilc.executable.benchmark",
            "--workload",
            "add_chain_v2",
            "--provider",
            "plaintext",
            "--repeat",
            "1",
            "--output-format",
            "json",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["results"][0]["provider_id"] == "plaintext"
    assert payload["results"][0]["comparison_time_s"] == payload["results"][0]["execution_time_s"]
    assert "protocol transport" in payload["results"][0]["comparison_scope"]


def test_full_benchmark_profile_fits_ckks_preflight() -> None:
    ckks = importlib.import_module("ilc.executable.providers.ckks")
    workload_ids = tuple(WORKLOAD_REGISTRY)
    depths = {
        value: ckks.required_encrypted_graph_depth(WORKLOAD_REGISTRY[value].program)
        for value in workload_ids
    }
    assert max(depths.values()) <= _SAFE_CKKS_DEPTH_LIMIT
    assert _required_ckks_slots(workload_ids) <= _SAFE_CKKS_PACKED_SLOT_LIMIT


def test_generate_keypair_secures_secret_directory() -> None:
    script = Path("scripts/generate_keypair.sh").read_text(encoding="utf-8")
    assert 'chmod 700 "${OUT_DIR}"' in script


def test_ckks_module_import_is_lazy() -> None:
    script = (
        "import sys, importlib; "
        "sys.modules.pop('openfhe', None); "
        "importlib.import_module('ilc.executable.providers.ckks'); "
        "assert 'openfhe' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_ckks_exact_width_replication_and_gemm_accounting() -> None:
    ckks = importlib.import_module("ilc.executable.providers.ckks")
    for width in range(1, 130):
        covered = []
        for exponent, offset in ckks._exact_width_chunks(width):
            covered.extend(range(offset, offset + (1 << exponent)))
        assert covered == list(range(width))

    chain = WORKLOAD_REGISTRY["gemm_chain_small"].program
    chain_encoding = compile_nonce_graph(chain, profile=_derived_profile(chain))
    chain_counts = ckks._gemm_kernel_counts(chain_encoding)
    assert chain_counts == {
        "gemm_row_ciphertext_products": 8,
        "gemm_output_plaintext_masks": 8,
        "gemm_recursive_layout_plaintext_masks": 8,
        "gemm_recursive_outputs": 2,
        "gemm_terminal_outputs": 2,
    }

    mnist = WORKLOAD_REGISTRY["mnist_linear_v1_b16"].program
    mnist_encoding = compile_nonce_graph(mnist, profile=_derived_profile(mnist))
    mnist_counts = ckks._gemm_kernel_counts(mnist_encoding)
    assert mnist_counts["gemm_row_ciphertext_products"] == 32
    assert mnist_counts["gemm_recursive_layout_plaintext_masks"] == 0
    assert mnist_counts["gemm_recursive_outputs"] == 0
    assert mnist_counts["gemm_terminal_outputs"] == 2


def test_ckks_blocked_gemm_exact_model_handles_non_power_of_two_widths() -> None:
    ckks = importlib.import_module("ilc.executable.providers.ckks")

    class Packed:
        def __init__(self, values: list[float]) -> None:
            self.values = values
            self.length = len(values)

        def SetLength(self, length: int) -> None:
            self.length = length

        def GetRealPackedValue(self) -> list[float]:
            return self.values[: self.length]

    class ExactSIMDContext:
        def __init__(self, width: int) -> None:
            self.width = width

        def MakeCKKSPackedPlaintext(self, values: list[float]) -> Packed:
            return Packed(list(values) + [0.0] * (self.width - len(values)))

        def Encrypt(self, _key: object, plaintext: Packed) -> tuple[float, ...]:
            return tuple(plaintext.values)

        def Decrypt(self, _key: object, ciphertext: tuple[float, ...]) -> Packed:
            return Packed(list(ciphertext))

        def EvalAdd(
            self, lhs: tuple[float, ...], rhs: tuple[float, ...]
        ) -> tuple[float, ...]:
            return tuple(left + right for left, right in zip(lhs, rhs))

        def EvalMult(
            self, lhs: tuple[float, ...], rhs: tuple[float, ...] | Packed
        ) -> tuple[float, ...]:
            right = rhs.values if isinstance(rhs, Packed) else rhs
            return tuple(left * value for left, value in zip(lhs, right))

        def EvalRotate(
            self, values: tuple[float, ...], amount: int
        ) -> tuple[float, ...]:
            return tuple(values[(index + amount) % self.width] for index in range(self.width))

    config = ckks.CKKSConfig(multiplicative_depth=10, batch_size=32)
    provider = object.__new__(ckks.CKKSProvider)
    provider._config = config
    provider._session = SimpleNamespace(
        session_id="exact-simd",
        _context=ExactSIMDContext(config.batch_size),
        _public_key=object(),
    )
    provider._secret_key = object()
    provider._mask_cache = {}
    provider._prefix_mask_cache = {}

    lhs = provider.encrypt_tensor(PlainTensor(tuple(range(1, 7)), (2, 3)))
    rhs = provider.encrypt_tensor(PlainTensor(tuple(range(1, 16)), (3, 5)))
    third = provider.encrypt_tensor(PlainTensor(tuple(range(1, 11)), (5, 2)))
    product = provider.gemm(lhs, rhs)
    assert provider.decrypt_tensor(product).values == pytest.approx(
        (46, 52, 58, 64, 70, 100, 115, 130, 145, 160)
    )
    terminal_product = provider.gemm(lhs, rhs, recursive=False)
    selector = provider.encrypt_tensor(PlainTensor((0, 1), (2,)))
    selected = provider.select_batch(
        selector,
        (([0, 1], [product, terminal_product], (2, 5)),),
        retain_layouts=False,
    )[0]
    assert selected._gemm_lhs_rows == ()
    assert selected._gemm_rhs_batches == ()
    assert provider.decrypt_tensor(selected).values == pytest.approx(
        (46, 52, 58, 64, 70, 100, 115, 130, 145, 160)
    )
    chained = provider.decrypt_tensor(provider.gemm(product, third))
    assert chained.values == pytest.approx((1570, 1860, 3550, 4200))


def test_ckks_provider_missing_dependency_or_semantic_validation() -> None:
    ckks = importlib.import_module("ilc.executable.providers.ckks")
    try:
        provider = ckks.CKKSProvider(ckks.CKKSConfig(multiplicative_depth=1, batch_size=32))
    except MissingDependencyError:
        return
    provider.validate_program(WORKLOAD_REGISTRY["mul_chain"].program)


@pytest.mark.integration
@pytest.mark.ckks
def test_ckks_depth_is_validated_once_against_supplied_encoding() -> None:
    pytest.importorskip("openfhe")
    ckks = importlib.import_module("ilc.executable.providers.ckks")
    provider = ckks.CKKSProvider(
        ckks.CKKSConfig(multiplicative_depth=1, batch_size=32)
    )
    program = WORKLOAD_REGISTRY["mul_chain"].program
    provider.validate_program(program)
    encoding = compile_nonce_graph(program, profile=_derived_profile(program))
    with pytest.raises(DepthBudgetError, match="execution profile"):
        provider.encrypt_program(program, encoding=encoding)


@pytest.mark.integration
@pytest.mark.ckks
def test_ckks_evaluator_view_contains_no_secret_key_or_decrypt_api() -> None:
    pytest.importorskip("openfhe")
    ckks = importlib.import_module("ilc.executable.providers.ckks")
    provider = ckks.CKKSProvider(ckks.CKKSConfig(multiplicative_depth=1, batch_size=32))

    evaluator = provider.evaluator_view()

    assert not hasattr(evaluator, "decrypt_tensor")
    assert not hasattr(evaluator._engine, "_secret_key")


@pytest.mark.integration
@pytest.mark.ckks
def test_ckks_encrypted_incidence_artifact_has_no_plaintext_graph() -> None:
    pytest.importorskip("openfhe")
    ckks = importlib.import_module("ilc.executable.providers.ckks")
    provider = ckks.CKKSProvider(ckks.CKKSConfig(multiplicative_depth=8, batch_size=64))
    program = PlainProgram(
        id="encrypted_branch_artifact",
        nodes=(
            _input("a", (2,)),
            _input("b", (2,)),
            _select("sum", ("a", "b"), (2,), branch=True),
        ),
        input_ids=("a", "b"),
        output_ids=("sum",),
    )
    encoding = compile_nonce_graph(program, profile=_derived_profile(program))
    encrypted_program = provider.encrypt_program(program, encoding=encoding)
    assert not hasattr(encrypted_program, "graph")
    assert encrypted_program.profile_id == encoding.profile_id
    assert not hasattr(encrypted_program, "real_node_count")
    assert not hasattr(encrypted_program, "nonce_node_count")
    assert not hasattr(encrypted_program, "branch")
    assert not hasattr(encrypted_program, "branch_selector")
    forged_schedule = replace(
        encrypted_program,
        operations=tuple(
            ProgramOp.MUL if operation == ProgramOp.SELECT else operation
            for operation in encrypted_program.operations
        ),
    )
    with pytest.raises(ProviderConfigurationError, match="profile metadata"):
        provider.evaluator_view().execute_program(forged_schedule, {})
    inputs = {
        "a": provider.encrypt_tensor(PlainTensor((1.0, 2.0), (2,))),
        "b": provider.encrypt_tensor(PlainTensor((3.0, 4.0), (2,))),
    }
    valid_artifact = ExecutableGraphRuntime().execute(provider, encrypted_program, inputs)
    valid = provider.decrypt_tensor(valid_artifact.outputs["sum"])
    assert valid.values == pytest.approx((1.0, 2.0), abs=1e-5)


def test_ckks_benchmark_cli_fails_without_openfhe() -> None:
    try:
        import openfhe  # type: ignore[import-not-found]  # noqa: F401
    except Exception:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "ilc.executable.benchmark",
                "--workload",
                "add_chain_v2",
                "--provider",
                "ckks",
                "--repeat",
                "1",
                "--output-format",
                "json",
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        assert completed.returncode != 0
        assert '"skipped": true' not in completed.stdout.lower()


def test_ilc_default_mode_encrypts_adds_and_decrypts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_execute(op: Any, **_: Any) -> Any:
        if op.path.endswith("/chart/setup"):
            return {
                "body": {
                    "RepresentativeSetup": {
                        "public_context": {
                            "context_id": [0] * 16,
                            "cipher_metric": [3, 5],
                        }
                    }
                }
            }
        if op.path.endswith("/chart/encrypt"):
            return {
                "body": {
                    "RepresentativeEncrypt": {
                        "ciphertext": {"opaque": "ciphertext", "shape": [2]},
                        "handle": {"id": [1] * 16},
                    }
                }
            }
        if op.path.endswith("/chart/decrypt"):
            return {"body": {"RepresentativeDecrypt": {"values": [16, 32]}}}
        if op.path.endswith("/chart/add"):
            return {"result": [3.0, 4.0]}
        raise AssertionError(f"unexpected op {op.path}")

    monkeypatch.setattr("ilc.executable.providers.ilc.execute_route", fake_execute)
    provider = ILCProvider(ILCConfig(scale_bits=4))
    lhs = provider.encrypt_tensor(PlainTensor((1.0, 2.0), (2,)))
    rhs = provider.encrypt_tensor(PlainTensor((1.0, 2.0), (2,)))
    assert provider.add(lhs, rhs).shape == (2,)
    with pytest.raises(UnsupportedOperationError):
        provider.encrypt_program(WORKLOAD_REGISTRY["add_chain_v2"].program)
    assert provider.decrypt_tensor(lhs) == PlainTensor((1.0, 2.0), (2,))


def test_ilc_provider_rejects_offline_without_explicit_opt_in() -> None:
    with pytest.raises(ValueError, match="no IND-CPA claim"):
        ILCConfig(mode="offline")


def test_ilc_offline_evaluator_requires_nonempty_credential() -> None:
    provider = ILCProvider(
        ILCConfig(mode="offline", allow_experimental=True),
        public_context={"payload_dims": 8},
        evaluator_token="  ",
    )
    with pytest.raises(ProviderConfigurationError, match="non-empty evaluator credential"):
        provider.evaluator_view()


def test_ilc_evaluator_view_has_no_server_or_decrypt_credential() -> None:
    provider = ILCProvider(
        ILCConfig(mode="offline", allow_experimental=True),
        public_context={"payload_dims": 8},
        bearer_token="server-decrypt-token",
        evaluator_token="local-evaluation-token",
    )

    evaluator = provider.evaluator_view()

    assert not hasattr(evaluator, "decrypt_tensor")
    assert evaluator._engine._server is None
    assert evaluator._engine._secret_context is None
    assert evaluator._engine._bearer_token == "local-evaluation-token"
    assert evaluator._engine._bearer_token != provider._bearer_token


def test_ilc_offline_provider_preserves_batched_gemm_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class OpaqueCiphertext(dict[str, Any]):
        def to_dict(self) -> dict[str, Any]:
            return dict(self)

    def ciphertext(shape: list[int]) -> OpaqueCiphertext:
        return OpaqueCiphertext({
            "opaque": "ciphertext",
            "shape": shape,
        })

    def fake_execute(op: Any, **_: Any) -> Any:
        if op.path.endswith("/offline/setup"):
            return {
                "body": {
                    "OfflineSetup": {
                        "public": {"layout_capacity": 8},
                        "context": {"opaque": "private-context"},
                    }
                }
            }
        if op.path.endswith("/offline/encrypt"):
            return {
                "body": {
                    "OfflineEncrypt": {
                        "ciphertext": ciphertext(list(op.body["shape"]))
                    }
                }
            }
        if op.path.endswith("/offline/gemm"):
            result = ciphertext([2, 2, 2])
            return {"eval_ciphertext": result}
        raise AssertionError(f"unexpected op {op.path}")

    monkeypatch.setattr("ilc.executable.providers.ilc.execute_route", fake_execute)
    provider = ILCProvider(
        ILCConfig(
            scale_bits=4,
            payload_dims=8,
            redundancy_dims=2,
            mode="offline",
            allow_experimental=True,
        ),
        evaluator_token="local-evaluation-token",
    )
    lhs = provider.encrypt_tensor(PlainTensor(tuple(range(8)), (2, 2, 2)))
    rhs = provider.encrypt_tensor(PlainTensor((1.0, 0.0, 0.0, 1.0), (2, 2)))
    output = provider.gemm(lhs, rhs)

    assert output.shape == (2, 2, 2)


def test_ilc_offline_executes_adjacency_tensor_without_server_round_trips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []
    scale_bits = 8
    scale = 1 << scale_bits

    class OpaqueCiphertext(dict[str, Any]):
        def to_dict(self) -> dict[str, Any]:
            return dict(self)

    def ciphertext(values: list[int], shape: list[int]) -> OpaqueCiphertext:
        return OpaqueCiphertext({
            "values": values,
            "opaque": "ciphertext",
            "shape": shape,
        })

    def response(value: dict[str, Any]) -> dict[str, Any]:
        return {"eval_ciphertext": value}

    def fake_execute(op: Any, **_: Any) -> Any:
        calls.append(op)
        if op.path.endswith("/offline/setup"):
            return {
                "body": {
                    "OfflineSetup": {
                        "public": {"layout_capacity": op.body["payload_dims"]},
                        "context": {"opaque": "private-context"},
                    }
                }
            }
        if op.path.endswith("/offline/encrypt"):
            return {
                "body": {
                    "OfflineEncrypt": {
                        "ciphertext": ciphertext(list(op.body["payload"]), list(op.body["shape"]))
                    }
                }
            }
        if op.path.endswith("/offline/decrypt"):
            return {"body": {"OfflineDecrypt": {"payload": op.body["ciphertext"]["values"]}}}
        if op.path.endswith("/offline/add"):
            lhs = op.body["eval_lhs"]
            rhs = op.body["eval_rhs"]
            return {"eval_ciphertext": ciphertext(
                [a + b for a, b in zip(lhs["values"], rhs["values"])], lhs["shape"]
            )}
        if op.path.endswith("/offline/mul"):
            lhs = op.body["eval_lhs"]
            rhs = op.body["eval_rhs"]
            return response(ciphertext(
                [round(a * b / scale) for a, b in zip(lhs["values"], rhs["values"])],
                lhs["shape"],
            ))
        if op.path.endswith("/offline/gemm"):
            lhs = op.body["eval_lhs"]
            rhs = op.body["eval_rhs"]
            rows, inner = lhs["shape"]
            _, cols = rhs["shape"]
            values = [
                round(sum(lhs["values"][row * inner + k] * rhs["values"][k * cols + col] for k in range(inner)) / scale)
                for row in range(rows)
                for col in range(cols)
            ]
            return response(ciphertext(values, [rows, cols]))
        if op.path.endswith("/offline/select"):
            request = op.body["eval_selection"]
            selector = request["selector"]
            outputs = []
            for selection in request["selections"]:
                candidates = selection["candidates"]
                values = [
                    sum(
                        selector["values"][slot] * candidate["values"][index]
                        for slot, candidate in zip(selection["selector_slots"], candidates)
                    )
                    for index in range(len(candidates[0]["values"]))
                ]
                outputs.append(ciphertext(values, list(selection["shape"])))
            return {"eval_ciphertexts": outputs}
        raise AssertionError(f"unexpected op {op.path}")

    monkeypatch.setattr("ilc.executable.providers.ilc.execute_route", fake_execute)
    provider = ILCProvider(
        ILCConfig(
            scale_bits=scale_bits,
            mode="offline",
            allow_experimental=True,
        ),
        evaluator_token="local-evaluation-token",
    )
    program = PlainProgram(
        id="encrypted-all-ops",
        nodes=(
            _input("a", (2, 2)),
            _input("b", (2, 2)),
            _op("sum", ProgramOp.ADD, ("a", "b"), (2, 2)),
            _op("product", ProgramOp.MUL, ("a", "b"), (2, 2)),
            _op("result", ProgramOp.GEMM, ("sum", "product"), (2, 2)),
        ),
        input_ids=("a", "b"),
        output_ids=("result",),
    )
    encoding = compile_nonce_graph(program, profile=_derived_profile(program))
    encrypted_program = provider.encrypt_program(program, encoding=encoding)
    assert not hasattr(encrypted_program, "graph")
    assert encrypted_program.adjacency.kind == "exact"
    assert encrypted_program.input_selector.kind == "exact"
    assert encrypted_program.output_selector.kind == "exact"
    assert encrypted_program.profile_id == encoding.profile_id
    assert not hasattr(encrypted_program, "nonce_node_count")
    assert encrypted_program.adjacency.shape == (
        len(encrypted_program.row_ids),
        2 * len(encrypted_program.row_ids),
    )
    inputs = {
        "a": provider.encrypt_tensor(PlainTensor((0.5, -0.25, 0.75, 0.5), (2, 2))),
        "b": provider.encrypt_tensor(PlainTensor((0.25, 0.5, -0.5, 0.25), (2, 2))),
    }
    call_count = len(calls)
    output = provider.execute_program(encrypted_program, inputs)["result"]
    execution_calls = calls[call_count:]
    assert all(op.method == "GET" for op in execution_calls)
    assert not any("ilc_server" in op.path for op in execution_calls)
    validate_evaluator_transcript((
        EvaluatorEvent.ARTIFACT_OBSERVATION,
        EvaluatorEvent.LOCAL_EVALUATION,
        EvaluatorEvent.CIPHERTEXT_OUTPUT,
    ))
    selection_calls = [
        op for op in execution_calls if op.path.endswith("/offline/select")
    ]
    assert len(selection_calls) == len(set(encrypted_program.node_levels)) + 1
    actual = provider.decrypt_tensor(output)
    expected = PlainTensor((0.0, -0.0625, -0.25, 0.0625), (2, 2))
    assert compare_outputs(
        {"result": actual},
        {"result": expected},
        absolute_tolerance=0.02,
        relative_tolerance=0.02,
    ).passed

    seeded_programs = [
        provider.encrypt_program(
            program,
            encoding=compile_nonce_graph(
                program,
                rng=random.Random(seed),
                profile=_derived_profile(program),
            ),
        )
        for seed in (101, 202)
    ]
    assert seeded_programs[0].row_ids != seeded_programs[1].row_ids
    seeded_outputs = [
        provider.decrypt_tensor(provider.execute_program(item, inputs)["result"])
        for item in seeded_programs
    ]
    assert all(
        compare_outputs(
            {"result": item},
            {"result": expected},
            absolute_tolerance=0.02,
            relative_tolerance=0.02,
        ).passed
        for item in seeded_outputs
    )

    zero_adjacency = provider._encrypt_program_tensor(
        PlainTensor(
            (0.0,) * prod(encrypted_program.adjacency.shape),
            encrypted_program.adjacency.shape,
        )
    )
    corrupted = replace(
        encrypted_program,
        adjacency=zero_adjacency,
    )
    corrupted_output = provider.decrypt_tensor(provider.execute_program(corrupted, inputs)["result"])
    assert corrupted_output != actual


def test_ilc_provider_from_environment_installs_local_wasm(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    wasm_path = tmp_path / "cipher_wasm.wasm"
    wasm_path.write_bytes(b"wasm")
    data_dir = tmp_path / "data"
    monkeypatch.setenv("TC_BEARER_TOKEN", "server-token")
    monkeypatch.setenv("TC_INSTALL_BEARER_TOKEN", "install-token")
    monkeypatch.setenv("TC_PUBLIC_KEY_B64", "public-key")
    monkeypatch.setenv("TC_ACTOR_ID", "ci-test")
    monkeypatch.setenv("TC_TOKEN_HOST", "/lib/applied-physics/ilc_server/0.1.0")
    monkeypatch.setenv("ILC_WASM_PATH", str(wasm_path))
    monkeypatch.setenv("ILC_EXECUTABLE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("ILC_INTEGRATION_SERVER", "https://example.test")

    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_build_local_kernel(schema_owner: Any, **kwargs: Any) -> object:
        calls.append(("build", {"schema_owner": schema_owner, **kwargs}))
        return object()

    def fake_wasm_install(schema_owner: Any, **kwargs: Any) -> object:
        calls.append(("install", {"schema_owner": schema_owner, **kwargs}))

        class Install:
            status = 204

        return Install()

    monkeypatch.setattr("ilc.executable.providers.ilc.build_local_kernel", fake_build_local_kernel)
    monkeypatch.setattr("ilc.executable.providers.ilc.wasm_install", fake_wasm_install)

    provider = ILCProvider.from_environment(ILCConfig())

    assert provider.provider_id == "ilc"
    assert [name for name, _ in calls] == ["build", "install"]
    assert calls[0][1]["actor_id"] == "ci-test"
    assert calls[0][1]["public_key_b64"] == "public-key"
    assert calls[1][1]["bearer_token"] == "install-token"
    assert calls[1][1]["wasm_path"] == wasm_path
    assert calls[1][1]["token_host"] == "/lib/applied-physics/ilc_server/0.1.0"
    assert calls[1][1]["actor_id"] == "ci-test"
    assert calls[1][1]["public_key_b64"] == "public-key"


@pytest.mark.integration
@pytest.mark.ckks
def test_ckks_provider_optional_integration() -> None:
    pytest.importorskip("openfhe")
    ckks = importlib.import_module("ilc.executable.providers.ckks")
    provider = ckks.CKKSProvider(ckks.CKKSConfig(multiplicative_depth=4, batch_size=64))
    direct_lhs = provider.encrypt_tensor(PlainTensor((2.0, 3.0), (1, 2)))
    direct_rhs = provider.encrypt_tensor(PlainTensor((5.0, 7.0), (2, 1)))
    direct_output = provider.decrypt_tensor(provider.gemm(direct_lhs, direct_rhs))
    assert direct_output.values == pytest.approx(
        (31.0,),
        abs=provider.absolute_tolerance,
        rel=provider.relative_tolerance,
    )


@pytest.mark.integration
@pytest.mark.ckks
def test_ckks_blocked_layouts_cover_batched_chained_gemm_and_selection() -> None:
    pytest.importorskip("openfhe")
    ckks = importlib.import_module("ilc.executable.providers.ckks")
    provider = ckks.CKKSProvider(
        ckks.CKKSConfig(multiplicative_depth=10, batch_size=128)
    )

    lhs = provider.encrypt_tensor(PlainTensor((1, 2, 3, 4), (2, 2)))
    rhs = provider.encrypt_tensor(PlainTensor((5, 6, 7, 8), (2, 2)))
    third = provider.encrypt_tensor(PlainTensor((1, 0, 0, 1), (2, 2)))
    assert len(lhs._gemm_lhs_rows) == 2
    assert len(lhs._gemm_rhs_batches) == 1
    chained = provider.decrypt_tensor(provider.gemm(provider.gemm(lhs, rhs), third))
    assert chained.values == pytest.approx((19, 22, 43, 50), abs=1e-4, rel=1e-3)

    terminal = provider.gemm(lhs, rhs, recursive=False)
    assert terminal._gemm_lhs_rows == ()
    assert terminal._gemm_rhs_batches == ()
    assert provider.decrypt_tensor(terminal).values == pytest.approx(
        (19, 22, 43, 50), abs=1e-4, rel=1e-3
    )

    batch_lhs = provider.encrypt_tensor(
        PlainTensor((1, 2, 3, 4, 2, 0, 0, 2), (2, 2, 2))
    )
    batch_rhs = provider.encrypt_tensor(
        PlainTensor((1, 0, 0, 1, 3, 4, 5, 6), (2, 2, 2))
    )
    batched = provider.decrypt_tensor(provider.gemm(batch_lhs, batch_rhs))
    assert batched.values == pytest.approx(
        (1, 2, 3, 4, 6, 8, 10, 12), abs=1e-4, rel=1e-3
    )

    selector = provider.encrypt_tensor(PlainTensor((0, 1), (2,)))
    selected = provider.select_batch(selector, (([0, 1], [lhs, rhs], (2, 2)),))[0]
    assert len(selected._gemm_lhs_rows) == 2
    assert len(selected._gemm_rhs_batches) == 1
    assert provider.decrypt_tensor(selected).values == pytest.approx(
        (5, 6, 7, 8),
        abs=1e-4,
        rel=1e-3,
    )


@pytest.mark.integration
@pytest.mark.ckks
def test_ckks_layout_validation_is_fail_closed_and_program_order_independent() -> None:
    pytest.importorskip("openfhe")
    ckks = importlib.import_module("ilc.executable.providers.ckks")
    provider = ckks.CKKSProvider(
        ckks.CKKSConfig(multiplicative_depth=10, batch_size=128)
    )
    before = provider.encrypt_tensor(PlainTensor((1, 2, 3, 4), (2, 2)))
    program = WORKLOAD_REGISTRY["gemm_chain_small"].program
    provider.encrypt_program(
        program,
        encoding=compile_nonce_graph(program, profile=_derived_profile(program)),
    )
    after = provider.encrypt_tensor(PlainTensor((1, 2, 3, 4), (2, 2)))
    assert (len(before._gemm_lhs_rows), len(before._gemm_rhs_batches)) == (2, 1)
    assert (len(after._gemm_lhs_rows), len(after._gemm_rhs_batches)) == (2, 1)

    malformed = replace(after, _gemm_rhs_batches=())
    with pytest.raises(ProviderConfigurationError, match="incomplete GEMM rhs layout"):
        provider.add(before, malformed)
    selector = provider.encrypt_tensor(PlainTensor((1, 0), (2,)))
    with pytest.raises(ProviderConfigurationError, match="incomplete GEMM rhs layout"):
        provider.select_batch(selector, (([0, 1], [before, malformed], (2, 2)),))


@pytest.mark.integration
@pytest.mark.ilc
def test_ilc_provider_live_integration_skips_without_credentials() -> None:
    if not os.environ.get("TC_BEARER_TOKEN"):
        pytest.skip("missing TC_BEARER_TOKEN for live ILC integration")
    provider = ILCProvider.from_environment(ILCConfig())
    provider.validate_program(WORKLOAD_REGISTRY["add_chain_v2"].program)


def test_public_boundary_no_private_mirrors_or_wasm() -> None:
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    source_text = "\n".join(path.read_text(encoding="utf-8") for path in (root / "src").rglob("*.py"))
    assert "from ilc_core" not in source_text
    assert "from ilc_server" not in source_text
    assert "from ilc_client" not in source_text
    assert "import ilc_core" not in source_text
    assert "import ilc_server" not in source_text
    assert "import ilc_client" not in source_text
    tracked = subprocess.check_output(["git", "ls-files"], cwd=root, text=True).splitlines()
    assert not [path for path in tracked if path.endswith(".wasm")]
