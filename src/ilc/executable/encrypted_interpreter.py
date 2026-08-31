"""Provider-neutral interpreter for encrypted graph incidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, TypeVar

from .encoding import (
    ENCRYPTED_GRAPH_TENSOR_NAMES,
    ExecutableProfile,
    validate_profile_metadata,
)
from .errors import ProgramValidationError
from .program import ProgramOp

TensorT = TypeVar("TensorT")


class EncryptedGraphAlgebra(Protocol[TensorT]):
    def select_batch(
        self,
        selector: TensorT,
        selections: Sequence[
            tuple[Sequence[int], Sequence[TensorT], tuple[int, ...]]
        ],
        *,
        retain_layouts: bool = True,
    ) -> tuple[TensorT, ...]: ...

    def add(self, lhs: TensorT, rhs: TensorT) -> TensorT: ...

    def mul(self, lhs: TensorT, rhs: TensorT) -> TensorT: ...

    def gemm(
        self,
        lhs: TensorT,
        rhs: TensorT,
        *,
        recursive: bool = True,
    ) -> TensorT: ...


class IncidenceMetadata(Protocol):
    profile: ExecutableProfile
    row_ids: tuple[str, ...]
    input_ids: tuple[str, ...]
    output_ids: tuple[str, ...]
    input_shapes: tuple[tuple[int, ...], ...]
    output_shapes: tuple[tuple[int, ...], ...]
    node_shapes: tuple[tuple[int, ...], ...]
    node_levels: tuple[int, ...]
    operations: tuple[ProgramOp, ...]
    operand_shapes: tuple[
        tuple[tuple[int, ...], tuple[int, ...]] | None, ...
    ]


class EncryptedIncidenceProgram(IncidenceMetadata, Protocol[TensorT]):
    adjacency: TensorT
    input_selector: TensorT
    output_selector: TensorT
    encrypted_nonce_inputs: tuple[TensorT, ...]


def validate_encrypted_incidence_metadata(
    program: EncryptedIncidenceProgram[TensorT],
) -> dict[str, tuple[int, ...]]:
    """Validate provider-neutral encrypted-program metadata and tensor shapes."""

    row_count = len(program.row_ids)
    if row_count == 0 or len(set(program.row_ids)) != row_count:
        raise ProgramValidationError("encrypted program requires unique opaque rows")
    if len(program.node_shapes) != row_count:
        raise ProgramValidationError("encrypted program node shape count mismatch")
    if len(program.node_levels) != row_count or any(level < 0 for level in program.node_levels):
        raise ProgramValidationError("encrypted program node level metadata mismatch")
    if len(program.operations) != row_count or len(program.operand_shapes) != row_count:
        raise ProgramValidationError("encrypted program operation metadata mismatch")
    if len(program.output_shapes) != len(program.output_ids):
        raise ProgramValidationError("encrypted program output shape count mismatch")
    total_inputs = len(program.input_shapes)
    nonce_count = total_inputs - len(program.input_ids)
    if nonce_count < 0 or len(program.encrypted_nonce_inputs) != nonce_count:
        raise ProgramValidationError("encrypted nonce input count mismatch")
    validate_profile_metadata(
        program.profile,
        node_shapes=program.node_shapes,
        node_levels=program.node_levels,
        operations=program.operations,
        operand_shapes=program.operand_shapes,
    )
    return {
        "adjacency": (row_count, 2 * row_count),
        "input_selector": (row_count, total_inputs),
        "output_selector": (len(program.output_ids), row_count),
    }


def direct_traversal_counts(program: IncidenceMetadata) -> dict[str, int]:
    """Return work counts derived from the interpreter's canonical traversal."""

    node_count = len(program.node_shapes)
    adjacency_candidates = 0
    selection_groups = 0
    input_candidates = 0
    for row, operation in enumerate(program.operations):
        if operation == ProgramOp.INPUT:
            input_candidates += len(
                _matching_indices(program.input_shapes, program.node_shapes[row])
            )
            selection_groups += 1
            continue
        operands = program.operand_shapes[row]
        if operands is None:
            raise ProgramValidationError("operation row is missing operand shapes")
        lhs_shape, rhs_shape = operands
        adjacency_candidates += len(_prior_rows(program, row, lhs_shape))
        adjacency_candidates += len(_prior_rows(program, row, rhs_shape))
        selection_groups += 1 if operation == ProgramOp.SELECT else 2
    output_candidates = sum(
        len(_matching_indices(program.node_shapes, shape)) for shape in program.output_shapes
    )
    level_count = len(set(program.node_levels))
    return {
        "encrypted_incidence_tensors": len(ENCRYPTED_GRAPH_TENSOR_NAMES),
        "encrypted_adjacency_candidate_entries": adjacency_candidates,
        "encrypted_selection_batches": level_count + 1,
        "encrypted_selection_groups": selection_groups + len(program.output_ids),
        "public_opcode_dispatches": node_count,
        "encrypted_input_candidate_entries": input_candidates,
        "encrypted_output_candidate_entries": output_candidates,
        "public_dependency_levels": level_count,
        "augmented_node_dispatches": node_count,
    }


def execute_encrypted_incidence(
    algebra: EncryptedGraphAlgebra[TensorT],
    program: EncryptedIncidenceProgram[TensorT],
    inputs: Mapping[str, TensorT],
) -> dict[str, TensorT]:
    """Dispatch public opcodes without consulting plaintext edges or I/O routes."""

    node_count = len(program.node_shapes)
    input_values = [inputs[input_id] for input_id in program.input_ids]
    input_values.extend(program.encrypted_nonce_inputs)
    values: list[TensorT | None] = [None] * node_count

    for level in sorted(set(program.node_levels)):
        rows = [row for row, row_level in enumerate(program.node_levels) if row_level == level]
        input_rows = [row for row in rows if program.operations[row] == ProgramOp.INPUT]
        if input_rows:
            input_selections = []
            for row in input_rows:
                output_shape = program.node_shapes[row]
                columns = _matching_indices(program.input_shapes, output_shape)
                input_selections.append((
                    [row * len(program.input_shapes) + column for column in columns],
                    [input_values[column] for column in columns],
                    output_shape,
                ))
            for row, selected in zip(
                input_rows,
                algebra.select_batch(program.input_selector, input_selections),
            ):
                values[row] = selected

        operation_rows = [row for row in rows if program.operations[row] != ProgramOp.INPUT]
        selections = []
        row_selection_ranges: dict[int, tuple[int, int]] = {}
        for row in operation_rows:
            operand_shapes = program.operand_shapes[row]
            if operand_shapes is None:
                raise ValueError("operation row is missing its public operand shape signature")
            lhs_shape, rhs_shape = operand_shapes
            lhs_rows = _prior_rows(program, row, lhs_shape)
            rhs_rows = _prior_rows(program, row, rhs_shape)
            lhs_values = [_require_value(values[index]) for index in lhs_rows]
            rhs_values = [_require_value(values[index]) for index in rhs_rows]
            start = len(selections)
            if program.operations[row] == ProgramOp.SELECT:
                selections.append((
                    [row * (2 * node_count) + index for index in lhs_rows]
                    + [row * (2 * node_count) + node_count + index for index in rhs_rows],
                    lhs_values + rhs_values,
                    program.node_shapes[row],
                ))
            else:
                selections.extend((
                    (
                        [row * (2 * node_count) + index for index in lhs_rows],
                        lhs_values,
                        lhs_shape,
                    ),
                    (
                        [row * (2 * node_count) + node_count + index for index in rhs_rows],
                        rhs_values,
                        rhs_shape,
                    ),
                ))
            row_selection_ranges[row] = (start, len(selections))

        selected_operands = algebra.select_batch(program.adjacency, selections) if selections else ()
        for row in operation_rows:
            start, end = row_selection_ranges[row]
            operands = selected_operands[start:end]
            operation = program.operations[row]
            if operation == ProgramOp.SELECT:
                result = operands[0]
            elif operation == ProgramOp.ADD:
                result = algebra.add(operands[0], operands[1])
            elif operation == ProgramOp.MUL:
                result = algebra.mul(operands[0], operands[1])
            elif operation == ProgramOp.GEMM:
                result = algebra.gemm(
                    operands[0],
                    operands[1],
                    recursive=requires_recursive_output(program, row),
                )
            else:
                raise ValueError(f"unsupported public program opcode {operation!r}")
            if result.shape != program.node_shapes[row]:
                raise ValueError("public operation signature produced the wrong shape")
            values[row] = result

    output_selections = []
    for output_index, (output_id, output_shape) in enumerate(
        zip(program.output_ids, program.output_shapes)
    ):
        rows = _matching_indices(program.node_shapes, output_shape)
        output_selections.append((
                [output_index * node_count + row for row in rows],
                [_require_value(values[row]) for row in rows],
                output_shape,
        ))
    selected_outputs = algebra.select_batch(
        program.output_selector,
        output_selections,
        retain_layouts=False,
    )
    return dict(zip(program.output_ids, selected_outputs))


def _require_value(value: TensorT | None) -> TensorT:
    if value is None:
        raise ValueError("public schedule references an unevaluated row")
    return value


def _matching_indices(
    shapes: Sequence[tuple[int, ...]],
    target: tuple[int, ...],
) -> list[int]:
    return [index for index, shape in enumerate(shapes) if shape == target]


def _prior_rows(
    program: IncidenceMetadata,
    row: int,
    shape: tuple[int, ...],
) -> list[int]:
    level = program.node_levels[row]
    return [
        index
        for index in range(row)
        if program.node_levels[index] < level and program.node_shapes[index] == shape
    ]


def requires_recursive_output(program: IncidenceMetadata, row: int) -> bool:
    """Conservatively retain provider layouts only while a row can be consumed.

    Incidence is encrypted, so liveness may depend only on the public schedule
    and shape signatures. A later row can select any earlier row with a matching
    shape; the predicate deliberately does not inspect encrypted edges.
    """

    shape = program.node_shapes[row]
    level = program.node_levels[row]
    for later in range(row + 1, len(program.node_shapes)):
        if program.node_levels[later] <= level:
            continue
        operands = program.operand_shapes[later]
        if operands is not None and shape in operands:
            return True
    return False
