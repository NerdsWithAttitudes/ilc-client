"""Dense nonce-graph encoding for executable encryption."""

from __future__ import annotations

import secrets
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from math import prod
from types import MappingProxyType
from typing import Mapping, Protocol

from .errors import ProgramValidationError
from .program import PlainProgram, ProgramOp, gemm_output_shape
from .tensors import PlainTensor

PROGRAM_ENCODING_VERSION = "program_dense_nonce_graph_encoding_v5"
EXECUTABLE_PROFILE_VERSION = "executable_profile_v1"
PROFILE_SCOPE_FIXED_FAMILY = "fixed-family"
PROFILE_SCOPE_PROGRAM_DERIVED = "program-derived"
ENCRYPTED_GRAPH_TENSOR_NAMES: tuple[str, ...] = (
    "adjacency",
    "input_selector",
    "output_selector",
)
OPCODE_ORDER: tuple[ProgramOp, ...] = (
    ProgramOp.INPUT,
    ProgramOp.ADD,
    ProgramOp.MUL,
    ProgramOp.GEMM,
    ProgramOp.SELECT,
)


class GraphRandom(Protocol):
    def random(self) -> float: ...

    def randrange(self, stop: int) -> int: ...

    def getrandbits(self, bits: int) -> int: ...

    def shuffle(self, values: list[object]) -> None: ...


@dataclass(frozen=True)
class OperationProfile:
    """A public quota for one typed operation at one execution stage."""

    level: int
    operation: ProgramOp
    lhs_shape: tuple[int, ...]
    rhs_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    count: int


@dataclass(frozen=True)
class ExecutableProfile:
    """Canonical public capacity commitment for executable-program compilation."""

    input_slots: tuple[tuple[tuple[int, ...], int], ...]
    operation_slots: tuple[OperationProfile, ...]
    scope: str = PROFILE_SCOPE_FIXED_FAMILY
    profile_id: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "input_slots",
            tuple((tuple(shape), int(count)) for shape, count in self.input_slots),
        )
        object.__setattr__(self, "operation_slots", tuple(self.operation_slots))
        if self.scope not in {
            PROFILE_SCOPE_FIXED_FAMILY,
            PROFILE_SCOPE_PROGRAM_DERIVED,
        }:
            raise ProgramValidationError("execution profile scope is invalid")
        if not self.input_slots:
            raise ProgramValidationError("execution profile requires input-shape slots")
        input_shapes = [shape for shape, _ in self.input_slots]
        if len(set(input_shapes)) != len(input_shapes):
            raise ProgramValidationError("execution profile input shapes must be unique")
        for shape, count in self.input_slots:
            if not shape or any(dim <= 0 for dim in shape) or count <= 0:
                raise ProgramValidationError("execution profile has an invalid input quota")

        operation_keys = []
        for slot in self.operation_slots:
            key = (
                slot.level,
                slot.operation,
                slot.lhs_shape,
                slot.rhs_shape,
                slot.output_shape,
            )
            operation_keys.append(key)
            if slot.level <= 0 or slot.count <= 0 or slot.operation == ProgramOp.INPUT:
                raise ProgramValidationError("execution profile has an invalid operation quota")
            if {slot.lhs_shape, slot.rhs_shape, slot.output_shape} - set(input_shapes):
                raise ProgramValidationError(
                    "execution profile requires nonce-input capacity for every operation shape"
                )
            if slot.operation in {ProgramOp.ADD, ProgramOp.MUL, ProgramOp.SELECT}:
                valid = slot.lhs_shape == slot.rhs_shape == slot.output_shape
            elif slot.operation == ProgramOp.GEMM:
                valid = gemm_output_shape(slot.lhs_shape, slot.rhs_shape) == slot.output_shape
            else:
                valid = False
            if not valid:
                raise ProgramValidationError("execution profile operation shape is invalid")
        if len(set(operation_keys)) != len(operation_keys):
            raise ProgramValidationError("execution profile operation quotas must be unique")
        object.__setattr__(self, "profile_id", _profile_id(self))

    @classmethod
    def for_programs(
        cls,
        programs: tuple[PlainProgram, ...],
        *,
        padding_per_bucket: int = 1,
    ) -> "ExecutableProfile":
        if len(programs) < 2:
            raise ProgramValidationError(
                "a fixed-family profile requires at least two declared family programs; "
                "use derive_for_program only for explicitly non-private benchmark/convenience use"
            )
        return cls._from_programs(
            programs,
            padding_per_bucket=padding_per_bucket,
            scope=PROFILE_SCOPE_FIXED_FAMILY,
        )

    @classmethod
    def derive_for_program(
        cls,
        program: PlainProgram,
        *,
        padding_per_bucket: int = 1,
    ) -> "ExecutableProfile":
        """Derive a profile which intentionally reveals this program's public histogram."""

        return cls._from_programs(
            (program,),
            padding_per_bucket=padding_per_bucket,
            scope=PROFILE_SCOPE_PROGRAM_DERIVED,
        )

    @classmethod
    def _from_programs(
        cls,
        programs: tuple[PlainProgram, ...],
        *,
        padding_per_bucket: int,
        scope: str,
    ) -> "ExecutableProfile":
        if padding_per_bucket <= 0:
            raise ProgramValidationError("profile padding_per_bucket must be positive")
        for program in programs:
            program.revalidate()

        input_maxima: dict[tuple[int, ...], int] = {}
        operation_maxima: dict[
            tuple[int, ProgramOp, tuple[int, ...], tuple[int, ...], tuple[int, ...]], int
        ] = {}
        all_shapes: set[tuple[int, ...]] = set()
        for program in programs:
            levels = _program_levels(program)
            shapes = {node.id: node.output_shape for node in program.nodes}
            all_shapes.update(shapes.values())
            input_counts = Counter(
                node.output_shape for node in program.nodes if node.op == ProgramOp.INPUT
            )
            for shape, count in input_counts.items():
                input_maxima[shape] = max(input_maxima.get(shape, 0), count)
            operation_counts = Counter(
                (
                    levels[node.id],
                    node.op,
                    shapes[node.inputs[0]],
                    shapes[node.inputs[1]],
                    node.output_shape,
                )
                for node in program.nodes
                if node.op != ProgramOp.INPUT
            )
            for key, count in operation_counts.items():
                operation_maxima[key] = max(operation_maxima.get(key, 0), count)

        input_slots = tuple(
            (shape, input_maxima.get(shape, 0) + padding_per_bucket)
            for shape in sorted(all_shapes)
        )
        operation_slots = tuple(
            OperationProfile(*key, count + padding_per_bucket)
            for key, count in sorted(
                operation_maxima.items(),
                key=lambda item: (
                    item[0][0],
                    item[0][1].value,
                    item[0][2],
                    item[0][3],
                    item[0][4],
                ),
            )
        )
        return cls(
            input_slots=input_slots,
            operation_slots=operation_slots,
            scope=scope,
        )

    def canonical_bytes(self) -> bytes:
        """Return the unique wire-independent representation committed by `profile_id`."""

        return json.dumps(
            {
                "input_slots": [
                    {"shape": list(shape), "count": count}
                    for shape, count in self.input_slots
                ],
                "operation_slots": [
                    {
                        "level": slot.level,
                        "operation": slot.operation.value,
                        "lhs_shape": list(slot.lhs_shape),
                        "rhs_shape": list(slot.rhs_shape),
                        "output_shape": list(slot.output_shape),
                        "count": slot.count,
                    }
                    for slot in self.operation_slots
                ],
                "scope": self.scope,
                "version": EXECUTABLE_PROFILE_VERSION,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")


@dataclass(frozen=True)
class ProgramEncoding:
    """Provider-neutral dense nonce graph ready for encryption."""

    version: str
    profile: ExecutableProfile
    program_id: str
    row_ids: tuple[str, ...]
    input_ids: tuple[str, ...]
    output_ids: tuple[str, ...]
    output_shapes: tuple[tuple[int, ...], ...]
    node_shapes: tuple[tuple[int, ...], ...]
    node_levels: tuple[int, ...]
    operations: tuple[ProgramOp, ...]
    operand_shapes: tuple[
        tuple[tuple[int, ...], tuple[int, ...]] | None, ...
    ]
    input_shapes: tuple[tuple[int, ...], ...]
    nonce_inputs: tuple[PlainTensor, ...] = field(repr=False)
    tensors: Mapping[str, PlainTensor] = field(repr=False)
    real_node_count: int = 0
    nonce_node_count: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "row_ids", tuple(self.row_ids))
        object.__setattr__(self, "input_ids", tuple(self.input_ids))
        object.__setattr__(self, "output_ids", tuple(self.output_ids))
        object.__setattr__(self, "output_shapes", tuple(tuple(shape) for shape in self.output_shapes))
        object.__setattr__(self, "node_shapes", tuple(tuple(shape) for shape in self.node_shapes))
        object.__setattr__(self, "node_levels", tuple(int(level) for level in self.node_levels))
        object.__setattr__(self, "operations", tuple(self.operations))
        object.__setattr__(self, "operand_shapes", tuple(self.operand_shapes))
        object.__setattr__(self, "input_shapes", tuple(tuple(shape) for shape in self.input_shapes))
        object.__setattr__(self, "nonce_inputs", tuple(self.nonce_inputs))
        object.__setattr__(self, "tensors", MappingProxyType(dict(self.tensors)))
        validate_program_encoding(self)

    @property
    def profile_id(self) -> str:
        return self.profile.profile_id


@dataclass(frozen=True)
class _AugmentedNode:
    token: str
    op: ProgramOp
    inputs: tuple[str, ...]
    shape: tuple[int, ...]
    real: bool
    level: int
    branch: bool | None = None


def encrypted_graph_tensor_shapes(
    *,
    node_count: int,
    input_count: int,
    output_count: int,
) -> dict[str, tuple[int, ...]]:
    return {
        "adjacency": (node_count, 2 * node_count),
        "input_selector": (node_count, input_count),
        "output_selector": (output_count, node_count),
    }


def compile_nonce_graph(
    program: PlainProgram,
    *,
    rng: GraphRandom | None = None,
    profile: ExecutableProfile | None = None,
) -> ProgramEncoding:
    """Embed a program into a fixed-profile, topologically staged nonce graph."""

    program.revalidate()
    random_source: GraphRandom = rng if rng is not None else secrets.SystemRandom()
    shapes = {node.id: node.output_shape for node in program.nodes}
    levels = _program_levels(program)
    if profile is None:
        raise ProgramValidationError(
            "compile_nonce_graph requires an explicit execution profile; use "
            "ExecutableProfile.derive_for_program only when histogram leakage is accepted"
        )

    input_buckets: dict[tuple[int, ...], list[_AugmentedNode]] = defaultdict(list)
    for node in program.nodes:
        if node.op == ProgramOp.INPUT:
            input_buckets[node.output_shape].append(
                _AugmentedNode(node.id, node.op, (), node.output_shape, True, 0)
            )

    nonce_input_tokens: list[str] = []
    nonce_inputs: list[PlainTensor] = []
    nonce_inputs_by_shape: dict[tuple[int, ...], list[str]] = defaultdict(list)
    input_slot_map = dict(profile.input_slots)
    if set(shapes.values()) - set(input_slot_map):
        raise ProgramValidationError("program contains a shape absent from the execution profile")
    nonce_input_index = 0
    for shape, capacity in profile.input_slots:
        bucket = input_buckets[shape]
        if len(bucket) > capacity:
            raise ProgramValidationError("program exceeds an execution-profile input quota")
        for _ in range(capacity - len(bucket)):
            token = f"__nonce_input_{nonce_input_index}"
            nonce_input_index += 1
            tensor = _random_tensor(shape, random_source)
            nonce_input_tokens.append(token)
            nonce_inputs.append(tensor)
            nonce_inputs_by_shape[shape].append(token)
            bucket.append(_AugmentedNode(token, ProgramOp.INPUT, (), shape, False, 0))

    operation_buckets: dict[
        tuple[int, ProgramOp, tuple[int, ...], tuple[int, ...], tuple[int, ...]],
        list[_AugmentedNode],
    ] = defaultdict(list)
    for node in program.nodes:
        if node.op == ProgramOp.INPUT:
            continue
        key = (
            levels[node.id],
            node.op,
            shapes[node.inputs[0]],
            shapes[node.inputs[1]],
            node.output_shape,
        )
        operation_buckets[key].append(
            _AugmentedNode(
                node.id,
                node.op,
                node.inputs,
                node.output_shape,
                True,
                levels[node.id],
                _select_branch(node),
            )
        )

    profile_keys = {
        (slot.level, slot.operation, slot.lhs_shape, slot.rhs_shape, slot.output_shape)
        for slot in profile.operation_slots
    }
    if set(operation_buckets) - profile_keys:
        raise ProgramValidationError("program contains an operation absent from the execution profile")
    nonce_op_index = 0
    for slot in profile.operation_slots:
        key = (slot.level, slot.operation, slot.lhs_shape, slot.rhs_shape, slot.output_shape)
        bucket = operation_buckets[key]
        if len(bucket) > slot.count:
            raise ProgramValidationError("program exceeds an execution-profile operation quota")
        lhs_candidates = nonce_inputs_by_shape[slot.lhs_shape]
        rhs_candidates = nonce_inputs_by_shape[slot.rhs_shape]
        if not lhs_candidates or not rhs_candidates:
            raise ProgramValidationError("profile requires a nonce input for every operand shape")
        for _ in range(slot.count - len(bucket)):
            bucket.append(
                _AugmentedNode(
                    f"__nonce_op_{nonce_op_index}",
                    slot.operation,
                    (
                        lhs_candidates[random_source.randrange(len(lhs_candidates))],
                        rhs_candidates[random_source.randrange(len(rhs_candidates))],
                    ),
                    slot.output_shape,
                    False,
                    slot.level,
                    bool(random_source.getrandbits(1))
                    if slot.operation == ProgramOp.SELECT
                    else None,
                )
            )
            nonce_op_index += 1

    nodes = _profile_order(input_buckets, operation_buckets, profile, random_source)
    node_rows = {node.token: row for row, node in enumerate(nodes)}
    node_shapes_by_token = {node.token: node.shape for node in nodes}
    if len(node_rows) != len(nodes):
        raise ProgramValidationError("nonce compiler produced duplicate node tokens")
    combined_input_tokens = list(program.input_ids) + nonce_input_tokens
    input_columns = {token: column for column, token in enumerate(combined_input_tokens)}
    node_count = len(nodes)
    input_count = len(combined_input_tokens)
    output_count = len(program.output_ids)
    shapes_by_tensor = encrypted_graph_tensor_shapes(
        node_count=node_count,
        input_count=input_count,
        output_count=output_count,
    )
    adjacency = [0.0] * prod(shapes_by_tensor["adjacency"])
    input_selector = [0.0] * prod(shapes_by_tensor["input_selector"])
    output_selector = [0.0] * prod(shapes_by_tensor["output_selector"])

    for row, node in enumerate(nodes):
        if node.op == ProgramOp.INPUT:
            input_selector[row * input_count + input_columns[node.token]] = 1.0
        else:
            lhs_row = node_rows[node.inputs[0]]
            rhs_row = node_rows[node.inputs[1]]
            if lhs_row >= row or rhs_row >= row:
                raise ProgramValidationError("nonce compiler produced a non-topological edge")
            if node.op == ProgramOp.SELECT:
                if node.branch is None:
                    raise ProgramValidationError("SELECT row is missing its branch choice")
                selected_column = lhs_row if node.branch else node_count + rhs_row
                adjacency[row * (2 * node_count) + selected_column] = 1.0
            else:
                adjacency[row * (2 * node_count) + lhs_row] = 1.0
                adjacency[row * (2 * node_count) + node_count + rhs_row] = 1.0

    for output_row, output_id in enumerate(program.output_ids):
        output_selector[output_row * node_count + node_rows[output_id]] = 1.0

    row_ids = tuple(f"row-{random_source.getrandbits(128):032x}" for _ in nodes)
    tensors = {
        "adjacency": PlainTensor(tuple(adjacency), shapes_by_tensor["adjacency"]),
        "input_selector": PlainTensor(tuple(input_selector), shapes_by_tensor["input_selector"]),
        "output_selector": PlainTensor(tuple(output_selector), shapes_by_tensor["output_selector"]),
    }
    return ProgramEncoding(
        version=PROGRAM_ENCODING_VERSION,
        profile=profile,
        program_id=program.id,
        row_ids=row_ids,
        input_ids=program.input_ids,
        output_ids=program.output_ids,
        output_shapes=tuple(shapes[output_id] for output_id in program.output_ids),
        node_shapes=tuple(node.shape for node in nodes),
        node_levels=tuple(node.level for node in nodes),
        operations=tuple(node.op for node in nodes),
        operand_shapes=tuple(
            None
            if node.op == ProgramOp.INPUT
            else (
                node_shapes_by_token[node.inputs[0]],
                node_shapes_by_token[node.inputs[1]],
            )
            for node in nodes
        ),
        input_shapes=tuple(shapes[input_id] for input_id in program.input_ids)
        + tuple(tensor.shape for tensor in nonce_inputs),
        nonce_inputs=tuple(nonce_inputs),
        tensors=tensors,
        real_node_count=len(program.nodes),
        nonce_node_count=len(nodes) - len(program.nodes),
    )


def validate_program_encoding(encoding: ProgramEncoding) -> None:
    if encoding.version != PROGRAM_ENCODING_VERSION:
        raise ProgramValidationError("program encoding version mismatch")
    if encoding.profile.profile_id != _profile_id(encoding.profile):
        raise ProgramValidationError("program encoding profile commitment mismatch")
    node_count = len(encoding.row_ids)
    if node_count == 0 or len(set(encoding.row_ids)) != node_count:
        raise ProgramValidationError("program encoding requires unique opaque rows")
    if len(encoding.node_shapes) != node_count:
        raise ProgramValidationError("program encoding node shape count mismatch")
    if len(encoding.node_levels) != node_count or any(level < 0 for level in encoding.node_levels):
        raise ProgramValidationError("program encoding node level metadata mismatch")
    if len(encoding.operations) != node_count or len(encoding.operand_shapes) != node_count:
        raise ProgramValidationError("program encoding typed operation metadata mismatch")
    if len(encoding.output_shapes) != len(encoding.output_ids):
        raise ProgramValidationError("program encoding output shape count mismatch")
    if encoding.real_node_count <= 0 or encoding.real_node_count + encoding.nonce_node_count != node_count:
        raise ProgramValidationError("program encoding node counts are inconsistent")
    total_inputs = len(encoding.input_ids) + len(encoding.nonce_inputs)
    if len(encoding.input_shapes) != total_inputs:
        raise ProgramValidationError("program encoding input shape count mismatch")
    for tensor, shape in zip(encoding.nonce_inputs, encoding.input_shapes[len(encoding.input_ids):]):
        if tensor.shape != shape:
            raise ProgramValidationError("nonce input shape mismatch")
    expected = encrypted_graph_tensor_shapes(
        node_count=node_count,
        input_count=total_inputs,
        output_count=len(encoding.output_ids),
    )
    if set(encoding.tensors) != set(expected):
        raise ProgramValidationError("program encoding tensor set mismatch")
    for name, shape in expected.items():
        if encoding.tensors[name].shape != shape:
            raise ProgramValidationError(f"program encoding tensor {name!r} shape mismatch")
    _validate_profile_schedule(encoding)
    _validate_plain_graph_semantics(encoding)


def _validate_profile_schedule(encoding: ProgramEncoding) -> None:
    validate_profile_metadata(
        encoding.profile,
        node_shapes=encoding.node_shapes,
        node_levels=encoding.node_levels,
        operations=encoding.operations,
        operand_shapes=encoding.operand_shapes,
    )


def validate_profile_metadata(
    profile: ExecutableProfile,
    *,
    node_shapes: tuple[tuple[int, ...], ...],
    node_levels: tuple[int, ...],
    operations: tuple[ProgramOp, ...],
    operand_shapes: tuple[
        tuple[tuple[int, ...], tuple[int, ...]] | None, ...
    ],
) -> None:
    """Verify that public row metadata is exactly the schedule committed by a profile."""

    if profile.profile_id != _profile_id(profile):
        raise ProgramValidationError("execution profile commitment mismatch")
    actual_inputs = Counter(
        shape
        for operation, shape in zip(operations, node_shapes)
        if operation == ProgramOp.INPUT
    )
    expected_inputs = Counter(dict(profile.input_slots))
    if actual_inputs != expected_inputs:
        raise ProgramValidationError("compiled input rows do not match the committed profile")

    actual_operations = Counter(
        (
            level,
            operation,
            operands[0],
            operands[1],
            output_shape,
        )
        for level, operation, operands, output_shape in zip(
            node_levels,
            operations,
            operand_shapes,
            node_shapes,
        )
        if operation != ProgramOp.INPUT and operands is not None
    )
    expected_operations = Counter(
        {
            (
                slot.level,
                slot.operation,
                slot.lhs_shape,
                slot.rhs_shape,
                slot.output_shape,
            ): slot.count
            for slot in profile.operation_slots
        }
    )
    if actual_operations != expected_operations:
        raise ProgramValidationError("compiled operation rows do not match the committed profile")


def _profile_id(profile: ExecutableProfile) -> str:
    return f"profile-sha256-{sha256(profile.canonical_bytes()).hexdigest()}"


def _validate_plain_graph_semantics(encoding: ProgramEncoding) -> None:
    node_count = len(encoding.row_ids)
    input_count = len(encoding.input_shapes)
    adjacency = encoding.tensors["adjacency"].values
    input_selector = encoding.tensors["input_selector"].values
    output_selector = encoding.tensors["output_selector"].values
    if any(value not in {0.0, 1.0} for tensor in encoding.tensors.values() for value in tensor.values):
        raise ProgramValidationError("program selectors must be binary")

    for row, output_shape in enumerate(encoding.node_shapes):
        op = encoding.operations[row]
        if not isinstance(op, ProgramOp):
            raise ProgramValidationError("each graph row requires a supported public opcode")
        input_row = input_selector[row * input_count:(row + 1) * input_count]
        adjacency_row = adjacency[row * 2 * node_count:(row + 1) * 2 * node_count]
        lhs = adjacency_row[:node_count]
        rhs = adjacency_row[node_count:]
        if op == ProgramOp.INPUT:
            if encoding.operand_shapes[row] is not None:
                raise ProgramValidationError("input rows must not declare operand shapes")
            if encoding.node_levels[row] != 0:
                raise ProgramValidationError("input rows must have public dependency level zero")
            if sum(input_row) != 1.0 or sum(adjacency_row) != 0.0:
                raise ProgramValidationError("input rows require one input and no graph edges")
            input_column = input_row.index(1.0)
            if encoding.input_shapes[input_column] != output_shape:
                raise ProgramValidationError("input selector shape mismatch")
            continue
        if sum(input_row) != 0.0:
            raise ProgramValidationError("operation rows must not select an external input")
        if op == ProgramOp.SELECT:
            if sum(lhs) + sum(rhs) != 1.0:
                raise ProgramValidationError("SELECT rows require one active encrypted edge")
            lhs_row = lhs.index(1.0) if sum(lhs) else None
            rhs_row = rhs.index(1.0) if sum(rhs) else None
        else:
            if sum(lhs) != 1.0 or sum(rhs) != 1.0:
                raise ProgramValidationError("binary operation rows require exactly two graph edges")
            lhs_row = lhs.index(1.0)
            rhs_row = rhs.index(1.0)
        selected_rows = tuple(index for index in (lhs_row, rhs_row) if index is not None)
        if any(index >= row for index in selected_rows):
            raise ProgramValidationError("graph edges must be topologically ordered")
        if any(
            encoding.node_levels[index] >= encoding.node_levels[row]
            for index in selected_rows
        ):
            raise ProgramValidationError("graph dependency does not precede its public stage")
        declared_operands = encoding.operand_shapes[row]
        if declared_operands is None:
            raise ProgramValidationError("operation row is missing its operand shape signature")
        lhs_shape, rhs_shape = declared_operands
        if lhs_row is not None and encoding.node_shapes[lhs_row] != lhs_shape:
            raise ProgramValidationError("left graph edge shape is inconsistent")
        if rhs_row is not None and encoding.node_shapes[rhs_row] != rhs_shape:
            raise ProgramValidationError("right graph edge shape is inconsistent")
        if op in {ProgramOp.ADD, ProgramOp.MUL, ProgramOp.SELECT}:
            valid = lhs_shape == rhs_shape == output_shape
        else:
            valid = gemm_output_shape(lhs_shape, rhs_shape) == output_shape
        if not valid:
            raise ProgramValidationError("graph edge shapes do not match the selected opcode")

    for output_row, output_shape in enumerate(encoding.output_shapes):
        selector = output_selector[output_row * node_count:(output_row + 1) * node_count]
        if sum(selector) != 1.0:
            raise ProgramValidationError("each output requires exactly one selected graph row")
        if encoding.node_shapes[selector.index(1.0)] != output_shape:
            raise ProgramValidationError("output selector shape mismatch")


def _program_levels(program: PlainProgram) -> dict[str, int]:
    levels: dict[str, int] = {}
    for node in program.nodes:
        levels[node.id] = (
            0 if node.op == ProgramOp.INPUT else 1 + max(levels[source] for source in node.inputs)
        )
    return levels


def _profile_order(
    input_buckets: Mapping[tuple[int, ...], list[_AugmentedNode]],
    operation_buckets: Mapping[
        tuple[int, ProgramOp, tuple[int, ...], tuple[int, ...], tuple[int, ...]],
        list[_AugmentedNode],
    ],
    profile: ExecutableProfile,
    rng: GraphRandom,
) -> list[_AugmentedNode]:
    ordered: list[_AugmentedNode] = []
    input_keys = [shape for shape, count in profile.input_slots for _ in range(count)]
    rng.shuffle(input_keys)
    for bucket in input_buckets.values():
        rng.shuffle(bucket)
    for shape in input_keys:
        ordered.append(input_buckets[shape].pop())

    slots_by_level: dict[
        int,
        list[tuple[int, ProgramOp, tuple[int, ...], tuple[int, ...], tuple[int, ...]]],
    ] = defaultdict(list)
    for slot in profile.operation_slots:
        key = (slot.level, slot.operation, slot.lhs_shape, slot.rhs_shape, slot.output_shape)
        slots_by_level[slot.level].extend([key] * slot.count)
    for bucket in operation_buckets.values():
        rng.shuffle(bucket)
    for level in sorted(slots_by_level):
        keys = slots_by_level[level]
        rng.shuffle(keys)
        for key in keys:
            ordered.append(operation_buckets[key].pop())
    return ordered


def _random_tensor(shape: tuple[int, ...], rng: GraphRandom) -> PlainTensor:
    return PlainTensor(
        tuple((rng.random() - 0.5) * 0.5 for _ in range(prod(shape))),
        shape,
    )


def _select_branch(node: object) -> bool | None:
    if getattr(node, "op", None) != ProgramOp.SELECT:
        return None
    branch = getattr(node, "attrs").get("branch")
    if not isinstance(branch, bool):
        raise ProgramValidationError("SELECT node requires a boolean branch attribute")
    return branch
