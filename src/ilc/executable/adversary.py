"""Declared leakage for the executable-incidence privacy game."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from .encoding import ExecutableProfile, PROFILE_SCOPE_FIXED_FAMILY
from .program import ProgramOp


class PublicProgramProfile(Protocol):
    program_id: str
    profile: ExecutableProfile
    profile_id: str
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


@dataclass(frozen=True)
class ExecutableLeakage:
    """Information intentionally visible to an evaluator."""

    program_id: str
    profile_id: str
    profile_scope: str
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


@dataclass(frozen=True)
class IncidenceChallengeContract:
    """Public interface frozen before either challenge program is compiled."""

    program_id: str
    profile_id: str
    profile_scope: str
    input_ids: tuple[str, ...]
    output_ids: tuple[str, ...]
    input_shapes: tuple[tuple[int, ...], ...]
    output_shapes: tuple[tuple[int, ...], ...]


class EvaluatorEvent(str, Enum):
    """Events which may occur in an executable-privacy experiment."""

    ARTIFACT_OBSERVATION = "artifact-observation"
    LOCAL_EVALUATION = "local-evaluation"
    CIPHERTEXT_TAMPERING = "ciphertext-tampering"
    OPCODE_TAMPERING = "opcode-tampering"
    CIPHERTEXT_OUTPUT = "ciphertext-output"
    SERVER_REQUEST = "server-request"
    DECRYPTION = "decryption"
    VALIDITY_FEEDBACK = "validity-feedback"
    PLAINTEXT_OUTPUT = "plaintext-output"
    OWNER_RESPONSE = "owner-response"


@dataclass(frozen=True)
class ActiveEvaluatorCapabilities:
    """Operations granted to the adversary controlling the evaluator device."""

    inspect_artifact: bool = True
    run_local_evaluator: bool = True
    copy_replace_reorder_ciphertexts: bool = True
    apply_supported_operations: bool = True
    alter_public_opcodes: bool = True


@dataclass(frozen=True)
class FeedbackBoundary:
    """Signals excluded from the active-evaluator confidentiality game."""

    server_requests: bool = False
    decryptions: bool = False
    validity_feedback: bool = False
    plaintext_outputs: bool = False
    owner_responses: bool = False

    def allows(self, event: EvaluatorEvent) -> bool:
        return {
            EvaluatorEvent.SERVER_REQUEST: self.server_requests,
            EvaluatorEvent.DECRYPTION: self.decryptions,
            EvaluatorEvent.VALIDITY_FEEDBACK: self.validity_feedback,
            EvaluatorEvent.PLAINTEXT_OUTPUT: self.plaintext_outputs,
            EvaluatorEvent.OWNER_RESPONSE: self.owner_responses,
        }.get(event, True)


@dataclass(frozen=True)
class ConditionalReduction:
    """Explicit prerequisites for the incidence-privacy reduction."""

    provider_assumption: str = "multi-message IND-CPA with public evaluation keys"
    profile_condition: str = "fixed-family profile independent of the challenge bit"
    transcript_condition: str = "data-independent evaluator schedule"
    feedback_condition: str = "no decrypt, validity, plaintext, owner, or server feedback"
    bound: str = "Adv_incidence <= N*Adv_provider_IND-CPA + Adv_profile + Adv_trace"


@dataclass(frozen=True)
class ExecutableAdversaryModel:
    """Canonical active-device confidentiality model for executable encryption."""

    visible_state: tuple[str, ...] = (
        "encrypted program and inputs",
        "public opcode/type/stage profile",
        "tensor shapes and external port identifiers",
        "local ciphertext transcript",
    )
    hidden_state: tuple[str, ...] = (
        "plaintext values",
        "adjacency and branch incidence",
        "input/output incidence",
        "real/nonce row classification",
    )
    capabilities: ActiveEvaluatorCapabilities = ActiveEvaluatorCapabilities()
    feedback: FeedbackBoundary = FeedbackBoundary()
    reduction: ConditionalReduction = ConditionalReduction()
    exclusions: tuple[str, ...] = (
        "execution integrity",
        "availability",
        "cache/timing/power/fault side channels",
        "runtime-data predicates",
        "security when a decrypt capability is present on the evaluator",
    )

    def validate(self) -> None:
        forbidden = (
            EvaluatorEvent.SERVER_REQUEST,
            EvaluatorEvent.DECRYPTION,
            EvaluatorEvent.VALIDITY_FEEDBACK,
            EvaluatorEvent.PLAINTEXT_OUTPUT,
            EvaluatorEvent.OWNER_RESPONSE,
        )
        if any(self.feedback.allows(event) for event in forbidden):
            raise ValueError("incidence privacy requires a no-feedback evaluator boundary")


ACTIVE_EVALUATOR_MODEL = ExecutableAdversaryModel()


def validate_evaluator_transcript(
    events: tuple[EvaluatorEvent, ...],
    *,
    model: ExecutableAdversaryModel = ACTIVE_EVALUATOR_MODEL,
) -> tuple[EvaluatorEvent, ...]:
    """Reject observations outside the declared evaluator feedback boundary."""

    model.validate()
    forbidden = tuple(event for event in events if not model.feedback.allows(event))
    if forbidden:
        names = ", ".join(event.value for event in forbidden)
        raise ValueError(f"evaluator transcript crosses the feedback boundary: {names}")
    return events


def declared_leakage(program: PublicProgramProfile) -> ExecutableLeakage:
    """Project a compiled or encrypted program onto its declared public view."""

    return ExecutableLeakage(
        program_id=program.program_id,
        profile_id=program.profile_id,
        profile_scope=program.profile.scope,
        row_ids=tuple(program.row_ids),
        input_ids=tuple(program.input_ids),
        output_ids=tuple(program.output_ids),
        input_shapes=tuple(program.input_shapes),
        output_shapes=tuple(program.output_shapes),
        node_shapes=tuple(program.node_shapes),
        node_levels=tuple(program.node_levels),
        operations=tuple(program.operations),
        operand_shapes=tuple(program.operand_shapes),
    )


def incidence_challenge_contract(
    program: PublicProgramProfile,
) -> IncidenceChallengeContract:
    """Return the challenge interface fixed independently of realized schedules."""

    return IncidenceChallengeContract(
        program_id=program.program_id,
        profile_id=program.profile_id,
        profile_scope=program.profile.scope,
        input_ids=tuple(program.input_ids),
        output_ids=tuple(program.output_ids),
        input_shapes=tuple(program.input_shapes),
        output_shapes=tuple(program.output_shapes),
    )


def validate_incidence_challenge(
    left: PublicProgramProfile,
    right: PublicProgramProfile,
    *,
    model: ExecutableAdversaryModel = ACTIVE_EVALUATOR_MODEL,
) -> IncidenceChallengeContract:
    """Validate the frozen public-interface precondition of the challenge game.

    Realized schedules belong to the transcript leakage and need only be
    distributionally equivalent under a fixed-family profile; they are not
    required to be identical for the two challenge programs.
    """

    model.validate()
    left_contract = incidence_challenge_contract(left)
    right_contract = incidence_challenge_contract(right)
    if left_contract != right_contract:
        raise ValueError("incidence challenge programs do not have the same frozen contract")
    if left_contract.profile_scope != PROFILE_SCOPE_FIXED_FAMILY:
        raise ValueError("incidence challenge requires a fixed-family execution profile")
    return left_contract
