"""Graph-blind executable-encryption runtime."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .errors import ProgramValidationError
from .program import EncryptedProgram
from .protocol import ExecutableEvaluator
from .tensors import EncryptedTensor


@dataclass(frozen=True)
class ExecutionArtifact:
    """Immutable encrypted output bundle."""

    program_id: str
    provider_id: str
    session_id: str
    representation_type: str
    outputs: MappingProxyType[str, EncryptedTensor]

    @classmethod
    def create(
        cls,
        *,
        program_id: str,
        provider_id: str,
        session_id: str,
        representation_type: str,
        outputs: Mapping[str, EncryptedTensor],
    ) -> "ExecutionArtifact":
        return cls(
            program_id=program_id,
            provider_id=provider_id,
            session_id=session_id,
            representation_type=representation_type,
            outputs=MappingProxyType(dict(outputs)),
        )


class ExecutableGraphRuntime:
    """Validate public metadata and dispatch encrypted execution to the provider."""

    def execute(
        self,
        provider: ExecutableEvaluator,
        encrypted_program: EncryptedProgram,
        inputs: Mapping[str, EncryptedTensor],
    ) -> ExecutionArtifact:
        evaluator = provider.evaluator_view()
        self._validate_encrypted_program(evaluator, encrypted_program)
        self._validate_inputs(evaluator, encrypted_program, inputs)
        outputs = evaluator.execute_program(encrypted_program, inputs)
        self._validate_outputs(evaluator, encrypted_program, outputs)

        return ExecutionArtifact.create(
            program_id=encrypted_program.program_id,
            provider_id=evaluator.provider_id,
            session_id=evaluator.session.session_id,
            representation_type=encrypted_program.representation_type,
            outputs=outputs,
        )

    @staticmethod
    def _validate_encrypted_program(
        provider: ExecutableEvaluator,
        encrypted_program: EncryptedProgram,
    ) -> None:
        if encrypted_program.provider_id != provider.provider_id:
            raise ProgramValidationError("encrypted program provider mismatch")
        if encrypted_program.session_id != provider.session.session_id:
            raise ProgramValidationError("encrypted program session mismatch")
        if not encrypted_program.program_id:
            raise ProgramValidationError("encrypted program id is empty")
        if not encrypted_program.representation_type:
            raise ProgramValidationError("encrypted program representation_type is empty")
        if len(encrypted_program.input_shapes) < len(encrypted_program.input_ids):
            raise ProgramValidationError("encrypted program input metadata mismatch")
        if len(encrypted_program.output_ids) != len(encrypted_program.output_shapes):
            raise ProgramValidationError("encrypted program output metadata mismatch")
        if len(set(encrypted_program.input_ids)) != len(encrypted_program.input_ids):
            raise ProgramValidationError("encrypted program input ids are not unique")
        if len(set(encrypted_program.output_ids)) != len(encrypted_program.output_ids):
            raise ProgramValidationError("encrypted program output ids are not unique")

    @staticmethod
    def _validate_inputs(
        provider: ExecutableEvaluator,
        encrypted_program: EncryptedProgram,
        inputs: Mapping[str, EncryptedTensor],
    ) -> None:
        expected = set(encrypted_program.input_ids)
        if set(inputs) != expected:
            raise ProgramValidationError(f"input ids mismatch: expected {expected!r}, got {set(inputs)!r}")
        shapes = dict(
            zip(
                encrypted_program.input_ids,
                encrypted_program.input_shapes[: len(encrypted_program.input_ids)],
            )
        )
        for input_id, tensor in inputs.items():
            if tensor.provider_id != provider.provider_id:
                raise ProgramValidationError(f"input {input_id!r} provider mismatch")
            if tensor.session_id != provider.session.session_id:
                raise ProgramValidationError(f"input {input_id!r} session mismatch")
            if tensor.shape != shapes[input_id]:
                raise ProgramValidationError(f"input {input_id!r} shape mismatch")

    @staticmethod
    def _validate_outputs(
        provider: ExecutableEvaluator,
        encrypted_program: EncryptedProgram,
        outputs: Mapping[str, EncryptedTensor],
    ) -> None:
        expected = set(encrypted_program.output_ids)
        if set(outputs) != expected:
            raise ProgramValidationError(f"output ids mismatch: expected {expected!r}, got {set(outputs)!r}")
        shapes = dict(zip(encrypted_program.output_ids, encrypted_program.output_shapes))
        for output_id, tensor in outputs.items():
            if tensor.provider_id != provider.provider_id:
                raise ProgramValidationError(f"output {output_id!r} provider mismatch")
            if tensor.session_id != provider.session.session_id:
                raise ProgramValidationError(f"output {output_id!r} session mismatch")
            if tensor.shape != shapes[output_id]:
                raise ProgramValidationError(f"output {output_id!r} shape mismatch")
