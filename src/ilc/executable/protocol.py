"""Executable-encryption provider protocol."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from .program import EncryptedProgram, PlainProgram
from .encoding import ProgramEncoding
from .session import ProviderSession
from .tensors import EncryptedTensor, PlainTensor


@runtime_checkable
class ExecutableEvaluator(Protocol):
    """Evaluator-only surface: public execution material and no decrypt method."""

    @property
    def provider_id(self) -> str: ...

    @property
    def session(self) -> ProviderSession: ...

    def evaluator_view(self) -> "ExecutableEvaluator": ...

    def execute_program(
        self,
        encrypted_program: EncryptedProgram,
        inputs: Mapping[str, EncryptedTensor],
    ) -> Mapping[str, EncryptedTensor]: ...


@runtime_checkable
class ExecutableEncryptionProvider(Protocol):
    """Required V1 provider surface."""

    @property
    def provider_id(self) -> str:
        ...

    @property
    def session(self) -> ProviderSession:
        ...

    @property
    def absolute_tolerance(self) -> float:
        ...

    @property
    def relative_tolerance(self) -> float:
        ...

    @property
    def benchmark_metadata(self) -> Mapping[str, object]:
        ...

    def validate_program(self, program: PlainProgram) -> None:
        ...

    def interpreter_operation_count(self, encoding: ProgramEncoding) -> Mapping[str, int]:
        ...

    def evaluator_view(self) -> ExecutableEvaluator:
        """Return a view with evaluation material but no decryption authority."""
        ...

    def encrypt_tensor(self, tensor: PlainTensor) -> EncryptedTensor:
        ...

    def encrypt_program(
        self,
        program: PlainProgram,
        *,
        assume_validated: bool = False,
        encoding: ProgramEncoding | None = None,
    ) -> EncryptedProgram:
        ...

    def execute_program(
        self,
        encrypted_program: EncryptedProgram,
        inputs: Mapping[str, EncryptedTensor],
    ) -> Mapping[str, EncryptedTensor]:
        ...

    def add(self, lhs: EncryptedTensor, rhs: EncryptedTensor) -> EncryptedTensor:
        ...

    def mul(self, lhs: EncryptedTensor, rhs: EncryptedTensor) -> EncryptedTensor:
        ...

    def gemm(
        self,
        lhs: EncryptedTensor,
        rhs: EncryptedTensor,
        *,
        recursive: bool = True,
    ) -> EncryptedTensor:
        ...

    def decrypt_tensor(self, tensor: EncryptedTensor) -> PlainTensor:
        ...
