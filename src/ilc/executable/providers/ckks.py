"""Optional CKKS executable-encryption provider backed by OpenFHE Python."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite, prod
from numbers import Real
from typing import Any
from uuid import uuid4

from ..encoding import (
    ExecutableProfile,
    ProgramEncoding,
    compile_nonce_graph,
    validate_program_encoding,
)
from ..encrypted_interpreter import (
    direct_traversal_counts,
    execute_encrypted_incidence,
    requires_recursive_output,
    validate_encrypted_incidence_metadata,
)
from ..errors import (
    DepthBudgetError,
    MissingDependencyError,
    ProviderConfigurationError,
    ShapeMismatchError,
)
from ..program import PlainProgram, ProgramOp, gemm_output_shape
from ..session import compute_fingerprint
from ..tensors import PlainTensor
from ._helpers import validate_pair, validate_tensor


@dataclass(frozen=True)
class CKKSConfig:
    """Public CKKS configuration for canonical blocked SIMD tensor packing."""

    multiplicative_depth: int = 5
    scaling_mod_size: int = 50
    first_mod_size: int = 60
    relative_tolerance: float = 1e-3
    absolute_tolerance: float = 1e-6
    batch_size: int = 2048
    packing: str = "simd"
    ring_dimension: int | None = None
    scaling_technique: str = "openfhe-auto"
    security_level: str = "HEStd_128_classic"

    def __post_init__(self) -> None:
        for name in ("multiplicative_depth", "scaling_mod_size", "first_mod_size", "batch_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("relative_tolerance", "absolute_tolerance"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative real")
            object.__setattr__(self, name, float(value))
        if self.batch_size & (self.batch_size - 1):
            raise ValueError("batch_size must be a power of two")
        if self.packing != "simd":
            raise ValueError("only SIMD CKKS packing is supported")
        if not isinstance(self.scaling_technique, str) or not self.scaling_technique:
            raise ValueError("scaling_technique must be a non-empty string")
        if self.security_level not in {
            "HEStd_128_classic",
            "HEStd_128_quantum",
            "HEStd_192_classic",
            "HEStd_192_quantum",
            "HEStd_256_classic",
            "HEStd_256_quantum",
        }:
            raise ValueError("security_level must name a supported OpenFHE HE standard")
        if self.ring_dimension is not None and (
            not isinstance(self.ring_dimension, int)
            or isinstance(self.ring_dimension, bool)
            or self.ring_dimension <= 0
        ):
            raise ValueError("ring_dimension must be a positive integer when set")


@dataclass(frozen=True)
class CKKSSession:
    """Public CKKS session metadata plus provider-owned OpenFHE public material."""

    provider_id: str
    session_id: str
    config_fingerprint: str
    config: CKKSConfig
    _context: Any = field(repr=False)
    _public_key: Any = field(repr=False)


@dataclass(frozen=True)
class CKKSEncryptedTensor:
    session_id: str
    shape: tuple[int, ...]
    depth_used: int
    _ciphertext: Any = field(repr=False)
    _gemm_lhs_rows: tuple[Any, ...] = field(default=(), repr=False)
    _gemm_rhs_batches: tuple[Any, ...] = field(default=(), repr=False)
    provider_id: str = field(default="ckks", init=False)

    def __post_init__(self) -> None:
        shape = tuple(int(dim) for dim in self.shape)
        if not shape or any(dim <= 0 for dim in shape):
            raise ValueError("shape must contain positive dimensions")
        object.__setattr__(self, "shape", shape)


@dataclass(frozen=True)
class CKKSEncryptedControlTensor:
    """Encrypted incidence control; never admitted as a data/GEMM operand."""

    session_id: str
    shape: tuple[int, ...]
    depth_used: int
    _ciphertext: Any = field(repr=False)
    provider_id: str = field(default="ckks", init=False)


@dataclass(frozen=True)
class CKKSEncryptedProgram:
    """CKKS-native encrypted incidence plus public opcode/type profile."""

    session_id: str
    program_id: str
    profile: ExecutableProfile
    row_ids: tuple[str, ...]
    input_ids: tuple[str, ...]
    output_ids: tuple[str, ...]
    input_shapes: tuple[tuple[int, ...], ...]
    output_shapes: tuple[tuple[int, ...], ...]
    node_shapes: tuple[tuple[int, ...], ...]
    node_levels: tuple[int, ...]
    operations: tuple[ProgramOp, ...]
    operand_shapes: tuple[tuple[tuple[int, ...], tuple[int, ...]] | None, ...]
    adjacency: CKKSEncryptedControlTensor = field(repr=False)
    input_selector: CKKSEncryptedControlTensor = field(repr=False)
    output_selector: CKKSEncryptedControlTensor = field(repr=False)
    encrypted_nonce_inputs: tuple[CKKSEncryptedTensor, ...] = field(repr=False)
    provider_id: str = field(default="ckks", init=False)
    representation_type: str = field(default="ckks_encrypted_incidence_graph_v5", init=False)

    @property
    def profile_id(self) -> str:
        return self.profile.profile_id


@dataclass(frozen=True)
class CKKSEvaluator:
    """CKKS execution view containing no secret-key reference or decrypt API."""

    _engine: "CKKSProvider" = field(repr=False)

    @property
    def provider_id(self) -> str:
        return self._engine.provider_id

    @property
    def session(self) -> CKKSSession:
        return self._engine.session

    def evaluator_view(self) -> "CKKSEvaluator":
        return self

    def execute_program(
        self,
        encrypted_program: CKKSEncryptedProgram,
        inputs: Mapping[str, CKKSEncryptedTensor],
    ) -> Mapping[str, CKKSEncryptedTensor]:
        return self._engine._execute_program(encrypted_program, inputs)


class CKKSProvider:
    """OpenFHE-backed provider using CKKS-native packed graph execution."""

    def __init__(self, config: CKKSConfig | None = None) -> None:
        self._openfhe = _require_openfhe()
        self._config = config or CKKSConfig()
        context = self._make_context(self._config)
        key_pair = context.KeyGen()
        public_key = _public_attr(key_pair, ("publicKey", "public_key", "GetPublicKey"))
        secret_key = _public_attr(key_pair, ("secretKey", "secret_key", "GetSecretKey"))
        context.EvalMultKeyGen(secret_key)
        context.EvalSumKeyGen(secret_key)
        rotations = []
        shift = 1
        while shift < self._config.batch_size:
            rotations.extend((-shift, shift))
            shift *= 2
        context.EvalRotateKeyGen(secret_key, rotations)
        self._session = CKKSSession(
            provider_id="ckks",
            session_id=uuid4().hex,
            config_fingerprint=compute_fingerprint("ckks", _fingerprint_payload(self._config)),
            config=self._config,
            _context=context,
            _public_key=public_key,
        )
        self._secret_key = secret_key
        self._mask_cache: dict[int, Any] = {}
        self._prefix_mask_cache: dict[int, Any] = {}

    @property
    def provider_id(self) -> str:
        return "ckks"

    @property
    def session(self) -> CKKSSession:
        return self._session

    @property
    def absolute_tolerance(self) -> float:
        return self._config.absolute_tolerance

    @property
    def relative_tolerance(self) -> float:
        return self._config.relative_tolerance

    @property
    def benchmark_metadata(self) -> Mapping[str, object]:
        return {
            "provider": "ckks",
            "library": "OpenFHE Python 1.5.x",
            "multiplicative_depth": self._config.multiplicative_depth,
            "scaling_mod_size": self._config.scaling_mod_size,
            "first_mod_size": self._config.first_mod_size,
            "scaling_technique": self._config.scaling_technique,
            "security_level": self._config.security_level,
            "actual_ring_dimension": (
                int(self._session._context.GetRingDimension())
                if hasattr(self._session._context, "GetRingDimension")
                else None
            ),
            "packing": self._config.packing,
            "batch_size": self._config.batch_size,
            "encryption_boundary": "in-process OpenFHE",
            "execution_strategy": "encrypted-incidence-nonce-graph",
            "gemm_strategy": "recursive-blocked-simd-row-product",
            "gemm_layout_policy": "public-schedule-liveness-pruned",
            "gemm_layout_conversion_counted": True,
            "operation_count_scope": (
                "encrypted-incidence traversal and selected blocked-GEMM kernel counts; "
                "not complete native OpenFHE additions, rotations, or key-switch totals"
            ),
            "declared_program_leakage": (
                "fixed profile commitment, augmented node count, public opcode/type/stage "
                "schedule, tensor shapes, input/output identifiers; branch incidence encrypted"
            ),
            "evaluator_key_custody": "evaluation view excludes secret key and decrypt API",
        }

    def validate_program(self, program: PlainProgram) -> None:
        program.revalidate()

    def interpreter_operation_count(self, encoding: ProgramEncoding) -> Mapping[str, int]:
        counts = direct_traversal_counts(encoding)
        data_shapes = encoding.input_shapes
        gemm_counts = _gemm_kernel_counts(encoding)
        return {
            **counts,
            **gemm_counts,
            "prepared_program_ciphertexts": 3 + len(encoding.nonce_inputs),
            "prepared_payload_ciphertexts": len(data_shapes),
            "prepared_gemm_layout_ciphertexts": sum(
                _layout_ciphertext_count(shape) for shape in data_shapes
            ),
            "terminal_payload_ciphertexts": len(encoding.output_shapes),
            "terminal_gemm_layout_ciphertexts": 0,
        }

    def evaluator_view(self) -> CKKSEvaluator:
        engine = object.__new__(CKKSProvider)
        engine._openfhe = self._openfhe
        engine._config = self._config
        engine._session = self._session
        engine._mask_cache = self._mask_cache
        engine._prefix_mask_cache = self._prefix_mask_cache
        return CKKSEvaluator(engine)

    def encrypt_tensor(self, tensor: PlainTensor) -> CKKSEncryptedTensor:
        self._require_capacity(prod(tensor.shape), "encrypt_tensor")
        matrix = len(tensor.shape) in (2, 3)
        return CKKSEncryptedTensor(
            session_id=self._session.session_id,
            shape=tensor.shape,
            depth_used=0,
            _ciphertext=self._encrypt_vector(tensor.values),
            _gemm_lhs_rows=(
                self._encrypt_gemm_lhs_rows(tensor.values, tensor.shape)
                if matrix
                else ()
            ),
            _gemm_rhs_batches=(
                self._encrypt_gemm_rhs_batches(tensor.values, tensor.shape)
                if matrix
                else ()
            ),
        )

    def encrypt_program(
        self,
        program: PlainProgram,
        *,
        assume_validated: bool = False,
        encoding: ProgramEncoding | None = None,
    ) -> CKKSEncryptedProgram:
        if not assume_validated:
            self.validate_program(program)
        if encoding is None:
            raise ProviderConfigurationError(
                "encrypted-program execution requires an explicitly compiled execution profile"
            )
        validate_program_encoding(encoding)
        if encoding.program_id != program.id:
            raise ProviderConfigurationError("compiled program id mismatch")
        required_depth = _required_encoding_depth(encoding)
        if required_depth > self._config.multiplicative_depth:
            raise DepthBudgetError(
                "execution profile exceeds CKKS multiplicative-depth budget",
                operation="encrypt_program",
                required_depth=required_depth,
                configured_depth=self._config.multiplicative_depth,
            )
        return CKKSEncryptedProgram(
            session_id=self._session.session_id,
            program_id=program.id,
            profile=encoding.profile,
            row_ids=encoding.row_ids,
            input_ids=encoding.input_ids,
            output_ids=encoding.output_ids,
            output_shapes=encoding.output_shapes,
            node_shapes=encoding.node_shapes,
            node_levels=encoding.node_levels,
            operations=encoding.operations,
            operand_shapes=encoding.operand_shapes,
            input_shapes=encoding.input_shapes,
            adjacency=self._encrypt_control_tensor(encoding.tensors["adjacency"]),
            input_selector=self._encrypt_control_tensor(encoding.tensors["input_selector"]),
            output_selector=self._encrypt_control_tensor(encoding.tensors["output_selector"]),
            encrypted_nonce_inputs=tuple(self.encrypt_tensor(tensor) for tensor in encoding.nonce_inputs),
        )

    def execute_program(
        self,
        encrypted_program: CKKSEncryptedProgram,
        inputs: Mapping[str, CKKSEncryptedTensor],
    ) -> Mapping[str, CKKSEncryptedTensor]:
        return self.evaluator_view().execute_program(encrypted_program, inputs)

    def _execute_program(
        self,
        encrypted_program: CKKSEncryptedProgram,
        inputs: Mapping[str, CKKSEncryptedTensor],
    ) -> Mapping[str, CKKSEncryptedTensor]:
        """Execute encrypted graph controls through local CKKS operations."""

        self._validate_encrypted_program_artifact(encrypted_program)
        input_values = self._validate_execution_inputs(encrypted_program, inputs)
        return execute_encrypted_incidence(self, encrypted_program, input_values)

    def decrypt_tensor(self, tensor: CKKSEncryptedTensor) -> PlainTensor:
        tensor = self._validate_tensor(tensor, "decrypt_tensor")
        return PlainTensor(
            values=self._decrypt_vector(tensor._ciphertext, prod(tensor.shape)),
            shape=tensor.shape,
        )

    def add(self, lhs: CKKSEncryptedTensor, rhs: CKKSEncryptedTensor) -> CKKSEncryptedTensor:
        lhs, rhs = self._validate_pair(lhs, rhs, "add", same_shape=True)
        self._require_layout_shape(lhs, "add lhs")
        self._require_layout_shape(rhs, "add rhs")
        return CKKSEncryptedTensor(
            session_id=self._session.session_id,
            shape=lhs.shape,
            depth_used=max(lhs.depth_used, rhs.depth_used),
            _ciphertext=self._call(
                "add",
                lambda: self._session._context.EvalAdd(lhs._ciphertext, rhs._ciphertext),
            ),
            _gemm_lhs_rows=self._binary_layouts("add", lhs._gemm_lhs_rows, rhs._gemm_lhs_rows),
            _gemm_rhs_batches=self._binary_layouts(
                "add", lhs._gemm_rhs_batches, rhs._gemm_rhs_batches
            ),
        )

    def mul(self, lhs: CKKSEncryptedTensor, rhs: CKKSEncryptedTensor) -> CKKSEncryptedTensor:
        lhs, rhs = self._validate_pair(lhs, rhs, "mul", same_shape=True)
        self._require_layout_shape(lhs, "mul lhs")
        self._require_layout_shape(rhs, "mul rhs")
        depth = self._next_depth("mul", lhs, rhs)
        return CKKSEncryptedTensor(
            session_id=self._session.session_id,
            shape=lhs.shape,
            depth_used=depth,
            _ciphertext=self._call(
                "mul",
                lambda: self._session._context.EvalMult(lhs._ciphertext, rhs._ciphertext),
            ),
            _gemm_lhs_rows=self._binary_layouts("mul", lhs._gemm_lhs_rows, rhs._gemm_lhs_rows),
            _gemm_rhs_batches=self._binary_layouts(
                "mul", lhs._gemm_rhs_batches, rhs._gemm_rhs_batches
            ),
        )

    def gemm(
        self,
        lhs: CKKSEncryptedTensor,
        rhs: CKKSEncryptedTensor,
        *,
        recursive: bool = True,
    ) -> CKKSEncryptedTensor:
        lhs, rhs = self._validate_pair(lhs, rhs, "gemm", same_shape=False)
        output_shape = gemm_output_shape(lhs.shape, rhs.shape)
        if output_shape is None:
            raise ShapeMismatchError(
                f"gemm requires compatible rank-2/rank-3 tensors, got {lhs.shape} @ {rhs.shape}"
            )
        lhs_batch, rows, shared = (1, lhs.shape[0], lhs.shape[1]) if len(lhs.shape) == 2 else lhs.shape
        rhs_batch, _, cols = (1, rhs.shape[0], rhs.shape[1]) if len(rhs.shape) == 2 else rhs.shape
        batch = max(lhs_batch, rhs_batch)
        self._require_matrix_layouts(lhs, "gemm lhs")
        self._require_matrix_layouts(rhs, "gemm rhs")
        return self._gemm_blocked(
            lhs,
            rhs,
            output_shape,
            lhs_batch,
            rhs_batch,
            batch,
            rows,
            shared,
            cols,
            recursive=recursive,
        )

    def select_batch(
        self,
        selector: CKKSEncryptedTensor | CKKSEncryptedControlTensor,
        selections: Sequence[
            tuple[Sequence[int], Sequence[CKKSEncryptedTensor], tuple[int, ...]]
        ],
        *,
        retain_layouts: bool = True,
    ) -> tuple[CKKSEncryptedTensor, ...]:
        selector = self._validate_selector(selector, "encrypted incidence selector")
        return tuple(
            self._select(
                selector,
                slots,
                candidates,
                shape,
                retain_layouts=retain_layouts,
            )
            for slots, candidates, shape in selections
        )

    def _make_context(self, config: CKKSConfig) -> Any:
        try:
            params = self._openfhe.CCParamsCKKSRNS()
            params.SetMultiplicativeDepth(config.multiplicative_depth)
            params.SetSecurityLevel(_security_level(self._openfhe, config.security_level))
            params.SetScalingModSize(config.scaling_mod_size)
            if config.scaling_technique != "openfhe-auto":
                if not hasattr(params, "SetScalingTechnique"):
                    raise ProviderConfigurationError("OpenFHE binding does not expose SetScalingTechnique")
                params.SetScalingTechnique(_scaling_technique(self._openfhe, config.scaling_technique))
            if hasattr(params, "SetFirstModSize"):
                params.SetFirstModSize(config.first_mod_size)
            if hasattr(params, "SetBatchSize"):
                params.SetBatchSize(config.batch_size)
            if config.ring_dimension is not None:
                if hasattr(params, "SetRingDim"):
                    params.SetRingDim(config.ring_dimension)
                else:
                    raise ProviderConfigurationError("OpenFHE binding does not expose SetRingDim")
            context = self._openfhe.GenCryptoContext(params)
            context.Enable(_feature(self._openfhe, "PKE"))
            context.Enable(_feature(self._openfhe, "KEYSWITCH"))
            context.Enable(_feature(self._openfhe, "LEVELEDSHE"))
            context.Enable(_feature(self._openfhe, "ADVANCEDSHE"))
            return context
        except ProviderConfigurationError:
            raise
        except Exception as exc:
            raise ProviderConfigurationError(f"OpenFHE rejected CKKS configuration: {exc}") from exc

    def _encrypt_vector(self, values: Sequence[float]) -> Any:
        return self._call(
            "encrypt",
            lambda: self._session._context.Encrypt(
                self._session._public_key,
                self._session._context.MakeCKKSPackedPlaintext([float(value) for value in values]),
            ),
        )

    def _decrypt_vector(self, ciphertext: Any, length: int) -> tuple[float, ...]:
        plaintext = self._call("decrypt", lambda: self._session._context.Decrypt(self._secret_key, ciphertext))
        if hasattr(plaintext, "SetLength"):
            plaintext.SetLength(length)
        if hasattr(plaintext, "GetRealPackedValue"):
            values = plaintext.GetRealPackedValue()
        elif hasattr(plaintext, "GetCKKSPackedValue"):
            values = plaintext.GetCKKSPackedValue()
        else:
            raise ProviderConfigurationError("OpenFHE plaintext has no packed value accessor")
        return tuple(float(value.real if hasattr(value, "real") else value) for value in values[:length])

    def _next_depth(self, operation: str, lhs: CKKSEncryptedTensor, rhs: CKKSEncryptedTensor) -> int:
        depth = max(lhs.depth_used, rhs.depth_used) + 1
        if depth > self._config.multiplicative_depth:
            raise DepthBudgetError(
                f"{operation} exceeds CKKS multiplicative-depth budget",
                operation=operation,
                required_depth=depth,
                configured_depth=self._config.multiplicative_depth,
            )
        return depth

    def _select(
        self,
        selector: CKKSEncryptedTensor | CKKSEncryptedControlTensor,
        selector_slots: Sequence[int],
        candidates: Sequence[CKKSEncryptedTensor],
        shape: tuple[int, ...],
        *,
        retain_layouts: bool,
    ) -> CKKSEncryptedTensor:
        if not candidates or len(selector_slots) != len(candidates):
            raise ProviderConfigurationError("encrypted selection requires aligned candidates")
        if any(candidate.shape != shape for candidate in candidates):
            raise ProviderConfigurationError("encrypted selection candidate shape mismatch")
        if retain_layouts:
            for candidate in candidates:
                self._require_layout_shape(candidate, "encrypted selection candidate")
        lhs_arity = len(candidates[0]._gemm_lhs_rows) if retain_layouts else 0
        rhs_arity = len(candidates[0]._gemm_rhs_batches) if retain_layouts else 0
        if retain_layouts and any(
            len(candidate._gemm_lhs_rows) != lhs_arity
            or len(candidate._gemm_rhs_batches) != rhs_arity
            for candidate in candidates[1:]
        ):
            raise ProviderConfigurationError(
                "encrypted selection candidates have unequal GEMM layout arity"
            )
        terms = []
        lhs_layout_terms: list[list[Any]] = [[] for _ in range(lhs_arity)]
        rhs_layout_terms: list[list[Any]] = [[] for _ in range(rhs_arity)]
        selector_depths = []
        for slot, candidate in zip(selector_slots, candidates):
            # The selected edge weight must cover every provider-native layout,
            # including GEMM blocks beyond the logical tensor prefix.
            selected = self._broadcast_slot(
                selector._ciphertext,
                slot,
                self._config.batch_size,
            )
            selector_depths.append(selector.depth_used + 1)
            terms.append(
                self._call(
                    "execute_program select",
                    lambda selected=selected, candidate=candidate: self._session._context.EvalMult(
                        selected, candidate._ciphertext
                    ),
                )
            )
            if retain_layouts:
                for index, layout in enumerate(candidate._gemm_lhs_rows):
                    lhs_layout_terms[index].append(
                        self._call(
                            "execute_program select GEMM lhs layout",
                            lambda selected=selected, layout=layout: self._session._context.EvalMult(
                                selected, layout
                            ),
                        )
                    )
                for index, layout in enumerate(candidate._gemm_rhs_batches):
                    rhs_layout_terms[index].append(
                        self._call(
                            "execute_program select GEMM rhs layout",
                            lambda selected=selected, layout=layout: self._session._context.EvalMult(
                                selected, layout
                            ),
                        )
                    )
        depth = max(
            max(candidate.depth_used for candidate in candidates),
            max(selector_depths),
        ) + 1
        if depth > self._config.multiplicative_depth:
            raise DepthBudgetError(
                "execute_program select exceeds CKKS multiplicative-depth budget",
                operation="execute_program select",
                required_depth=depth,
                configured_depth=self._config.multiplicative_depth,
            )
        return CKKSEncryptedTensor(
            session_id=self._session.session_id,
            shape=shape,
            depth_used=depth,
            _ciphertext=self._sum_ciphertexts(terms, "execute_program select"),
            _gemm_lhs_rows=tuple(
                self._sum_ciphertexts(layout, "execute_program select GEMM lhs layout")
                for layout in lhs_layout_terms
            ),
            _gemm_rhs_batches=tuple(
                self._sum_ciphertexts(layout, "execute_program select GEMM rhs layout")
                for layout in rhs_layout_terms
            ),
        )

    def _encrypt_control_tensor(self, tensor: PlainTensor) -> CKKSEncryptedControlTensor:
        self._require_capacity(prod(tensor.shape), "encrypt control tensor")
        return CKKSEncryptedControlTensor(
            session_id=self._session.session_id,
            shape=tensor.shape,
            depth_used=0,
            _ciphertext=self._encrypt_vector(tensor.values),
        )

    def _broadcast_slot(self, ciphertext: Any, slot: int, width: int) -> Any:
        isolated = self._call(
            "execute_program selector mask",
            lambda: self._session._context.EvalMult(ciphertext, self._mask(slot)),
        )
        unit = self._rotate(isolated, slot)
        powers = [unit]
        size = 1
        while size * 2 <= width:
            previous = powers[-1]
            shifted = self._rotate(previous, -size)
            powers.append(
                self._call(
                    "execute_program selector broadcast",
                    lambda previous=previous, shifted=shifted: self._session._context.EvalAdd(
                        previous, shifted
                    ),
                )
            )
            size *= 2

        chunks = []
        remaining = width
        for exponent, offset in _exact_width_chunks(width):
            chunk_size = 1 << exponent
            chunk = powers[exponent]
            chunks.append(self._rotate(chunk, -offset) if offset else chunk)
            remaining -= chunk_size
        if remaining:
            raise ProviderConfigurationError("exact-width selector broadcast is incomplete")
        return self._sum_ciphertexts(chunks, "execute_program selector broadcast exact width")

    def _mask(self, slot: int) -> Any:
        if slot < 0 or slot >= self._config.batch_size:
            raise ProviderConfigurationError(f"CKKS slot {slot} exceeds packed capacity")
        plaintext = self._mask_cache.get(slot)
        if plaintext is None:
            values = [0.0] * self._config.batch_size
            values[slot] = 1.0
            plaintext = self._session._context.MakeCKKSPackedPlaintext(values)
            self._mask_cache[slot] = plaintext
        return plaintext

    def _prefix_mask(self, width: int) -> Any:
        if width <= 0 or width > self._config.batch_size:
            raise ProviderConfigurationError("invalid CKKS prefix-mask width")
        plaintext = self._prefix_mask_cache.get(width)
        if plaintext is None:
            plaintext = self._session._context.MakeCKKSPackedPlaintext(
                [1.0] * width + [0.0] * (self._config.batch_size - width)
            )
            self._prefix_mask_cache[width] = plaintext
        return plaintext

    def _rotate(self, ciphertext: Any, steps: int) -> Any:
        if steps == 0:
            return ciphertext
        direction = 1 if steps > 0 else -1
        remaining = abs(steps)
        shift = 1
        result = ciphertext
        while remaining:
            if remaining & 1:
                result = self._call(
                    "rotate",
                    lambda result=result, amount=direction * shift: self._session._context.EvalRotate(
                        result, amount
                    ),
                )
            remaining >>= 1
            shift <<= 1
        return result

    def _sum_ciphertexts(self, values: Sequence[Any], operation: str) -> Any:
        if not values:
            raise ProviderConfigurationError(f"{operation} requires at least one ciphertext")
        level = list(values)
        while len(level) > 1:
            level = [
                level[index]
                if index + 1 == len(level)
                else self._call(
                    operation,
                    lambda lhs=level[index], rhs=level[index + 1]: self._session._context.EvalAdd(lhs, rhs),
                )
                for index in range(0, len(level), 2)
            ]
        return level[0]

    def _require_capacity(self, size: int, operation: str) -> None:
        if size > self._config.batch_size:
            raise ProviderConfigurationError(
                f"{operation} requires {size} CKKS slots, configured capacity is {self._config.batch_size}"
            )

    def _encrypt_gemm_lhs_rows(
        self,
        values: Sequence[float],
        shape: tuple[int, ...],
    ) -> tuple[Any, ...]:
        batch, rows, shared = _matrix_shape(shape)
        block_width = self._config.batch_size // shared
        layouts = []
        for batch_index in range(batch):
            for row in range(rows):
                offset = batch_index * rows * shared + row * shared
                packed = [
                    float(values[offset + inner])
                    for inner in range(shared)
                    for _ in range(block_width)
                ]
                layouts.append(self._encrypt_vector(packed))
        return tuple(layouts)

    def _encrypt_gemm_rhs_batches(
        self,
        values: Sequence[float],
        shape: tuple[int, ...],
    ) -> tuple[Any, ...]:
        batch, shared, cols = _matrix_shape(shape)
        block_width = self._config.batch_size // shared
        if cols > block_width:
            raise ProviderConfigurationError("GEMM rhs columns exceed the CKKS block width")
        layouts = []
        for batch_index in range(batch):
            packed = [0.0] * (shared * block_width)
            offset = batch_index * shared * cols
            for inner in range(shared):
                start = inner * block_width
                packed[start : start + cols] = [
                    float(value)
                    for value in values[offset + inner * cols : offset + (inner + 1) * cols]
                ]
            layouts.append(self._encrypt_vector(packed))
        return tuple(layouts)

    def _gemm_blocked(
        self,
        lhs: CKKSEncryptedTensor,
        rhs: CKKSEncryptedTensor,
        output_shape: tuple[int, ...],
        lhs_batch: int,
        rhs_batch: int,
        batch: int,
        rows: int,
        shared: int,
        cols: int,
        *,
        recursive: bool,
    ) -> CKKSEncryptedTensor:
        depth = max(lhs.depth_used, rhs.depth_used) + 2
        if depth > self._config.multiplicative_depth:
            raise DepthBudgetError(
                "blocked gemm exceeds CKKS multiplicative-depth budget",
                operation="gemm",
                required_depth=depth,
                configured_depth=self._config.multiplicative_depth,
            )
        block_width = self._config.batch_size // shared
        row_terms = []
        reduced_rows = []
        output_rows = []
        for batch_index in range(batch):
            lhs_index = (0 if lhs_batch == 1 else batch_index) * rows
            rhs_index = 0 if rhs_batch == 1 else batch_index
            rhs_layout = rhs._gemm_rhs_batches[rhs_index]
            for row in range(rows):
                products = self._call(
                    "blocked gemm multiply",
                    lambda lhs_layout=lhs._gemm_lhs_rows[lhs_index + row], rhs_layout=rhs_layout: (
                        self._session._context.EvalMult(lhs_layout, rhs_layout)
                    ),
                )
                reduced = self._sum_blocks(products, block_width, shared)
                output_row = self._call(
                    "blocked gemm output mask",
                    lambda reduced=reduced: self._session._context.EvalMult(
                        reduced, self._prefix_mask(cols)
                    ),
                )
                reduced_rows.append(reduced)
                output_rows.append(output_row)
                output_slot = (batch_index * rows + row) * cols
                row_terms.append(self._rotate(output_row, -output_slot))
        return CKKSEncryptedTensor(
            session_id=self._session.session_id,
            shape=output_shape,
            depth_used=depth,
            _ciphertext=self._sum_ciphertexts(row_terms, "blocked gemm row layout"),
            _gemm_lhs_rows=(
                self._derive_gemm_lhs_rows(reduced_rows, output_shape)
                if recursive
                else ()
            ),
            _gemm_rhs_batches=(
                self._derive_gemm_rhs_batches(output_rows, output_shape)
                if recursive
                else ()
            ),
        )

    def _sum_blocks(self, ciphertext: Any, block_width: int, count: int) -> Any:
        def sum_power(source: Any, blocks: int) -> Any:
            value = source
            shift = 1
            while shift < blocks:
                rotated = self._rotate(value, shift * block_width)
                value = self._call(
                    "blocked gemm reduce",
                    lambda value=value, rotated=rotated: self._session._context.EvalAdd(
                        value, rotated
                    ),
                )
                shift *= 2
            return value

        leading = 1 << (count.bit_length() - 1)
        result = sum_power(ciphertext, leading)
        offset = leading
        remaining = count - leading
        while remaining:
            chunk = 1 << (remaining.bit_length() - 1)
            tail = self._rotate(ciphertext, offset * block_width)
            tail = sum_power(tail, chunk)
            result = self._call(
                "blocked gemm reduce",
                lambda result=result, tail=tail: self._session._context.EvalAdd(result, tail),
            )
            offset += chunk
            remaining -= chunk
        return result

    def _derive_gemm_lhs_rows(
        self,
        rows: Sequence[Any],
        shape: tuple[int, ...],
    ) -> tuple[Any, ...]:
        _, _, shared = _matrix_shape(shape)
        block_width = self._config.batch_size // shared
        layouts = []
        for row in rows:
            terms = [
                self._rotate(self._broadcast_slot(row, inner, block_width), -inner * block_width)
                for inner in range(shared)
            ]
            layouts.append(self._sum_ciphertexts(terms, "derive GEMM lhs layout"))
        return tuple(layouts)

    def _derive_gemm_rhs_batches(
        self,
        rows: Sequence[Any],
        shape: tuple[int, ...],
    ) -> tuple[Any, ...]:
        batch, shared, _ = _matrix_shape(shape)
        block_width = self._config.batch_size // shared
        layouts = []
        for batch_index in range(batch):
            batch_rows = rows[batch_index * shared : (batch_index + 1) * shared]
            layouts.append(
                self._sum_ciphertexts(
                    [
                        self._rotate(row, -inner * block_width)
                        for inner, row in enumerate(batch_rows)
                    ],
                    "derive GEMM rhs layout",
                )
            )
        return tuple(layouts)

    def _binary_layouts(
        self,
        operation: str,
        lhs: Sequence[Any],
        rhs: Sequence[Any],
    ) -> tuple[Any, ...]:
        if not lhs and not rhs:
            return ()
        if len(lhs) != len(rhs):
            raise ProviderConfigurationError(f"{operation} requires equal GEMM layout arity")
        evaluator = (
            self._session._context.EvalAdd
            if operation == "add"
            else self._session._context.EvalMult
        )
        return tuple(
            self._call(
                f"{operation} GEMM layout",
                lambda left=left, right=right: evaluator(left, right),
            )
            for left, right in zip(lhs, rhs)
        )

    def _require_matrix_layouts(
        self,
        tensor: CKKSEncryptedTensor,
        operation: str,
    ) -> None:
        if len(tensor.shape) not in (2, 3):
            raise ProviderConfigurationError(f"{operation} requires a rank-2 or rank-3 tensor")
        self._require_layout_shape(tensor, operation)

    @staticmethod
    def _require_layout_shape(tensor: CKKSEncryptedTensor, operation: str) -> None:
        if len(tensor.shape) in (2, 3):
            batch, rows, _ = _matrix_shape(tensor.shape)
            if len(tensor._gemm_lhs_rows) != batch * rows:
                raise ProviderConfigurationError(
                    f"{operation} has incomplete GEMM lhs layout"
                )
            if len(tensor._gemm_rhs_batches) != batch:
                raise ProviderConfigurationError(
                    f"{operation} has incomplete GEMM rhs layout"
                )
        elif tensor._gemm_lhs_rows or tensor._gemm_rhs_batches:
            raise ProviderConfigurationError(
                f"{operation} has GEMM layouts on a non-matrix tensor"
            )

    def _validate_pair(
        self,
        lhs: object,
        rhs: object,
        operation: str,
        *,
        same_shape: bool,
    ) -> tuple[CKKSEncryptedTensor, CKKSEncryptedTensor]:
        return validate_pair(
            lhs,
            rhs,
            provider_id="ckks",
            session_id=self._session.session_id,
            expected_type=CKKSEncryptedTensor,
            operation=operation,
            same_shape=same_shape,
        )

    def _validate_tensor(self, tensor: object, operation: str) -> CKKSEncryptedTensor:
        return validate_tensor(
            tensor,
            provider_id="ckks",
            session_id=self._session.session_id,
            expected_type=CKKSEncryptedTensor,
            operation=operation,
        )

    def _validate_selector(
        self,
        tensor: object,
        operation: str,
    ) -> CKKSEncryptedTensor | CKKSEncryptedControlTensor:
        if isinstance(tensor, CKKSEncryptedTensor):
            return self._validate_tensor(tensor, operation)
        return validate_tensor(
            tensor,
            provider_id="ckks",
            session_id=self._session.session_id,
            expected_type=CKKSEncryptedControlTensor,
            operation=operation,
        )

    def _validate_encrypted_program_artifact(
        self,
        encrypted_program: CKKSEncryptedProgram,
    ) -> None:
        if not isinstance(encrypted_program, CKKSEncryptedProgram):
            raise ProviderConfigurationError("expected a CKKS packed program")
        if encrypted_program.session_id != self._session.session_id:
            raise ProviderConfigurationError("encrypted program session mismatch")
        try:
            expected_shapes = validate_encrypted_incidence_metadata(encrypted_program)
        except Exception as exc:
            raise ProviderConfigurationError(
                f"encrypted program profile metadata is invalid: {exc}"
            ) from exc
        for name, shape in expected_shapes.items():
            tensor = self._validate_selector(
                getattr(encrypted_program, name),
                f"encrypted {name} tensor",
            )
            if tensor.shape != shape:
                raise ProviderConfigurationError(f"encrypted {name} tensor shape mismatch")
        for tensor in encrypted_program.encrypted_nonce_inputs:
            self._validate_tensor(tensor, "encrypted nonce input")

    def _validate_execution_inputs(
        self,
        encrypted_program: CKKSEncryptedProgram,
        inputs: Mapping[str, CKKSEncryptedTensor],
    ) -> dict[str, CKKSEncryptedTensor]:
        if set(inputs) != set(encrypted_program.input_ids):
            raise ProviderConfigurationError("encrypted execution input ids mismatch")
        values = {}
        expected_shapes = dict(
            zip(
                encrypted_program.input_ids,
                encrypted_program.input_shapes[: len(encrypted_program.input_ids)],
            )
        )
        for input_id, tensor in inputs.items():
            encrypted_tensor = self._validate_tensor(tensor, f"execute_program input {input_id!r}")
            if encrypted_tensor.shape != expected_shapes[input_id]:
                raise ProviderConfigurationError(f"execute_program input {input_id!r} shape mismatch")
            values[input_id] = encrypted_tensor
        return values

    @staticmethod
    def _call(operation: str, fn: Any) -> Any:
        try:
            return fn()
        except (DepthBudgetError, ProviderConfigurationError):
            raise
        except Exception as exc:
            raise ProviderConfigurationError(f"OpenFHE failed during {operation}: {exc}") from exc


def _require_openfhe() -> Any:
    try:
        import openfhe  # type: ignore[import-not-found]
    except Exception as exc:
        raise MissingDependencyError("CKKSProvider requires optional OpenFHE Python bindings") from exc
    return openfhe


def _public_attr(value: Any, names: tuple[str, ...]) -> Any:
    for name in names:
        if hasattr(value, name):
            attr = getattr(value, name)
            return attr() if callable(attr) else attr
    raise ProviderConfigurationError(f"OpenFHE key pair lacks expected attributes {names!r}")


def _feature(openfhe: Any, name: str) -> Any:
    enum = getattr(openfhe, "PKESchemeFeature", None)
    if enum is not None and hasattr(enum, name):
        return getattr(enum, name)
    return getattr(openfhe, name)


def _scaling_technique(openfhe: Any, name: str) -> Any:
    normalized = name.replace("-", "_").upper()
    enum = getattr(openfhe, "ScalingTechnique", None)
    if enum is not None and hasattr(enum, normalized):
        return getattr(enum, normalized)
    if hasattr(openfhe, normalized):
        return getattr(openfhe, normalized)
    raise ProviderConfigurationError(f"OpenFHE scaling technique {name!r} is unavailable")


def _security_level(openfhe: Any, name: str) -> Any:
    enum = getattr(openfhe, "SecurityLevel", None)
    if enum is not None and hasattr(enum, name):
        return getattr(enum, name)
    if hasattr(openfhe, name):
        return getattr(openfhe, name)
    raise ProviderConfigurationError(f"OpenFHE security level {name!r} is unavailable")


def _fingerprint_payload(config: CKKSConfig) -> dict[str, object]:
    return {
        "provider_id": "ckks",
        "multiplicative_depth": config.multiplicative_depth,
        "scaling_mod_size": config.scaling_mod_size,
        "first_mod_size": config.first_mod_size,
        "batch_size": config.batch_size,
        "relative_tolerance": config.relative_tolerance,
        "absolute_tolerance": config.absolute_tolerance,
        "packing": config.packing,
        "ring_dimension": config.ring_dimension,
        "scaling_technique": config.scaling_technique,
        "security_level": config.security_level,
    }


def _matrix_shape(shape: tuple[int, ...]) -> tuple[int, int, int]:
    if len(shape) == 2:
        return 1, shape[0], shape[1]
    if len(shape) == 3:
        return shape
    raise ProviderConfigurationError("CKKS GEMM packing requires a rank-2 or rank-3 tensor")


def _layout_ciphertext_count(shape: tuple[int, ...]) -> int:
    if len(shape) not in (2, 3):
        return 0
    batch, rows, _ = _matrix_shape(shape)
    return batch * rows + batch


def _exact_width_chunks(width: int) -> tuple[tuple[int, int], ...]:
    """Return disjoint power-of-two chunks covering exactly ``range(width)``."""

    if width <= 0:
        raise ProviderConfigurationError("selector broadcast width must be positive")
    chunks = []
    offset = 0
    for exponent in range(width.bit_length() - 1, -1, -1):
        chunk_size = 1 << exponent
        if offset + chunk_size <= width:
            chunks.append((exponent, offset))
            offset += chunk_size
    if offset != width:
        raise ProviderConfigurationError("selector broadcast width decomposition failed")
    return tuple(chunks)


def _gemm_kernel_counts(encoding: ProgramEncoding) -> dict[str, int]:
    """Count the blocked GEMM kernel work, including recursive layout repair.

    These counts intentionally exclude encrypted-incidence selection, which is
    reported by ``direct_traversal_counts``. They make the matrix baseline's
    row products, output masks, and recursively reusable layout conversion
    visible rather than treating conversion as free.
    """

    row_products = 0
    output_masks = 0
    recursive_layout_masks = 0
    recursive_outputs = 0
    terminal_outputs = 0
    for row, operation in enumerate(encoding.operations):
        if operation != ProgramOp.GEMM:
            continue
        operands = encoding.operand_shapes[row]
        if operands is None:
            raise ProviderConfigurationError("GEMM count is missing operand shapes")
        lhs_shape, _ = operands
        output_shape = encoding.node_shapes[row]
        lhs_batch, rows, _ = _matrix_shape(lhs_shape)
        output_batch, _, output_cols = _matrix_shape(output_shape)
        products = max(lhs_batch, output_batch) * rows
        row_products += products
        output_masks += products
        if requires_recursive_output(encoding, row):
            recursive_outputs += 1
            recursive_layout_masks += products * output_cols
        else:
            terminal_outputs += 1
    return {
        "gemm_row_ciphertext_products": row_products,
        "gemm_output_plaintext_masks": output_masks,
        "gemm_recursive_layout_plaintext_masks": recursive_layout_masks,
        "gemm_recursive_outputs": recursive_outputs,
        "gemm_terminal_outputs": terminal_outputs,
    }


def _required_encrypted_graph_depth(program: PlainProgram) -> int:
    encoding = compile_nonce_graph(
        program,
        rng=random.Random(0),
        profile=ExecutableProfile.derive_for_program(program),
    )
    return _required_encoding_depth(encoding)


def _required_encoding_depth(encoding: ProgramEncoding) -> int:
    depths: list[int] = []
    for row, (output_shape, level) in enumerate(
        zip(encoding.node_shapes, encoding.node_levels)
    ):
        prior = [index for index in range(row) if encoding.node_levels[index] < level]
        operation = encoding.operations[row]
        if operation == ProgramOp.INPUT:
            depths.append(2)
            continue
        operand_shapes = encoding.operand_shapes[row]
        if operand_shapes is None:
            raise ProviderConfigurationError("operation depth profile is missing operand shapes")
        lhs_shape, rhs_shape = operand_shapes
        lhs_depth = max(
            depths[index] for index in prior if encoding.node_shapes[index] == lhs_shape
        )
        rhs_depth = max(
            depths[index] for index in prior if encoding.node_shapes[index] == rhs_shape
        )
        selected_depth = max(lhs_depth, rhs_depth) + 1
        operation_cost = {
            ProgramOp.ADD: 0,
            ProgramOp.MUL: 1,
            ProgramOp.SELECT: 0,
            ProgramOp.GEMM: 2,
        }[operation]
        depths.append(selected_depth + operation_cost)
    output_depth = max(
        max(
            depths[row]
            for row, shape in enumerate(encoding.node_shapes)
            if shape == output_shape
        )
        for output_shape in encoding.output_shapes
    )
    return output_depth + 1


def required_encrypted_graph_depth(program: PlainProgram) -> int:
    """Public benchmark planner for CKKS-native adjacency-tensor execution."""

    return _required_encrypted_graph_depth(program)
