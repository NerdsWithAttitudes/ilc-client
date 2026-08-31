"""Public ILC executable-encryption provider adapter."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite, prod
from numbers import Real
from pathlib import Path
from typing import Any
from uuid import uuid4

from tinychain.uri import URI

from ...config import (
    DEFAULT_CLIENT_WASM_PATH,
    DEFAULT_SERVER_LIBRARY_ROOT,
    ENV_ILC_CLIENT_WASM_PATH,
    ENV_ILC_CLIENT_WASM_SHA256,
    ENV_ILC_LOCAL_AUTHORITY,
    ENV_ILC_SERVER_AUTHORITY,
    ENV_TC_ACTOR_ID,
    ENV_TC_BEARER_TOKEN,
    ENV_TC_EVALUATOR_BEARER_TOKEN,
    ENV_TC_INSTALL_BEARER_TOKEN,
    ENV_TC_PUBLIC_KEY_B64,
    ENV_TC_TOKEN_HOST,
)
from ...library import ILCClient, ILCMode, ILCServer
from ...runtime import backend_context, build_local_kernel, execute_route, wasm_install
from ..errors import (
    ProviderConfigurationError,
    UnsupportedOperationError,
)
from ..encoding import (
    ExecutableProfile,
    ProgramEncoding,
    validate_program_encoding,
)
from ..encrypted_interpreter import (
    direct_traversal_counts,
    execute_encrypted_incidence,
    validate_encrypted_incidence_metadata,
)
from ..program import PlainProgram, ProgramOp, gemm_output_shape
from ..session import BasicSession, compute_fingerprint
from ..tensors import PlainTensor
from ._helpers import validate_pair, validate_tensor


@dataclass(frozen=True)
class ILCConfig:
    scale_bits: int = 20
    relative_tolerance: float = 1e-3
    absolute_tolerance: float = 1e-6
    metric: tuple[int, ...] = (1,)
    setup_params: dict[str, Any] = field(default_factory=dict, repr=False)
    payload_dims: int | None = None
    redundancy_dims: int = 1
    value_bound: int = (1 << 62) - 1
    metric_encryption: str = "aes256"
    allow_experimental: bool = False
    mode: ILCMode | str = ILCMode.STANDARD

    def __post_init__(self) -> None:
        if not isinstance(self.scale_bits, int) or self.scale_bits <= 0:
            raise ValueError("scale_bits must be a positive integer")
        for name in ("relative_tolerance", "absolute_tolerance"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative real")
            object.__setattr__(self, name, float(value))
        object.__setattr__(self, "metric", tuple(int(value) for value in self.metric))
        if self.metric_encryption not in {"aes256", "hha5"}:
            raise ValueError("metric_encryption must be 'aes256' or 'hha5'")
        if not isinstance(self.allow_experimental, bool):
            raise ValueError("allow_experimental must be a bool")
        if self.metric_encryption == "hha5" and not self.allow_experimental:
            raise ValueError("hha5 requires allow_experimental=True")
        try:
            object.__setattr__(self, "mode", ILCMode(self.mode))
        except ValueError as exc:
            raise ValueError("mode must be 'standard' or 'offline'") from exc
        if self.mode is ILCMode.OFFLINE and not self.allow_experimental:
            raise ValueError(
                "offline has no IND-CPA claim and requires allow_experimental=True"
            )
        if self.payload_dims is not None and (
            isinstance(self.payload_dims, bool)
            or not isinstance(self.payload_dims, int)
            or self.payload_dims <= 0
        ):
            raise ValueError("payload_dims must be a positive integer when set")
        if (
            isinstance(self.value_bound, bool)
            or not isinstance(self.value_bound, int)
            or self.value_bound <= 0
        ):
            raise ValueError("value_bound must be a positive integer")


@dataclass(frozen=True)
class ILCEncryptedTensor:
    session_id: str
    shape: tuple[int, ...]
    _payload: Any = field(repr=False)
    kind: str = "approx"
    provider_id: str = field(default="ilc", init=False)


@dataclass(frozen=True)
class ILCEncryptedProgram:
    """Encrypted graph controls plus public shape/stage execution profile."""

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
    adjacency: ILCEncryptedTensor = field(repr=False)
    input_selector: ILCEncryptedTensor = field(repr=False)
    output_selector: ILCEncryptedTensor = field(repr=False)
    encrypted_nonce_inputs: tuple[ILCEncryptedTensor, ...] = field(repr=False)
    provider_id: str = field(default="ilc", init=False)
    representation_type: str = field(
        default="ilc_encrypted_incidence_graph_v4",
        init=False,
    )

    @property
    def profile_id(self) -> str:
        return self.profile.profile_id


@dataclass(frozen=True)
class ILCEvaluator:
    """Local evaluator view with no server object or decrypt credential."""

    _engine: "ILCProvider" = field(repr=False)

    @property
    def provider_id(self) -> str:
        return self._engine.provider_id

    @property
    def session(self) -> BasicSession:
        return self._engine.session

    def evaluator_view(self) -> "ILCEvaluator":
        return self

    def execute_program(
        self,
        encrypted_program: ILCEncryptedProgram,
        inputs: Mapping[str, ILCEncryptedTensor],
    ) -> Mapping[str, ILCEncryptedTensor]:
        return self._engine._execute_program(encrypted_program, inputs)


class ILCProvider:
    """Executable provider using public ILC server/client route wrappers."""

    def __init__(
        self,
        config: ILCConfig | None = None,
        *,
        server: ILCServer | None = None,
        client: ILCClient | None = None,
        public_context: dict[str, Any] | None = None,
        bearer_token: str | None = None,
        evaluator_token: str | None = None,
        kernel: Any | None = None,
    ) -> None:
        self._config = config or ILCConfig()
        mode = self._config.mode
        self._server = server or ILCServer.for_mode(mode)
        self._client = client or ILCClient.for_mode(mode)
        if self._server.mode is not mode or self._client.mode is not mode:
            raise ProviderConfigurationError("ILC provider and wrapper modes must match")
        self._public_context = public_context
        self._secret_context: dict[str, Any] | None = None
        self._bearer_token = bearer_token
        self._evaluator_token = evaluator_token
        self._kernel = kernel
        configured_capacity = self._config.payload_dims or 1
        if public_context is not None:
            configured_capacity = int(public_context.get("payload_dims", configured_capacity))
        self._payload_dims = configured_capacity
        self._session = BasicSession(
            provider_id="ilc",
            session_id=uuid4().hex,
            config_fingerprint=compute_fingerprint("ilc", self._config),
        )

    @classmethod
    def from_environment(cls, config: ILCConfig | None = None) -> "ILCProvider":
        config = config or ILCConfig()
        token = os.environ.get(ENV_TC_BEARER_TOKEN)
        if not token:
            raise ProviderConfigurationError(f"ILCProvider requires {ENV_TC_BEARER_TOKEN} for live execution")
        install_token = os.environ.get(ENV_TC_INSTALL_BEARER_TOKEN, token)
        public_key = os.environ.get(ENV_TC_PUBLIC_KEY_B64)
        if not public_key:
            raise ProviderConfigurationError(f"ILCProvider requires {ENV_TC_PUBLIC_KEY_B64} for local WASM execution")
        actor_id = os.environ.get(ENV_TC_ACTOR_ID)
        if not actor_id:
            raise ProviderConfigurationError(f"ILCProvider requires {ENV_TC_ACTOR_ID} for Falcon-512 token verification")
        evaluator_token = os.environ.get(ENV_TC_EVALUATOR_BEARER_TOKEN)
        if config.mode is ILCMode.OFFLINE and not evaluator_token:
            raise ProviderConfigurationError(
                f"offline executable evaluation requires a local-only {ENV_TC_EVALUATOR_BEARER_TOKEN}"
            )

        server_authority = os.environ.get("ILC_INTEGRATION_SERVER") or os.environ.get(ENV_ILC_SERVER_AUTHORITY)
        local_authority = os.environ.get(ENV_ILC_LOCAL_AUTHORITY)
        wasm_path = Path(os.environ.get("ILC_WASM_PATH") or os.environ.get(ENV_ILC_CLIENT_WASM_PATH) or DEFAULT_CLIENT_WASM_PATH)
        if not wasm_path.exists():
            raise ProviderConfigurationError(f"ILCProvider requires local WASM artifact at {wasm_path}")

        mode = config.mode
        server = (
            ILCServer.for_mode(mode, authority=URI.parse(server_authority))
            if server_authority
            else ILCServer.for_mode(mode)
        )
        client = (
            ILCClient.for_mode(mode, authority=URI.parse(local_authority))
            if local_authority
            else ILCClient.for_mode(mode)
        )
        client.bind_server(server)
        data_dir = Path(os.environ.get("ILC_EXECUTABLE_DATA_DIR", ".ilc-executable"))
        data_dir.mkdir(parents=True, exist_ok=True)
        token_host = os.environ.get(ENV_TC_TOKEN_HOST, DEFAULT_SERVER_LIBRARY_ROOT)
        kernel = build_local_kernel(
            client,
            data_dir=data_dir,
            token_host=token_host,
            actor_id=actor_id,
            public_key_b64=public_key,
            server_authority=server_authority,
        )
        install = wasm_install(
            client,
            bearer_token=install_token,
            wasm_path=wasm_path,
            expected_sha256=os.environ.get(ENV_ILC_CLIENT_WASM_SHA256),
            kernel=kernel,
            data_dir=data_dir,
            token_host=token_host,
            actor_id=actor_id,
            public_key_b64=public_key,
        )
        if getattr(install, "status", None) not in (None, 200, 201, 204):
            raise ProviderConfigurationError(f"ILC WASM install failed with status {getattr(install, 'status', None)}")
        return cls(
            config,
            server=server,
            client=client,
            bearer_token=token,
            evaluator_token=evaluator_token,
            kernel=kernel,
        )

    @property
    def provider_id(self) -> str:
        return "ilc"

    @property
    def session(self) -> BasicSession:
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
            "mode": self._config.mode,
            "metric_encryption": self._config.metric_encryption,
            "encryption_boundary": "trusted-server route",
            "layout_capacity": self._payload_dims,
            "deployment_profile_disclosed": False,
            "security_status": self._security_status(),
            "operation_count_scope": (
                "public adapter and interpreter request counts; backend-native "
                "arithmetic and deployment tuning are excluded"
            ),
            "execution_strategy": (
                "offline-evaluator-adapter"
                if self._config.mode is ILCMode.OFFLINE
                else "not-applicable"
            ),
            "declared_program_leakage": (
                "fixed profile commitment, augmented node count, public opcode/type/stage "
                "schedule, tensor shapes, input/output identifiers; branch incidence encrypted"
                if self._config.mode is ILCMode.OFFLINE
                else "not-applicable"
            ),
            "evaluator_key_custody": (
                "local evaluation token only; no server object or decrypt context"
                if self._config.mode is ILCMode.OFFLINE
                else "not-applicable"
            ),
        }

    def validate_program(self, program: PlainProgram) -> None:
        program.revalidate()

    def interpreter_operation_count(self, encoding: ProgramEncoding) -> Mapping[str, int]:
        encrypted_tensor_count = 4 + len(encoding.input_ids) + len(encoding.nonce_inputs)
        return {
            **direct_traversal_counts(encoding),
            "nonce_input_ciphertexts": len(encoding.nonce_inputs),
            "trusted_server_encryption_requests": encrypted_tensor_count,
            "prepared_payload_ciphertexts": len(encoding.input_shapes),
            "prepared_layout_ciphertexts": 0,
            "terminal_payload_ciphertexts": len(encoding.output_shapes),
        }

    def evaluator_view(self) -> ILCEvaluator:
        self._ensure_public_context()
        if self._config.mode is ILCMode.OFFLINE and not (
            isinstance(self._evaluator_token, str) and self._evaluator_token.strip()
        ):
            raise ProviderConfigurationError(
                "offline evaluator creation requires a non-empty evaluator credential"
            )
        engine = object.__new__(ILCProvider)
        engine._config = self._config
        engine._server = None
        engine._client = ILCClient.for_mode(
            self._client.mode,
            authority=self._client.authority,
        )
        engine._public_context = self._public_context
        engine._secret_context = None
        engine._bearer_token = self._evaluator_token
        engine._evaluator_token = self._evaluator_token
        engine._kernel = self._kernel
        engine._payload_dims = self._payload_dims
        engine._session = self._session
        return ILCEvaluator(engine)

    def _security_status(self) -> str:
        if self._config.mode is ILCMode.OFFLINE:
            return "experimental; no IND-CPA claim"
        if self._config.metric_encryption == "hha5":
            return "experimental HH-A5 encryption setting; no independent HH-A5 FHE or IND-CPA proof"
        return "IND-CPA standard mode"

    def encrypt_tensor(self, tensor: PlainTensor) -> ILCEncryptedTensor:
        if self._config.mode is ILCMode.OFFLINE:
            self._reserve_payload_slots(prod(tensor.shape))
        self._ensure_public_context()
        scaled = [int(round(value * (1 << self._config.scale_bits))) for value in tensor.values]
        if self._config.mode is ILCMode.OFFLINE:
            if any(abs(value) > self._config.value_bound for value in scaled):
                raise ProviderConfigurationError(
                    "scaled tensor exceeds the declared offline value bound"
                )
            payload = self._execute(
                self._server.encrypt(
                    context=self._secret_context_or_raise(),
                    payload=scaled,
                    shape=list(tensor.shape),
                    budget_log2=None,
                    scale_bits=self._config.scale_bits,
                )
            )
        else:
            payload = self._execute(
                self._server.encrypt(
                    context=self._public_context_or_raise(),
                    payload=scaled,
                    shape=list(tensor.shape),
                    budget_log2=self._config.scale_bits,
                )
            )
        return ILCEncryptedTensor(
            session_id=self._session.session_id,
            shape=tensor.shape,
            _payload=payload,
        )

    def encrypt_program(
        self,
        program: PlainProgram,
        *,
        assume_validated: bool = False,
        encoding: ProgramEncoding | None = None,
    ) -> ILCEncryptedProgram:
        if self._config.mode is not ILCMode.OFFLINE:
            raise UnsupportedOperationError(
                "encrypted-program execution requires experimental offline mode"
            )
        if not assume_validated:
            self.validate_program(program)
        if encoding is None:
            raise ProviderConfigurationError(
                "encrypted-program execution requires an explicitly compiled execution profile"
            )
        validate_program_encoding(encoding)
        if encoding.program_id != program.id:
            raise ProviderConfigurationError("compiled program id mismatch")
        required_slots = max(
            *(prod(tensor.shape) for tensor in encoding.tensors.values()),
            *(prod(shape) for shape in encoding.node_shapes),
            *(prod(tensor.shape) for tensor in encoding.nonce_inputs),
            1,
        )
        self._reserve_payload_slots(required_slots)
        return ILCEncryptedProgram(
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
            adjacency=self._encrypt_program_tensor(encoding.tensors["adjacency"]),
            input_selector=self._encrypt_program_tensor(encoding.tensors["input_selector"]),
            output_selector=self._encrypt_program_tensor(encoding.tensors["output_selector"]),
            encrypted_nonce_inputs=tuple(
                self.encrypt_tensor(tensor) for tensor in encoding.nonce_inputs
            ),
        )

    def execute_program(
        self,
        encrypted_program: ILCEncryptedProgram,
        inputs: Mapping[str, ILCEncryptedTensor],
    ) -> dict[str, ILCEncryptedTensor]:
        return dict(self.evaluator_view().execute_program(encrypted_program, inputs))

    def _execute_program(
        self,
        encrypted_program: ILCEncryptedProgram,
        inputs: Mapping[str, ILCEncryptedTensor],
    ) -> dict[str, ILCEncryptedTensor]:
        self._validate_encrypted_program_artifact(encrypted_program)
        if self._config.mode is not ILCMode.OFFLINE:
            raise UnsupportedOperationError(
                "encrypted-program execution requires experimental offline mode"
            )
        if set(inputs) != set(encrypted_program.input_ids):
            raise ProviderConfigurationError("encrypted execution input ids mismatch")
        input_shapes = dict(
            zip(
                encrypted_program.input_ids,
                encrypted_program.input_shapes[: len(encrypted_program.input_ids)],
            )
        )
        validated = {}
        for input_id, tensor in inputs.items():
            tensor = self._validate_tensor(tensor, f"execute_program input {input_id!r}")
            if tensor.shape != input_shapes[input_id]:
                raise ProviderConfigurationError(
                    f"execute_program input {input_id!r} shape mismatch"
                )
            validated[input_id] = tensor
        for tensor in encrypted_program.encrypted_nonce_inputs:
            self._validate_tensor(tensor, "encrypted nonce input")
            if tensor.kind != "approx":
                raise ProviderConfigurationError("encrypted nonce inputs must be approximate")
        return execute_encrypted_incidence(self, encrypted_program, validated)

    def select_batch(
        self,
        selector: ILCEncryptedTensor,
        selections: Sequence[
            tuple[Sequence[int], Sequence[ILCEncryptedTensor], tuple[int, ...]]
        ],
        *,
        retain_layouts: bool = True,
    ) -> tuple[ILCEncryptedTensor, ...]:
        selector = self._validate_tensor(selector, "encrypted adjacency weight")
        if selector.kind != "exact":
            raise ProviderConfigurationError("adjacency weight must be exact")
        encoded = []
        for selector_slots, candidates, shape in selections:
            values = tuple(
                self._validate_tensor(candidate, "encrypted adjacency candidate")
                for candidate in candidates
            )
            if not selector_slots or len(selector_slots) != len(values):
                raise ProviderConfigurationError("encrypted adjacency selection is not aligned")
            if any(slot < 0 or slot >= prod(selector.shape) for slot in selector_slots):
                raise ProviderConfigurationError("adjacency weight has an invalid tensor slot")
            if any(value.kind != "approx" or value.shape != shape for value in values):
                raise ProviderConfigurationError("encrypted selection candidate mismatch")
            encoded.append((
                list(selector_slots),
                [_ciphertext_dict(value._payload) for value in values],
                list(shape),
            ))
        raw = self._execute(
            self._client.select_batch(
                context=self._public_context_or_raise(),
                selector=_ciphertext_dict(selector._payload),
                selections=encoded,
            )
        )
        if isinstance(raw, dict) and isinstance(raw.get("error"), str):
            raise ProviderConfigurationError(f"ILC selection failed: {raw['error']}")
        payload = _response_payload(raw) if isinstance(raw, dict) else {}
        outputs = payload.get("eval_ciphertexts")
        if not isinstance(outputs, list) or len(outputs) != len(selections):
            raise ProviderConfigurationError("ILC selection batch response is not aligned")
        return tuple(
            ILCEncryptedTensor(self._session.session_id, shape, output)
            for (_, _, shape), output in zip(selections, outputs)
        )

    def decrypt_tensor(self, tensor: ILCEncryptedTensor) -> PlainTensor:
        tensor = self._validate_tensor(tensor, "decrypt_tensor")
        if tensor.kind != "approx":
            raise ProviderConfigurationError("decrypt_tensor requires approximate data ciphertext")
        self._ensure_public_context()
        if self._config.mode is ILCMode.OFFLINE:
            raw = self._execute(
                self._server.decrypt(
                    context=self._secret_context_or_raise(),
                    ciphertext=_ciphertext_dict(tensor._payload),
                )
            )
        else:
            raw = self._execute(
                self._server.decrypt(
                    context=self._public_context_or_raise(),
                    ciphertext=_ciphertext_dict(tensor._payload),
                    handle=_handle_dict(tensor._payload),
                )
            )
        values = _values_from_decrypt(raw)
        scale = float(1 << self._config.scale_bits)
        expected = prod(tensor.shape)
        return PlainTensor(values=tuple(float(value) / scale for value in values[:expected]), shape=tensor.shape)

    def add(self, lhs: ILCEncryptedTensor, rhs: ILCEncryptedTensor) -> ILCEncryptedTensor:
        lhs, rhs = self._validate_pair(lhs, rhs, "add", same_shape=True)
        if lhs.kind != "approx" or rhs.kind != "approx":
            raise ProviderConfigurationError("add requires approximate data ciphertexts")
        self._ensure_public_context()
        if self._config.mode is ILCMode.OFFLINE:
            payload = self._execute(
                self._client.add(
                    context=self._public_context_or_raise(),
                    lhs=_ciphertext_dict(lhs._payload),
                    rhs=_ciphertext_dict(rhs._payload),
                )
            )
        else:
            payload = self._execute(
                self._client.add(
                    context=self._public_context_or_raise(),
                    lhs=_ciphertext_dict(lhs._payload),
                    rhs=_ciphertext_dict(rhs._payload),
                )
            )
        return ILCEncryptedTensor(self._session.session_id, lhs.shape, payload)

    def mul(self, lhs: ILCEncryptedTensor, rhs: ILCEncryptedTensor) -> ILCEncryptedTensor:
        lhs, rhs = self._validate_pair(lhs, rhs, "mul", same_shape=True)
        if lhs.kind != "approx" or rhs.kind != "approx":
            raise ProviderConfigurationError("mul requires approximate data ciphertexts")
        if self._config.mode is ILCMode.OFFLINE:
            payload = self._execute(
                self._client.mul(
                    context=self._public_context_or_raise(),
                    lhs=_ciphertext_dict(lhs._payload),
                    rhs=_ciphertext_dict(rhs._payload),
                )
            )
            return ILCEncryptedTensor(self._session.session_id, lhs.shape, payload)
        raise UnsupportedOperationError(
            "multiplication requires deployment-provided evaluation data and is not available "
            "through this direct tensor interface"
        )

    def gemm(
        self,
        lhs: ILCEncryptedTensor,
        rhs: ILCEncryptedTensor,
        *,
        recursive: bool = True,
    ) -> ILCEncryptedTensor:
        lhs, rhs = self._validate_pair(lhs, rhs, "gemm", same_shape=False)
        if lhs.kind != "approx" or rhs.kind != "approx":
            raise ProviderConfigurationError("gemm requires approximate data ciphertexts")
        if self._config.mode is ILCMode.OFFLINE:
            output_shape = gemm_output_shape(lhs.shape, rhs.shape)
            if output_shape is None:
                raise ProviderConfigurationError(
                    f"GEMM shape mismatch: {lhs.shape} @ {rhs.shape}"
                )
            payload = self._execute(
                self._client.gemm(
                    context=self._public_context_or_raise(),
                    lhs=_ciphertext_dict(lhs._payload),
                    rhs=_ciphertext_dict(rhs._payload),
                )
            )
            return ILCEncryptedTensor(
                self._session.session_id,
                output_shape,
                payload,
            )
        raise UnsupportedOperationError(
            "GEMM requires deployment-provided evaluation data and is not available through "
            "this direct tensor interface"
        )

    def _encrypt_program_tensor(self, tensor: PlainTensor) -> ILCEncryptedTensor:
        self._reserve_payload_slots(prod(tensor.shape))
        self._ensure_public_context()
        values = [int(round(value)) for value in tensor.values]
        if any(value not in (0, 1) for value in values):
            raise ProviderConfigurationError("encrypted program tensor must be binary")
        payload = self._execute(
            self._server.encrypt(
                context=self._secret_context_or_raise(),
                payload=values,
                shape=list(tensor.shape),
                budget_log2=None,
            )
        )
        return ILCEncryptedTensor(self._session.session_id, tensor.shape, payload, "exact")

    def _ensure_public_context(self) -> None:
        if self._public_context is not None:
            return
        if self._config.mode is ILCMode.OFFLINE:
            dimension = self._payload_dims + self._config.redundancy_dims
            metric = list(self._config.metric)
            if not metric:
                raise ProviderConfigurationError("metric must not be empty")
            metric = [metric[index % len(metric)] for index in range(dimension)]
            raw = self._execute(
                self._server.setup(
                    params=self._config.setup_params,
                    secret_metric=metric,
                    payload_dims=self._payload_dims,
                    redundancy_dims=self._config.redundancy_dims,
                    magnitude_bound=self._config.value_bound,
                    metric_encryption=self._config.metric_encryption,
                    allow_experimental=True,
                )
            )
            public_context, context = _split_setup_context(raw)
            self._secret_context = context
        else:
            raw = self._execute(
                self._server.setup(
                    params=self._config.setup_params,
                    payload_dims=self._payload_dims,
                    redundancy_dims=self._config.redundancy_dims,
                    metric_encryption=self._config.metric_encryption,
                    allow_experimental=self._config.allow_experimental,
                )
            )
            public_context = _setup_public_context(raw)
        if public_context is None:
            raise ProviderConfigurationError("ILC setup response did not include public_context")
        self._public_context = public_context

    def _reserve_payload_slots(self, required: int) -> None:
        if required <= 0:
            raise ProviderConfigurationError("payload slot requirement must be positive")
        if self._public_context is not None:
            if required > self._payload_dims:
                raise ProviderConfigurationError(
                    f"tensor requires {required} payload slots but the fixed context has "
                    f"capacity {self._payload_dims}"
                )
            return
        if self._config.payload_dims is not None and required > self._config.payload_dims:
            raise ProviderConfigurationError(
                f"tensor requires {required} payload slots but payload_dims is "
                f"{self._config.payload_dims}"
            )
        self._payload_dims = max(self._payload_dims, required)

    def _public_context_or_raise(self) -> dict[str, Any]:
        if self._public_context is None:
            raise ProviderConfigurationError("ILC provider has no public_context")
        return self._public_context

    def _secret_context_or_raise(self) -> dict[str, Any]:
        if self._secret_context is None:
            raise ProviderConfigurationError("ILC provider has no secret context")
        return self._secret_context

    def _execute(self, op: Any) -> Any:
        try:
            with backend_context(self._kernel, bearer_token=self._bearer_token):
                return execute_route(op)
        except Exception as exc:
            raise ProviderConfigurationError(f"ILC execution failed: {exc}") from exc

    def _validate_pair(
        self,
        lhs: object,
        rhs: object,
        operation: str,
        *,
        same_shape: bool,
    ) -> tuple[ILCEncryptedTensor, ILCEncryptedTensor]:
        return validate_pair(
            lhs,
            rhs,
            provider_id="ilc",
            session_id=self._session.session_id,
            expected_type=ILCEncryptedTensor,
            operation=operation,
            same_shape=same_shape,
        )

    def _validate_tensor(self, tensor: object, operation: str) -> ILCEncryptedTensor:
        return validate_tensor(
            tensor,
            provider_id="ilc",
            session_id=self._session.session_id,
            expected_type=ILCEncryptedTensor,
            operation=operation,
        )

    def _validate_encrypted_program_artifact(
        self,
        program: object,
    ) -> ILCEncryptedProgram:
        if not isinstance(program, ILCEncryptedProgram):
            raise ProviderConfigurationError("expected an ILC adjacency-tensor program")
        if program.session_id != self._session.session_id:
            raise ProviderConfigurationError("encrypted program session mismatch")
        try:
            expected_shapes = validate_encrypted_incidence_metadata(program)
        except Exception as exc:
            raise ProviderConfigurationError(
                f"encrypted program profile metadata is invalid: {exc}"
            ) from exc
        for name, shape in expected_shapes.items():
            tensor = self._validate_tensor(getattr(program, name), f"encrypted {name} tensor")
            if tensor.kind != "exact" or tensor.shape != shape:
                raise ProviderConfigurationError(f"encrypted {name} tensor shape mismatch")
        return program


def _ciphertext_dict(payload: Any) -> dict[str, Any]:
    if hasattr(payload, "to_dict"):
        return payload.to_dict()
    if isinstance(payload, dict):
        if "error" in payload:
            raise ProviderConfigurationError(f"ILC evaluator rejected operation: {payload['error']}")
        response = _response_payload(payload)
        if isinstance(response.get("ciphertext"), dict):
            return response["ciphertext"]
        value = payload.get("eval_ciphertext")
        if isinstance(value, dict):
            return value
        if {"key_id", "params_id", "shape"}.issubset(payload):
            return payload
        raise ProviderConfigurationError(
            "ILC response did not contain an offline ciphertext; "
            f"top-level fields={sorted(map(str, payload))}"
        )
    raise ProviderConfigurationError("ILC ciphertext payload is not serializable")


def _handle_dict(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        response = _response_payload(payload)
        if isinstance(response.get("handle"), dict):
            return response["handle"]
        handle = payload.get("handle")
        if isinstance(handle, dict):
            return handle
    raise ProviderConfigurationError("ILC ciphertext payload has no decrypt handle")


def _setup_public_context(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    if isinstance(raw.get("public_context"), dict):
        return raw["public_context"]
    setup = _response_payload(raw)
    if isinstance(setup.get("public_context"), dict):
        return setup["public_context"]
    return None


def _split_setup_context(raw: Any) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not isinstance(raw, dict):
        return None, None
    setup = _response_payload(raw)
    public = setup.get("public")
    context = setup.get("context")
    if isinstance(public, dict) and isinstance(context, dict):
        return public, context
    return None, None


def _values_from_decrypt(raw: Any) -> list[float | int]:
    if isinstance(raw, dict):
        response = _response_payload(raw)
        if isinstance(response.get("values"), list):
            return response["values"]
        if isinstance(response.get("payload"), list):
            return response["payload"]
        payload = raw.get("payload", raw)
        if isinstance(payload, dict) and isinstance(payload.get("values"), list):
            return payload["values"]
        if isinstance(raw.get("values"), list):
            return raw["values"]
    if isinstance(raw, list):
        return raw
    raise ProviderConfigurationError("ILC decrypt returned unsupported payload")


def _response_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Unwrap a typed TinyChain response without depending on backend type names."""
    payload = raw.get("body", raw)
    if not isinstance(payload, dict):
        return {}
    if len(payload) == 1:
        nested = next(iter(payload.values()))
        if isinstance(nested, dict):
            return nested
    return payload
