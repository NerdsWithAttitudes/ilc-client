"""Shared provider-side validation and tensor arithmetic helpers."""

from __future__ import annotations

from typing import Any, TypeVar

from ..errors import ProviderCompatibilityError, SessionCompatibilityError, ShapeMismatchError
from ..program import gemm_output_shape
from ..tensors import PlainTensor

_T = TypeVar("_T")


def validate_tensor(
    value: Any,
    *,
    provider_id: str,
    session_id: str,
    expected_type: type[_T],
    operation: str,
) -> _T:
    """Validate provider/session/type metadata and return the typed value."""

    if getattr(value, "provider_id", None) != provider_id:
        raise ProviderCompatibilityError(f"{operation} requires {provider_id} tensor")
    if getattr(value, "session_id", None) != session_id:
        raise SessionCompatibilityError(f"{operation} requires current {provider_id} session")
    if not isinstance(value, expected_type):
        raise ProviderCompatibilityError(f"{operation} requires {expected_type.__name__}")
    return value


def validate_pair(
    lhs: Any,
    rhs: Any,
    *,
    provider_id: str,
    session_id: str,
    expected_type: type[_T],
    operation: str,
    same_shape: bool,
) -> tuple[_T, _T]:
    left = validate_tensor(
        lhs,
        provider_id=provider_id,
        session_id=session_id,
        expected_type=expected_type,
        operation=operation,
    )
    right = validate_tensor(
        rhs,
        provider_id=provider_id,
        session_id=session_id,
        expected_type=expected_type,
        operation=operation,
    )
    if same_shape and left.shape != right.shape:
        raise ShapeMismatchError(f"{operation} requires equal shapes")
    return left, right


def elementwise_plain(
    lhs: PlainTensor,
    rhs: PlainTensor,
    op: str,
) -> PlainTensor:
    if lhs.shape != rhs.shape:
        raise ShapeMismatchError(f"{op} requires equal shapes")
    if op == "add":
        values = tuple(a + b for a, b in zip(lhs.values, rhs.values))
    elif op == "mul":
        values = tuple(a * b for a, b in zip(lhs.values, rhs.values))
    else:
        raise ValueError(f"unsupported elementwise op {op!r}")
    return PlainTensor(values=values, shape=lhs.shape)


def gemm_plain(lhs: PlainTensor, rhs: PlainTensor) -> PlainTensor:
    output_shape = gemm_output_shape(lhs.shape, rhs.shape)
    if output_shape is None:
        raise ShapeMismatchError(f"gemm shape mismatch: {lhs.shape} @ {rhs.shape}")
    lhs_batch, m, k = (1, lhs.shape[0], lhs.shape[1]) if len(lhs.shape) == 2 else lhs.shape
    rhs_batch, _, n = (1, rhs.shape[0], rhs.shape[1]) if len(rhs.shape) == 2 else rhs.shape
    batch = max(lhs_batch, rhs_batch)
    values = []
    for batch_index in range(batch):
        lhs_offset = (0 if lhs_batch == 1 else batch_index) * m * k
        rhs_offset = (0 if rhs_batch == 1 else batch_index) * k * n
        values.extend(
            sum(
                lhs.values[lhs_offset + row * k + idx]
                * rhs.values[rhs_offset + idx * n + col]
                for idx in range(k)
            )
            for row in range(m)
            for col in range(n)
        )
    return PlainTensor(
        values=tuple(values),
        shape=output_shape,
    )
