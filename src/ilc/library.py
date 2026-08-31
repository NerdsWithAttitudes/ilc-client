from __future__ import annotations

from enum import Enum
from typing import Any

import tinychain.executor as tc_executor
from tinychain.library import Library
from tinychain.opref import OpRef, get as op_get, post as op_post
from tinychain.uri import URI

from .config import (
    DEFAULT_LOCAL_AUTHORITY,
    DEFAULT_SERVER_AUTHORITY,
    DEFAULT_SERVER_LIBRARY_ROOT,
    DEFAULT_VERSION,
    CLIENT_NAME,
    PUBLISHER,
    SERVER_NAME,
)

def _maybe_execute(op: OpRef) -> object:
    executor = tc_executor.try_current()
    if executor is not None and executor.is_eager():
        return executor.execute(op)
    return op


def _library_route(library: Library, path: str) -> URI:
    base = library.link()
    suffix = path.strip("/")
    route_path = f"{base.path.rstrip('/')}/{suffix}" if suffix else base.path
    return URI(
        path=route_path,
        scheme=base.scheme,
        host=base.host,
        port=base.port,
    )


class ILCMode(str, Enum):
    """Select one ILC execution profile for the lifetime of a wrapper."""

    STANDARD = "standard"
    OFFLINE = "offline"


class ILCServer(Library):
    """Remote ILC server wrapper for authenticated encrypt/decrypt routes."""

    publisher = PUBLISHER
    resource_name = SERVER_NAME
    version = DEFAULT_VERSION
    authority = URI.parse(DEFAULT_SERVER_AUTHORITY)
    @property
    def mode(self) -> ILCMode:
        return getattr(self, "_ilc_mode", ILCMode.STANDARD)

    @classmethod
    def for_mode(
        cls,
        mode: ILCMode | str,
        *,
        authority: URI | None = None,
    ) -> "ILCServer":
        instance = cls(authority=authority)
        instance._ilc_mode = ILCMode(mode)
        return instance

    @property
    def route_root(self) -> str:
        return self.id().path

    def _post(self, path: str, body: dict[str, Any]) -> object:
        route = _library_route(self, path)
        return _maybe_execute(op_post(route.absolute(), body=body))

    def setup(
        self,
        *,
        params: dict[str, Any],
        payload_dims: int,
        redundancy_dims: int = 0,
        representative_dims: int | None = None,
        metric_policy: str = "public-client-default",
        admitted_ops: list[str] | None = None,
        payload_budget_log2: int | None = None,
        metric_encryption: str = "aes256",
        allow_experimental: bool = False,
        secret_metric: list[int] | None = None,
        magnitude_bound: int = (1 << 62) - 1,
        salt_hex: str | None = None,
    ) -> object:
        if metric_encryption not in {"aes256", "hha5"}:
            raise ValueError("metric_encryption must be 'aes256' or 'hha5'")
        if metric_encryption == "hha5" and not allow_experimental:
            raise ValueError("hha5 requires allow_experimental=True")
        if self.mode is ILCMode.OFFLINE:
            if not allow_experimental:
                raise ValueError(
                    "offline ILC has no IND-CPA claim and requires allow_experimental=True"
                )
            if not secret_metric:
                raise ValueError("offline ILC setup requires secret_metric")
            return self._post(
                "/offline/setup",
                {
                    "params": params,
                    "secret_metric": secret_metric,
                    "payload_dims": payload_dims,
                    "redundancy_dims": redundancy_dims,
                    "magnitude_bound": magnitude_bound,
                    "salt_hex": salt_hex,
                    "metric_encryption": metric_encryption,
                    "allow_experimental": True,
                },
            )

        body: dict[str, object] = {
            "params": params,
            "payload_dims": payload_dims,
            "representative_dims": representative_dims or payload_dims + redundancy_dims,
            "metric_policy": metric_policy,
            "admitted_ops": admitted_ops or ["add"],
            "metric_encryption": metric_encryption,
            "allow_experimental": allow_experimental,
        }
        if payload_budget_log2 is not None:
            body["payload_budget_log2"] = payload_budget_log2
        return self._post("/chart/setup", body)

    def encrypt(
        self,
        *,
        context: dict[str, Any],
        payload: list[int],
        shape: list[int] | None = None,
        budget_log2: int | None = None,
        scale_bits: int | None = None,
    ) -> object:
        context_field = "context" if self.mode is ILCMode.OFFLINE else "public_context"
        body: dict[str, object] = {context_field: context, "payload": payload}
        if shape is not None:
            body["shape"] = shape
        if budget_log2 is not None:
            body["budget_log2"] = budget_log2
        if scale_bits is not None:
            body["scale_bits"] = scale_bits
        route = "/offline/encrypt" if self.mode is ILCMode.OFFLINE else "/chart/encrypt"
        return self._post(route, body)

    def decrypt(
        self,
        *,
        context: dict[str, Any],
        ciphertext: dict[str, Any],
        handle: dict[str, Any] | None = None,
    ) -> object:
        if self.mode is ILCMode.OFFLINE:
            return self._post(
                "/offline/decrypt",
                {"context": context, "ciphertext": ciphertext},
            )
        if handle is None:
            raise ValueError("decrypt requires handle")
        return self._post(
            "/chart/decrypt",
            {
                "public_context": context,
                "ciphertext": ciphertext,
                "handle": handle,
            },
        )

    def record_eval(
        self,
        *,
        public_context: dict[str, Any],
        op: str,
        input_handles: list[dict[str, Any]],
    ) -> object:
        return self._post(
            "/chart/record_eval",
            {
                "public_context": public_context,
                "op": op,
                "input_handles": input_handles,
            },
        )


class ILCClient(Library):
    """Local ILC evaluator wrapper for ciphertext-domain add/mul/gemm routes."""

    publisher = PUBLISHER
    resource_name = CLIENT_NAME
    version = DEFAULT_VERSION
    dependencies = (URI.parse(DEFAULT_SERVER_LIBRARY_ROOT),)
    authority = URI.parse(DEFAULT_LOCAL_AUTHORITY)
    @property
    def mode(self) -> ILCMode:
        return getattr(self, "_ilc_mode", ILCMode.STANDARD)

    @classmethod
    def for_mode(
        cls,
        mode: ILCMode | str,
        *,
        authority: URI | None = None,
    ) -> "ILCClient":
        instance = cls(authority=authority)
        instance._ilc_mode = ILCMode(mode)
        return instance

    def bind_server(
        self,
        server: ILCServer | URI | str | None = None,
    ) -> "ILCClient":
        if server is None:
            self.ilc_server = ILCServer.for_mode(self.mode)
        elif isinstance(server, ILCServer):
            if server.mode is not self.mode:
                raise ValueError("client and server modes must match")
            self.ilc_server = server
        elif isinstance(server, URI):
            self.ilc_server = ILCServer.for_mode(self.mode, authority=server)
        else:
            self.ilc_server = ILCServer.for_mode(
                self.mode,
                authority=URI.parse(server),
            )
        return self

    @property
    def route_root(self) -> str:
        return self.id().path

    def _get(self, path: str, body: dict[str, Any]) -> object:
        return _maybe_execute(op_get(f"{self.route_root}{path}", body=body))

    def add(
        self,
        *,
        context: dict[str, Any],
        lhs: dict[str, Any],
        rhs: dict[str, Any],
        scale_bits: int | None = None,
    ) -> object:
        if self.mode is ILCMode.OFFLINE:
            if scale_bits is not None:
                raise ValueError("offline add derives scale from ciphertext metadata")
            return self._get(
                "/offline/add",
                {"eval_public": context, "eval_lhs": lhs, "eval_rhs": rhs},
            )
        return self._get(
            "/chart/add",
            {
                "public_context": context,
                "lhs_ciphertext": lhs,
                "rhs_ciphertext": rhs,
            },
        )

    def mul(
        self,
        *,
        context: dict[str, Any],
        lhs: dict[str, Any],
        rhs: dict[str, Any],
        witness: dict[str, Any] | None = None,
        scale_bits: int | None = None,
    ) -> object:
        if self.mode is ILCMode.OFFLINE:
            if scale_bits is not None or witness is not None:
                raise ValueError("offline mul accepts neither scale_bits nor a witness")
            return self._get(
                "/offline/mul",
                {"eval_public": context, "eval_lhs": lhs, "eval_rhs": rhs},
            )
        if scale_bits is not None:
            return self._get(
                "/chart/approx/mul",
                {
                    "public_context": context,
                    "lhs_approx": lhs,
                    "rhs_approx": rhs,
                    "witness_approx": witness,
                },
            )
        return self._get(
            "/chart/exact/mul",
            {
                "public_context": context,
                "lhs_ciphertext": lhs,
                "rhs_ciphertext": rhs,
                "witness": witness,
            },
        )

    def gemm(
        self,
        *,
        context: dict[str, Any],
        lhs: dict[str, Any],
        rhs: dict[str, Any],
        witness: dict[str, Any] | None = None,
        scale_bits: int | None = None,
    ) -> object:
        if self.mode is ILCMode.OFFLINE:
            if scale_bits is not None or witness is not None:
                raise ValueError("offline gemm accepts neither scale_bits nor a witness")
            return self._get(
                "/offline/gemm",
                {"eval_public": context, "eval_lhs": lhs, "eval_rhs": rhs},
            )
        if scale_bits is not None:
            return self._get(
                "/chart/approx/gemm",
                {
                    "public_context": context,
                    "lhs_approx": lhs,
                    "rhs_approx": rhs,
                    "witness_approx": witness,
                },
            )
        return self._get(
            "/chart/exact/gemm",
            {
                "public_context": context,
                "lhs_ciphertext": lhs,
                "rhs_ciphertext": rhs,
                "witness": witness,
            },
        )

    def select_batch(
        self,
        *,
        context: dict[str, Any],
        selector: dict[str, Any],
        selections: list[tuple[list[int], list[dict[str, Any]], list[int]]],
    ) -> object:
        if self.mode is not ILCMode.OFFLINE:
            raise ValueError("select_batch is supported only in offline mode")
        encoded_selections = []
        for selector_slots, candidates, shape in selections:
            encoded_selections.append({
                "selector_slots": selector_slots,
                "candidates": candidates,
                "shape": shape,
            })
        return self._get(
            "/offline/select",
            {
                "eval_selection": {
                    "public": context,
                    "selector": selector,
                    "selections": encoded_selections,
                }
            },
        )
