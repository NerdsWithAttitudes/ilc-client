"""Stable public identities and deployment descriptors for benchmarks."""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field

from .errors import BenchmarkConfigurationError

ILC_OFFLINE_ROUTE_CONTRACT_ID = "ilc-offline-evaluator-v1"
REFERENCE_ILC_SERVER_BUILD_REVISION = (
    "5a6901a3e88b4e99ec120db1081dbcfa9b86c407"
)
ILC_OFFLINE_CONFIG_ENV = "ILC_OFFLINE_CONFIG_JSON"


@dataclass(frozen=True)
class OfflineBenchmarkProfile:
    """Resolved deployment descriptor consumed by the offline adapter."""

    route_contract_id: str
    profile_id: str
    server_build_revision: str
    setup_params: Mapping[str, object] = field(repr=False)
    value_bound: int


def offline_benchmark_profile_from_mapping(
    config: Mapping[str, object],
) -> OfflineBenchmarkProfile:
    """Validate a deployment descriptor without choosing its source."""

    route_contract_id = config.get("route_contract_id")
    if route_contract_id != ILC_OFFLINE_ROUTE_CONTRACT_ID:
        raise BenchmarkConfigurationError(
            f"{ILC_OFFLINE_CONFIG_ENV} route_contract_id must be "
            f"{ILC_OFFLINE_ROUTE_CONTRACT_ID!r}"
        )

    profile_id = config.get("profile_id")
    if not isinstance(profile_id, str) or not profile_id.strip():
        raise BenchmarkConfigurationError(
            f"{ILC_OFFLINE_CONFIG_ENV} requires a non-empty profile_id"
        )

    revision = config.get("server_build_revision")
    if not isinstance(revision, str) or len(revision) != 40 or any(
        character not in "0123456789abcdef" for character in revision
    ):
        raise BenchmarkConfigurationError(
            f"{ILC_OFFLINE_CONFIG_ENV} requires a 40-character lowercase hexadecimal "
            "server_build_revision"
        )
    setup_params = config.get("setup_params")
    if not isinstance(setup_params, dict):
        raise BenchmarkConfigurationError(
            f"{ILC_OFFLINE_CONFIG_ENV} requires an object-valued setup_params"
        )

    value_bound = config.get("value_bound")
    if (
        not isinstance(value_bound, int)
        or isinstance(value_bound, bool)
        or value_bound <= 0
    ):
        raise BenchmarkConfigurationError(
            f"{ILC_OFFLINE_CONFIG_ENV} requires a positive integer value_bound"
        )

    return OfflineBenchmarkProfile(
        route_contract_id=route_contract_id,
        profile_id=profile_id.strip(),
        server_build_revision=revision,
        setup_params=dict(setup_params),
        value_bound=value_bound,
    )


def offline_benchmark_profile_from_json(raw: str) -> OfflineBenchmarkProfile:
    """Parse and validate one serialized offline deployment descriptor."""

    try:
        config = json.loads(raw)
    except json.JSONDecodeError as cause:
        raise BenchmarkConfigurationError(
            f"{ILC_OFFLINE_CONFIG_ENV} is not valid JSON"
        ) from cause
    if not isinstance(config, dict):
        raise BenchmarkConfigurationError(
            f"{ILC_OFFLINE_CONFIG_ENV} must contain a JSON object"
        )
    return offline_benchmark_profile_from_mapping(config)


def load_offline_benchmark_profile(
    environ: Mapping[str, str] | None = None,
) -> OfflineBenchmarkProfile:
    """Resolve the profile from the sole currently supported configuration source."""

    source = os.environ if environ is None else environ
    raw = source.get(ILC_OFFLINE_CONFIG_ENV)
    if not raw:
        raise BenchmarkConfigurationError(
            f"ILC benchmark requires the deployment-supplied {ILC_OFFLINE_CONFIG_ENV}"
        )
    return offline_benchmark_profile_from_json(raw)
