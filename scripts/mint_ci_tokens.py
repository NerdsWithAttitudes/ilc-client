#!/usr/bin/env python3
"""Mint short-lived Falcon-512 RJWT tokens for CI.

The protected CI environment supplies the Falcon private key. This script
mints fresh runtime, install, and evaluator tokens inside an approved job,
avoiding expiring bearer-token secrets and keeping evaluator authority separate
from server authority.
"""

from __future__ import annotations

import argparse
import base64
import math
import os
import time


DEFAULT_CLIENT_LIBRARY_ROOT = "/lib/applied-physics/ilc_client/0.1.0"
DEFAULT_TTL_SECS = 3600.0
MAX_TTL_SECS = 3600
MODE_USER_RWX = 0o700


def _env(name: str, *, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if value is None or not value.strip():
        raise SystemExit(f"error: missing required environment variable {name}")
    return value.strip()


def _load_private_key() -> bytes:
    encoded = _env("TC_FALCON512_SECRET_KEY_B64")
    try:
        return base64.b64decode(encoded, validate=True)
    except Exception as exc:
        raise SystemExit(f"error: TC_FALCON512_SECRET_KEY_B64 is not valid base64: {exc}") from exc


def _mint_tokens() -> tuple[str, str, str]:
    try:
        import rjwt
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "error: the pinned TinyChain rjwt-py revision from "
            "scripts/tinychain_revisions.sh is required"
        ) from exc

    actor_id = _env("TC_ACTOR_ID")
    if "/" in actor_id:
        raise SystemExit("error: TC_ACTOR_ID must not contain '/'")

    token_host = _env("TC_TOKEN_HOST").rstrip("/")
    client_lib = (os.environ.get("ILC_CLIENT_LIBRARY_ROOT") or DEFAULT_CLIENT_LIBRARY_ROOT).strip().rstrip("/")
    try:
        ttl_value = float(os.environ.get("TC_TOKEN_TTL_SECS") or DEFAULT_TTL_SECS)
    except ValueError as exc:
        raise SystemExit("error: TC_TOKEN_TTL_SECS must be an integer") from exc
    if not math.isfinite(ttl_value) or not ttl_value.is_integer():
        raise SystemExit("error: TC_TOKEN_TTL_SECS must be a finite integer")
    ttl_secs = int(ttl_value)
    if not 1 <= ttl_secs <= MAX_TTL_SECS:
        raise SystemExit(
            f"error: TC_TOKEN_TTL_SECS must be between 1 and {MAX_TTL_SECS} seconds"
        )

    now = time.time()
    actor = rjwt.Actor.with_keypair(actor_id, _load_private_key(), "falcon512")

    runtime_token = rjwt.Token(
        token_host,
        now,
        ttl_secs,
        actor_id,
        {token_host: MODE_USER_RWX},
    )
    runtime_signed = actor.sign_token(runtime_token)

    install_signed = actor.consume_and_sign(
        runtime_signed,
        token_host,
        {client_lib: MODE_USER_RWX},
        now,
    )

    evaluator_token = rjwt.Token(
        token_host,
        now,
        ttl_secs,
        actor_id,
        {client_lib: MODE_USER_RWX},
    )
    evaluator_signed = actor.sign_token(evaluator_token)

    return runtime_signed.jwt(), install_signed.jwt(), evaluator_signed.jwt()


def _write_github_env(
    runtime_token: str,
    install_token: str,
    evaluator_token: str,
) -> None:
    github_env = os.environ.get("GITHUB_ENV")
    if not github_env:
        raise SystemExit("error: mint_ci_tokens.py is CI-only and requires GITHUB_ENV")

    for name, token in (
        ("TC_BEARER_TOKEN", runtime_token),
        ("TC_INSTALL_BEARER_TOKEN", install_token),
        ("TC_EVALUATOR_BEARER_TOKEN", evaluator_token),
    ):
        if "\n" in token or "\r" in token:
            raise SystemExit(f"error: minted {name} contains a line break")

    print(f"::add-mask::{runtime_token}")
    print(f"::add-mask::{install_token}")
    print(f"::add-mask::{evaluator_token}")
    with open(github_env, "a", encoding="utf-8") as handle:
        handle.write(f"TC_BEARER_TOKEN={runtime_token}\n")
        handle.write(f"TC_INSTALL_BEARER_TOKEN={install_token}\n")
        handle.write(f"TC_EVALUATOR_BEARER_TOKEN={evaluator_token}\n")


def _exec_with_tokens(
    command: list[str],
    runtime_token: str,
    install_token: str,
    evaluator_token: str,
) -> None:
    if not command:
        raise SystemExit("error: --exec requires a command")
    environment = os.environ.copy()
    environment.pop("TC_FALCON512_SECRET_KEY_B64", None)
    environment.update(
        {
            "TC_BEARER_TOKEN": runtime_token,
            "TC_INSTALL_BEARER_TOKEN": install_token,
            "TC_EVALUATOR_BEARER_TOKEN": evaluator_token,
        }
    )
    os.execvpe(command[0], command, environment)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exec",
        dest="command",
        nargs=argparse.REMAINDER,
        help="mint tokens and replace this process with COMMAND without printing them",
    )
    args = parser.parse_args()

    runtime_token, install_token, evaluator_token = _mint_tokens()
    if args.command is not None:
        _exec_with_tokens(
            args.command,
            runtime_token,
            install_token,
            evaluator_token,
        )
    else:
        _write_github_env(runtime_token, install_token, evaluator_token)
        print("minted fresh Falcon-512 CI bearer tokens")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
