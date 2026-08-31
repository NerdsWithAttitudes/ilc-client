from __future__ import annotations

import unittest
import base64
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import json
import tempfile
import types
from unittest.mock import patch

import tinychain as tc
from tinychain.uri import URI

import ilc.runtime as ilc_runtime
from ilc import (
    AbcEvaluation,
    DEFAULT_CLIENT_LIBRARY_ROOT,
    DEFAULT_CLIENT_WASM_PATH,
    DEFAULT_LOCAL_AUTHORITY,
    DEFAULT_SERVER_LIBRARY_ROOT,
    DEFAULT_SERVER_AUTHORITY,
    ENV_TC_TOKEN_HOST,
    ILCClient,
    ILCMode,
    ILCServer,
    evaluate_abc,
    wasm_install,
)


class ContractTests(unittest.TestCase):
    @staticmethod
    def _repo_root() -> Path:
        return Path(__file__).resolve().parents[1]

    def test_default_library_contracts(self) -> None:
        client = ILCClient()
        server = ILCServer()

        self.assertEqual(client.id().path, DEFAULT_CLIENT_LIBRARY_ROOT)
        self.assertEqual(
            [dep.path for dep in client.dependencies],
            [DEFAULT_SERVER_LIBRARY_ROOT],
        )
        self.assertEqual(
            str(client.link()),
            f"{DEFAULT_LOCAL_AUTHORITY}{DEFAULT_CLIENT_LIBRARY_ROOT}",
        )
        self.assertEqual(
            str(server.link()),
            f"{DEFAULT_SERVER_AUTHORITY}{DEFAULT_SERVER_LIBRARY_ROOT}",
        )

    def test_authority_override(self) -> None:
        client = ILCClient(authority=URI.parse("http://127.0.0.1:4100"))
        server = ILCServer(authority=URI.parse("https://example.test"))

        self.assertEqual(
            str(client.link()),
            f"http://127.0.0.1:4100{DEFAULT_CLIENT_LIBRARY_ROOT}",
        )
        self.assertEqual(
            str(server.link()),
            f"https://example.test{DEFAULT_SERVER_LIBRARY_ROOT}",
        )

    def test_wasm_install_rejects_hash_mismatch(self) -> None:
        client = ILCClient()
        with tempfile.TemporaryDirectory() as temp_dir:
            wasm_path = Path(temp_dir) / "cipher_wasm.wasm"
            wasm_path.write_bytes(b"test-bytes")
            with self.assertRaises(ValueError):
                wasm_install(
                    client,
                    bearer_token="stub-token",
                    wasm_path=wasm_path,
                    expected_sha256="0" * 64,
                )

    def test_wasm_install_requires_binary_path(self) -> None:
        with self.assertRaises(FileNotFoundError):
            wasm_install(
                ILCClient(),
                bearer_token="stub-token",
                wasm_path=Path("does-not-exist/cipher_wasm.wasm"),
            )

    def test_wasm_install_normalizes_authorization_header_token(self) -> None:
        client = ILCClient()
        with tempfile.TemporaryDirectory() as temp_dir:
            wasm_path = Path(temp_dir) / "cipher_wasm.wasm"
            wasm_path.write_bytes(b"\0asm")

            class Install:
                status = 204

            with patch("ilc.runtime.tc.install", return_value=Install()) as install:
                result = wasm_install(
                    client,
                    bearer_token="  Bearer signed.jwt.token  ",
                    wasm_path=wasm_path,
                    token_host=DEFAULT_CLIENT_LIBRARY_ROOT,
                    actor_id="ci-test",
                    public_key_b64="falcon-public-key",
                )

        self.assertEqual(result.status, 204)
        token = install.call_args.kwargs["token"]
        self.assertEqual(token.bearer_token, "signed.jwt.token")
        self.assertEqual(token.host, DEFAULT_CLIENT_LIBRARY_ROOT)
        self.assertEqual(token.actor_id, "ci-test")
        self.assertEqual(token.public_key_b64, "falcon-public-key")
        self.assertEqual(token.alg, "falcon512")

    def test_backend_context_uses_explicit_authorization_header(self) -> None:
        with patch("ilc.runtime.tc.backend") as backend:
            with ilc_runtime.backend_context(
                "kernel",
                bearer_token="  Bearer signed.jwt.token  ",
            ):
                pass

        backend.assert_called_once_with(
            "kernel",
            mode="eager",
            headers=[("authorization", "Bearer signed.jwt.token")],
        )

    def test_wasm_install_explains_invalid_bearer_token(self) -> None:
        client = ILCClient()
        with tempfile.TemporaryDirectory() as temp_dir:
            wasm_path = Path(temp_dir) / "cipher_wasm.wasm"
            wasm_path.write_bytes(b"\0asm")

            with patch(
                "ilc.runtime.tc.install",
                side_effect=ValueError("invalid bearer token"),
            ):
                with self.assertRaisesRegex(RuntimeError, "TC_INSTALL_BEARER_TOKEN"):
                    wasm_install(
                        client,
                        bearer_token="bad-token",
                        wasm_path=wasm_path,
                    )

    def test_local_kernel_dependency_failure_is_fail_closed(self) -> None:
        client = ILCClient()
        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch.object(ilc_runtime.tc, "KernelHandle", object, create=True),
                patch(
                    "ilc.runtime.tc.kernel.with_library",
                    side_effect=ValueError("invalid dependency route authority"),
                ),
            ):
                with self.assertRaisesRegex(ValueError, "dependency"):
                    ilc_runtime.build_local_kernel(
                        client,
                        data_dir=Path(temp_dir),
                        token_host=DEFAULT_SERVER_LIBRARY_ROOT,
                        actor_id="ci-test",
                        public_key_b64="cHVi",
                        server_authority=DEFAULT_SERVER_AUTHORITY,
                    )

    def test_local_kernel_uses_falcon512_token_verifier(self) -> None:
        client = ILCClient()
        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch.object(ilc_runtime.tc, "KernelHandle", object, create=True),
                patch(
                    "ilc.runtime.tc.kernel.with_library",
                    return_value="kernel",
                ) as with_library,
            ):
                kernel = ilc_runtime.build_local_kernel(
                    client,
                    data_dir=Path(temp_dir),
                    token_host=DEFAULT_SERVER_LIBRARY_ROOT,
                    actor_id="ci-test",
                    public_key_b64="falcon-public-key",
                )

        self.assertEqual(kernel, "kernel")
        self.assertEqual(with_library.call_args.kwargs["token"].alg, "falcon512")

    def test_example_dry_run(self) -> None:
        out = subprocess.check_output(
            [sys.executable, "examples/abc.py", "--dry-run", "--json"],
            text=True,
        )
        payload = json.loads(out)
        self.assertEqual(
            payload["client_id"],
            DEFAULT_CLIENT_LIBRARY_ROOT,
        )
        self.assertEqual(
            payload["server_route_root"],
            DEFAULT_SERVER_LIBRARY_ROOT,
        )
        self.assertEqual(
            payload["server_link"],
            f"{DEFAULT_SERVER_AUTHORITY}{DEFAULT_SERVER_LIBRARY_ROOT}",
        )
        self.assertEqual(payload["wasm_path"], str(DEFAULT_CLIENT_WASM_PATH))

    def test_bootstrap_uses_pinned_framework_revisions(self) -> None:
        scripts = self._repo_root() / "scripts"
        bootstrap = (scripts / "bootstrap_and_test.sh").read_text(encoding="utf-8")
        revisions = (scripts / "tinychain_revisions.sh").read_text(encoding="utf-8")
        project = (self._repo_root() / "pyproject.toml").read_text(encoding="utf-8")

        self.assertIn('source "$ROOT/scripts/tinychain_revisions.sh"', bootstrap)
        self.assertIn('pip" install "$TINYCHAIN_PY_SPEC"', bootstrap)
        self.assertIn('pip" install -e .', bootstrap)
        self.assertIn("client.git@${TINYCHAIN_CLIENT_REV}", revisions)
        self.assertIn("rjwt.git@${RJWT_REV}", revisions)
        self.assertIn(
            "rjwt.git@6b5874009184b8e949f8149c644a379c526fc896#subdirectory=rjwt-py",
            project,
        )

    def test_ci_mints_bearer_tokens_at_runtime(self) -> None:
        root = self._repo_root()
        workflow = (root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        preflight = (root / ".github" / "workflows" / "preflight.yml").read_text(encoding="utf-8")
        mint_script = (root / "scripts" / "mint_ci_tokens.py").read_text(encoding="utf-8")

        combined_workflows = workflow + "\n" + preflight
        self.assertIn("Mint live smoke bearer tokens", workflow)
        self.assertIn("Mint preflight bearer tokens", preflight)
        self.assertIn("github.event_name != 'pull_request'", workflow)
        self.assertIn("github.ref == 'refs/heads/main'", workflow)
        self.assertIn("github.ref == 'refs/heads/main'", preflight)
        self.assertIn("permissions:\n  contents: read", workflow)
        self.assertIn("permissions:\n  contents: read", preflight)
        self.assertIn("environment: live-smoke", workflow)
        self.assertIn("environment: live-smoke", preflight)
        self.assertIn("persist-credentials: false", combined_workflows)
        self.assertNotIn("actions/checkout@v", combined_workflows)
        self.assertNotIn("actions/setup-python@v", combined_workflows)
        self.assertNotIn("dtolnay/rust-toolchain@stable", combined_workflows)
        self.assertIn("TC_FALCON512_SECRET_KEY_B64", combined_workflows)
        self.assertNotIn("secrets.TC_BEARER_TOKEN", combined_workflows)
        self.assertNotIn("secrets.TC_INSTALL_BEARER_TOKEN", combined_workflows)
        self.assertIn("consume_and_sign", mint_script)
        self.assertIn('print(f"::add-mask::{runtime_token}")', mint_script)
        self.assertIn('print(f"::add-mask::{evaluator_token}")', mint_script)
        self.assertNotIn('os.environ.get("GITHUB_ACTIONS")', mint_script)
        self.assertIn("TC_EVALUATOR_BEARER_TOKEN", mint_script)
        self.assertNotIn("--print-env", mint_script)
        self.assertIn('"--exec"', mint_script)
        self.assertIn("MAX_TTL_SECS = 3600", mint_script)
        public_scripts = "\n".join(
            path.read_text(encoding="utf-8")
            for path in (root / "scripts").iterdir()
            if path.is_file()
        )
        self.assertNotIn("gh secret ", public_scripts)
        self.assertNotIn("gh variable ", public_scripts)

    def test_ci_evaluator_token_is_distinct_and_client_only(self) -> None:
        script_path = self._repo_root() / "scripts" / "mint_ci_tokens.py"
        spec = importlib.util.spec_from_file_location("test_mint_ci_tokens", script_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)

        issued: list[object] = []

        class FakeToken:
            def __init__(self, host, now, ttl, actor, grants):
                self.host = host
                self.grants = grants
                issued.append(self)

        class FakeSigned:
            def __init__(self, label, token):
                self.label = label
                self.token = token

            def jwt(self):
                return self.label

        class FakeActor:
            @classmethod
            def with_keypair(cls, actor, key, algorithm):
                self = cls()
                self.actor = actor
                self.key = key
                self.algorithm = algorithm
                return self

            def sign_token(self, token):
                return FakeSigned(f"signed-{len(issued)}", token)

            def consume_and_sign(self, runtime, host, grants, now):
                token = FakeToken(host, now, 0, self.actor, grants)
                return FakeSigned("install", token)

        fake_rjwt = types.SimpleNamespace(Actor=FakeActor, Token=FakeToken)
        environment = {
            "TC_FALCON512_SECRET_KEY_B64": base64.b64encode(b"secret").decode(),
            "TC_ACTOR_ID": "ilc-ci-bot",
            "TC_TOKEN_HOST": "/lib/applied-physics/ilc_server/0.1.0",
        }
        with patch.dict(sys.modules, {"rjwt": fake_rjwt}), patch.dict(
            "os.environ", environment, clear=True
        ):
            spec.loader.exec_module(module)
            runtime, install, evaluator = module._mint_tokens()
            for invalid_ttl in ("nan", "3601", "1.5"):
                with patch.dict(
                    "os.environ",
                    {**environment, "TC_TOKEN_TTL_SECS": invalid_ttl},
                    clear=True,
                ):
                    with self.assertRaises(SystemExit):
                        module._mint_tokens()

        self.assertEqual(len({runtime, install, evaluator}), 3)
        evaluator_token = issued[-1]
        self.assertEqual(
            evaluator_token.grants,
            {"/lib/applied-physics/ilc_client/0.1.0": 0o700},
        )
        self.assertNotIn(
            "/lib/applied-physics/ilc_server/0.1.0", evaluator_token.grants
        )

        with patch.object(module.os, "execvpe") as execute, patch.dict(
            module.os.environ,
            {
                "TC_FALCON512_SECRET_KEY_B64": "private-key",
                "UNCHANGED": "value",
            },
            clear=True,
        ):
            module._exec_with_tokens(
                ["client", "--argument"], runtime, install, evaluator
            )
        execute.assert_called_once()
        command, arguments, child_environment = execute.call_args.args
        self.assertEqual(command, "client")
        self.assertEqual(arguments, ["client", "--argument"])
        self.assertNotIn("TC_FALCON512_SECRET_KEY_B64", child_environment)
        self.assertEqual(child_environment["TC_BEARER_TOKEN"], runtime)
        self.assertEqual(child_environment["TC_INSTALL_BEARER_TOKEN"], install)
        self.assertEqual(child_environment["TC_EVALUATOR_BEARER_TOKEN"], evaluator)
        self.assertEqual(child_environment["UNCHANGED"], "value")

    def test_generate_keypair_requires_falcon512_rjwt_binding(self) -> None:
        script = (self._repo_root() / "scripts" / "generate_keypair.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn('getattr(rjwt.Actor, "new_falcon512")', script)
        self.assertIn("required dependencies with: pip install -e .", script)

    def test_live_preflight_rejects_common_auth_misconfiguration(self) -> None:
        script = (self._repo_root() / "scripts" / "ci_preflight.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("raw RJWT token", script)
        self.assertIn("TC_ACTOR_ID must not contain '/'", script)
        self.assertIn("expected Falcon-512", script)
        self.assertIn("elif isinstance(custom, dict)", script)
        self.assertIn('required_libs=(client_lib,)', script)
        self.assertIn('forbidden_libs=(token_host,)', script)
        self.assertIn("ILC_OFFLINE_CONFIG_JSON requires", script)
        self.assertIn("structural and scope check only", script)

    def test_live_smoke_download_verifies_before_install(self) -> None:
        script = (self._repo_root() / "scripts" / "ci_live_smoke.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("--proto '=https'", script)
        self.assertIn("--proto-redir '=https'", script)
        self.assertIn("DOWNLOADED_WASM", script)
        self.assertLess(script.index("ACTUAL_SHA256="), script.index('ln -- "$DOWNLOADED_WASM"'))

    def test_live_preflight_enforces_evaluator_scope(self) -> None:
        token_host = "/lib/applied-physics/ilc_server/0.1.0"
        client_lib = "/lib/applied-physics/ilc_client/0.1.0"

        def token(*claims: str) -> str:
            payload = {
                "actor_id": "ilc-ci-bot",
                "iss": token_host,
                "exp": 4_102_444_800,
                "custom": {claim: 0o700 for claim in claims},
            }
            encoded = base64.urlsafe_b64encode(
                json.dumps(payload).encode("utf-8")
            ).decode("ascii").rstrip("=")
            return f"e30.{encoded}.signature"

        with tempfile.TemporaryDirectory() as temp_dir:
            wasm = Path(temp_dir) / "cipher.wasm"
            wasm.write_bytes(b"wasm")
            environment = {
                **os.environ,
                "ILC_ENABLE_LIVE_SMOKE": "1",
                "ILC_INTEGRATION_SERVER": "https://example.test",
                "ILC_CLIENT_WASM_SHA256": "0" * 64,
                "ILC_OFFLINE_CONFIG_JSON": json.dumps(
                    {"setup_params": {}, "value_bound": 1}
                ),
                "ILC_WASM_PATH": str(wasm),
                "TC_BEARER_TOKEN": token(token_host),
                "TC_INSTALL_BEARER_TOKEN": token(token_host, client_lib),
                "TC_EVALUATOR_BEARER_TOKEN": token(client_lib),
                "TC_PUBLIC_KEY_B64": base64.b64encode(b"p" * 1024).decode(),
                "TC_TOKEN_HOST": token_host,
                "TC_ACTOR_ID": "ilc-ci-bot",
            }
            accepted = subprocess.run(
                ["bash", "scripts/ci_preflight.sh"],
                cwd=self._repo_root(),
                env=environment,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(accepted.returncode, 0, accepted.stderr)

            environment["TC_EVALUATOR_BEARER_TOKEN"] = token(client_lib, token_host)
            rejected = subprocess.run(
                ["bash", "scripts/ci_preflight.sh"],
                cwd=self._repo_root(),
                env=environment,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("forbidden library claim", rejected.stderr)

    def test_deferred_add_uses_representative_ciphertext_contract(self) -> None:
        client = ILCClient()
        public_context = {"context_id": [4] * 16, "payload_dims": 2}
        lhs = {"limbs": [[10, 0]], "shape": [2]}
        rhs = {"limbs": [[-3, 0]], "shape": [2]}

        op = client.add(
            context=public_context,
            lhs=lhs,
            rhs=rhs,
        )

        self.assertEqual(op.path, f"{DEFAULT_CLIENT_LIBRARY_ROOT}/chart/add")
        self.assertEqual(op.body["public_context"], public_context)
        self.assertEqual(op.body["rhs_ciphertext"], rhs)
        self.assertNotIn("context", op.body)

    def test_representative_mul_and_gemm_routes_use_ciphertext_contract(self) -> None:
        client = ILCClient()
        public_context = {"context_id": [4] * 16, "payload_dims": 2}
        lhs = {"limbs": [[1, 2]], "shape": [2]}
        rhs = {"limbs": [[3, 4]], "shape": [2]}
        witness = {"limbs": [[0, 0]], "shape": [2]}

        mul = client.mul(
            context=public_context,
            lhs=lhs,
            rhs=rhs,
            witness=witness,
        )
        gemm = client.gemm(
            context=public_context,
            lhs=lhs,
            rhs=rhs,
            witness=witness,
        )

        self.assertEqual(mul.path, f"{DEFAULT_CLIENT_LIBRARY_ROOT}/chart/exact/mul")
        self.assertEqual(gemm.path, f"{DEFAULT_CLIENT_LIBRARY_ROOT}/chart/exact/gemm")
        self.assertEqual(mul.body["public_context"], public_context)
        self.assertEqual(mul.body["lhs_ciphertext"], lhs)
        self.assertEqual(gemm.body["witness"], witness)

    def test_server_encrypt_includes_explicit_public_context(self) -> None:
        server = ILCServer()
        public_context = {"context_id": [1] * 16, "payload_dims": 3}
        op = server.encrypt(
            context=public_context,
            payload=[1, 2, 3],
            shape=[3, 1],
            budget_log2=20,
        )
        self.assertEqual(
            op.path,
            f"{DEFAULT_SERVER_AUTHORITY}{DEFAULT_SERVER_LIBRARY_ROOT}/chart/encrypt",
        )
        self.assertEqual(op.body["public_context"], public_context)
        self.assertEqual(op.body["payload"], [1, 2, 3])
        self.assertEqual(op.body["shape"], [3, 1])

    def test_server_routes_preserve_authority(self) -> None:
        server = ILCServer.for_mode(
            ILCMode.OFFLINE,
            authority=URI.parse("http://127.0.0.1:4310"),
        )

        op = server.setup(
            params={"moduli": [17, 19], "params_id": [3] * 16},
            secret_metric=[3, 5, 7, 11],
            payload_dims=2,
            redundancy_dims=2,
            allow_experimental=True,
        )

        self.assertEqual(
            op.path,
            "http://127.0.0.1:4310"
            f"{DEFAULT_SERVER_LIBRARY_ROOT}/offline/setup",
        )

    def test_secret_routes_require_context_while_offline_eval_uses_public_context(self) -> None:
        public_context = {"context_id": [7] * 16, "payload_dims": 2}
        encrypt_op = ILCServer.for_mode(ILCMode.OFFLINE).encrypt(
            context=public_context,
            payload=[7, 0],
            budget_log2=20,
        )
        self.assertEqual(encrypt_op.body["context"], public_context)

        eval_op = ILCClient.for_mode(ILCMode.OFFLINE).add(
            context=public_context,
            lhs={"opaque": "lhs"},
            rhs={"opaque": "rhs"},
        )
        self.assertEqual(eval_op.body["eval_public"], public_context)
        self.assertNotIn("context", eval_op.body)

    def test_offline_eval_rejects_scale_and_witness_arguments(self) -> None:
        client = ILCClient.for_mode(ILCMode.OFFLINE)
        kwargs = {
            "context": {"context_id": [7] * 16},
            "lhs": {"opaque": "lhs"},
            "rhs": {"opaque": "rhs"},
        }
        with self.assertRaisesRegex(ValueError, "ciphertext metadata"):
            client.add(**kwargs, scale_bits=20)
        with self.assertRaisesRegex(ValueError, "neither scale_bits nor a witness"):
            client.mul(**kwargs, witness={"opaque": "witness"})
        with self.assertRaisesRegex(ValueError, "neither scale_bits nor a witness"):
            client.gemm(**kwargs, scale_bits=20)

    def test_offline_mode_requires_explicit_opt_in(self) -> None:
        with self.assertRaisesRegex(ValueError, "allow_experimental"):
            ILCServer.for_mode(ILCMode.OFFLINE).setup(
                params={"moduli": [17, 19], "params_id": [3] * 16},
                secret_metric=[3, 5, 7, 11],
                payload_dims=2,
                redundancy_dims=2,
            )

    def test_evaluate_abc_returns_expected_result(self) -> None:
        client = ILCClient()
        with patch.object(
            ILCClient,
            "add",
            side_effect=[
                tc.opref.get("/test/add-ab"),
                tc.opref.get("/test/add-neg-c"),
            ],
        ), patch.object(
            tc,
            "execute",
            side_effect=[
                {"ciphertext": {"limbs": [[12.0, 0.0]], "shape": [2]}},
                {"ciphertext": {"limbs": [[9.0, 0.0]], "shape": [2]}},
            ],
        ) as execute_mock:
            result = evaluate_abc(client=client, a=7, b=5, c=3)

        self.assertEqual(execute_mock.call_count, 2)
        self.assertIsInstance(result, AbcEvaluation)
        self.assertEqual(result.recovered, 9)
        self.assertEqual(result.expected, 9)
        self.assertTrue(result.ok)

    def test_no_package_local_http_transport_shim(self) -> None:
        root = self._repo_root()
        src_files = sorted((root / "src").rglob("*.py"))
        self.assertTrue(src_files, "expected Python source files under src/")

        combined = "\n".join(p.read_text(encoding="utf-8") for p in src_files)
        self.assertNotIn("post_json", combined)
        self.assertNotIn("urllib.request", combined)
        self.assertNotIn("urlopen(", combined)

if __name__ == "__main__":
    unittest.main()
