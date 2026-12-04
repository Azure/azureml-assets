# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Tests for vLLM rollout ZeroMQ message authentication."""

import ast
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import ipaddress
import os
from pathlib import Path
import socket
import ssl
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from zmq_auth import (
    sign_message,
    validate_ray_transport_for_addresses,
    verify_message,
    verify_ray_worker_transport,
)


class ZmqAuthTests(unittest.TestCase):
    """Validate signing and verification of rollout RPC frames."""

    def test_round_trip(self):
        """A signed message verifies and returns its payload."""
        key = b"k" * 32
        payload = b"serialized request"

        frames = sign_message(key, 0, payload, "request")
        self.assertEqual(
            verify_message(key, 0, frames, "request"),
            payload,
        )

    def test_chunked_payload_round_trip_and_tampering(self):
        """Large payloads use bounded frames without weakening authentication."""
        key = b"k" * 32
        payload = b"multimodal input" * 8
        frames = sign_message(key, 0, payload, "request", max_frame_size=32)

        self.assertGreater(len(frames), 3)
        self.assertTrue(all(len(frame) <= 32 for frame in frames))
        self.assertEqual(verify_message(key, 0, frames, "request"), payload)
        frames[2] = b"x" + frames[2][1:]
        with self.assertRaises(ValueError):
            verify_message(key, 0, frames, "request")

    def test_rejects_tampered_payload(self):
        """A modified payload is rejected."""
        key = b"k" * 32
        frames = sign_message(key, 0, b"serialized request", "request")
        frames[1] = b"tampered request"

        with self.assertRaises(ValueError):
            verify_message(key, 0, frames, "request")

    def test_rejects_replayed_sequence(self):
        """A message with an unexpected sequence is rejected."""
        key = b"k" * 32
        frames = sign_message(key, 0, b"serialized request", "request")

        with self.assertRaises(ValueError):
            verify_message(key, 1, frames, "request")

    def test_rejects_invalid_frame_count(self):
        """A message with the wrong frame count is rejected."""
        with self.assertRaises(ValueError):
            verify_message(b"k" * 32, 0, [b"single frame"], "request")

    def test_rejects_wrong_direction(self):
        """A request signature cannot be reused as a response."""
        key = b"k" * 32
        frames = sign_message(key, 0, b"serialized request", "request")

        with self.assertRaises(ValueError):
            verify_message(key, 0, frames, "response")

    def test_rejects_wrong_key_length(self):
        """An authentication key must be exactly 32 bytes."""
        with self.assertRaises(ValueError):
            sign_message(b"too-short", 0, b"payload", "request")

    def test_rejects_frame_limit_smaller_than_signature(self):
        """Every frame limit must accommodate the authentication signature."""
        with self.assertRaises(ValueError):
            sign_message(b"k" * 32, 0, b"payload", "request", max_frame_size=31)

    def test_tcp_requires_ray_tls(self):
        """TCP worker credentials require Ray TLS configuration."""
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "RAY_USE_TLS"):
                validate_ray_transport_for_addresses(
                    ["tcp://10.0.0.2:1234"]
                )

    def test_tcp_rejects_invalid_ray_tls_files(self):
        """File existence alone does not establish valid TLS credentials."""
        with (
            tempfile.NamedTemporaryFile() as cert,
            tempfile.NamedTemporaryFile() as key,
            tempfile.NamedTemporaryFile() as ca,
        ):
            env = {
                "RAY_USE_TLS": "1",
                "RAY_TLS_SERVER_CERT": cert.name,
                "RAY_TLS_SERVER_KEY": key.name,
                "RAY_TLS_CA_CERT": ca.name,
                "VERL_VLLM_ALLOW_PRIVATE_RAY_WITHOUT_TLS": "1",
            }
            with patch.dict("os.environ", env, clear=True):
                with self.assertRaises(RuntimeError):
                    validate_ray_transport_for_addresses(["tcp://10.0.0.2:1234"])


class RayTlsTests(unittest.TestCase):
    """Verify key release against real TLS and plaintext listeners."""

    @classmethod
    def setUpClass(cls):
        """Create a local test CA and certificate for mutual TLS."""
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.environment = cls._make_environment(
            "ip", x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
        )
        cls.dns_environment = cls._make_environment(
            "dns", x509.DNSName("127.0.0.1"),
        )
        cls.mismatch_environment = cls._make_environment(
            "mismatch", x509.DNSName("127.0.0.2"),
        )

    @classmethod
    def _make_environment(cls, name, alternative_name):
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = x509.Name([
            x509.NameAttribute(NameOID.COMMON_NAME, "rollout-test"),
        ])
        now = datetime.now(timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(subject)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=1))
            .not_valid_after(now + timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=True, path_length=None),
                           critical=True)
            .add_extension(x509.SubjectAlternativeName([
                alternative_name,
            ]), critical=False)
            .sign(key, hashes.SHA256())
        )
        cert_path = Path(cls.directory.name) / f"{name}-cert.pem"
        key_path = Path(cls.directory.name) / f"{name}-key.pem"
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        key_path.write_bytes(key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ))
        return {
            "RAY_USE_TLS": "1",
            "RAY_TLS_SERVER_CERT": str(cert_path),
            "RAY_TLS_SERVER_KEY": str(key_path),
            "RAY_TLS_CA_CERT": str(cert_path),
        }

    @contextmanager
    def listener(self, tls, environment=None, allow_disconnect=False):
        """Serve a TLS or plaintext endpoint without needing GPUs or Ray."""
        environment = environment or self.environment
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(
            environment["RAY_TLS_SERVER_CERT"],
            environment["RAY_TLS_SERVER_KEY"],
        )
        context.load_verify_locations(
            environment["RAY_TLS_CA_CERT"],
        )
        context.verify_mode = ssl.CERT_REQUIRED
        errors = []
        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            server.listen()
            server.settimeout(5)

            def serve():
                try:
                    with server.accept()[0] as connection:
                        connection.settimeout(5)
                        if tls:
                            with context.wrap_socket(
                                connection, server_side=True,
                            ) as secure:
                                if secure.recv(33):
                                    secure.sendall(b"\x00")
                        else:
                            connection.sendall(b"not a TLS listener")
                except (ConnectionAbortedError, ConnectionResetError, ssl.SSLEOFError) as exc:
                    if not allow_disconnect:
                        errors.append(exc)
                except Exception as exc:
                    errors.append(exc)

            thread = threading.Thread(target=serve, daemon=True)
            thread.start()
            try:
                yield server.getsockname()
            finally:
                thread.join(6)
                self.assertFalse(thread.is_alive())
                self.assertEqual(errors, [])

    def credentials(self, address="tcp://127.0.0.1:1234", caller_ip="127.0.0.1"):
        """Load the actual worker key-return method without GPU imports."""
        source = Path(__file__).with_name("vllm_rollout").read_text(
            encoding="utf-8",
        )
        rollout = next(
            node for node in ast.parse(source).body
            if isinstance(node, ast.ClassDef)
            and node.name == "vLLMAsyncRollout"
        )
        method = next(
            node for node in rollout.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "get_zeromq_address"
        )
        namespace = {"verify_ray_worker_transport": verify_ray_worker_transport}
        exec(compile(ast.Module(body=[method], type_ignores=[]),
                     "vllm_rollout", "exec"), namespace)
        worker = SimpleNamespace(
            address=address,
            _zmq_auth_key=b"k" * 32,
            _zmq_max_frame_size=64,
        )
        return namespace["get_zeromq_address"](worker, caller_ip)

    def test_refuses_key_without_tls(self):
        """Key release fails even when the caller uses effective nnodes=1."""
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "RAY_USE_TLS"):
                self.credentials()

    def test_refuses_key_from_plaintext_ray(self):
        """Late TLS settings cannot disguise a plaintext listener."""
        with self.listener(tls=False) as address:
            with (
                patch.dict(os.environ, self.environment, clear=True),
                patch("zmq_auth._ray_worker_rpc_address",
                      return_value=address),
            ):
                with self.assertRaisesRegex(RuntimeError, "verified TLS"):
                    self.credentials()

    def test_releases_key_after_mutual_tls(self):
        """A worker releases its key only after a real verified handshake."""
        with self.listener(tls=True) as address:
            with (
                patch.dict(os.environ, self.environment, clear=True),
                patch("zmq_auth._ray_worker_rpc_address",
                      return_value=address),
            ):
                self.assertEqual(
                    self.credentials(),
                    ("tcp://127.0.0.1:1234", (b"k" * 32).hex(), 64),
                )

    def test_releases_private_key_without_tls_when_allowed(self):
        """Private plaintext Ray is allowed only with the explicit setting."""
        environment = {"VERL_VLLM_ALLOW_PRIVATE_RAY_WITHOUT_TLS": "1"}
        with (
            patch.dict(os.environ, environment, clear=True),
            patch("zmq_auth._ray_worker_rpc_address",
                  return_value=("10.0.0.2", 1234)),
        ):
            self.assertEqual(
                self.credentials("tcp://10.0.0.2:1234", "10.0.0.3"),
                ("tcp://10.0.0.2:1234", (b"k" * 32).hex(), 64),
            )

    def test_refuses_public_rollout_address_without_tls(self):
        """The private-network setting does not allow public rollout IPs."""
        environment = {"VERL_VLLM_ALLOW_PRIVATE_RAY_WITHOUT_TLS": "1"}
        with patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(RuntimeError, "RAY_USE_TLS"):
                self.credentials("tcp://8.8.8.8:1234")

    def test_refuses_public_ray_address_without_tls(self):
        """The Ray worker itself must also use a private IP."""
        environment = {"VERL_VLLM_ALLOW_PRIVATE_RAY_WITHOUT_TLS": "1"}
        with (
            patch.dict(os.environ, environment, clear=True),
            patch("zmq_auth._ray_worker_rpc_address",
                  return_value=("8.8.8.8", 1234)),
        ):
            with self.assertRaisesRegex(RuntimeError, "must be private"):
                self.credentials("tcp://10.0.0.2:1234", "10.0.0.3")

    def test_refuses_public_ray_caller_without_tls(self):
        """A private worker cannot send its key to a public Ray caller."""
        environment = {"VERL_VLLM_ALLOW_PRIVATE_RAY_WITHOUT_TLS": "1"}
        with patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(RuntimeError, "Ray caller IP"):
                self.credentials("tcp://10.0.0.2:1234", "8.8.8.8")

    def test_accepts_ray_dns_ip_san_and_true_tls_flag(self):
        """Ray's DNS-encoded IP SAN and boolean TLS setting are supported."""
        environment = {**self.dns_environment, "RAY_USE_TLS": "true"}
        with self.listener(tls=True, environment=environment) as address:
            with (
                patch.dict(os.environ, environment, clear=True),
                patch("zmq_auth._ray_worker_rpc_address",
                      return_value=address),
            ):
                self.assertEqual(
                    self.credentials(),
                    ("tcp://127.0.0.1:1234", (b"k" * 32).hex(), 64),
                )

    def test_refuses_mismatched_ray_certificate(self):
        """A trusted CA does not permit a certificate for another IP."""
        environment = self.mismatch_environment
        with self.listener(tls=True, environment=environment, allow_disconnect=True) as address:
            with (
                patch.dict(os.environ, environment, clear=True),
                patch("zmq_auth._ray_worker_rpc_address",
                      return_value=address),
            ):
                with self.assertRaisesRegex(RuntimeError, "verified TLS") as error:
                    self.credentials()
                self.assertIsInstance(error.exception.__cause__, ssl.CertificateError)
                self.assertIn("does not match 127.0.0.1", str(error.exception.__cause__))

    def test_ipc_does_not_require_ray_tls(self):
        """Local IPC preserves its existing behavior without TLS settings."""
        with patch.dict(os.environ, {}, clear=True):
            verify_ray_worker_transport("ipc:///tmp/rollout-test.ipc")


if __name__ == "__main__":
    unittest.main()
