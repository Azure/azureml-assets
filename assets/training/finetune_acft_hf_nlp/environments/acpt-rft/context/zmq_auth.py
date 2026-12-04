# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""HMAC framing for vLLM rollout ZeroMQ RPC messages."""

import hashlib
import hmac
import ipaddress
import logging
import os
import socket
import ssl
from collections.abc import Iterable
from urllib.parse import urlsplit


_SEQUENCE_SIZE = 8
_KEY_SIZE = 32
_SIGNATURE_SIZE = hashlib.sha256().digest_size
_PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(network)
    for network in (
        "10.0.0.0/8",
        "100.64.0.0/10",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "::1/128",
        "fc00::/7",
        "fe80::/10",
    )
)
logger = logging.getLogger(__name__)


def validate_key(key: bytes) -> None:
    """Validate an HMAC-SHA256 authentication key."""
    if not isinstance(key, bytes):
        raise ValueError("ZeroMQ authentication key must be bytes")
    if len(key) != _KEY_SIZE:
        raise ValueError("ZeroMQ authentication key must be exactly 32 bytes")


def validate_frame_size(max_frame_size: int) -> None:
    """Validate a ZeroMQ frame limit for authenticated messages."""
    if type(max_frame_size) is not int or (
        max_frame_size != -1 and max_frame_size < _SIGNATURE_SIZE
    ):
        raise ValueError("ZeroMQ frame limit must be -1 or at least 32 bytes")


def _is_private_ip(host: str) -> bool:
    if not isinstance(host, str):
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return any(address.version == network.version and address in network for network in _PRIVATE_NETWORKS)


def _is_private_tcp_address(address: str) -> bool:
    try:
        host = urlsplit(address).hostname
    except ValueError:
        return False
    return host is not None and _is_private_ip(host)


def validate_ray_transport_for_addresses(
    addresses: Iterable[str],
) -> ssl.SSLContext | None:
    """Require Ray TLS or an explicitly trusted private TCP transport."""
    tcp_addresses = [address for address in addresses if address.startswith("tcp://")]
    if not tcp_addresses:
        return

    if os.getenv("RAY_USE_TLS", "0").lower() not in ("1", "true"):
        allow_private = os.getenv("VERL_VLLM_ALLOW_PRIVATE_RAY_WITHOUT_TLS", "0").lower() in ("1", "true")
        if allow_private and all(_is_private_tcp_address(address) for address in tcp_addresses):
            logger.warning("Distributing rollout keys over a trusted private Ray network without TLS")
            return
        raise RuntimeError(
            "TCP vLLM rollout RPC requires RAY_USE_TLS=1 or an explicitly trusted private Ray network"
        )

    tls_names = (
        "RAY_TLS_SERVER_CERT",
        "RAY_TLS_SERVER_KEY",
        "RAY_TLS_CA_CERT",
    )
    for name in tls_names:
        path = os.getenv(name)
        if not path or not os.path.isfile(path):
            raise RuntimeError(
                f"TCP vLLM rollout RPC requires readable Ray TLS file {name}"
            )

    try:
        context = ssl.create_default_context(
            cafile=os.environ["RAY_TLS_CA_CERT"]
        )
        context.load_cert_chain(
            os.environ["RAY_TLS_SERVER_CERT"],
            os.environ["RAY_TLS_SERVER_KEY"],
        )
    except (OSError, ssl.SSLError) as exc:
        raise RuntimeError("Invalid Ray TLS credentials") from exc
    return context


def _ray_worker_rpc_address() -> tuple[str, int]:
    # Ray 2.56 exposes the owning core worker address through object ownership.
    import ray
    from ray._private.worker import global_worker
    from ray.core.generated.common_pb2 import Address

    reference = ray.put(None)
    address = Address()
    address.ParseFromString(
        global_worker.core_worker.get_owner_address(reference)
    )
    if not address.ip_address or not address.port:
        raise RuntimeError("Cannot determine the Ray worker RPC address")
    return address.ip_address, address.port


def _verify_ray_tls_identity(certificate: dict, host: str) -> None:
    try:
        expected = ipaddress.ip_address(host)
    except ValueError:
        ssl.match_hostname(certificate, host)
        return
    for kind, value in certificate.get("subjectAltName", ()):
        if kind not in ("DNS", "IP Address"):
            continue
        try:
            if ipaddress.ip_address(value) == expected:
                return
        except ValueError:
            continue
    raise ssl.CertificateError(f"Ray TLS certificate does not match {host}")


def verify_ray_worker_transport(address: str, caller_ip: str | None = None) -> None:
    """Verify the Ray transport before releasing TCP credentials."""
    context = validate_ray_transport_for_addresses([address])
    if context is None:
        if address.startswith("tcp://"):
            if caller_ip is None or not _is_private_ip(caller_ip):
                raise RuntimeError("Ray caller IP address must be private when TLS is disabled")
            host, _ = _ray_worker_rpc_address()
            if not _is_private_ip(host):
                raise RuntimeError("Ray worker RPC address must be private when TLS is disabled")
        return
    host, port = _ray_worker_rpc_address()
    try:
        context.set_alpn_protocols(["h2"])
        context.check_hostname = False
        with socket.create_connection((host, port), timeout=5) as connection:
            with context.wrap_socket(
                connection, server_hostname=host,
            ) as secure:
                _verify_ray_tls_identity(secure.getpeercert(), host)
                # Complete an HTTP/2 exchange so TLS 1.3 client-auth alerts
                # cannot arrive after a successful client-side handshake.
                secure.sendall(
                    b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"
                    b"\x00\x00\x00\x04\x00\x00\x00\x00\x00"
                )
                if not secure.recv(1):
                    raise OSError("Ray RPC TLS listener closed the connection")
    except (OSError, ssl.SSLError) as exc:
        raise RuntimeError(
            "Ray worker RPC must use verified TLS before key distribution"
        ) from exc


def sign_message(
    key: bytes,
    sequence: int,
    payload: bytes,
    direction: str,
    max_frame_size: int = -1,
) -> list[bytes]:
    """Return ZeroMQ frames with the sequence, payload and signature."""
    validate_key(key)
    validate_frame_size(max_frame_size)
    sequence_frame = sequence.to_bytes(_SEQUENCE_SIZE, "big")
    signature = hmac.new(
        key,
        direction.encode("ascii") + b"\x00" + sequence_frame + payload,
        hashlib.sha256,
    ).digest()
    if max_frame_size == -1:
        payload_frames = [payload]
    else:
        payload_frames = [
            payload[offset:offset + max_frame_size]
            for offset in range(0, len(payload), max_frame_size)
        ] or [b""]
    return [sequence_frame, *payload_frames, signature]


def verify_message(
    key: bytes,
    expected_sequence: int,
    frames: list[bytes],
    direction: str,
) -> bytes:
    """Validate signed frames and return payload or raise ValueError."""
    validate_key(key)
    if len(frames) < 3:
        raise ValueError("Invalid authenticated message frame count")

    sequence_frame, *payload_frames, signature = frames
    if (
        len(sequence_frame) != _SEQUENCE_SIZE
        or int.from_bytes(sequence_frame, "big") != expected_sequence
    ):
        raise ValueError("Invalid authenticated message sequence")

    expected_signature = hmac.new(
        key,
        direction.encode("ascii") + b"\x00" + sequence_frame,
        hashlib.sha256,
    )
    for payload_frame in payload_frames:
        expected_signature.update(payload_frame)
    if not hmac.compare_digest(signature, expected_signature.digest()):
        raise ValueError("Invalid authenticated message signature")

    return b"".join(payload_frames)
