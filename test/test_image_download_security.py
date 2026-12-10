# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Offline transport regressions for independently shipped image downloaders."""

import importlib.util
import io
import socket
import ssl
from pathlib import Path

import pytest
import requests
import urllib3.connection


ROOT = Path(__file__).resolve().parents[1]
DOWNLOADERS = [
    ROOT / "assets/training/model_management/src/azureml/model/mgmt/processors/common/image_download.py",
    ROOT / "assets/batch_score/components/driver/src/batch_score/common/image_download.py",
]
PUBLIC_IP = "93.184.216.34"
PUBLIC_IPV6 = "2606:4700:4700::1111"


@pytest.fixture(params=DOWNLOADERS, ids=["vision", "batch-score"])
def downloader(request):
    """Load each shipped implementation without importing unrelated model dependencies."""
    spec = importlib.util.spec_from_file_location("image_download_under_test", request.param)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    """Fail closed if a test forgets to mock DNS or socket creation."""
    def fail(*args, **kwargs):
        raise AssertionError("Unexpected network access")

    monkeypatch.setattr(socket, "getaddrinfo", fail)
    monkeypatch.setattr(socket, "socket", fail)


def address_info(ip, port=80):
    """Construct a resolver answer for either IP family."""
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    address = (ip, port, 0, 0) if family == socket.AF_INET6 else (ip, port)
    return family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", address


class FakeSocket:
    """Serve an HTTP response through the actual Requests/urllib3 transport."""

    def __init__(self, response):
        self.response = response
        self.connections = []
        self.sent = b""
        self.timeout = None
        self.closed = False

    def connect(self, address):
        """Record the exact socket address selected by the downloader."""
        self.connections.append(address)

    def settimeout(self, timeout):
        """Record the transport timeout."""
        self.timeout = timeout

    def setsockopt(self, *args):
        """Accept urllib3 socket options."""

    def sendall(self, data):
        """Capture the outgoing HTTP request."""
        self.sent += bytes(data)

    def makefile(self, *args, **kwargs):
        """Return the simulated HTTP response."""
        return io.BytesIO(self.response)

    def close(self):
        """Record transport cleanup."""
        self.closed = True


def install_transport(monkeypatch, response, ip=PUBLIC_IP):
    """Make DNS rebind after validation; any actual connection remains fully offline."""
    resolutions = []
    sockets = []

    def resolve(host, port, **kwargs):
        resolutions.append((host, port))
        return [address_info(ip if len(resolutions) == 1 else "127.0.0.1", port)]

    def make_socket(*args, **kwargs):
        sock = FakeSocket(response)
        sockets.append(sock)
        return sock

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(socket, "socket", make_socket)
    return resolutions, sockets


@pytest.mark.parametrize("ip", [
    "127.0.0.1", "10.0.0.1", "172.16.0.1", "192.168.1.1",
    "169.254.169.254", "0.0.0.0", "224.0.0.1", "240.0.0.1",
    "100.64.0.1", "168.63.129.16", "::1", "::", "fe80::1",
    "fc00::1", "ff02::1", "::ffff:127.0.0.1", "2001:db8::1",
    "64:ff9b::a00:1", "2002:0a00:0001::1",
])
def test_non_public_answers_are_rejected(downloader, monkeypatch, ip):
    """No connection is attempted for direct, mixed, or IPv6 non-public answers."""
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: [
        address_info(PUBLIC_IP), address_info(ip),
    ])
    with pytest.raises(downloader.UnsafeImageUrl):
        downloader.download_image("https://images.example/image.png")


@pytest.mark.parametrize("url", [
    "file:///image.png", "ftp://images.example/image.png", "//images.example/image.png",
    "https:///image.png", "http://", "https://[::1", "https://images.example:invalid/image",
    "https://images.example:0/image",
    "https://images.example:65536/image", "https://user:password@images.example/image",
    "https://images.example\\@127.0.0.1/image", "https://images.example/\r\nHost:localhost",
    " https://images.example/image", "https://%31%32%37.0.0.1/image", "http://[fe80::1%25eth0]/",
])
def test_invalid_urls_fail_before_dns(downloader, url):
    """Reject ambiguous authorities, credentials, malformed ports, and unsupported schemes."""
    with pytest.raises(downloader.UnsafeImageUrl):
        downloader.download_image(url)


@pytest.mark.parametrize("host", ["127.1", "2130706433", "0x7f000001", "0177.0.0.1"])
def test_alternate_numeric_hosts_use_resolved_address_policy(downloader, monkeypatch, host):
    """OS-supported numeric hostname spellings cannot bypass destination validation."""
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: [address_info("127.0.0.1")])
    with pytest.raises(downloader.UnsafeImageUrl):
        downloader.download_image(f"http://{host}/image.png")


def test_resolution_failure_is_rejected(downloader, monkeypatch):
    """Empty and failed lookups do not reach the transport."""
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: [])
    with pytest.raises(downloader.UnsafeImageUrl):
        downloader.download_image("https://images.example/image")

    def fail(*args, **kwargs):
        raise socket.gaierror("No address")

    monkeypatch.setattr(socket, "getaddrinfo", fail)
    with pytest.raises(downloader.UnsafeImageUrl):
        downloader.download_image("https://images.example/image")


@pytest.mark.parametrize("ip", [PUBLIC_IP, PUBLIC_IPV6])
def test_real_transport_pins_dns_and_preserves_authority(downloader, monkeypatch, ip):
    """Requests connects to the validated sockaddr, never a rebound DNS result or env proxy."""
    resolutions, sockets = install_transport(
        monkeypatch, b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nimage", ip)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:8080")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:8080")
    monkeypatch.setenv("NETRC", "must-not-read-netrc")
    assert downloader.download_image("http://images.example:8081/image?version=1", timeout=7) == b"image"
    assert resolutions == [("images.example", 8081)]
    assert len(sockets) == 1
    assert sockets[0].connections == [address_info(ip, 8081)[4]]
    assert b"Host: images.example:8081\r\n" in sockets[0].sent
    assert b"GET /image?version=1 HTTP/1.1\r\n" in sockets[0].sent
    assert sockets[0].timeout == 7
    assert sockets[0].closed


def test_https_retains_hostname_and_certificate_verification(downloader, monkeypatch):
    """IP pinning does not replace SNI or disable certificate checks."""
    resolutions, sockets = install_transport(
        monkeypatch, b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nimage")
    tls_options = []

    def wrap_socket(*args, **kwargs):
        tls_options.append(kwargs)
        sock = kwargs["sock"]
        sock.getpeercert = lambda **kwargs: {"subjectAltName": (("DNS", "images.example"),)}
        return sock

    monkeypatch.setattr(urllib3.connection, "ssl_wrap_socket", wrap_socket)
    assert downloader.download_image("https://images.example/image") == b"image"
    assert resolutions == [("images.example", 443)]
    assert sockets[0].connections == [(PUBLIC_IP, 443)]
    assert tls_options[0]["server_hostname"] == "images.example"
    assert tls_options[0]["ssl_context"].verify_mode == ssl.CERT_REQUIRED


@pytest.mark.parametrize("status", [300, 301, 302, 303, 304, 307, 308])
def test_redirect_never_causes_second_request(downloader, monkeypatch, status):
    """The actual Requests redirect machinery never gets to fetch a second destination."""
    resolutions, sockets = install_transport(monkeypatch, (
        f"HTTP/1.1 {status} Redirect\r\nLocation: http://127.0.0.1/private\r\n"
        "Content-Length: 0\r\n\r\n"
    ).encode())
    with pytest.raises(requests.HTTPError, match="redirects"):
        downloader.download_image("http://images.example/image")
    assert resolutions == [("images.example", 80)]
    assert len(sockets) == 1
    assert sockets[0].connections == [(PUBLIC_IP, 80)]
    assert sockets[0].closed


@pytest.mark.parametrize("headers,body", [
    (b"Content-Length: 999\r\n", b""),
    (b"", b"0123456789"),
    (b"Transfer-Encoding: chunked\r\n", b"a\r\n0123456789\r\n0\r\n\r\n"),
])
def test_bounded_downloads(downloader, monkeypatch, headers, body):
    """Enforce the streamed byte cap even when length is missing or transfer is chunked."""
    monkeypatch.setattr(downloader, "MAX_IMAGE_BYTES", 5)
    _, sockets = install_transport(monkeypatch, b"HTTP/1.1 200 OK\r\n" + headers + b"\r\n" + body)
    with pytest.raises(requests.RequestException, match="size limit"):
        downloader.download_image("http://images.example/image")
    assert sockets[0].closed


def test_download_limit_counts_decompressed_bytes(downloader, monkeypatch):
    """Compressed responses cannot bypass the body limit."""
    import gzip

    monkeypatch.setattr(downloader, "MAX_IMAGE_BYTES", 50)
    body = gzip.compress(b"x" * 100)
    install_transport(monkeypatch, b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\n\r\n" + body)
    with pytest.raises(requests.RequestException, match="size limit"):
        downloader.download_image("http://images.example/image")


def test_expected_status_preserves_vesta_contract(downloader, monkeypatch):
    """Vesta continues to reject even successful HTTP statuses other than 200."""
    install_transport(monkeypatch, b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n")
    with pytest.raises(requests.HTTPError, match="status"):
        downloader.download_image("http://images.example/image", expected_status=200)
