# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Bounded image downloads pinned to validated public destinations.

This module is shipped independently with model exports and batch score.
Keep both copies in sync.
"""

import ipaddress
import socket
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import NewConnectionError


MAX_IMAGE_BYTES = 50 * 1024 * 1024
_TRANSITION_NETWORKS = tuple(ipaddress.ip_network(network) for network in (
    "64:ff9b::/96", "64:ff9b:1::/48", "2002::/16", "2001::/32",
))


class UnsafeImageUrl(ValueError):
    """Image URL does not identify an exclusively public HTTP(S) destination."""


def _resolve_image_url(url):
    """Normalize the HTTP authority and validate every resolved address."""
    try:
        if not isinstance(url, str) or any(ord(char) <= 32 or ord(char) == 127 for char in url) or "\\" in url:
            raise UnsafeImageUrl("Invalid image URL.")
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None:
            raise UnsafeImageUrl("Only public HTTP(S) image URLs without credentials are allowed.")
        if "%" in parsed.hostname:
            raise UnsafeImageUrl("Encoded or scoped image hosts are not allowed.")
        if parsed.port is not None and not 0 < parsed.port <= 65535:
            raise UnsafeImageUrl("Invalid image URL port.")
        prepared = requests.Request("GET", url).prepare()
        parsed = urlsplit(prepared.url)
        port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
        if not 0 < port <= 65535:
            raise UnsafeImageUrl("Invalid image URL port.")
        addresses = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
        if not addresses:
            raise UnsafeImageUrl("Image host did not resolve.")
        for family, _, _, _, sockaddr in addresses:
            ip = ipaddress.ip_address(sockaddr[0])
            if (family not in (socket.AF_INET, socket.AF_INET6)
                    or not ip.is_global or ip.is_multicast or ip.is_reserved
                    or str(ip) == "168.63.129.16"
                    or (ip.version == 6 and any(ip in network for network in _TRANSITION_NETWORKS))):
                raise UnsafeImageUrl("Image URLs must resolve exclusively to public addresses.")
        return prepared.url, addresses
    except (ValueError, OSError, requests.RequestException) as exc:
        raise UnsafeImageUrl("Image URL is not permitted or its host could not be resolved.") from exc


class _PinnedAdapter(HTTPAdapter):
    """Keep the original HTTP/TLS authority, but connect only to vetted socket addresses."""

    def __init__(self, addresses):
        self._addresses = addresses
        super().__init__(max_retries=0)

    def init_poolmanager(self, *args, **kwargs):
        """Install per-session connection pools without modifying urllib3 global state."""
        super().init_poolmanager(*args, **kwargs)
        addresses = self._addresses

        class PinnedConnection:
            def _new_conn(self):
                last_error = None
                for family, socktype, proto, _, sockaddr in addresses:
                    sock = None
                    try:
                        sock = socket.socket(family, socktype, proto)
                        sock.settimeout(self.timeout)
                        for option in self.socket_options or ():
                            sock.setsockopt(*option)
                        if self.source_address:
                            sock.bind(self.source_address)
                        # No second DNS lookup: use the exact sockaddr vetted above.
                        sock.connect(sockaddr)
                        return sock
                    except OSError as exc:
                        last_error = exc
                        if sock is not None:
                            sock.close()
                raise NewConnectionError(self, "Unable to connect to the validated image host.") from last_error

        class PinnedHTTPConnection(PinnedConnection, HTTPConnection):
            pass

        class PinnedHTTPSConnection(PinnedConnection, HTTPSConnection):
            pass

        class PinnedHTTPPool(HTTPConnectionPool):
            ConnectionCls = PinnedHTTPConnection

        class PinnedHTTPSPool(HTTPSConnectionPool):
            ConnectionCls = PinnedHTTPSConnection

        self.poolmanager.pool_classes_by_scheme = {
            "http": PinnedHTTPPool,
            "https": PinnedHTTPSPool,
        }


def download_image(url, timeout=30, expected_status=None):
    """Fetch at most 50 MiB, without redirects, proxies, ambient credentials, or DNS rebinding."""
    url, addresses = _resolve_image_url(url)
    with requests.Session() as session:
        # Environment proxies could resolve the hostname again or bypass the destination policy.
        session.trust_env = False
        session.mount(urlsplit(url).scheme + "://", _PinnedAdapter(addresses))
        with session.get(url, allow_redirects=False, stream=True, timeout=timeout) as response:
            if 300 <= response.status_code < 400:
                raise requests.HTTPError("Image URL redirects are not allowed.", response=response)
            response.raise_for_status()
            if expected_status is not None and response.status_code != expected_status:
                raise requests.HTTPError("Unexpected image response status.", response=response)
            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                try:
                    length = int(content_length)
                except ValueError as exc:
                    raise requests.RequestException("Invalid image response length.") from exc
                if length < 0 or length > MAX_IMAGE_BYTES:
                    raise requests.RequestException("Image response exceeds the download size limit.")
            content = bytearray()
            for chunk in response.iter_content(chunk_size=64 * 1024):
                if len(content) + len(chunk) > MAX_IMAGE_BYTES:
                    raise requests.RequestException("Image response exceeds the download size limit.")
                content.extend(chunk)
            return bytes(content)
