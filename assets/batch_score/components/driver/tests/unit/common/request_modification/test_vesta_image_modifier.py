# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""This file contains unit tests for vesta image modifier."""

import os
from pathlib import Path
from urllib.parse import urlparse
from unittest.mock import patch

import pytest
from mock import MagicMock

from src.batch_score.common.request_modification.modifiers.vesta_image_encoder import (
    FolderNotMounted,
    ImageEncoder,
    UnsafeUrl,
    UnsuccessfulUrlResponse,
    VestaImageModificationException,
)
from src.batch_score.common.request_modification.modifiers.vesta_image_modifier import (
    VestaImageModifier,
)
from tests.fixtures.vesta_image_modifier import (
    MOCKED_BINARY_FROM_FILE,
    MOCKED_BINARY_FROM_URL,
)


def test_vesta_payload_type():
    """Test vesta payload tpye."""
    assert VestaImageModifier.vesta_payload_type(request_obj={"transcript": []}) == "transcript"
    assert VestaImageModifier.vesta_payload_type(request_obj={"prompt": []}) == "prompt"
    assert VestaImageModifier.vesta_payload_type(request_obj={"foobar123": []}) is None
    assert VestaImageModifier.vesta_payload_type(request_obj={"prompt": [], "transcript": []}) is None


def test_is_vesta_payload():
    """Test is vesta payload."""
    assert VestaImageModifier.is_vesta_payload(request_obj={"prompt": [{"type": "text", "data": "foobar"}]}) is True
    assert VestaImageModifier.is_vesta_payload(
        request_obj={"transcript": [{"type": "text", "data": "foobar"}]}) is True
    assert VestaImageModifier.is_vesta_payload(
        request_obj={"transcript": [{"type": "text", "data": "foobar"}, {"hello": "world"}]}) is False
    assert VestaImageModifier.is_vesta_payload(request_obj={"transcript": [{"hello": "world"}]}) is False
    assert VestaImageModifier.is_vesta_payload(request_obj={"prompt": [{"hello": "world"}]}) is False
    assert VestaImageModifier.is_vesta_payload(request_obj={"invalid": [{"hello": "world"}]}) is False


def test_modify(mock_get_logger, make_vesta_image_modifier, mock__b64_from_url):
    """Test modify."""
    vesta_request_obj = {
        "transcript": [
            {
                "type": "text",
                "data": "This is just a test. These aren't even images"
            },
            {
                "type": "image",
                "data": "ImageUrl!https://fake.url"
            },
            {
                "type": "image",
                "data": "ImageUrl!https://another.fake.url"
            },
            {
                "type": "image",
                "data": "/9j/4AAQSkZJRgABAQAAAQABAAD/"
            },
            {
                "type": "image_hr",
                "data": "/9j/4AAQSkZJRgABAQAAAQABAAD/"
            },
            {
                "type": "text",
                "data": "End of the test"
            }]}
    vesta_image_modifier: VestaImageModifier = make_vesta_image_modifier()

    modified_request_obj = vesta_image_modifier.modify(request_obj=vesta_request_obj)

    # Assert the two URLs were called
    assert any("fake.url" in urlparse(url).hostname for url in mock__b64_from_url)
    assert any("another.fake.url" in urlparse(url).hostname for url in mock__b64_from_url)

    # Assert modifications are correct
    assert modified_request_obj["transcript"][1]["data"] == MOCKED_BINARY_FROM_URL
    assert modified_request_obj["transcript"][2]["data"] == MOCKED_BINARY_FROM_URL
    assert modified_request_obj["transcript"][3]["data"] == "/9j/4AAQSkZJRgABAQAAAQABAAD/"
    assert modified_request_obj["transcript"][4]["data"] == "/9j/4AAQSkZJRgABAQAAAQABAAD/"


def test_modify_invalid_image(mock_get_logger, make_vesta_image_modifier, mock_encode_b64):
    """Test modify invalid image."""
    vesta_request_obj = {"transcript": [{"type": "image", "data": "invalid_data"}]}
    vesta_image_modifier: VestaImageModifier = make_vesta_image_modifier()

    mock_encode_b64["exception"] = FolderNotMounted()
    with pytest.raises(VestaImageModificationException):
        vesta_image_modifier.modify(vesta_request_obj)

    mock_encode_b64["exception"] = Exception()
    with pytest.raises(VestaImageModificationException):
        vesta_image_modifier.modify(vesta_request_obj)


def test_encode_b64_file(mock_get_logger, make_image_encoder, mock__b64_from_file):
    """Test encode b64 file."""
    path_prefix = "E:/fake/folder/"
    image_encoder: ImageEncoder = make_image_encoder(image_input_folder_str=path_prefix)

    image_target = "target.png"
    image_data = f"ImageFile!{image_target}"
    encoding = image_encoder.encode_b64(image_data=image_data)

    assert encoding == MOCKED_BINARY_FROM_FILE
    assert mock__b64_from_file[-1] == os.path.join(str(Path(path_prefix)), str(Path(image_target)))
    assert mock_get_logger.debug.called or mock_get_logger.info.called

    image_encoder: ImageEncoder = make_image_encoder(image_input_folder_str=None)
    with pytest.raises(FolderNotMounted):
        image_encoder.encode_b64(image_data=image_data)


def test_encode_b64_url(mock_get_logger, make_image_encoder, mock__b64_from_url):
    """Test encode b64 url."""
    image_encoder: ImageEncoder = make_image_encoder(image_input_folder_str=None)

    image_target = "https://fake.url"
    image_data = f"ImageUrl!{image_target}"
    encoding = image_encoder.encode_b64(image_data=image_data)

    assert encoding == MOCKED_BINARY_FROM_URL
    assert mock__b64_from_url[-1] == image_target
    assert mock_get_logger.debug.called or mock_get_logger.info.called


def test__b64_from_url(mock_get_logger: MagicMock, monkeypatch, make_image_encoder):
    """Test b64 from url."""
    image_encoder: ImageEncoder = make_image_encoder()
    target_url = "https://fake.url"

    # Resolve to a public address so the SSRF validation permits the request.
    monkeypatch.setattr(
        "socket.getaddrinfo",
        lambda host, port, **kwargs: [(2, 1, 6, "", ("93.184.216.34", port or 443))])

    import requests

    response = requests.Response()
    response.status_code = 200
    response._content = b"MOCK_CONTENT_BYTES"
    response._content_consumed = True

    with patch("requests.sessions.Session.send", return_value=response):
        encoding = image_encoder._b64_from_url(target_url)
        assert encoding

        response.status_code = 404
        response.reason = "mocked for testing purposes"

        with pytest.raises(UnsuccessfulUrlResponse):
            image_encoder._b64_from_url(target_url)
    assert mock_get_logger.info.called
    assert target_url in mock_get_logger.info.call_args.args[0]


def test__b64_from_url_rejects_disallowed_scheme(make_image_encoder):
    """Test that non-http(s) urls are rejected to mitigate SSRF (CWE-918)."""
    image_encoder: ImageEncoder = make_image_encoder()

    for url in ["file:///etc/passwd", "ftp://example.com/image.png", "gopher://example.com"]:
        with pytest.raises(UnsafeUrl):
            image_encoder._b64_from_url(url)


def test__b64_from_url_rejects_non_public_address(monkeypatch, make_image_encoder):
    """Test that urls resolving to non-public addresses are rejected to mitigate SSRF (CWE-918)."""
    image_encoder: ImageEncoder = make_image_encoder()

    def fail_get(*args, **kwargs):
        raise AssertionError("requests.get must not be called for an unsafe url")

    monkeypatch.setattr("requests.get", fail_get)

    blocked_ips = [
        "169.254.169.254",  # cloud instance metadata endpoint (link-local)
        "127.0.0.1",        # loopback
        "10.0.0.5",         # private
        "192.168.1.1",      # private
        "0.0.0.0",          # unspecified
    ]
    for ip in blocked_ips:
        monkeypatch.setattr(
            "socket.getaddrinfo",
            lambda host, port, _ip=ip, **kwargs: [(2, 1, 6, "", (_ip, port or 443))])
        with pytest.raises(UnsafeUrl):
            image_encoder._b64_from_url("https://malicious.example/image.png")


def test__b64_from_url_rejects_unresolvable_host(monkeypatch, make_image_encoder):
    """Test that urls whose host cannot be resolved are rejected to mitigate SSRF (CWE-918)."""
    import socket

    image_encoder: ImageEncoder = make_image_encoder()

    def raise_gaierror(*args, **kwargs):
        raise socket.gaierror("name resolution failed")

    monkeypatch.setattr("socket.getaddrinfo", raise_gaierror)

    with pytest.raises(UnsafeUrl):
        image_encoder._b64_from_url("https://does-not-resolve.example/image.png")


@pytest.mark.parametrize("modifier_fixture,payload", [
    ("make_vesta_image_modifier", {
        "transcript": [{"type": "image", "data": "ImageUrl!https://images.example/image"}],
    }),
    ("make_vesta_chat_completion_image_modifier", {
        "messages": [{"role": "user", "content": [{"image": "ImageUrl!https://images.example/image"}]}],
    }),
])
def test_modifiers_reject_redirects(mock_get_logger, monkeypatch, request, modifier_fixture, payload):
    """Both per-row schemas reject redirects instead of encoding a second destination's body."""
    import requests

    monkeypatch.setattr("socket.getaddrinfo", lambda *args, **kwargs: [
        (2, 1, 6, "", ("93.184.216.34", 443)),
    ])
    response = requests.Response()
    response.status_code = 302
    response.headers["Location"] = "http://127.0.0.1/private"
    response._content = b""
    response._content_consumed = True
    modifier = request.getfixturevalue(modifier_fixture)()
    with patch("requests.sessions.Session.send", return_value=response) as send:
        with pytest.raises(VestaImageModificationException):
            modifier.modify(payload)
    assert send.call_count == 1
    assert send.call_args.kwargs["allow_redirects"] is False


def test_encode_b64_raw(mock_get_logger, make_image_encoder):
    """Test encode b64 raw."""
    image_encoder: ImageEncoder = make_image_encoder(image_input_folder_str=None)
    image_data = "MOCK_DATA"
    encoding = image_encoder.encode_b64(image_data=image_data)

    assert encoding == image_data
    assert mock_get_logger.debug.called or mock_get_logger.info.called
