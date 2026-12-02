# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Test vision utility code."""

import base64
import importlib
import os
import pytest
import requests
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

from unittest.mock import patch
from PIL import Image, ImageChops
from pathlib import Path

from azureml.model.mgmt.processors.common.vision_utils import (
    process_image, process_image_pandas_series, save_image, _is_valid_url
)


class TestVisionUtilities:
    """Test vision utility functions."""

    def test_save_image(self):
        """Test that save_image() behaves correctly for png files."""
        image = Image.new("RGB", (640, 480))
        image.putpixel((320, 240), (0, 0, 255))
        image.putpixel((320, 241), (255, 255, 0))

        with tempfile.TemporaryDirectory() as temporary_directory_name:
            image_file_name = save_image(temporary_directory_name, image, "png")

            image2 = Image.open(os.path.join(temporary_directory_name, image_file_name))
            assert not ImageChops.difference(image, image2).getbbox()

    def test_process_image_bytes(self):
        """Test process_image() with a bytes object."""
        image_bytes = bytes([0, 1])

        assert process_image(image_bytes) == image_bytes

    @patch("azureml.model.mgmt.processors.common.vision_utils.download_image")
    def test_process_image_url_successful(self, mock_requests_get):
        """Test process_image() with a 'correct' URL."""
        image_url = "http://microsoft.com/image.jpg"
        image_bytes = bytes([2, 3])

        mock_requests_get.return_value = image_bytes

        assert process_image(image_url) == image_bytes
        mock_requests_get.assert_called_once_with(image_url)

    @patch("azureml.model.mgmt.processors.common.vision_utils.download_image")
    def test_process_image_url_unavailable(self, mock_requests_get):
        """Test process_image() with an 'incorrect' URL."""
        image_url = "http://microsoft.com/this_image_does_not_exist.jpg"

        mock_requests_get.side_effect = requests.exceptions.RequestException("Url unavailable.")

        with pytest.raises(ValueError) as e:
            assert process_image(image_url)
        assert "Unable to retrieve image from url string due to exception: " in str(e.value)

    def test_process_image_b64(self):
        """Test process_image() with a b64encoded string."""
        image_bytes = b"45"
        image_str = base64.encodebytes(image_bytes).decode("utf-8")

        assert process_image(image_str) == image_bytes

    def test_process_image_url_invalid(self):
        """Test process_image() with an invalid URL."""
        image_url = "ftp://microsoft.com/image.jpg"

        with pytest.raises(ValueError) as e:
            assert process_image(image_url)
        assert "The provided image string cannot be decoded. Expected format is base64 string or url string." in str(
            e.value
        )

    def test_process_image_list(self):
        """Test process_image() with an invalid image type."""
        image_array = [6, 7]

        with pytest.raises(ValueError) as e:
            assert process_image(image_array)
        assert (
            "Image received in <class 'list'> format which is not supported. "
            "Expected format is bytes, base64 string or url string."
        ) in str(e.value)

    def test_process_image_pandas_series1(self):
        """Test process_image_pandas_series() with a b64encoded string."""
        image_bytes = b"89"
        image_str = base64.encodebytes(image_bytes).decode("utf-8")

        assert (process_image_pandas_series(pd.Series(image_str)) == pd.Series(image_bytes)).all()

    def test_process_image_pandas_series2(self):
        """Test process_image_pandas_series() with similar usage as in the CLIP wrapper."""
        input_data = pd.DataFrame(
            columns=["image", "text"],
            data=[
                [base64.encodebytes(b"image with things").decode("utf-8"), "thing1,thing2"],
                [base64.encodebytes(b"image with stuff").decode("utf-8"), "stuff"],
                [base64.encodebytes(b"blank image").decode("utf-8"), "nothing"],
            ]
        )

        expected_decoded_images = [b"image with things", b"image with stuff", b"blank image"]

        decoded_images = input_data.loc[:, ["image"]].apply(axis=1, func=process_image_pandas_series)
        for decoded_image, expected_decoded_image in zip(decoded_images.iloc[:, 0], expected_decoded_images):
            assert decoded_image == expected_decoded_image

    def test_is_valid_url_llava_example(self):
        """Test that the function validating the URL validates the LLaVA example URL."""
        assert _is_valid_url("https://llava-vl.github.io/static/images/view.jpg")


@pytest.fixture(params=[
    "azureml.model.mgmt.processors.common.vision_utils",
    "azureml.model.mgmt.processors.pyfunc.virchow.vision_utils",
    "azureml.model.mgmt.processors.pyfunc.hibou_b.vision_utils",
])
def vision_module(request):
    """Load each independently maintained vision helper."""
    return importlib.import_module(request.param)


def test_all_vision_helpers_reject_internal_destinations(monkeypatch, vision_module):
    """Every helper copy applies the public destination policy to the actual parsed host."""
    monkeypatch.setattr("socket.getaddrinfo", lambda *args, **kwargs: [
        (2, 1, 6, "", ("127.0.0.1", 80)),
    ])

    def fail_connect(*args, **kwargs):
        raise AssertionError("Unsafe image must not create a socket")

    monkeypatch.setattr("socket.socket", fail_connect)
    with pytest.raises(ValueError, match="Unable to retrieve image"):
        vision_module.process_image("http://127.0.0.1/private?image=example.com")

    assert vision_module.process_image(b"image") == b"image"
    assert vision_module.process_image(base64.b64encode(b"image").decode()) == b"image"


def test_exported_helpers_import_without_model_management(tmp_path, vision_module):
    """Exported code works without the azureml.model.mgmt package on the import path."""
    shutil.copyfile(vision_module.__file__, tmp_path / "vision_utils.py")
    helper = Path(vision_module.download_image.__code__.co_filename)
    shutil.copyfile(helper, tmp_path / "image_download.py")
    subprocess.run([
        sys.executable, "-I", "-c",
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from vision_utils import process_image; assert process_image('aW1hZ2U=') == b'image'",
        str(tmp_path),
    ], check=True, capture_output=True, text=True)
