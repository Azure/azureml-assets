# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Test argument handling and output capture for MLflow local validation."""

import importlib.util
import sys
from pathlib import Path
from subprocess import PIPE, STDOUT
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def validation_modules(monkeypatch):
    """Load component modules without initializing AzureML job telemetry."""
    source_dir = Path(__file__).resolve().parents[1] / "assets" / "common" / "src"
    utils = ModuleType("utils")
    utils.__path__ = [str(source_dir / "utils")]
    monkeypatch.setitem(sys.modules, "utils", utils)
    logging_utils = ModuleType("utils.logging_utils")
    logging_utils.get_logger = MagicMock(return_value=MagicMock())
    logging_utils.custom_dimensions = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "utils.logging_utils", logging_utils)

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    load("utils.config", source_dir / "utils" / "config.py")
    load("utils.exceptions", source_dir / "utils" / "exceptions.py")
    common = load("utils.common_utils", source_dir / "utils" / "common_utils.py")
    validation = load("mlflow_validation_test_runner", source_dir / "run_mlflow_model_local_validation.py")
    return common, validation


@pytest.mark.parametrize("capture_file", [False, True])
def test_run_command_preserves_arguments_and_capture(validation_modules, monkeypatch, tmp_path, capture_file):
    """Arguments remain literal and both streams use the requested capture destination."""
    common, _ = validation_modules
    command = ["python", "path with spaces.py", "column's name; $value `name`\nnext"]
    subprocess_run = MagicMock(return_value=SimpleNamespace(
        returncode=7, stdout=None if capture_file else "command output"
    ))
    monkeypatch.setattr(common, "run", subprocess_run)

    with (tmp_path / "output.log").open("w") as output:
        kwargs = {"stdout": output} if capture_file else {}
        result = common.run_command(command, cwd=tmp_path, **kwargs)

        subprocess_run.assert_called_once_with(
            command, cwd=tmp_path, shell=False, stdout=output if capture_file else PIPE,
            stderr=STDOUT, encoding=sys.stdout.encoding, errors="ignore",
        )
    assert result == (7, "" if capture_file else "command output")


def _prepare_validation(validation, monkeypatch, tmp_path, mapping=None):
    model_dir = tmp_path / "model's folder"
    model_dir.mkdir()
    (model_dir / "conda.yaml").write_text("name: validation\n")
    output_model = tmp_path / "output model"
    argv = ["validation", "--model-path", str(model_dir), "--output-model-path", str(output_model)]
    test_data_path = tmp_path / "test data.csv"
    if mapping is not None:
        argv.extend(["--test-data-path", str(test_data_path), "--column-rename-map", mapping])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.chdir(tmp_path)
    return model_dir, output_model, test_data_path


@pytest.mark.parametrize("mapping", [None, "col1:ren1; col2:ren2", "column's name:ren; $value:`name`\nnext"])
def test_validation_preserves_inputs_logs_and_model(validation_modules, monkeypatch, tmp_path, mapping):
    """All Conda calls avoid shell parsing while preserving optional inputs and output."""
    common, validation = validation_modules
    model_dir, output_model, test_data_path = _prepare_validation(validation, monkeypatch, tmp_path, mapping)

    def execute(command, **kwargs):
        if kwargs["stdout"] == PIPE:
            return SimpleNamespace(returncode=0, stdout="environment output")
        kwargs["stdout"].write("validation stdout\nvalidation stderr\n")
        return SimpleNamespace(returncode=0, stdout=None)

    subprocess_run = MagicMock(side_effect=execute)
    monkeypatch.setattr(common, "run", subprocess_run)
    validation.run.__wrapped__()

    commands = [call.args[0] for call in subprocess_run.call_args_list]
    assert commands[:2] == [
        ["conda", "env", "create", "-p", validation.ENV_PREFIX, "-f", "conda.yaml", "-q"],
        ["conda", "list", "-p", validation.ENV_PREFIX],
    ]
    expected = [
        "conda", "run", "-p", validation.ENV_PREFIX, "python", validation.SCRIPT_PATH,
        "--model-path", str(model_dir),
    ]
    if mapping is not None:
        expected.extend(["--test-data-path", str(test_data_path), "--column-rename-map", mapping])
    assert commands[2] == expected
    assert all(call.kwargs["shell"] is False for call in subprocess_run.call_args_list)
    assert all(call.kwargs["stderr"] == STDOUT for call in subprocess_run.call_args_list)
    assert (tmp_path / "output.log").read_text() == "validation stdout\nvalidation stderr\n"
    validation.logger.info.assert_any_call("[SCRIPT_LOG] validation stdout\n")
    validation.logger.info.assert_any_call("[SCRIPT_LOG] validation stderr\n")
    assert (output_model / "conda.yaml").read_text() == (model_dir / "conda.yaml").read_text()


@pytest.mark.parametrize("failed_call", [1, 2, 3])
def test_validation_failure_does_not_copy_model(validation_modules, monkeypatch, tmp_path, failed_call):
    """A failed environment or validation command stops processing and preserves logs."""
    common, validation = validation_modules
    _, output_model, _ = _prepare_validation(validation, monkeypatch, tmp_path)
    calls = []

    def execute(command, **kwargs):
        calls.append(command)
        returncode = 1 if len(calls) == failed_call else 0
        if kwargs["stdout"] == PIPE:
            return SimpleNamespace(returncode=returncode, stdout="command output")
        kwargs["stdout"].write("validation failed\n")
        return SimpleNamespace(returncode=returncode, stdout=None)

    monkeypatch.setattr(common, "run", execute)
    expected_message = {
        1: validation.ModelImportErrorStrings.CONDA_ENV_CREATION_ERROR,
        2: "Error in listing env",
        3: validation.ModelImportErrorStrings.MLFLOW_LOCAL_VALIDATION_ERROR,
    }[failed_call]
    with pytest.raises(validation.MlException, match=expected_message):
        validation.run.__wrapped__()

    assert len(calls) == failed_call
    assert not output_model.exists()
    if failed_call == 3:
        assert (tmp_path / "output.log").read_text() == "validation failed\n"
        validation.logger.info.assert_any_call("[SCRIPT_LOG] validation failed\n")
