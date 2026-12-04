# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Run MLflow model Local validations module."""

import argparse
import os
import shutil
from azure.ai.ml.exceptions import ErrorTarget, ErrorCategory, MlException
from pathlib import Path

from utils.config import AppName
from utils.logging_utils import custom_dimensions, get_logger
from utils.common_utils import run_command
from utils.exceptions import (
    swallow_all_exceptions,
    ModelImportErrorStrings,
)


logger = get_logger(__name__)
custom_dimensions.app_name = AppName.MLFLOW_MODEL_LOCAL_VALIDATION

ENV_PREFIX = "/azureml-envs/inferencing"
LOCAL_VALIDATION_OUT_FILE = "output.log"
CONDA_FILE_NAME = "conda.yaml"
SCRIPT_PATH = "scripts/validate_model.py"


def _get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True, help="Model input path")
    parser.add_argument("--test-data-path", type=Path, required=False, help="Test dataset path")
    parser.add_argument("--column-rename-map", type=str, required=False, help="")
    parser.add_argument("--output-model-path", type=Path, required=True, help="Output model path")
    return parser


@swallow_all_exceptions(logger)
def run():
    """Run mlflow model local validation."""
    parser = _get_parser()
    args, _ = parser.parse_known_args()

    model_dir: Path = args.model_path
    test_data_path: Path = args.test_data_path
    col_rename_map_str: str = args.column_rename_map
    output_model_path: Path = args.output_model_path

    logger.info(f"col_rename_map_str {col_rename_map_str}")
    logger.info(f"listing model dir {os.listdir(model_dir)}")

    conda_file_path = os.path.join(model_dir, CONDA_FILE_NAME)
    if not os.path.exists(conda_file_path):
        message = ModelImportErrorStrings.CONDA_FILE_MISSING_ERROR
        raise MlException(
            message=message, no_personal_data_message=message,
            error_category=ErrorCategory.SYSTEM_ERROR, target=ErrorTarget.MODEL
        )

    # copy conda.yaml to cwd
    shutil.copy(conda_file_path, CONDA_FILE_NAME)

    # create conda env
    logger.info("Creating conda env")
    exit_code, stdout = run_command(["conda", "env", "create", "-p", ENV_PREFIX, "-f", CONDA_FILE_NAME, "-q"])
    if exit_code != 0:
        logger.warning(f"Error in creating conda env. Error details {stdout}")
        message = ModelImportErrorStrings.CONDA_ENV_CREATION_ERROR
        raise MlException(
            message=message, no_personal_data_message=message,
            error_category=ErrorCategory.SYSTEM_ERROR, target=ErrorTarget.ENVIRONMENT,
            error=stdout
        )

    exit_code, stdout = run_command(["conda", "list", "-p", ENV_PREFIX])
    if exit_code != 0:
        message = "Error in listing env at {ENV_PREFIX}. Error details {stdout}"
        logger.warning(message.format(ENV_PREFIX=ENV_PREFIX, stdout=stdout))
        raise MlException(
            message=message, no_personal_data_message=message.format(ENV_PREFIX=ENV_PREFIX, stdout=stdout),
            error_category=ErrorCategory.SYSTEM_ERROR, target=ErrorTarget.ENVIRONMENT,
            error=stdout
        )
    logger.info(f"pip list: \n{stdout}")

    cmd = ["conda", "run", "-p", ENV_PREFIX, "python", SCRIPT_PATH, "--model-path", str(model_dir)]
    if test_data_path:
        cmd.extend(["--test-data-path", str(test_data_path)])
    if col_rename_map_str:
        cmd.extend(["--column-rename-map", col_rename_map_str])

    with open(LOCAL_VALIDATION_OUT_FILE, "w") as output_file:
        exit_code, stdout = run_command(cmd, stdout=output_file)
    if os.path.exists(LOCAL_VALIDATION_OUT_FILE):
        # read script logs and feed to logger handler here
        with open(LOCAL_VALIDATION_OUT_FILE) as f:
            for line in f:
                logger.info(f"[SCRIPT_LOG] {line}")
    else:
        logger.warning("local validation script execution log was not captured")

    if exit_code != 0:
        logger.warning(f"Local validation failed. Error {stdout}")
        message = ModelImportErrorStrings.MLFLOW_LOCAL_VALIDATION_ERROR
        raise MlException(
            message=message, no_personal_data_message=message,
            error_category=ErrorCategory.SYSTEM_ERROR, target=ErrorTarget.ENVIRONMENT,
            error=stdout
        )

    # copy the model to output dir
    shutil.copytree(src=model_dir, dst=output_model_path, dirs_exist_ok=True)


if __name__ == "__main__":
    run()
