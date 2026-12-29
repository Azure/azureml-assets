# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import os
import json
import math
import logging
from typing import Dict, List, Union, Optional, Tuple

from typing_extensions import overload, override

from azure.ai.evaluation._exceptions import EvaluationException, ErrorBlame, ErrorCategory, ErrorTarget
from azure.ai.evaluation._model_configurations import Conversation
from azure.ai.evaluation._common._experimental import experimental
from azure.ai.evaluation._constants import EVALUATION_PASS_FAIL_MAPPING

from azure.ai.evaluation._evaluators import _common as _sdk_common

# ---------------------------------------------------------------------------
# Imports target azure-ai-evaluation >= 1.18.1. Each ``except ImportError``
# branch below inlines the corresponding azure-ai-evaluation 1.18.1
# implementation so the evaluator also runs on azure-ai-evaluation 1.17.x,
# which predates these symbols. The 1.17.x compatibility branches are kept only
# for backward compatibility and can be removed once 1.17.x is no longer
# supported.
# ---------------------------------------------------------------------------

try:  # azure-ai-evaluation >= 1.18.1
    from azure.ai.evaluation._common.utils import (
        _is_intermediate_response,
        _preprocess_messages,
        _split_messages_at_latest_user,
    )
except ImportError:  # azure-ai-evaluation 1.17.x (backward compat; remove when 1.17.x is dropped)  # pragma: no cover
    from azure.ai.evaluation._evaluators._common._base_prompty_eval import (
        _is_intermediate_response,
        _preprocess_messages,
    )

    def _split_messages_at_latest_user(messages: List[dict]) -> Tuple[List[dict], List[dict]]:
        latest_user_index = max(
            (index for index, message in enumerate(messages) if message.get("role") == "user"),
            default=-1,
        )
        if latest_user_index == -1:
            raise EvaluationException(
                message="messages must contain at least one message with role 'user'.",
                blame=ErrorBlame.USER_ERROR,
                category=ErrorCategory.INVALID_VALUE,
                target=ErrorTarget.COMPLETENESS_EVALUATOR,
            )
        return messages[: latest_user_index + 1], messages[latest_user_index + 1:]

# Re-exported so the module keeps exposing the message-preprocessing helpers used
# by the test suite; they are invoked indirectly through _preprocess_messages.
try:  # azure-ai-evaluation >= 1.18.1
    from azure.ai.evaluation._common.utils import (  # noqa: F401
        _drop_mcp_approval_messages,
        _normalize_function_call_types,
    )
except ImportError:  # azure-ai-evaluation 1.17.x (backward compat; remove when 1.17.x is dropped)  # pragma: no cover
    from azure.ai.evaluation._evaluators._common._base_prompty_eval import (  # noqa: F401
        _drop_mcp_approval_messages,
        _normalize_function_call_types,
    )

ModelEvaluatorBase = getattr(_sdk_common, "ModelEvaluatorBase", _sdk_common.PromptyEvaluatorBase)
try:
    from azure.ai.evaluation._evaluators._common._decision_strategy import DecisionEvaluationStrategy, LikertScoring
except ImportError as exc:
    if exc.name != "azure.ai.evaluation._evaluators._common._decision_strategy":
        raise
    DecisionEvaluationStrategy = LikertScoring = None
_SDK_SUPPORTS_DECISION = (
    hasattr(_sdk_common, "ModelEvaluatorBase") and DecisionEvaluationStrategy is not None and LikertScoring is not None
)


def _load_decision_questions(path: str, question_id: str) -> Dict:
    """Load the packaged applicability and rating questions without initializing a chat flow."""
    from azure.ai.evaluation._legacy.prompty._yaml_utils import load_yaml

    rubric = json.loads(json.dumps(load_yaml(path)))
    return {"status": rubric["status"], question_id: rubric["result"]}


logger = logging.getLogger(__name__)


def _parse_json_response_if_applicable(response):
    """Parse ``response`` as JSON when it is a JSON-encoded string of chat messages.

    If ``response`` is a string that successfully parses as JSON into a list, the parsed
    list is returned so it can be handled by the existing message-list preprocessing path.
    Any other input (a plain string, an already-parsed list, or a string that fails to
    parse as JSON) is returned unchanged.

    :param response: The raw response value from the eval input.
    :type response: Any
    :return: The parsed list of messages, or the original response if it is not a
        JSON-encoded list.
    :rtype: Any
    """
    if isinstance(response, str):
        try:
            parsed = json.loads(response)
        except (ValueError, TypeError):
            return response
        if isinstance(parsed, list):
            return parsed
    return response


@experimental
class ResponseCompletenessEvaluator(ModelEvaluatorBase[Union[str, float]]):
    """Evaluate the extent to which a response contains necessary and relevant information with respect to truth.

    The completeness measure assesses how thoroughly an AI model's generated response aligns with the key information,
    claims, and statements established in the ground truth. This evaluation considers the presence, accuracy,
    and relevance of the content provided.
    The assessment spans multiple levels, ranging from fully incomplete to fully complete, ensuring a comprehensive
    evaluation of the response's content quality.
    Use this metric when you need to evaluate an AI model's ability to deliver comprehensive and accurate information,
    particularly in text generation tasks where conveying all essential details is crucial for clarity,
    context, and correctness.
    Completeness scores range from 1 to 5:
    1: Fully incomplete — Contains none of the necessary information.
    2: Barely complete — Contains only a small portion of the required information.
    3: Moderately complete — Covers about half of the required content.
    4: Mostly complete — Includes most of the necessary details with minimal omissions.
    5: Fully complete — Contains all key information without any omissions.
    :param model_config: Configuration for a chat model, or a mapping with ``type="decision"``,
        ``azure_endpoint`` and ``azure_deployment`` for a native Decision model.
        Authenticate with ``api_key`` or ``credential``.
    :type model_config: Union[~azure.ai.evaluation.AzureOpenAIModelConfiguration,
        ~azure.ai.evaluation.OpenAIModelConfiguration]

    .. admonition:: Example:

        .. literalinclude:: ../samples/evaluation_samples_evaluate.py
            :start-after: [START completeness_evaluator]
            :end-before: [END completeness_evaluator]
            :language: python
            :dedent: 8
            :caption: Initialize and call a CompletenessEvaluator with a response and groundtruth.

    .. admonition:: Example using Azure AI Project URL:

        .. literalinclude:: ../samples/evaluation_samples_evaluate_fdp.py
            :start-after: [START completeness_evaluator]
            :end-before: [END completeness_evaluator]
            :language: python
            :dedent: 8
            :caption: Initialize and call CompletenessEvaluator using Azure AI Project URL in the following format
                https://{resource_name}.services.ai.azure.com/api/projects/{project_name}

    """

    # Constants must be defined within eval's directory to be save/loadable

    _supports_decision_models = True
    _DECISION_FILE = "response_completeness.decision.yaml"
    _PROMPTY_FILE = "response_completeness.prompty"
    _RESULT_KEY = "response_completeness"

    id = "azureai://built-in/evaluators/response_completeness"

    _MIN_COMPLETENESS_SCORE = 1
    _MAX_COMPLETENESS_SCORE = 5
    _DEFAULT_COMPLETENESS_THRESHOLD = 3

    """Evaluator identifier, experimental and to be used only with evaluation in cloud."""

    @override
    def __init__(
        self, model_config, *, threshold: Optional[float] = _DEFAULT_COMPLETENESS_THRESHOLD, credential=None, **kwargs
    ):
        """Initialize the Response Completeness evaluator.

        :param model_config: Configuration for a chat model, or a mapping with ``type="decision"``,
        ``azure_endpoint`` and ``azure_deployment`` for a native Decision model.
        Authenticate with ``api_key`` or ``credential``.
        :type model_config: Union[~azure.ai.evaluation.AzureOpenAIModelConfiguration,
            ~azure.ai.evaluation.OpenAIModelConfiguration]
        :param threshold: The threshold for evaluation.
        :type threshold: Optional[float]
        :param credential: The credential for authentication.
        :type credential: Optional[Any]
        :param kwargs: Additional keyword arguments.
        :type kwargs: Any
        """
        current_dir = os.path.dirname(__file__)
        prompty_path = os.path.join(current_dir, self._PROMPTY_FILE)
        threshold_value = kwargs.pop("threshold", threshold)
        higher_is_better_value = kwargs.pop("_higher_is_better", True)
        self.threshold = threshold_value  # to be removed in favor of _threshold
        self._decision_selected = isinstance(model_config, dict) and model_config.get("type") == "decision"
        self._strategy = None
        if self._decision_selected and not _SDK_SUPPORTS_DECISION:
            raise EvaluationException(
                message="Decision models require an azure-ai-evaluation version with decision model support.",
                blame=ErrorBlame.USER_ERROR,
                category=ErrorCategory.INVALID_VALUE,
                target=ErrorTarget.COMPLETENESS_EVALUATOR,
            )

        super().__init__(
            model_config=model_config,
            prompty_file=prompty_path,
            result_key=self._RESULT_KEY,
            threshold=threshold_value,
            credential=credential,
            _higher_is_better=higher_is_better_value,
            **kwargs,
        )

        if self._decision_selected:
            self._strategy = self._create_decision_strategy(os.path.join(current_dir, self._DECISION_FILE))

    def _create_decision_strategy(self, path: str):
        """Use the SDK runner and scoring with this asset's packaged rubric."""
        return DecisionEvaluationStrategy(
            self._decision_model_runner,
            result_key=self._result_key,
            error_target=ErrorTarget.COMPLETENESS_EVALUATOR,
            questions=_load_decision_questions(path, self._result_key),
            scoring=LikertScoring(5, minimum=1),
            threshold=self._threshold,
            timeout=self._LLM_CALL_TIMEOUT,
        )

    @overload
    def __call__(
        self,
        *,
        ground_truth: str,
        response: str,
    ) -> Dict[str, Union[str, float]]:
        """Evaluate completeness in given response.

        Accepts ground truth and response for evaluation.
        Example usage:
        Evaluating completeness for a response string
        ```python
        from azure.ai.evaluation import CompletenessEvaluator
        completeness_evaluator = CompletenessEvaluator(model_config)
        ground_truth = "The ground truth to be evaluated."
        response = "The response to be evaluated."
        completeness_results = completeness_evaluator(ground_truth=ground_truth, response=response)
        ```
        :keword ground_truth: The ground truth to be evaluated.
        :paramtype ground_truth: str
        :keyword response: The response to be evaluated.
        :paramtype response: Union[str, List[Message]]
        :return: The response completeness score results.
        :rtype: Dict[str, Union[str, float]]
        """

    @overload
    def __call__(
        self,
        *,
        conversation: Conversation,
    ) -> Dict[str, Union[float, Dict[str, List[Union[str, float]]]]]:
        """Evaluate completeness for a conversation.

        :keyword conversation: The conversation to evaluate. Expected to contain a list of conversation turns under the
            key "messages", and potentially a global context under the key "context". Conversation turns are expected
            to be dictionaries with keys "content", "role", and possibly "context".
        :paramtype conversation: Optional[~azure.ai.evaluation.Conversation]
        :return: The fluency score
        :rtype: Dict[str, Union[float, Dict[str, List[float]]]]
        """

    @overload
    def __call__(self, *, messages: List[dict], ground_truth: str) -> Dict[str, Union[str, float]]:
        """Evaluate completeness using messages split at the latest user turn."""

    @override
    def __call__(  # pylint: disable=docstring-missing-param
        self,
        *args,
        **kwargs,
    ):
        """
        Invoke the instance using the overloaded __call__ signature.

        For detailed parameter types and return value documentation, see the overloaded __call__ definition.
        """
        return super().__call__(*args, **kwargs)

    def _return_not_applicable_result(
        self, error_message: str, threshold: Union[int, float]
    ) -> Dict[str, Union[str, float, Dict, None]]:
        """Return a result indicating that the tool call is not applicable for evaluation.

        :param error_message: The error message indicating why the evaluation is not applicable.
        :type error_message: str
        :param threshold: The threshold value for the evaluation.
        :type threshold: Union[int, float]
        :return: A dictionary containing the result of the evaluation.
        :rtype: Dict[str, Union[str, float, None]]
        """
        token_metadata = self._get_token_metadata({})
        result = {
            f"{self._result_key}": None,
            f"{self._result_key}_score": None,
            f"{self._result_key}_passed": None,
            f"{self._result_key}_result": "not_applicable",
            f"{self._result_key}_reason": f"Not applicable: {error_message}",
            f"{self._result_key}_status": "skipped",
            f"{self._result_key}_threshold": threshold,
            f"{self._result_key}_properties": None,
        }
        # Add top-level token metadata fields for backward compatibility.
        result.update({f"{self._result_key}_{key}": value for key, value in token_metadata.items()})
        return result

    @staticmethod
    def _get_token_metadata(prompty_output: Dict) -> Dict:
        """Extract token usage and model metadata from the prompty output dict."""
        return {
            "prompt_tokens": prompty_output.get("input_token_count", 0),
            "completion_tokens": prompty_output.get("output_token_count", 0),
            "total_tokens": prompty_output.get("total_token_count", 0),
            "finish_reason": prompty_output.get("finish_reason", ""),
            "model": prompty_output.get("model_id", ""),
            "sample_input": prompty_output.get("sample_input", ""),
            "sample_output": prompty_output.get("sample_output", ""),
        }

    @staticmethod
    def _unusable_judge_output(llm_output: Dict) -> Optional[str]:
        """Return why the judge's output cannot be graded, or None when it holds a usable score.

        A judge that reports an error, or whose score is missing, null, a boolean or not a
        finite number, is not graded: {"status": "error", "score": 5} -> "The judge reported an error."
        """
        if llm_output.get("status") == "error":
            return "The judge reported an error."
        score = llm_output.get("score")
        if score is None:
            return "Evaluator returned a missing or null score."
        try:
            usable = not isinstance(score, bool) and math.isfinite(float(score))
        except (TypeError, ValueError):
            usable = False
        return None if usable else f"Evaluator returned an invalid score: {score!r}."

    def _unscored_error_result(self, message: str, llm_output: Dict, prompty_output: Dict) -> Dict:
        """Return an error row without a grade that keeps the judge's reason and usage."""
        reason = llm_output.get("reason")
        properties = llm_output.get("properties")
        judge_properties = properties if isinstance(properties, dict) else {}
        token_metadata = self._get_token_metadata(prompty_output)
        result = {
            self._result_key: None,
            f"{self._result_key}_score": None,
            f"{self._result_key}_passed": None,
            f"{self._result_key}_result": "error",
            f"{self._result_key}_reason": f"{message} {reason}" if reason else message,
            f"{self._result_key}_status": "error",
            f"{self._result_key}_threshold": self._threshold,
            f"{self._result_key}_properties": {**judge_properties, **token_metadata},
        }
        # Add top-level token metadata fields for backward compatibility.
        result.update({f"{self._result_key}_{key}": value for key, value in token_metadata.items()})
        return result

    @override
    async def _do_eval(self, eval_input: Dict) -> Dict[str, Union[float, str]]:  # type: ignore[override]
        """Do completeness evaluation.

        :param eval_input: The input to the evaluator. Expected to contain whatever inputs are needed for the
            _flow method
        :type eval_input: Dict
        :return: The evaluation result.
        :rtype: Dict
        """
        # we override the _do_eval method as we want the output to be a dictionary,
        # which is a different schema than _base_prompty_eval.py
        if "ground_truth" not in eval_input or "response" not in eval_input:
            raise EvaluationException(
                message="Both ground_truth and response must be provided as input to the completeness evaluator.",
                internal_message="Both ground_truth and response must be provided as input to the completeness "
                "evaluator.",
                blame=ErrorBlame.USER_ERROR,
                category=ErrorCategory.MISSING_FIELD,
                target=ErrorTarget.COMPLETENESS_EVALUATOR,
            )

        eval_input["response"] = _parse_json_response_if_applicable(eval_input.get("response"))

        if _is_intermediate_response(eval_input.get("response")):
            return self._return_not_applicable_result(
                "Intermediate response. Please provide the agent's final response for evaluation.",
                self._threshold,
            )
        if isinstance(eval_input.get("response"), list):
            eval_input["response"] = _preprocess_messages(eval_input["response"])
        if isinstance(eval_input.get("query"), list):
            eval_input["query"] = _preprocess_messages(eval_input["query"])

        if self._decision_selected:
            # The native state is exactly the inputs response_completeness.prompty renders.
            state = {"response": eval_input["response"], "ground_truth": eval_input["ground_truth"]}
            return await self._strategy.evaluate(state)

        result = await self._flow(timeout=self._LLM_CALL_TIMEOUT, **eval_input)
        llm_output = result.get("llm_output", result) if isinstance(result, dict) else result

        if isinstance(llm_output, dict):
            # Handle skipped status from LLM
            llm_status = llm_output.get("status", "completed")
            if llm_status == "skipped":
                reason = llm_output.get("reason", "")
                skipped = self._return_not_applicable_result(reason, self._threshold)
                metadata = self._get_token_metadata(result)
                skipped[f"{self._result_key}_properties"] = {**(llm_output.get("properties") or {}), **metadata}
                skipped.update({f"{self._result_key}_{key}": value for key, value in metadata.items()})
                return skipped

            unusable = self._unusable_judge_output(llm_output)
            if unusable is not None:
                return self._unscored_error_result(unusable, llm_output, result)
            score = float(llm_output["score"])
            score_result = self._get_binary_result(score)
            reason = llm_output.get("reason", "")
            llm_properties = llm_output.get("properties", {}) or {}

            token_metadata = self._get_token_metadata(result if isinstance(result, dict) else {})
            llm_properties.update(token_metadata)

            response_dict = {
                self._result_key: score,
                f"{self._result_key}_score": score,
                f"{self._result_key}_passed": score_result == "pass",
                f"{self._result_key}_result": score_result,
                f"{self._result_key}_reason": reason,
                f"{self._result_key}_status": "completed",
                f"{self._result_key}_threshold": self._threshold,
                f"{self._result_key}_properties": llm_properties,
            }
            # Add top-level token metadata fields for backward compatibility.
            response_dict.update({f"{self._result_key}_{key}": value for key, value in token_metadata.items()})
            return response_dict

        raise EvaluationException(
            message="Evaluator returned invalid output.",
            blame=ErrorBlame.SYSTEM_ERROR,
            category=ErrorCategory.FAILED_EXECUTION,
            target=ErrorTarget.COMPLETENESS_EVALUATOR,
        )

    @override
    async def _real_call(self, **kwargs):
        """Perform the asynchronous call where real end-to-end evaluation logic runs.

        :keyword kwargs: The inputs to evaluate.
        :type kwargs: Dict
        :return: The evaluation result.
        :rtype: Union[DoEvalResult[T_EvalValue], AggregateResult[T_EvalValue]]
        """
        messages = kwargs.pop("messages", None)
        if messages is not None:
            try:
                query_messages, response_messages = _split_messages_at_latest_user(messages)
            except ValueError as exc:
                raise EvaluationException(
                    message=str(exc),
                    blame=ErrorBlame.USER_ERROR,
                    category=ErrorCategory.INVALID_VALUE,
                    target=ErrorTarget.COMPLETENESS_EVALUATOR,
                ) from exc
            kwargs["query"] = query_messages
            kwargs["response"] = response_messages

        if self._decision_selected:
            return await super()._real_call(**kwargs)

        # Convert inputs into list of evaluable inputs.
        try:
            eval_input_list = self._convert_kwargs_to_eval_input(**kwargs)
        except Exception as e:
            logger.error(f"Error converting kwargs to eval_input_list: {e}")
            raise e
        per_turn_results = []
        # Evaluate all inputs.
        for eval_input in eval_input_list:
            result = await self._do_eval(eval_input)
            # logic to determine threshold pass/fail
            # if it wasn't computed in _do_eval
            try:
                keys = list(result.keys())
                contains_result_key = any(key.endswith("_result") for key in keys)
                contains_threshold_key = any(key.endswith("_threshold") for key in keys)
                if not contains_result_key or not contains_threshold_key:
                    for key in keys:
                        if key.endswith("_score"):
                            score_value = result[key]
                            base_key = key[:-6]  # Remove "_score" suffix
                            result_key = f"{base_key}_result"
                            threshold_key = f"{base_key}_threshold"
                            threshold_value = (
                                self._threshold.get(base_key) if isinstance(self._threshold, dict) else self._threshold
                            )
                            if not isinstance(threshold_value, (int, float)):
                                raise EvaluationException(
                                    "Threshold value must be a number.",
                                    internal_message=str(threshold_value),
                                    target=ErrorTarget.EVALUATE,
                                    category=ErrorCategory.INVALID_VALUE,
                                    blame=ErrorBlame.USER_ERROR,
                                )

                            if not contains_threshold_key:
                                result[threshold_key] = threshold_value

                            if not contains_result_key:
                                if self._higher_is_better:
                                    if float(score_value) >= threshold_value:
                                        result[result_key] = EVALUATION_PASS_FAIL_MAPPING[True]
                                    else:
                                        result[result_key] = EVALUATION_PASS_FAIL_MAPPING[False]
                                else:
                                    if float(score_value) <= threshold_value:
                                        result[result_key] = EVALUATION_PASS_FAIL_MAPPING[True]
                                    else:
                                        result[result_key] = EVALUATION_PASS_FAIL_MAPPING[False]
            except Exception as e:
                logger.warning(f"Error calculating binary result: {e}")
            per_turn_results.append(result)
        # Return results as-is if only one result was produced.

        if len(per_turn_results) == 1:
            return per_turn_results[0]
        if len(per_turn_results) == 0:
            return {}  # TODO raise something?
        # Otherwise, aggregate results.
        return self._aggregate_results(per_turn_results=per_turn_results)
