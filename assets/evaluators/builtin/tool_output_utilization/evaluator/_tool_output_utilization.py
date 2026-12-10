# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import os
import json
import math
import logging
from copy import deepcopy
from enum import Enum
from typing import Dict, Union, List, Optional, Tuple

from typing_extensions import overload, override

from azure.ai.evaluation._exceptions import (
    EvaluationException,
    ErrorBlame,
    ErrorCategory,
    ErrorTarget,
)
from azure.ai.evaluation._evaluators import _common as _sdk_common
from azure.ai.evaluation._common.utils import (
    reformat_agent_response,
    reformat_tool_definitions,
)
# Conversation-history helpers are re-exported so the module keeps exposing them to the
# test suite. They exist in azure-ai-evaluation 1.17.x and >= 1.18.1, so using the SDK
# implementation keeps this evaluator aligned with the installed SDK version.
from azure.ai.evaluation._common.utils import (  # noqa: F401
    reformat_conversation_history,
    _get_conversation_history,
    _pretty_format_conversation_history,
    _get_agent_response,
)
from azure.ai.evaluation._common._experimental import experimental
from azure.ai.evaluation._constants import EVALUATION_PASS_FAIL_MAPPING
# ConversationValidator is re-exported for the test suite / capability surface (unused here).
from azure.ai.evaluation._evaluators._common._validators import (  # noqa: F401
    ValidatorInterface,
    ConversationValidator,
    ToolDefinitionsValidator,
)

ModelEvaluatorBase = getattr(_sdk_common, "ModelEvaluatorBase", _sdk_common.PromptyEvaluatorBase)
try:
    from azure.ai.evaluation._evaluators._common._decision_strategy import BinaryScoring, DecisionEvaluationStrategy
except ImportError as exc:
    if exc.name != "azure.ai.evaluation._evaluators._common._decision_strategy":
        raise
    BinaryScoring = DecisionEvaluationStrategy = None
_SDK_SUPPORTS_DECISION = (
    hasattr(_sdk_common, "ModelEvaluatorBase")
    and BinaryScoring is not None
    and callable(getattr(DecisionEvaluationStrategy, "parse", None))
)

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
    # Bodies below are copied from azure-ai-evaluation 1.18.1. The 1.17.x
    # _base_prompty_eval versions do not normalize openapi_call / openapi_call_output
    # content types, so inlining the 1.18.1 bodies keeps OpenAPI tool handling
    # consistent across SDK versions. _preprocess_messages resolves the two helpers
    # defined in the block below at call time.
    def _is_intermediate_response(response):
        """Return True if the assistant's last content item is a function_call or mcp_approval_request."""
        if isinstance(response, list) and len(response) > 0:
            last_msg = response[-1]
            if isinstance(last_msg, dict) and last_msg.get("role") == "assistant":
                content = last_msg.get("content", [])
                if isinstance(content, list) and len(content) > 0:
                    last_content = content[-1]
                    if isinstance(last_content, dict) and last_content.get("type") in (
                        "function_call",
                        "mcp_approval_request",
                    ):
                        return True
        return False

    def _preprocess_messages(messages):
        """Drop MCP approval messages, then normalize function/openapi call types."""
        messages = _drop_mcp_approval_messages(messages)
        messages = _normalize_function_call_types(messages)
        return messages

    def _split_messages_at_latest_user(messages: List[dict]) -> Tuple[List[dict], List[dict]]:
        latest_user_index = max(
            (index for index, message in enumerate(messages) if message.get("role") == "user"), default=-1
        )
        if latest_user_index == -1:
            raise EvaluationException(
                message="messages must contain at least one message with role 'user'.",
                blame=ErrorBlame.USER_ERROR,
                category=ErrorCategory.INVALID_VALUE,
                target=ErrorTarget.TOOL_OUTPUT_UTILIZATION_EVALUATOR,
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
    # Bodies below are copied from azure-ai-evaluation 1.18.1; they add openapi_call /
    # openapi_call_output normalization that the 1.17.x _base_prompty_eval versions lack.
    def _drop_mcp_approval_messages(messages):
        """Remove MCP approval request/response messages from a conversation."""
        if not isinstance(messages, list):
            return messages
        return [
            msg
            for msg in messages
            if not (
                isinstance(msg, dict)
                and isinstance(msg.get("content"), list)
                and (
                    (
                        msg.get("role") == "assistant"
                        and any(
                            isinstance(c, dict) and c.get("type") == "mcp_approval_request"
                            for c in msg["content"]
                        )
                    )
                    or (
                        msg.get("role") == "tool"
                        and any(
                            isinstance(c, dict) and c.get("type") == "mcp_approval_response"
                            for c in msg["content"]
                        )
                    )
                )
            )
        ]

    def _normalize_function_call_types(messages):
        """Normalize function_call/function_call_output/openapi_call/openapi_call_output to tool_call/tool_result."""
        if not isinstance(messages, list):
            return messages
        for msg in messages:
            if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
                continue
            for item in msg["content"]:
                if not isinstance(item, dict):
                    continue
                t = item.get("type")
                if t == "function_call":
                    item["type"] = "tool_call"
                elif t == "function_call_output":
                    item["type"] = "tool_result"
                    if "function_call_output" in item:
                        item["tool_result"] = item.pop("function_call_output")
                elif t == "openapi_call":
                    item["type"] = "tool_call"
                elif t == "openapi_call_output":
                    item["type"] = "tool_result"
                    if "openapi_call_output" in item:
                        item["tool_result"] = item.pop("openapi_call_output")
        return messages

try:  # azure-ai-evaluation >= 1.18.1
    # Re-exported so the module keeps exposing these helpers to the test suite.
    from azure.ai.evaluation._common.utils import _stringify_tool_result, _log_safe_summary  # noqa: F401
except ImportError:  # azure-ai-evaluation 1.17.x (backward compat; remove when 1.17.x is dropped)  # pragma: no cover
    # Bodies below are copied from azure-ai-evaluation 1.18.1 (the earliest release
    # that ships these symbols).
    def _stringify_tool_result(result):
        """Render a tool_result value as a string the LLM judge can read.

        Tool outputs arrive in mixed shapes depending on the producer: function/MCP tools usually
        emit a plain ``str``, while built-in grounding tools (``azure_ai_search``, ``azure_fabric``,
        ``sharepoint_grounding``) emit a list/dict. Falling back to ``f"{result}"`` for the latter
        produced a Python ``repr`` (single quotes, trailing commas) that the LLM had to
        reverse-engineer. Strings are passed through unchanged (zero behavior change for function/MCP
        tools), anything else is serialized as JSON with ``default=str`` so non-JSON-native values do
        not raise, and ``None`` renders as the empty string.

        :param result: The raw tool_result value.
        :type result: Any
        :return: A string representation suitable for an LLM prompt.
        :rtype: str
        """
        if result is None:
            return ""
        if isinstance(result, str):
            return result
        try:
            return json.dumps(result, default=str, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(result)

    def _log_safe_summary(obj):
        """Return a non-sensitive structural summary of a payload for safe logging.

        The raw payload may contain customer-controlled data (tool arguments, tool results, assistant
        text, database rows, file content, etc.) which can include credentials or PII. Logging the
        payload itself risks leaking that data into telemetry sinks at any log level. This helper
        returns shape-only metadata - type, length, top-level keys/roles - which is sufficient to
        diagnose schema drift without exposing values.

        :param obj: The payload to summarize.
        :type obj: Any
        :return: A shape-only, non-sensitive summary string.
        :rtype: str
        """
        try:
            type_name = type(obj).__name__
            if isinstance(obj, list):
                roles = []
                for item in obj[:10]:
                    if isinstance(item, dict):
                        role = item.get("role")
                        if isinstance(role, str):
                            roles.append(role)
                roles_summary = roles if roles else "n/a"
                return f"type={type_name} len={len(obj)} roles={roles_summary}"
            if isinstance(obj, dict):
                keys = sorted(k for k in obj.keys() if isinstance(k, str))[:10]
                return f"type={type_name} top_keys={keys}"
            length = len(obj) if hasattr(obj, "__len__") else "n/a"
            return f"type={type_name} len={length}"
        except Exception:  # pylint: disable=broad-except
            return f"type={type(obj).__name__} (summary unavailable)"


logger = logging.getLogger(__name__)


# ``` updated _exceptions.py
# Extend ErrorTarget enum if needed
def _create_extended_error_target(ErrorTarget):
    """Create an extended ErrorTarget enum that includes TOOL_OUTPUT_UTILIZATION_EVALUATOR."""
    existing_members = {member.name: member.value for member in ErrorTarget}
    existing_members["TOOL_OUTPUT_UTILIZATION_EVALUATOR"] = "ToolOutputUtilizationEvaluator"

    ErrorTarget = Enum("ExtendedErrorTarget", existing_members)
    return ErrorTarget


ErrorTarget = _create_extended_error_target(ErrorTarget)
# ```


# ``` updated utils.py
def _filter_to_used_tools(tool_definitions, msgs_lists, logger=None):
    """Filter the tool definitions to only include those that were actually used in the messages lists."""
    try:
        used_tool_names = set()
        any_tools_used = False
        for msgs in msgs_lists:
            for msg in msgs:
                if msg.get("role") == "assistant" and "content" in msg:
                    for content in msg.get("content", []):
                        if content.get("type") == "tool_call":
                            any_tools_used = True
                            if "tool_call" in content and "function" in content["tool_call"]:
                                used_tool_names.add(content["tool_call"]["function"])
                            elif "name" in content:
                                used_tool_names.add(content["name"])

        filtered_tools = [tool for tool in tool_definitions if tool.get("name") in used_tool_names]
        if any_tools_used and not filtered_tools:
            if logger:
                logger.warning("No tool definitions matched the tools used in the messages. Returning original list.")
            filtered_tools = tool_definitions

        return filtered_tools
    except Exception as e:
        if logger:
            logger.warning(f"Failed to filter tool definitions, returning original list. Error: {e}")
        return tool_definitions


def _load_decision_questions(path: str, question_id: str) -> Dict:
    """Load this independently packaged evaluator's applicability and scoring questions."""
    from azure.ai.evaluation._legacy.prompty._yaml_utils import load_yaml

    rubric = json.loads(json.dumps(load_yaml(path)))
    return {"status": rubric["status"], question_id: rubric["result"]}


@experimental
class ToolOutputUtilizationEvaluator(ModelEvaluatorBase[Union[str, float]]):
    """Evaluate how effectively an AI agent uses tool outputs.

    This evaluator checks whether the agent correctly incorporates information from tools into its responses.

    Scoring is based on two levels:
    1. Pass - effectively utilizes tool outputs and accurately incorporates the information into its response.
    2. Fail - fails to properly utilize tool outputs or incorrectly incorporates the information into its response.

    The evaluation includes the score, a brief explanation, and a final pass/fail result.


    :param model_config: Configuration for the Azure OpenAI model.
    :type model_config: Union[~azure.ai.evaluation.AzureOpenAIModelConfiguration,
        ~azure.ai.evaluation.OpenAIModelConfiguration]

    .. admonition:: Example:
        .. literalinclude:: ../samples/evaluation_samples_evaluate.py
            :start-after: [START tool_output_utilization_evaluator]
            :end-before: [END tool_output_utilization_evaluator]
            :language: python
            :dedent: 8
            :caption: Initialize and call a ToolOutputUtilizationEvaluator with a query and response.

    .. admonition:: Example using Azure AI Project URL:

        .. literalinclude:: ../samples/evaluation_samples_evaluate_fdp.py
            :start-after: [START tool_output_utilization_evaluator]
            :end-before: [END tool_output_utilization_evaluator]
            :language: python
            :dedent: 8
            :caption: Initialize and call ToolOutputUtilizationEvaluator
                using Azure AI Project URL in the following format
                https://{resource_name}.services.ai.azure.com/api/projects/{project_name}
    """

    _supports_decision_models = True
    _binary_decision = True
    _DECISION_FILE = "tool_output_utilization.decision.yaml"
    _PROMPTY_FILE = "tool_output_utilization.prompty"
    _RESULT_KEY = "tool_output_utilization"
    _OPTIONAL_PARAMS = ["tool_definitions"]
    _NO_TOOL_DEFINITIONS_MESSAGE = "Tool definitions must be provided."

    _validator: ValidatorInterface

    _DEFAULT_TOOL_OUTPUT_UTILIZATION_SCORE = 1

    id = "azureai://built-in/evaluators/tool_output_utilization"
    """Evaluator identifier, experimental and to be used only with evaluation in cloud."""

    @override
    def __init__(
        self,
        model_config,
        *,
        credential=None,
        probability_threshold=None,
        **kwargs,
    ):
        """Initialize the Tool Output Utilization Evaluator.

        :keyword probability_threshold: Decision-only probability cutoff in [0, 1].
            Overrides model_config["probability_threshold"] without mutating the configuration.
            The default is 0.75; applicability uses a separate fixed cutoff of 0.5.
        :paramtype probability_threshold: Optional[float]
        """
        current_dir = os.path.dirname(__file__)
        prompty_path = os.path.join(current_dir, self._PROMPTY_FILE)

        # Initialize input validator
        self._validator = ToolDefinitionsValidator(
            error_target=ErrorTarget.TOOL_OUTPUT_UTILIZATION_EVALUATOR,
            optional_tool_definitions=True,
            check_for_unsupported_tools=True,
        )
        # These tools are supported by this evaluator. Some remain in the SDK's
        # UNSUPPORTED_TOOLS list, so remove them from this validator instance.
        self._validator.UNSUPPORTED_TOOLS = [
            tool
            for tool in self._validator.UNSUPPORTED_TOOLS
            if tool
            not in (
                "azure_ai_search",
                "azure_fabric",
                "bing_custom_search",
                "bing_grounding",
                "openapi_call",
                "sharepoint_grounding",
                "web_search",
            )
        ]

        decision_selected = isinstance(model_config, dict) and model_config.get("type") == "decision"
        if probability_threshold is not None:
            if not decision_selected:
                raise EvaluationException(
                    message="probability_threshold is only supported for Decision models.",
                    blame=ErrorBlame.USER_ERROR,
                    category=ErrorCategory.INVALID_VALUE,
                    target=ErrorTarget.TOOL_OUTPUT_UTILIZATION_EVALUATOR,
                )
            model_config = {**model_config, "probability_threshold": probability_threshold}
        if decision_selected and not _SDK_SUPPORTS_DECISION:
            raise EvaluationException(
                message="Decision models require an azure-ai-evaluation version with decision model support.",
                blame=ErrorBlame.USER_ERROR,
                category=ErrorCategory.INVALID_VALUE,
                target=ErrorTarget.TOOL_OUTPUT_UTILIZATION_EVALUATOR,
            )

        super().__init__(
            model_config=model_config,
            prompty_file=prompty_path,
            result_key=self._RESULT_KEY,
            threshold=self._DEFAULT_TOOL_OUTPUT_UTILIZATION_SCORE,
            credential=credential,
            _higher_is_better=True,
            **kwargs,
        )

        self._decision_strategy = None
        if decision_selected:
            runner = self._decision_model_runner
            self._decision_strategy = DecisionEvaluationStrategy(
                runner,
                result_key=self._result_key,
                error_target=ErrorTarget.TOOL_OUTPUT_UTILIZATION_EVALUATOR,
                questions=_load_decision_questions(os.path.join(current_dir, self._DECISION_FILE), self._result_key),
                scoring=BinaryScoring(runner.probability_threshold),
                threshold=self._threshold,
                timeout=self._LLM_CALL_TIMEOUT,
            )

    @override
    async def _real_call(self, **kwargs):
        """Perform asynchronous call where real end-to-end evaluation logic is executed.

        :keyword kwargs: The inputs to evaluate.
        :type kwargs: Dict
        :return: The evaluation result.
        :rtype: Union[DoEvalResult[T_EvalValue], AggregateResult[T_EvalValue]]
        """
        if "conversation" in kwargs:
            raise EvaluationException(
                message="conversation is not a supported input. Use messages, query, and response instead.",
                blame=ErrorBlame.USER_ERROR,
                category=ErrorCategory.INVALID_VALUE,
                target=ErrorTarget.TOOL_OUTPUT_UTILIZATION_EVALUATOR,
            )

        messages = kwargs.pop("messages", None)
        if messages is not None:
            try:
                kwargs["query"], kwargs["response"] = _split_messages_at_latest_user(messages)
            except ValueError as exc:
                raise EvaluationException(
                    message=str(exc),
                    blame=ErrorBlame.USER_ERROR,
                    category=ErrorCategory.INVALID_VALUE,
                    target=ErrorTarget.TOOL_OUTPUT_UTILIZATION_EVALUATOR,
                ) from exc

        self._validator.validate_eval_input(kwargs)
        return await self._the_super_real_call(**kwargs)

    async def _the_super_real_call(self, **kwargs):
        """Perform the asynchronous call where real end-to-end evaluation logic runs.

        :keyword kwargs: The inputs to evaluate.
        :type kwargs: Dict
        :return: The evaluation result.
        :rtype: Union[DoEvalResult[T_EvalValue], AggregateResult[T_EvalValue]]
        """
        if self._decision_strategy is not None:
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

    @overload
    def __call__(
        self,
        *,
        query: Union[str, List[dict]],
        response: Union[str, List[dict]],
        tool_definitions: Optional[Union[dict, List[dict]]] = None,
    ) -> Dict[str, Union[str, float]]:
        """Evaluate tool output utilization for a given query, response, and optional tool defintions.

        The query and response can be either a string or a list of messages.
        Example with string inputs and no tools:
            evaluator = ToolOutputUtilizationEvaluator(model_config)
            query = "What is the weather today?"
            response = "The weather is sunny."

            result = evaluator(query=query, response=response)

        Example with list of messages:
            evaluator = ToolOutputUtilizationEvaluator(model_config)
            query = [
                {
                    "role": "system",
                    "content": "You are a helpful customer service assistant.",
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Hi, can you check the status of my last order?",
                        }
                    ],
                },
            ]

            response = [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Sure! Let me look that up for you."}
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_call",
                            "tool_call": {
                                "id": "tool_1",
                                "type": "function",
                                "function": {
                                    "name": "get_order_status",
                                    "arguments": {"order_id": "123"},
                                },
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "tool_1",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_result": '{"order_id": "123", "status": "shipped"}',
                        }
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "Your order 123 has been shipped and is on its way!",
                        }
                    ],
                },
            ]

            tool_definitions = [
                {
                    "name": "get_order_status",
                    "description": "Retrieve the status of an order by its ID.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "order_id": {
                                "type": "string",
                                "description": "The order ID to check.",
                            }
                        },
                    },
                }
            ]


            result = evaluator(query=query, response=response, tool_definitions=tool_definitions)

        :keyword query: The query being evaluated, either a string or a list of messages.
        :paramtype query: Union[str, List[dict]]
        :keyword response: The response being evaluated, either a string or a list of messages
        (full agent response potentially including tool calls)
        :paramtype response: Union[str, List[dict]]
        :keyword tool_definitions: An optional list of messages containing the tool definitions the agent is aware of.
            When not provided, the evaluation is skipped and reported as not applicable.
        :paramtype tool_definitions: Optional[Union[dict, List[dict]]]
        :return: A dictionary with the tool output utilization evaluation results.
        :rtype: Dict[str, Union[str, float]]
        """

    @override
    def __call__(  # pylint: disable=docstring-missing-param
        self,
        *args,
        **kwargs,
    ):
        """Invoke the instance using the overloaded __call__ signature.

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
        """Do Tool Output Utilization evaluation.

        :param eval_input: The input to the evaluator. Expected to contain whatever inputs are needed for the _flow
            method
        :type eval_input: Dict
        :return: The evaluation result.
        :rtype: Dict
        """
        # we override the _do_eval method as we want the output to be a dictionary,
        # which is a different schema than _base_prompty_eval.py
        if ("query" not in eval_input) and ("response" not in eval_input):
            raise EvaluationException(
                message="Query and response are required inputs to the Tool Output Utilization evaluator.",
                internal_message="Query and response are required inputs to the Tool Output Utilization evaluator.",
                blame=ErrorBlame.USER_ERROR,
                category=ErrorCategory.MISSING_FIELD,
                target=ErrorTarget.TOOL_OUTPUT_UTILIZATION_EVALUATOR,
            )

        if _is_intermediate_response(eval_input.get("response")):
            return self._return_not_applicable_result(
                "Intermediate response. Please provide the agent's final response for evaluation.",
                self._threshold,
            )
        if not eval_input.get("tool_definitions"):
            return self._return_not_applicable_result(self._NO_TOOL_DEFINITIONS_MESSAGE, self._threshold)
        if isinstance(eval_input.get("response"), list):
            eval_input["response"] = _preprocess_messages(deepcopy(eval_input["response"]))
        if isinstance(eval_input.get("query"), list):
            eval_input["query"] = _preprocess_messages(deepcopy(eval_input["query"]))

        # If response or tool_definitions are strings, pass directly without reformatting
        # Process each parameter individually - strings pass through, dicts get reformatted
        tool_definitions = eval_input["tool_definitions"]
        if not isinstance(tool_definitions, str):
            if not isinstance(eval_input.get("query"), str) and not isinstance(eval_input.get("response"), str):
                filtered_tool_definitions = _filter_to_used_tools(
                    tool_definitions=tool_definitions,
                    msgs_lists=[eval_input["query"], eval_input["response"]],
                    logger=logger,
                )
            else:
                filtered_tool_definitions = tool_definitions
            eval_input["tool_definitions"] = reformat_tool_definitions(filtered_tool_definitions, logger)

        if not isinstance(eval_input.get("query"), str):
            eval_input["query"] = reformat_conversation_history(
                eval_input["query"],
                logger,
                include_system_messages=True,
                include_tool_messages=True,
            )
        if not isinstance(eval_input.get("response"), str):
            eval_input["response"] = reformat_agent_response(
                eval_input["response"], logger, include_tool_messages=True
            )

        if self._decision_strategy is not None:
            return await self._decision_strategy.evaluate(eval_input)

        prompty_output_dict = await self._flow(timeout=self._LLM_CALL_TIMEOUT, **eval_input)
        llm_output = prompty_output_dict.get("llm_output", prompty_output_dict)
        if isinstance(llm_output, dict):
            # Handle skipped status from LLM
            llm_status = llm_output.get("status", "completed")
            if llm_status == "skipped":
                reason = llm_output.get("reason", "")
                result = self._return_not_applicable_result(reason, self._threshold)
                token_metadata = self._get_token_metadata(prompty_output_dict)
                result[f"{self._result_key}_properties"] = {
                    **(llm_output.get("properties", {}) or {}), **token_metadata,
                }
                result.update({f"{self._result_key}_{key}": value for key, value in token_metadata.items()})
                return result

            unusable = self._unusable_judge_output(llm_output)
            if unusable is not None:
                return self._unscored_error_result(unusable, llm_output, prompty_output_dict)
            score = float(llm_output["score"])
            score_result = "pass" if score >= 1.0 else "fail"
            reason = llm_output.get("reason", "")
            llm_properties = llm_output.get("properties", {}) or {}
            token_metadata = self._get_token_metadata(prompty_output_dict)
            llm_properties.update(token_metadata)

            result = {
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
            result.update({f"{self._result_key}_{key}": value for key, value in token_metadata.items()})
            return result
        raise EvaluationException(
            message="Evaluator returned invalid output.",
            blame=ErrorBlame.SYSTEM_ERROR,
            category=ErrorCategory.FAILED_EXECUTION,
            target=ErrorTarget.TOOL_OUTPUT_UTILIZATION_EVALUATOR,
        )
