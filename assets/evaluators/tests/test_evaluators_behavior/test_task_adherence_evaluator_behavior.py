# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Behavioral tests for Task Adherence Evaluator."""

import asyncio
import builtins
from copy import deepcopy
from typing import Any, Dict, List
from unittest.mock import patch

import pytest
from azure.ai.evaluation._exceptions import EvaluationException

from .base_tools_evaluator_behavior_test import BaseToolsEvaluatorBehaviorTest
from .base_decision_routing_test import (
    CHAT_CONFIG,
    DECISION_CONFIG,
    PROMPTY_LOAD,
    DecisionRoutingTests,
    construct_evaluator,
    enable_fake_decision_sdk,
)
from .base_evaluator_behavior_test import _TurnLevelUtilE2ETests, _MessagesUtilE2ETests
from .base_tool_evaluation_test import BaseToolEvaluationTest
from .base_validator_unit_test import (
    AgentResponseReformatUnitTests,
    ConversationSerializationUnitTests,
    ConversationValidatorToolCheckUnitTests,
    ConversationValidatorUnitTests,
    CorePromptyValidatorUnitTests,
    MessagePreprocessUnitTests,
    MessagesOrQueryResponseUnitTests,
    SuperDoEvalNotApplicableUnitTests,
    ToolDefinitionsValidatorUnitTests,
)
from . import common_tool_test_data as data
from ...builtin.task_adherence.evaluator._task_adherence import (
    TaskAdherenceEvaluator,
    EvaluationLevel,
    serialize_messages,
)
from ..common.evaluator_mock_config import (
    create_mocked_evaluator,
    run_none_score_not_applicable,
)


def _split_tool_lines(expected_response: str) -> Dict[str, str]:
    """Return the expected judge inputs: tool calls and results in ``tool_calls``, the assistant text in ``response``.

    The shared expected strings render the whole agent turn inline, as other evaluators receive it.
    """
    lines = expected_response.split("\n")
    is_tool = [line.startswith(("[TOOL_CALL]", "[TOOL_RESULT]")) for line in lines]
    return {
        "response": "\n".join(line for line, tool in zip(lines, is_tool) if not tool),
        "tool_calls": "\n".join(line for line, tool in zip(lines, is_tool) if tool),
    }


def _split_tool_block(expected_response: str) -> Dict[str, str]:
    """Split one contiguous tool call and result whose arguments span several lines."""
    start = expected_response.index("[TOOL_CALL]")
    end = expected_response.index("\n", expected_response.index("[TOOL_RESULT]"))
    return {
        "response": expected_response[:start] + expected_response[end + 1:],
        "tool_calls": expected_response[start:end],
    }


@pytest.mark.unittest
class TestTaskAdherenceEvaluatorBehavior(
    BaseToolsEvaluatorBehaviorTest, BaseToolEvaluationTest, _TurnLevelUtilE2ETests, _MessagesUtilE2ETests
):
    """
    Behavioral tests for Task Adherence Evaluator.

    Tests different input formats and scenarios.
    """

    # region Expected flow inputs for each test
    test_function_tool_local_calls_expected_flow_inputs = {
        "system_message": "",
        "query": data.LOCAL_CALLS_EXPECTED_FLOW_QUERY,
        **_split_tool_lines(data.LOCAL_CALLS_EXPECTED_FLOW_RESPONSE),
    }

    test_code_interpreter_expected_flow_inputs = {
        "system_message": "",
        "query": data.CODE_INTERPRETER_EXPECTED_FLOW_QUERY,
        **_split_tool_block(data.CODE_INTERPRETER_EXPECTED_FLOW_RESPONSE),
    }

    test_bing_grounding_expected_flow_inputs = {
        "system_message": "",
        "query": data.BING_GROUNDING_EXPECTED_FLOW_QUERY,
        **_split_tool_lines(data.BING_GROUNDING_EXPECTED_FLOW_RESPONSE),
    }

    test_bing_custom_search_expected_flow_inputs = {
        "system_message": "",
        "query": data.BING_CUSTOM_SEARCH_EXPECTED_FLOW_QUERY,
        **_split_tool_lines(data.BING_CUSTOM_SEARCH_EXPECTED_FLOW_RESPONSE),
    }

    test_file_search_expected_flow_inputs = {
        "system_message": "",
        "query": data.FILE_SEARCH_EXPECTED_FLOW_QUERY,
        **_split_tool_lines(data.FILE_SEARCH_EXPECTED_FLOW_RESPONSE),
    }

    test_azure_ai_search_expected_flow_inputs = {
        "system_message": "",
        "query": data.AZURE_AI_SEARCH_EXPECTED_FLOW_QUERY,
        **_split_tool_lines(data.AZURE_AI_SEARCH_EXPECTED_FLOW_RESPONSE),
    }

    test_sharepoint_grounding_expected_flow_inputs = {
        "system_message": "",
        "query": data.SHAREPOINT_EXPECTED_FLOW_QUERY,
        **_split_tool_lines(data.SHAREPOINT_EXPECTED_FLOW_RESPONSE),
    }

    test_fabric_data_agent_expected_flow_inputs = {
        "system_message": "",
        "query": data.FABRIC_EXPECTED_FLOW_QUERY,
        **_split_tool_lines(data.FABRIC_EXPECTED_FLOW_RESPONSE),
    }

    test_openapi_expected_flow_inputs = {
        "system_message": "",
        "query": data.OPENAPI_EXPECTED_FLOW_QUERY,
        **_split_tool_lines(data.OPENAPI_EXPECTED_FLOW_RESPONSE),
    }

    test_web_search_expected_flow_inputs = {
        "system_message": "",
        "query": data.WEB_SEARCH_EXPECTED_FLOW_QUERY,
        **_split_tool_lines(data.WEB_SEARCH_EXPECTED_FLOW_RESPONSE),
    }

    test_browser_automation_expected_flow_inputs = {
        "system_message": "",
        "query": data.BROWSER_AUTOMATION_EXPECTED_FLOW_QUERY,
        **_split_tool_lines(data.BROWSER_AUTOMATION_EXPECTED_FLOW_RESPONSE),
    }

    test_image_generation_expected_flow_inputs = {
        "system_message": "",
        "query": data.IMAGE_GEN_EXPECTED_FLOW_QUERY,
        **_split_tool_lines(data.IMAGE_GEN_EXPECTED_FLOW_RESPONSE),
    }

    test_memory_search_expected_flow_inputs = {
        "system_message": "",
        "query": data.MEMORY_SEARCH_EXPECTED_FLOW_QUERY,
        **_split_tool_lines(data.MEMORY_SEARCH_EXPECTED_FLOW_RESPONSE),
    }

    test_kb_mcp_expected_flow_inputs = {
        "system_message": "",
        "query": data.KB_MCP_EXPECTED_FLOW_QUERY,
        **_split_tool_lines(data.KB_MCP_EXPECTED_FLOW_RESPONSE),
    }

    test_mcp_expected_flow_inputs = {
        "system_message": "",
        "query": data.MCP_EXPECTED_FLOW_QUERY,
        **_split_tool_lines(data.MCP_EXPECTED_FLOW_RESPONSE),
    }
    # endregion

    evaluator_type = TaskAdherenceEvaluator

    MINIMAL_RESPONSE = BaseToolsEvaluatorBehaviorTest.email_tool_call_and_assistant_response


def _create_mocked_evaluator():
    """Create a TaskAdherenceEvaluator with both _flow and _multi_turn_flow mocked."""
    return create_mocked_evaluator(TaskAdherenceEvaluator, "task_adherence")


# region Conversation-level (messages) behavioral tests

VALID_MESSAGES: List[Dict[str, Any]] = [
    {
        "role": "user",
        "content": [{"type": "text", "text": "Book a flight from NYC to London for next Friday."}],
    },
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "I found a direct British Airways flight at $450. Shall I book it?"}
        ],
    },
    {
        "role": "user",
        "content": [{"type": "text", "text": "Yes, book it."}],
    },
    {
        "role": "assistant",
        "content": [{"type": "text", "text": "Done! Your flight is booked. Confirmation sent."}],
    },
]

VALID_TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "search_flights",
        "description": "Search for flights between two cities.",
        "parameters": {
            "type": "object",
            "properties": {
                "origin": {"type": "string"},
                "destination": {"type": "string"},
            },
        },
    }
]


@pytest.mark.unittest
class TestTaskAdherenceMultiturnBehavior:
    """Behavioral tests for the multi-turn (messages) path of TaskAdherenceEvaluator."""

    def test_messages_valid_input(self):
        """Valid messages list produces expected output fields."""
        evaluator = _create_mocked_evaluator()
        result = evaluator(messages=VALID_MESSAGES)

        assert "task_adherence" in result
        assert "task_adherence_result" in result
        assert "task_adherence_reason" in result
        assert "task_adherence_properties" in result
        assert "task_adherence_threshold" in result
        assert result["task_adherence"] in (0.0, 1.0)

    def test_messages_with_tool_definitions(self):
        """Messages plus tool_definitions works correctly."""
        evaluator = _create_mocked_evaluator()
        result = evaluator(messages=VALID_MESSAGES, tool_definitions=VALID_TOOL_DEFINITIONS)

        assert "task_adherence" in result
        assert result["task_adherence"] in (0.0, 1.0)

    def test_messages_empty_list_raises_error(self):
        """Empty messages list raises validation error."""
        evaluator = _create_mocked_evaluator()
        with pytest.raises(EvaluationException):
            evaluator(messages=[])

    def test_messages_invalid_type_raises_error(self):
        """Non-list messages raises validation error."""
        evaluator = _create_mocked_evaluator()
        with pytest.raises(EvaluationException):
            evaluator(messages="not a list")

    def test_messages_with_system_message(self):
        """Messages with a system message are handled correctly."""
        evaluator = _create_mocked_evaluator()
        messages_with_system = [
            {"role": "system", "content": "You are a helpful travel assistant."},
        ] + VALID_MESSAGES
        result = evaluator(messages=messages_with_system)

        assert "task_adherence" in result
        assert result["task_adherence"] in (0.0, 1.0)

    def test_messages_uses_multi_turn_flow(self):
        """Messages input calls _multi_turn_flow and not _flow."""
        evaluator = _create_mocked_evaluator()
        evaluator(messages=VALID_MESSAGES)

        evaluator._multi_turn_flow.assert_called_once()
        evaluator._flow.assert_not_called()

    def test_query_response_uses_single_turn_flow(self):
        """query/response input still calls _flow and not _multi_turn_flow."""
        evaluator = _create_mocked_evaluator()
        evaluator(query="Plan a trip.", response="Here's your itinerary.")

        evaluator._flow.assert_called_once()
        evaluator._multi_turn_flow.assert_not_called()

    def test_messages_without_tool_definitions(self):
        """Messages path does not inject tool_definitions when absent."""
        evaluator = _create_mocked_evaluator()
        evaluator(messages=VALID_MESSAGES)

        call_kwargs = evaluator._multi_turn_flow.call_args
        assert "tool_definitions" not in call_kwargs.kwargs

    def test_messages_rejects_invalid_role(self):
        """Messages with invalid role raise validation error."""
        evaluator = _create_mocked_evaluator()
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
            {"role": "narrator", "content": [{"type": "text", "text": "The agent answered."}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]},
        ]
        with pytest.raises(EvaluationException, match="Invalid role"):
            evaluator(messages=messages)

    def test_messages_rejects_no_user_message(self):
        """Messages without user role raise validation error."""
        evaluator = _create_mocked_evaluator()
        messages = [
            {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]},
        ]
        with pytest.raises(EvaluationException, match="user"):
            evaluator(messages=messages)

    def test_messages_rejects_no_assistant_message(self):
        """Messages without assistant role raise validation error."""
        evaluator = _create_mocked_evaluator()
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
        ]
        with pytest.raises(EvaluationException, match="assistant"):
            evaluator(messages=messages)

    def test_messages_intermediate_response(self):
        """Messages ending with only tool calls are accepted (mid-execution guard removed to align with SDK)."""
        evaluator = _create_mocked_evaluator()
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "Search for info."}]},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "function_call",
                        "name": "search_info",
                        "tool_call_id": "call_1",
                        "arguments": {"query": "info"},
                    }
                ],
            },
        ]
        result = evaluator(messages=messages)
        assert isinstance(result, dict)

# endregion


# region evaluation_level tests

def _create_mocked_evaluator_with_level(evaluation_level=None):
    """Create a TaskAdherenceEvaluator with evaluation_level and mocked flows."""
    return create_mocked_evaluator(
        TaskAdherenceEvaluator, "task_adherence", evaluation_level=evaluation_level
    )


@pytest.mark.unittest
class TestTaskAdherenceEvaluationLevel:
    """Tests for the evaluation_level parameter."""

    def test_auto_detect_uses_multi_turn_for_messages(self):
        """Default (None) mode auto-detects multi-turn when messages provided."""
        evaluator = _create_mocked_evaluator_with_level(evaluation_level=None)
        evaluator(messages=VALID_MESSAGES)
        evaluator._multi_turn_flow.assert_called_once()
        evaluator._flow.assert_not_called()

    def test_auto_detect_uses_single_turn_for_query_response(self):
        """Default (None) mode auto-detects single-turn when query/response provided."""
        evaluator = _create_mocked_evaluator_with_level(evaluation_level=None)
        evaluator(query="Plan a trip.", response="Here's your itinerary.")
        evaluator._flow.assert_called_once()
        evaluator._multi_turn_flow.assert_not_called()

    def test_forced_conversation_with_messages(self):
        """Forced conversation level works with messages."""
        evaluator = _create_mocked_evaluator_with_level(
            evaluation_level=EvaluationLevel.CONVERSATION
        )
        result = evaluator(messages=VALID_MESSAGES)
        evaluator._multi_turn_flow.assert_called_once()
        evaluator._flow.assert_not_called()
        assert "task_adherence" in result

    def test_forced_turn_with_query_response(self):
        """Forced turn level works with query/response."""
        evaluator = _create_mocked_evaluator_with_level(
            evaluation_level=EvaluationLevel.TURN
        )
        result = evaluator(query="Plan a trip.", response="Here's your itinerary.")
        evaluator._flow.assert_called_once()
        evaluator._multi_turn_flow.assert_not_called()
        assert "task_adherence" in result

    def test_forced_conversation_with_query_response_message_lists_converts(self):
        """Forced conversation level converts query/response message lists into messages."""
        evaluator = _create_mocked_evaluator_with_level(
            evaluation_level=EvaluationLevel.CONVERSATION
        )
        result = evaluator(query=VALID_MESSAGES[:3], response=VALID_MESSAGES[3:])
        evaluator._multi_turn_flow.assert_called_once()
        evaluator._flow.assert_not_called()
        call_kwargs = evaluator._multi_turn_flow.call_args
        merged_messages = call_kwargs.kwargs.get("messages", "")
        assert "Book a flight from NYC to London for next Friday." in merged_messages
        assert "Yes, book it." in merged_messages
        assert "Done! Your flight is booked. Confirmation sent." in merged_messages
        assert "task_adherence" in result

    def test_forced_turn_with_messages_converts(self):
        """Forced turn level converts messages into query/response around the latest user turn."""
        evaluator = _create_mocked_evaluator_with_level(
            evaluation_level=EvaluationLevel.TURN
        )
        result = evaluator(messages=VALID_MESSAGES)
        evaluator._flow.assert_called_once()
        evaluator._multi_turn_flow.assert_not_called()
        call_kwargs = evaluator._flow.call_args
        query_text = call_kwargs.kwargs.get("query", "")
        response_text = call_kwargs.kwargs.get("response", "")
        assert "Yes, book it." in query_text
        assert "Done! Your flight is booked. Confirmation sent." in response_text
        assert "task_adherence" in result

    def test_forced_conversation_with_string_query_response_wraps_to_messages(self):
        """Forced conversation level wraps string query/response into messages and uses multi-turn."""
        evaluator = _create_mocked_evaluator_with_level(
            evaluation_level=EvaluationLevel.CONVERSATION
        )
        result = evaluator(query="Plan a trip.", response="Here's your itinerary.")
        evaluator._multi_turn_flow.assert_called_once()
        evaluator._flow.assert_not_called()
        call_kwargs = evaluator._multi_turn_flow.call_args
        conversation_text = call_kwargs.kwargs.get("messages", "")
        assert "Plan a trip." in conversation_text
        assert "Here's your itinerary." in conversation_text
        assert "task_adherence" in result

    def test_forced_conversation_with_empty_string_query_raises(self):
        """Forced conversation level rejects empty string query."""
        evaluator = _create_mocked_evaluator_with_level(
            evaluation_level=EvaluationLevel.CONVERSATION
        )
        with pytest.raises(EvaluationException):
            evaluator(query="", response="Here's your itinerary.")

    def test_forced_turn_with_messages_without_response_raises_invalid_value(self):
        """Forced turn level requires response messages after the latest user turn."""
        evaluator = _create_mocked_evaluator_with_level(
            evaluation_level=EvaluationLevel.TURN
        )
        with pytest.raises(EvaluationException, match="Response list cannot be empty"):
            evaluator(
                messages=[
                    {"role": "user", "content": [{"type": "text", "text": "Book a flight."}]},
                    {"role": "assistant", "content": [{"type": "text", "text": "Where to?"}]},
                    {"role": "user", "content": [{"type": "text", "text": "To London."}]},
                ]
            )

    def test_string_level_conversation(self):
        """String 'conversation' is accepted as evaluation_level."""
        evaluator = _create_mocked_evaluator_with_level(evaluation_level="conversation")
        result = evaluator(messages=VALID_MESSAGES)
        evaluator._multi_turn_flow.assert_called_once()
        evaluator._flow.assert_not_called()
        assert "task_adherence" in result

    def test_string_level_turn(self):
        """String 'turn' is accepted as evaluation_level."""
        evaluator = _create_mocked_evaluator_with_level(evaluation_level="turn")
        result = evaluator(query="Plan a trip.", response="Here's your itinerary.")
        evaluator._flow.assert_called_once()
        evaluator._multi_turn_flow.assert_not_called()
        assert "task_adherence" in result

    def test_empty_string_level_defaults_to_auto_detect_messages(self):
        """Empty string evaluation_level is treated as None (auto-detect) and uses multi-turn for messages."""
        evaluator = _create_mocked_evaluator_with_level(evaluation_level="")
        result = evaluator(messages=VALID_MESSAGES)
        evaluator._multi_turn_flow.assert_called_once()
        evaluator._flow.assert_not_called()
        assert "task_adherence" in result

    def test_empty_string_level_defaults_to_auto_detect_query_response(self):
        """Empty string evaluation_level is treated as None (auto-detect) and uses single-turn for query/response."""
        evaluator = _create_mocked_evaluator_with_level(evaluation_level="")
        evaluator(query="Plan a trip.", response="Here's your itinerary.")
        evaluator._flow.assert_called_once()
        evaluator._multi_turn_flow.assert_not_called()

    def test_invalid_string_level_raises(self):
        """Invalid string evaluation_level raises at init time."""
        with pytest.raises(EvaluationException, match="Invalid evaluation_level"):
            _create_mocked_evaluator_with_level(evaluation_level="batch")

    def test_invalid_type_level_raises(self):
        """Non-string/non-enum evaluation_level raises at init time."""
        with pytest.raises(EvaluationException, match="Invalid evaluation_level"):
            _create_mocked_evaluator_with_level(evaluation_level=42)


# endregion


# region serialize_messages tests


@pytest.mark.unittest
class TestTaskAdherenceSerializeMessages:
    """Unit tests for the serialize_messages helper used by task adherence."""

    def test_simple_conversation(self):
        """Simple user/assistant exchange serializes correctly."""
        messages = [
            {"role": "user", "content": "What color is the sky?"},
            {"role": "assistant", "content": "The sky is blue."},
        ]
        result = serialize_messages(messages)
        assert "User turn 1:" in result
        assert "What color is the sky?" in result
        assert "Agent turn 1:" in result
        assert "The sky is blue." in result

    def test_system_content_block_list_flattened_to_string(self):
        """System message with content-block list is flattened, not passed as raw list."""
        messages = [
            {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
        ]
        result = serialize_messages(messages)
        assert "You are a helpful assistant." in result
        assert "SYSTEM_PROMPT:" in result

    def test_developer_content_block_list_flattened_to_string(self):
        """Developer message with content-block list is treated like system."""
        messages = [
            {"role": "developer", "content": [{"type": "text", "text": "Be concise."}]},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        result = serialize_messages(messages)
        assert "Be concise." in result

    def test_system_string_content_still_works(self):
        """System message with plain string content still works after the fix."""
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
        ]
        result = serialize_messages(messages)
        assert "You are helpful." in result

    def test_user_content_block_list_produces_flat_turns(self):
        """User messages with content-block lists produce correctly flattened turns."""
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "Question one."}]},
            {"role": "assistant", "content": "Answer one."},
        ]
        result = serialize_messages(messages)
        assert "Question one." in result
        assert "User turn 1:" in result

    def test_multi_text_block_user_message(self):
        """User message with multiple text blocks produces flat turn content."""
        messages = [
            {"role": "user", "content": [
                {"type": "text", "text": "Part A."},
                {"type": "text", "text": "Part B."},
            ]},
            {"role": "assistant", "content": "Got it."},
        ]
        result = serialize_messages(messages)
        assert "Part A." in result
        assert "Part B." in result

    def test_system_content_block_multi_text(self):
        """System message with multiple text blocks joins them with newline."""
        messages = [
            {"role": "system", "content": [
                {"type": "text", "text": "Rule 1."},
                {"type": "text", "text": "Rule 2."},
            ]},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
        ]
        result = serialize_messages(messages)
        assert "Rule 1." in result
        assert "Rule 2." in result


# endregion


# region None score handling tests


@pytest.mark.unittest
class TestTaskAdherenceNoneScoreHandling:
    """Regression tests for None-score handling in _do_eval (math.isnan(None) fix).

    When the flow returns a skipped/None score, _do_eval must return the standardized
    not-applicable result instead of crashing on math.isnan(None).
    """

    def test_turn_level_none_score_does_not_crash(self):
        """Turn-level eval with score=None from _flow returns not-applicable."""
        run_none_score_not_applicable(
            TaskAdherenceEvaluator,
            "task_adherence",
            query="Plan a trip to Paris.",
            response="Here is your itinerary.",
        )

    def test_conversation_level_none_score_does_not_crash(self):
        """Conversation-level eval with score=None from _multi_turn_flow returns not-applicable."""
        run_none_score_not_applicable(TaskAdherenceEvaluator, "task_adherence", messages=VALID_MESSAGES)


# endregion


@pytest.mark.unittest
class TestTaskAdherenceValidatorUnit(
    CorePromptyValidatorUnitTests,
    SuperDoEvalNotApplicableUnitTests,
    MessagePreprocessUnitTests,
    ConversationValidatorUnitTests,
    ConversationValidatorToolCheckUnitTests,
    ToolDefinitionsValidatorUnitTests,
    ConversationSerializationUnitTests,
    MessagesOrQueryResponseUnitTests,
    AgentResponseReformatUnitTests,
):
    """Low-level unit tests for task_adherence's repeated validators, utils and methods."""

    evaluator_class = TaskAdherenceEvaluator


@pytest.mark.unittest
class TestTaskAdherenceDoEvalBranches:
    """Cover task_adherence-specific ``_do_eval`` branches not exercised by the shared mixins."""

    def test_missing_query_and_response_raises(self):
        """Raise when neither query nor response is present in the turn-level input."""
        evaluator = create_mocked_evaluator(TaskAdherenceEvaluator, "task_adherence")
        with pytest.raises(EvaluationException):
            asyncio.run(evaluator._do_eval({}))


# region Native Decision routing coverage on the released SDK

DECISION_STRATEGY_MODULE = "azure.ai.evaluation._evaluators._common._decision_strategy"


@pytest.mark.unittest
class TestTaskAdherenceDecisionRouting(DecisionRoutingTests):
    """Cover the native Decision branches of task_adherence without a Decision-capable SDK."""

    result_key = "task_adherence"
    class_name = "TaskAdherenceEvaluator"
    inputs = {"query": "Plan a trip to Paris.", "response": "Here is your itinerary."}
    strategy_attribute = "_decision"
    scorings = ("BinaryScoring",)
    expected_strategies = 2

    def test_broken_decision_import_is_not_hidden(self, monkeypatch):
        """A broken SDK dependency propagates instead of being read as a missing Decision capability."""
        original_import = builtins.__import__
        error = ModuleNotFoundError(name="broken_dependency")

        def broken_import(name, *args, **kwargs):
            if name == DECISION_STRATEGY_MODULE:
                raise error
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", broken_import)
        with pytest.raises(ModuleNotFoundError) as caught:
            self.load()
        assert caught.value is error

    def test_turn_state_is_the_rendered_prompt_inputs(self, monkeypatch):
        """The turn-level native state is exactly the four fields the chat prompt renders, as strings."""
        module = self.load()
        sdk = enable_fake_decision_sdk(monkeypatch, module, self.class_name, result_key=self.result_key,
                                       scorings=self.scorings)
        evaluator, _ = construct_evaluator(module, self.class_name)
        result = evaluator(
            query=deepcopy(data.LOCAL_CALLS_QUERY),
            response=deepcopy(data.LOCAL_CALLS_RESPONSE),
            tool_definitions=deepcopy(data.LOCAL_CALLS_TOOL_DEFINITIONS),
        )
        assert result == {"task_adherence": 1}
        state = evaluator._decision.evaluate.await_args.args[0]
        assert state == {
            "system_message": "",
            "query": data.LOCAL_CALLS_EXPECTED_FLOW_QUERY,
            **_split_tool_lines(data.LOCAL_CALLS_EXPECTED_FLOW_RESPONSE),
        }
        sdk.scorings["BinaryScoring"].assert_called_with(sdk.runner.probability_threshold)
        evaluator._multi_turn_decision.evaluate.assert_not_awaited()

    def test_conversation_state_is_the_transcript_with_optional_tool_definitions(self, monkeypatch):
        """Messages route to the conversation strategy with the serialized transcript and rendered tools."""
        module = self.load()
        enable_fake_decision_sdk(monkeypatch, module, self.class_name, result_key=self.result_key,
                                 scorings=self.scorings)
        evaluator, _ = construct_evaluator(module, self.class_name)
        assert evaluator(messages=deepcopy(VALID_MESSAGES)) == {"task_adherence": 1}
        state = evaluator._multi_turn_decision.evaluate.await_args.args[0]
        assert set(state) == {"messages"}
        assert "Book a flight from NYC to London" in state["messages"]
        evaluator(messages=deepcopy(VALID_MESSAGES), tool_definitions=deepcopy(VALID_TOOL_DEFINITIONS))
        state = evaluator._multi_turn_decision.evaluate.await_args.args[0]
        assert set(state) == {"messages", "tool_definitions"}
        assert "search_flights" in state["tool_definitions"]
        evaluator._decision.evaluate.assert_not_awaited()

    def test_probability_cutoff_override_builds_a_new_configuration(self, monkeypatch):
        """The explicit cutoff reaches the model configuration without mutating the caller's mapping."""
        module = self.load()
        enable_fake_decision_sdk(monkeypatch, module, self.class_name, result_key=self.result_key,
                                 scorings=self.scorings)
        base = module["ModelEvaluatorBase"]
        chat_initializer = base.__init__
        seen = {}

        def capture(instance, **kwargs):
            seen.update(kwargs["model_config"])
            chat_initializer(instance, **kwargs)

        monkeypatch.setattr(base, "__init__", capture)
        config = dict(DECISION_CONFIG)
        original = dict(config)
        with patch(PROMPTY_LOAD):
            evaluator = module[self.class_name](config, probability_threshold=0.9)
        assert seen["probability_threshold"] == 0.9
        assert config == original
        assert evaluator._decision is not None

    def test_chat_configuration_rejects_probability_cutoff_before_loading_prompts(self):
        """A Decision-only cutoff on a chat configuration fails before any prompt is loaded."""
        with patch(PROMPTY_LOAD) as load:
            with pytest.raises(EvaluationException, match="only supported for Decision models"):
                TaskAdherenceEvaluator(dict(CHAT_CONFIG), probability_threshold=0.8)
        load.assert_not_called()

    def test_chat_skip_with_string_model_output_keeps_usage(self):
        """A skipped chat answer delivered as a JSON string keeps its properties and measured usage."""
        evaluator = _create_mocked_evaluator()
        usage = {"input_token_count": 4, "output_token_count": 2, "total_token_count": 6, "model_id": "chat"}
        parsed = evaluator._return_not_applicable_result(
            "No evidence", 0, {"llm_output": '{"properties": {"diagnostic": "empty"}}', **usage}
        )
        assert parsed["task_adherence"] is None
        assert parsed["task_adherence_status"] == "skipped"
        assert parsed["task_adherence_properties"]["diagnostic"] == "empty"
        assert parsed["task_adherence_properties"]["total_tokens"] == 6
        assert parsed["task_adherence_total_tokens"] == 6
        malformed = evaluator._return_not_applicable_result("No evidence", 0, {"llm_output": "not json", **usage})
        assert "diagnostic" not in malformed["task_adherence_properties"]
        assert malformed["task_adherence_properties"]["total_tokens"] == 6


# endregion
