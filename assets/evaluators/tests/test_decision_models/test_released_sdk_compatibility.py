# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Exercise released SDK chat compatibility without live model calls."""

import asyncio
from copy import deepcopy
import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from azure.ai.evaluation._evaluators import _common
from azure.ai.evaluation._exceptions import EvaluationException


CHAT_CONFIG = {"azure_endpoint": "https://example.openai.azure.com", "azure_deployment": "test-model"}
DECISION_CONFIG = {"type": "decision", "azure_endpoint": "https://example.services.ai.azure.com",
                   "azure_deployment": "Decision-1", "api_key": "test-only"}
BUILTIN = Path(__file__).parents[2] / "builtin"
EVALUATORS = [("task_completion", "TaskCompletionEvaluator"), ("tool_call_accuracy", "ToolCallAccuracyEvaluator")]
STRATEGY_MODULE = "azure.ai.evaluation._evaluators._common._prompty_strategy"
DECISION_MODULE = "azure.ai.evaluation._evaluators._common._decision_strategy"
METADATA = {
    "prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5,
    "finish_reason": "stop", "model": "test", "sample_input": "input", "sample_output": "output",
}
OUTPUT_METADATA = {
    "input_token_count": 2, "output_token_count": 3, "total_token_count": 5,
    "finish_reason": "stop", "model_id": "test", "sample_input": "input", "sample_output": "output",
}
MESSAGES = [{"role": "user", "content": "Say hello"}, {"role": "assistant", "content": "Hello"}]


@pytest.mark.parametrize("name,class_name", EVALUATORS)
def test_standalone_asset_packages_native_rubrics_without_public_auth(tmp_path, name, class_name):
    """The published evaluator path includes native rubrics and excludes authentication from its public schema."""
    from azure.ai.evaluation._legacy.prompty._yaml_utils import load_yaml
    from jsonschema import ValidationError, validate

    spec = load_yaml(str(BUILTIN / name / "spec.yaml"))
    package = tmp_path / "evaluator"
    shutil.copytree(BUILTIN / name / spec["path"], package, ignore=shutil.ignore_patterns("__pycache__"))
    module = runpy.run_path(str(package / f"_{name}.py"))
    evaluator_class = module[class_name]
    files = [evaluator_class._DECISION_FILE]
    if name == "task_completion":
        files.append(evaluator_class._MULTI_TURN_DECISION_FILE)
    for filename in files:
        questions = module["_load_decision_questions"](str(package / filename), name)
        assert set(questions) == {"status", name}
        assert questions["status"]["type"] == "noul"
        assert questions[name]["type"] == ("noul" if name == "task_completion" else "score")
    schema = spec["initParameterSchema"]
    public_config = {key: value for key, value in DECISION_CONFIG.items() if key != "api_key"}
    validate({"deployment_name": "chat-model"}, schema)
    for level in spec["supportedEvaluationLevels"]:
        validate({"deployment_name": "chat-model", "evaluation_level": level}, schema)
    if name == "tool_call_accuracy":
        for level in ("conversation", "unsupported"):
            with pytest.raises(ValidationError):
                validate({"deployment_name": "chat-model", "evaluation_level": level}, schema)
    assert "model_config" not in schema["properties"]
    assert "not" not in schema
    for selection in ({}, {"model_config": public_config}):
        with pytest.raises(ValidationError):
            validate(selection, schema)
    for auth_field in ("api_key", "credential", "authorization", "headers"):
        with pytest.raises(ValidationError):
            validate({"model_config": {**public_config, auth_field: "not-public"}}, schema)
    if name == "task_completion":
        validate({"deployment_name": "Decision-1", "probability_threshold": 0.8}, schema)
        for selection in ({"deployment_name": "Decision-1"},):
            for cutoff in (-0.1, 1.1, "0.8", True):
                with pytest.raises(ValidationError):
                    validate({**selection, "probability_threshold": cutoff}, schema)


def test_chat_completion_rejects_decision_probability_cutoff_before_loading_prompty():
    """A caller's Decision-only cutoff cannot be ignored on the released chat backend."""
    module = runpy.run_path(str(BUILTIN / "task_completion" / "evaluator" / "_task_completion.py"))
    with patch("azure.ai.evaluation._legacy.prompty.AsyncPrompty.load") as load:
        with pytest.raises(EvaluationException, match="only supported for Decision models"):
            module["TaskCompletionEvaluator"](dict(CHAT_CONFIG), probability_threshold=0.8)
    load.assert_not_called()


def _inputs(name):
    return {"query": "Say hello", "response": "Hello"} if name == "task_completion" else {
        "query": "Weather in Paris?",
        "tool_calls": [{"type": "tool_call", "name": "weather", "tool_call_id": "call-1", "arguments": {}}],
        "tool_definitions": [{"name": "weather", "parameters": {}}],
    }


def _exercise_chat_usage(
    module, tmp_path, name="tool_call_accuracy", class_name="ToolCallAccuracyEvaluator",
    *, skipped=False, conversation=False, intermediate=False,
):
    from azure.ai.evaluation import evaluate

    with patch("azure.ai.evaluation._legacy.prompty.AsyncPrompty.load"):
        evaluator = module[class_name](
            dict(CHAT_CONFIG), **({"evaluation_level": "conversation"} if conversation else {}),
        )
    metadata = {
        "input_token_count": 9 if skipped else 10, "output_token_count": 3,
        "total_token_count": 12 if skipped else 13,
        "model_id": "chat-judge-skip-fixture" if skipped else "measured-chat-model",
    }
    flow = AsyncMock(return_value={
        "llm_output": {
            "score": None if skipped else 5, "status": "skipped" if skipped else "completed",
            "reason": "not applicable" if skipped else "Measured chat judgment.", "properties": {"custom": True},
        }, **metadata,
    })
    evaluator._flow = flow
    if conversation:
        evaluator._multi_turn_flow = flow
    inputs = _inputs(name)
    if intermediate:
        inputs["query"] = [{"role": "user", "content": [{"type": "text", "text": inputs["query"]}]}]
        inputs["response"] = [{"role": "assistant", "content": [
            {"type": "function_call", "name": "weather", "arguments": {}, "tool_call_id": "call-1"},
        ]}]
    data = tmp_path / "usage.jsonl"
    data.write_text(json.dumps(inputs) + "\n", encoding="utf-8")
    result = evaluate(
        data=str(data), evaluators={"accuracy": evaluator}, _convert_to_aoai_evaluation_result=True,
    )
    row, = result["_evaluation_results_list"]
    metric, = row["results"]
    assert metric["metric"] == name
    if skipped or intermediate:
        assert metric["status"] == "skipped"
        assert metric["score"] is None and metric["passed"] is None
    if intermediate:
        flow.assert_not_awaited()
        assert result["_evaluation_summary"]["per_model_usage"] == []
        assert not any(metric.get("sample", {}).get("usage", {}).values())
        return
    flow.assert_awaited_once()
    if skipped:
        assert metric["reason"] == "Not applicable: not applicable"
        assert metric["properties"]["custom"] is True
    else:
        assert metric["score"] == 5 and metric["passed"] is True
    usage = {
        "prompt_tokens": metadata["input_token_count"], "completion_tokens": 3,
        "total_tokens": metadata["total_token_count"],
    }
    assert {key: metric["properties"][key] for key in usage} == usage
    assert metric["sample"]["model"] == metadata["model_id"]
    assert metric["sample"]["usage"] == usage
    assert result["_evaluation_summary"]["per_model_usage"] == [{
        "model_name": metadata["model_id"], "invocation_count": 1,
        **usage, "cached_tokens": 0,
    }]


def test_chat_usage_reaches_actual_batch_conversion_and_totals(tmp_path):
    """Retain measured chat usage exactly once through the installed SDK's public batch path."""
    module = runpy.run_path(str(BUILTIN / "tool_call_accuracy" / "evaluator" / "_tool_call_accuracy.py"))
    _exercise_chat_usage(module, tmp_path)


@pytest.mark.parametrize("name,class_name,conversation,intermediate", [
    ("task_completion", "TaskCompletionEvaluator", False, False),
    ("task_completion", "TaskCompletionEvaluator", True, False),
    ("tool_call_accuracy", "ToolCallAccuracyEvaluator", False, False),
    ("task_completion", "TaskCompletionEvaluator", False, True),
    ("tool_call_accuracy", "ToolCallAccuracyEvaluator", False, True),
])
def test_skipped_chat_usage_reaches_actual_batch_conversion(
    tmp_path, name, class_name, conversation, intermediate,
):
    """Distinguish measured model skips from pre-inference skips through actual SDK conversion."""
    module = runpy.run_path(str(BUILTIN / name / "evaluator" / f"_{name}.py"))
    _exercise_chat_usage(
        module, tmp_path, name, class_name, skipped=True, conversation=conversation, intermediate=intermediate,
    )


def _expected(name, score, threshold, *, skipped=False, metadata=None):
    passed = score >= (1 if name == "task_completion" else threshold) if not skipped else None
    result = {
        name: score,
        f"{name}_score": score,
        f"{name}_passed": passed,
        f"{name}_result": "not_applicable" if skipped else "pass" if passed else "fail",
        f"{name}_reason": "Not applicable: reason" if skipped else "reason",
        f"{name}_status": "skipped" if skipped else "completed",
        f"{name}_threshold": threshold,
        f"{name}_properties": metadata if skipped else {"custom": True, **metadata},
    }
    result.update({f"{name}_{key}": value for key, value in metadata.items()})
    return result


def _exercise_chat(module, name, class_name):
    evaluator_class = module[class_name]
    threshold = 0.25 if name == "task_completion" else 3
    original = AsyncMock(side_effect=AssertionError("Original flow must not run"))
    with patch("azure.ai.evaluation._legacy.prompty.AsyncPrompty.load", return_value=original):
        evaluator = evaluator_class(dict(CHAT_CONFIG), threshold=threshold)
    if module["PromptyEvaluationStrategy"] is not None:
        assert isinstance(evaluator._strategy, module["PromptyEvaluationStrategy"])
    else:
        assert evaluator._strategy is None
    replacement = AsyncMock()
    evaluator._flow = replacement
    for score in ([0, 0.5, 1] if name == "task_completion" else [1, 2, 3, 5]):
        replacement.return_value = {
            "llm_output": {"score": score, "reason": "reason", "properties": {"custom": True}}, **OUTPUT_METADATA,
        }
        expected = _expected(name, float(score), threshold, metadata=METADATA)
        assert evaluator(**_inputs(name)) == expected
        assert asyncio.run(evaluator._to_async()(**_inputs(name))) == expected
        assert replacement.await_args.kwargs["timeout"] == evaluator._LLM_CALL_TIMEOUT

    replacement.return_value = {"llm_output": {"status": "skipped", "reason": "reason"}, **OUTPUT_METADATA}
    empty_metadata = {key: 0 if key.endswith("tokens") else "" for key in METADATA}
    expected = _expected(name, None, threshold, skipped=True, metadata=METADATA)
    assert evaluator(**_inputs(name)) == expected
    assert asyncio.run(evaluator._to_async()(**_inputs(name))) == expected

    for output in (["invalid"], {"llm_output": "{\"score\": 1}"}, "invalid", None):
        replacement.return_value = output
        with pytest.raises(EvaluationException, match="invalid output"):
            evaluator(**_inputs(name))
    if name == "tool_call_accuracy":
        for result_type in ("tool_result", "function_call_output", "openapi_call_output"):
            _exercise_selected_chat_results(evaluator_class, result_type=result_type)
        for score in (None, 0, -1, 6, "invalid", float("nan")):
            replacement.return_value = {"llm_output": {"score": score}}
            with pytest.raises(EvaluationException, match="Invalid score"):
                evaluator(**_inputs(name))
        replacement.return_value = {"llm_output": {}}
        with pytest.raises(EvaluationException, match="Invalid score"):
            evaluator(**_inputs(name))
    else:
        # A missing, out-of-range or judge-reported-error score is an unscored error row that keeps its usage.
        for unusable in ({}, {"score": 2}, {"status": "error", "score": 1}):
            replacement.return_value = {"llm_output": unusable, **OUTPUT_METADATA}
            unscored = evaluator(**_inputs(name))
            assert unscored["task_completion"] is None
            assert unscored["task_completion_result"] == "error"
            assert unscored["task_completion_status"] == "error"
            assert unscored["task_completion_total_tokens"] == METADATA["total_tokens"]
            assert unscored["task_completion_model"] == METADATA["model"]
        replacement.return_value = {"llm_output": {"score": 1}}
        replacement.reset_mock()
        multi = AsyncMock(return_value={
            "llm_output": {"score": 0, "reason": "reason", "properties": {"custom": True}}, **OUTPUT_METADATA,
        })
        evaluator._multi_turn_flow = multi
        assert evaluator(messages=MESSAGES) == _expected(name, 0.0, threshold, metadata=METADATA)
        assert asyncio.run(evaluator._to_async()(messages=MESSAGES))["task_completion_result"] == "fail"
        replacement.assert_not_awaited()
        assert "User turn 1:" in multi.await_args.kwargs["messages"]
        assert "Agent turn 1:" in multi.await_args.kwargs["messages"]
        multi.return_value = {"llm_output": {"status": "skipped", "reason": "reason"}}
        assert evaluator(messages=MESSAGES) == _expected(name, None, threshold, skipped=True, metadata=empty_metadata)
        for level in ("conversation", "turn"):
            with patch("azure.ai.evaluation._legacy.prompty.AsyncPrompty.load", return_value=original):
                routed = evaluator_class(dict(CHAT_CONFIG), evaluation_level=level)
            routed._flow = AsyncMock(return_value={"llm_output": {"score": 1}})
            routed._multi_turn_flow = AsyncMock(return_value={"llm_output": {"score": 0}})
            inputs = _inputs(name) if level == "conversation" else {"messages": MESSAGES}
            assert routed(**inputs)["task_completion_score"] == (0 if level == "conversation" else 1)
            selected = routed._multi_turn_flow if level == "conversation" else routed._flow
            unused = routed._flow if level == "conversation" else routed._multi_turn_flow
            selected.assert_awaited_once()
            unused.assert_not_awaited()
    original.assert_not_awaited()
    if not module["_SDK_SUPPORTS_DECISION"]:
        with patch("azure.ai.evaluation._legacy.prompty.AsyncPrompty.load") as load:
            with pytest.raises(EvaluationException, match="version with decision model support"):
                evaluator_class(dict(DECISION_CONFIG))
            load.assert_not_called()


def _exercise_selected_chat_results(
    evaluator_class, *, as_dict=False, include_response_calls=False, result_type="tool_result",
):
    evaluator = evaluator_class(dict(CHAT_CONFIG))
    flow = evaluator._flow
    captured = []

    async def render_only(timeout, **prepared):
        captured.append((deepcopy(prepared), json.dumps(flow.render(**prepared))))
        return {"llm_output": {"score": 5, "reason": "Mocked judgment."}}

    evaluator._flow = AsyncMock(side_effect=render_only)
    selected = {
        "type": "tool_call", "name": "search", "tool_call_id": "selected",
        "arguments": {"q": "selected query"},
    }
    sibling = {**selected, "tool_call_id": "sibling", "arguments": {"q": "unselected query"}}
    outcomes = ({"value": "selected success"}, {"error": "selected timeout"})
    for outcome in outcomes:
        response = [
            {"role": "tool", "tool_call_id": "sibling",
             "content": [{"type": result_type, result_type: "unselected result"}]},
            {"role": "tool", "tool_call_id": "selected",
             "content": [{"type": result_type, result_type: outcome}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Done."}]},
        ]
        if include_response_calls:
            response.insert(0, {"role": "assistant", "content": [
                sibling, {**selected, "arguments": {"q": "response arguments must not replace selection"}},
            ]})
        inputs = {
            "query": "Find selected query", "tool_calls": deepcopy(selected) if as_dict else [deepcopy(selected)],
            "response": response, "tool_definitions": [{"name": "search", "parameters": {}}],
        }
        original = deepcopy(inputs)
        evaluator(**inputs)
        prepared, rendered = captured[-1]
        assert prepared["tool_calls"] == [{**selected, "tool_result": outcome}]
        assert set(prepared) == {"query", "tool_calls", "tool_definitions"}
        assert next(iter(outcome.values())) in rendered
        assert all(text not in rendered for text in (
            "unselected query", "unselected result", "response arguments must not replace selection",
        ))
        assert inputs == original
    assert captured[0][1] != captured[1][1]
    assert evaluator._flow.await_count == 2


@pytest.mark.parametrize("as_dict", [False, True])
@pytest.mark.parametrize("include_response_calls", [False, True])
@pytest.mark.parametrize("result_type", ["tool_result", "function_call_output", "openapi_call_output"])
def test_chat_selected_calls_render_matching_execution_results(as_dict, include_response_calls, result_type):
    """Render distinct success/error evidence without replacing selected calls, leaking siblings or mutating inputs."""
    module = runpy.run_path(str(BUILTIN / "tool_call_accuracy" / "evaluator" / "_tool_call_accuracy.py"))
    _exercise_selected_chat_results(
        module["ToolCallAccuracyEvaluator"], as_dict=as_dict,
        include_response_calls=include_response_calls, result_type=result_type,
    )


@pytest.mark.parametrize("call_id", [None, "unmatched"])
def test_chat_selected_calls_do_not_guess_execution_result_matches(call_id):
    """Leave existing selected evidence untouched when no nonempty call ID matches."""
    module = runpy.run_path(str(BUILTIN / "tool_call_accuracy" / "evaluator" / "_tool_call_accuracy.py"))
    evaluator = module["ToolCallAccuracyEvaluator"](dict(CHAT_CONFIG))
    selected = {
        "type": "tool_call", "name": "search", "arguments": {"q": "selected"},
        "tool_result": "explicit result",
    }
    if call_id is not None:
        selected["tool_call_id"] = call_id
    inputs = {
        "query": "Search", "tool_calls": [selected], "tool_definitions": [{"name": "search"}],
        "response": [{"role": "tool", "tool_call_id": "other",
                      "content": [{"type": "tool_result", "tool_result": "unrelated result"}]}],
    }
    original = deepcopy(inputs)
    assert evaluator._convert_kwargs_to_eval_input(**inputs)["tool_calls"] == [selected]
    assert inputs == original


@pytest.mark.parametrize("name,class_name", EVALUATORS)
@pytest.mark.parametrize("capabilities", ["shared", "old_base", "old_sdk", "no_strategy", "no_decision",
                                          "no_strategy_symbol", "no_decision_symbol"])
def test_released_sdk_prompt_strategy_and_decision_rejection(monkeypatch, name, class_name, capabilities):
    """Preserve chat evaluation and reject unsupported Decision configurations across SDK capabilities."""
    if capabilities in ("old_base", "old_sdk"):
        monkeypatch.delattr(_common, "ModelEvaluatorBase", raising=False)
    if capabilities in ("old_sdk", "no_strategy"):
        monkeypatch.setitem(sys.modules, STRATEGY_MODULE, None)
    if capabilities == "no_decision":
        monkeypatch.setitem(sys.modules, DECISION_MODULE, None)
    if capabilities == "no_strategy_symbol":
        if sys.modules.get(STRATEGY_MODULE) is None:
            pytest.skip("Installed SDK has no shared Prompty strategy to remove")
        monkeypatch.delattr(sys.modules[STRATEGY_MODULE], "PromptyEvaluationStrategy")
    if capabilities == "no_decision_symbol":
        if sys.modules.get(DECISION_MODULE) is None:
            pytest.skip("Installed SDK has no Decision strategy to remove")
        monkeypatch.delattr(sys.modules[DECISION_MODULE], "DecisionEvaluationStrategy")
    module = runpy.run_path(str(BUILTIN / name / "evaluator" / f"_{name}.py"))
    if capabilities in ("old_base", "old_sdk", "no_decision", "no_decision_symbol"):
        assert module["_SDK_SUPPORTS_DECISION"] is False
    base = getattr(_common, "ModelEvaluatorBase", _common.PromptyEvaluatorBase)
    assert issubclass(module[class_name], base)
    _exercise_chat(module, name, class_name)


@pytest.mark.parametrize("name,class_name", EVALUATORS)
@pytest.mark.parametrize("error", [ImportError("Broken SDK module"), ModuleNotFoundError(name="broken_dependency")])
def test_broken_strategy_import_is_not_hidden(monkeypatch, name, class_name, error):
    """Propagate broken strategy imports rather than treating them as unavailable SDK features."""
    import builtins

    original_import = builtins.__import__

    def import_with_broken_strategy(module_name, *args, **kwargs):
        if module_name == STRATEGY_MODULE:
            raise error
        return original_import(module_name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_with_broken_strategy)
    with pytest.raises(type(error)) as caught:
        runpy.run_path(str(BUILTIN / name / "evaluator" / f"_{name}.py"))
    assert caught.value is error


@pytest.mark.parametrize("version", ["1.17.0", "1.18.2", "1.18.8", "1.18.9", "1.18.10", "1.18.11", "1.18.12"])
@pytest.mark.parametrize("name,class_name", EVALUATORS)
def test_actual_released_wheel_standalone_asset(tmp_path, version, name, class_name, released_sdk_target):
    """Verify standalone asset chat evaluation with an isolated released SDK installation."""
    target = released_sdk_target(version)
    package = tmp_path / "evaluator"
    shutil.copytree(BUILTIN / name / "evaluator", package, ignore=shutil.ignore_patterns("__pycache__"))
    script = """
import importlib.util
import runpy
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import azure.ai.evaluation as sdk
from azure.ai.evaluation._version import VERSION
assert Path(sdk.__file__).is_relative_to(Path(sys.argv[1])), sdk.__file__
assert VERSION == sys.argv[6], VERSION
tests = runpy.run_path(sys.argv[2])
module = runpy.run_path(sys.argv[3])
# 1.18.10 and later parse chat output with the shared Prompty strategy on the newer evaluator base.
has_strategy = importlib.util.find_spec('azure.ai.evaluation._evaluators._common._prompty_strategy') is not None
assert (module['PromptyEvaluationStrategy'] is not None) == has_strategy
common = sdk._evaluators._common
assert module['ModelEvaluatorBase'] is getattr(common, 'ModelEvaluatorBase', common.PromptyEvaluatorBase)
if not has_strategy:
    assert not module['_SDK_SUPPORTS_DECISION']
tests['_exercise_chat'](module, sys.argv[4], sys.argv[5])
if sys.argv[4] == 'tool_call_accuracy' and VERSION == '1.18.9':
    tests['_exercise_chat_usage'](module, Path(sys.argv[3]).parent)
if VERSION == '1.18.9':
    for conversation in ([False, True] if sys.argv[4] == 'task_completion' else [False]):
        tests['_exercise_chat_usage'](
            module, Path(sys.argv[3]).parent, sys.argv[4], sys.argv[5], skipped=True, conversation=conversation,
        )
    tests['_exercise_chat_usage'](
        module, Path(sys.argv[3]).parent, sys.argv[4], sys.argv[5], skipped=True, intermediate=True,
    )
for name, loaded in tuple(sys.modules.items()):
    if name.startswith('azure.ai.evaluation') and getattr(loaded, '__file__', None):
        assert Path(loaded.__file__).is_relative_to(Path(sys.argv[1])), (name, loaded.__file__)
print('Released SDK standalone sync/async chat checks passed')
"""
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-c", script, str(target), str(Path(__file__).resolve()),
         str(package / f"_{name}.py"), name, class_name, version],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name,class_name", [
    ("output_quality", "OutputQualityEvaluator"), ("tool_use_quality", "ToolUseQualityEvaluator"),
])
@pytest.mark.parametrize("version", ["1.17.0", "1.18.2", "1.18.8", "1.18.9"])
def test_actual_released_wheel_composite_package(tmp_path, name, class_name, version, released_sdk_target):
    """Exercise copied composite packages against explicitly provisioned released SDKs without providers."""
    target = released_sdk_target(version)
    package = tmp_path / "evaluator"
    shutil.copytree(BUILTIN / name / "evaluator", package, ignore=shutil.ignore_patterns("__pycache__"))
    script = """
import runpy
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch
import azure.ai.evaluation as sdk
from azure.ai.evaluation._version import VERSION
assert Path(sdk.__file__).is_relative_to(Path(sys.argv[1])), sdk.__file__
assert VERSION == sys.argv[4], VERSION
module = runpy.run_path(sys.argv[2])
cls = module[sys.argv[3]]
assert not module['_SDK_SUPPORTS_DECISION']
assert module['ModelEvaluatorBase'] is sdk._evaluators._common.PromptyEvaluatorBase
config = {'azure_endpoint': 'https://example.openai.azure.com', 'azure_deployment': 'chat'}
original = dict(config)
thresholds = {cls._EVALUATORS[0]['name']: 3.5}
evaluator = cls(config, threshold=thresholds)
assert config == original
thresholds[cls._EVALUATORS[0]['name']] = -1
assert evaluator._threshold_for(cls._EVALUATORS[0]['name']) == 3.5
output = {'llm_output': {member['name']: {'score': member['max'], 'status': 'completed', 'reason': 'test'}
                       for member in cls._EVALUATORS}, 'input_token_count': 30, 'output_token_count': 4,
          'total_token_count': 34, 'model_id': 'actual-model'}
actual_turn = evaluator._flow
actual_conversation = evaluator._multi_turn_flow
async def render_only(timeout, **inputs):
    flow = actual_conversation if 'messages' in inputs else actual_turn
    rendered = flow.render(**inputs)
    assert 'Hello' in str(rendered)
    return output
evaluator._flow = AsyncMock(side_effect=render_only)
evaluator._multi_turn_flow = AsyncMock(side_effect=render_only)
inputs = {'query': 'Hello?', 'response': 'Hello'}
legacy_thresholds = (1, 2, 3, 4, 5) if cls._RESULT_KEY == 'output_quality' else (0, 1)
omitted = cls(config)
omitted._flow = AsyncMock(side_effect=render_only)
numeric_evaluators = [cls(config, threshold=value) for value in legacy_thresholds]
for legacy_numeric in numeric_evaluators:
    legacy_numeric._flow = AsyncMock(side_effect=render_only)
maximum_output = output
for likert_score, binary_score in ((3, 1), (2, 1), (3, 0)):
    output = {**maximum_output, 'llm_output': {
        member['name']: {'score': likert_score if member['max'] == 5 else binary_score,
                         'status': 'completed', 'reason': 'test'} for member in cls._EVALUATORS}}
    expected = omitted(**inputs)
    assert expected[cls._RESULT_KEY] == int(likert_score == 3 and binary_score == 1)
    for legacy_numeric in numeric_evaluators:
        legacy_result = legacy_numeric(**inputs)
        assert legacy_result == expected
        for member in cls._EVALUATORS:
            assert legacy_result[member['name'] + '_threshold'] == member['default_threshold']
output = maximum_output
assert evaluator(**inputs)[cls._RESULT_KEY] == 1
assert evaluator(**inputs, tool_definitions=None)[cls._RESULT_KEY] == 1
assert evaluator(messages=[{'role': 'user', 'content': 'Hello?'}, {'role': 'assistant', 'content': 'Hello'}])[
    cls._RESULT_KEY] == 1
if cls._RESULT_KEY == 'output_quality':
    renders = []
    async def record(timeout, **flow_inputs):
        flow = actual_conversation if 'messages' in flow_inputs else actual_turn
        renders.append(str(flow.render(**flow_inputs)))
        return output
    evaluator._flow = AsyncMock(side_effect=record)
    evaluator._multi_turn_flow = AsyncMock(side_effect=record)
    hello = [{'role': 'user', 'content': 'Hello?'}, {'role': 'assistant', 'content': 'Hello'}]
    evaluator(**inputs, context='Context marker 4711')
    evaluator(messages=hello, context='Context marker 4712')
    evaluator(**inputs, context=' ')
    evaluator(messages=hello, context='<>')
    assert 'Context marker 4711' in renders[0] and 'GROUNDEDNESS CONTEXT' in renders[0], renders[0]
    assert 'Context marker 4712' in renders[1] and 'GROUNDEDNESS_CONTEXT' in renders[1], renders[1]
    assert all('GROUNDEDNESS' not in text for text in renders[2:]), renders[2:]
for invalid in (True, '3', {'unknown': 1}, {cls._EVALUATORS[0]['name']: True}):
    try:
        cls(config, threshold=invalid)
    except module['EvaluationException']:
        pass
    else:
        raise AssertionError('Invalid threshold accepted')
try:
    cls({'type': 'decision', 'azure_endpoint': 'https://example.services.ai.azure.com',
         'azure_deployment': 'Decision-1'})
except module['EvaluationException'] as exc:
    assert 'parse support' in str(exc)
else:
    raise AssertionError('Decision accepted by released SDK')
for name, loaded in tuple(sys.modules.items()):
    if name.startswith('azure.ai.evaluation') and getattr(loaded, '__file__', None):
        assert Path(loaded.__file__).is_relative_to(Path(sys.argv[1])), (name, loaded.__file__)
print('Released composite package chat/threshold/capability checks passed')
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(target)
    result = subprocess.run(
        [sys.executable, "-c", script, str(target), str(package / f"_{name}.py"), class_name, version],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("version", ["1.17.0", "1.18.2", "1.18.8", "1.18.9", "1.18.10", "1.18.11", "1.18.12"])
@pytest.mark.parametrize("configured", [False, True])
def test_released_sdk_absence_is_an_actionable_skip(tmp_path, monkeypatch, released_sdk_target, version, configured):
    """Explain missing opt-in or isolated SDK installations without failing clean machines."""
    if configured:
        monkeypatch.setenv("AZUREML_COMPAT_SDK_ROOT", str(tmp_path))
    else:
        monkeypatch.delenv("AZUREML_COMPAT_SDK_ROOT", raising=False)
    with pytest.raises(pytest.skip.Exception, match="AZUREML_COMPAT_SDK_ROOT"):
        released_sdk_target(version)
