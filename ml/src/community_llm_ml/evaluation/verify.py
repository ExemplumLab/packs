from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from community_llm_ml.evaluation.environment import CaseTrace
from community_llm_ml.evaluation.packs import (
    ExactExpected,
    JsonExpected,
    NoToolExpected,
    PackCase,
    ToolCallExpected,
)

# Environments' search tools normalize free-text queries; treat the expected query
# case-insensitively so a correct search is not failed for casing.
CASEFOLD_ARGUMENT_KEYS = frozenset({"query"})


@dataclass(frozen=True)
class VerifyResult:
    passed: bool
    detail: str
    failure_mode: str = ""


def _arguments_match(
    expected: Any,
    actual: Any,
    *,
    key: str | None = None,
) -> bool:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(
            key_name in actual and _arguments_match(value, actual[key_name], key=key_name)
            for key_name, value in expected.items()
        )
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            return False
        return all(
            _arguments_match(left, right) for left, right in zip(expected, actual, strict=True)
        )
    if key in CASEFOLD_ARGUMENT_KEYS and isinstance(expected, str) and isinstance(actual, str):
        return expected.casefold() == actual.casefold()
    # Keep JSON types distinct: bool is not 1, and "1" is not 1. Numeric int/float
    # equality is retained because JSON has one number type.
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return expected == actual
    if type(expected) is not type(actual):
        return False
    return expected == actual


def _tool_calls_match(
    case: PackCase, trace: CaseTrace, expected: ToolCallExpected
) -> tuple[bool, str, str]:
    actual = trace.tool_calls
    if len(actual) != len(expected.calls):
        mode = "extra_calls" if len(actual) > len(expected.calls) else "missing_calls"
        return False, f"expected {len(expected.calls)} tool call(s), got {len(actual)}", mode
    for index, (wanted, got) in enumerate(zip(expected.calls, actual, strict=True)):
        if wanted.name != got["name"]:
            return False, f"call {index}: expected {wanted.name}, got {got['name']}", "wrong_call"
        if not _arguments_match(wanted.arguments, got["arguments"]):
            return (
                False,
                f"call {index} ({wanted.name}): expected arguments {wanted.arguments}, got {got['arguments']}",
                "wrong_arguments",
            )
    return True, "tool calls matched", "passed"


def _json_match(expected: JsonExpected, trace: CaseTrace) -> tuple[bool, str, str]:
    if not trace.final_text.strip():
        return False, "no final message to parse as JSON", "no_final_message"
    try:
        value = json.loads(trace.final_text)
    except json.JSONDecodeError as exc:
        return False, f"final message is not valid JSON: {exc.msg}", "invalid_json"
    if expected.json_schema:
        try:
            Draft202012Validator(expected.json_schema).validate(value)
        except ValidationError as exc:
            return False, f"JSON schema: {exc.message}", "schema_mismatch"
    if not _arguments_match(expected.value, value):
        return (
            False,
            f"JSON value mismatch: expected {expected.value}, got {value}",
            "wrong_value",
        )
    return True, "JSON matched", "passed"


def _normalize(text: str, mode: str) -> str:
    text = text.strip()
    if mode == "loose":
        text = text.lower()
        text = re.sub(r"[\s]+", " ", text)
        text = re.sub(r"[^\w\s]", "", text)
    return text


def _exact_match(expected: ExactExpected, trace: CaseTrace) -> tuple[bool, str, str]:
    wanted = _normalize(expected.value, expected.normalize)
    got = _normalize(trace.final_text, expected.normalize)
    if wanted == got:
        return True, "exact match", "passed"
    return False, f"expected {wanted!r}, got {got!r}", "wrong_value"


def verify_case(case: PackCase, trace: CaseTrace) -> VerifyResult:
    if trace.error:
        return VerifyResult(False, f"harness error: {trace.error}", "harness_error")
    expected = case.expected
    if isinstance(expected, ToolCallExpected):
        passed, detail, failure_mode = _tool_calls_match(case, trace, expected)
    elif isinstance(expected, NoToolExpected):
        if trace.tool_calls:
            passed, detail, failure_mode = False, "tool was called", "tool_called"
        elif not trace.final_text.strip():
            passed, detail, failure_mode = False, "no final message", "empty_final"
        else:
            passed, detail, failure_mode = True, "no tool calls", "passed"
    elif isinstance(expected, JsonExpected):
        passed, detail, failure_mode = _json_match(expected, trace)
    elif isinstance(expected, ExactExpected):
        passed, detail, failure_mode = _exact_match(expected, trace)
    else:  # pragma: no cover - pydantic union is exhaustive
        passed, detail, failure_mode = (
            False,
            f"unknown expected type {type(expected).__name__}",
            "unknown",
        )
    return VerifyResult(passed, detail, failure_mode)
