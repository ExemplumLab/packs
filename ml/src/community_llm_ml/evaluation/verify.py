from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from community_llm_ml.evaluation.environment import CaseTrace
from community_llm_ml.evaluation.packs import (
    ConstraintsExpected,
    ExactExpected,
    JsonExpected,
    NoToolExpected,
    PackCase,
    QueryExecExpected,
    RankingExpected,
    ToolCallExpected,
)
from community_llm_ml.evaluation.sql_fixtures import SqlFixtureError, rows_match, run_readonly_query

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


def _submitted_data(trace: CaseTrace) -> dict[str, Any] | None:
    for call in reversed(trace.tool_calls):
        if call.get("name") != "submit_answer":
            continue
        arguments = call.get("arguments")
        if isinstance(arguments, dict) and isinstance(arguments.get("data"), dict):
            return arguments["data"]
    if trace.final_text.strip():
        try:
            value = json.loads(trace.final_text)
        except json.JSONDecodeError:
            return None
        if isinstance(value, dict):
            data = value.get("data", value)
            return data if isinstance(data, dict) else None
    return None


def _constraints_match(expected: ConstraintsExpected, trace: CaseTrace) -> tuple[bool, str, str]:
    data = _submitted_data(trace)
    if data is None:
        return False, "no submitted answer object", "missing_answer"
    if expected.value and not _arguments_match(expected.value, data):
        return (
            False,
            f"submitted fields mismatch: expected {expected.value}, got {data}",
            "wrong_value",
        )
    text = data.get(expected.text_field)
    if not isinstance(text, str):
        return False, f"submitted field {expected.text_field!r} is not a string", "missing_field"
    folded = text.casefold()
    for phrase in expected.required_substrings:
        if phrase.casefold() not in folded:
            return False, f"required phrase missing: {phrase!r}", "constraint_missing"
    for phrase in expected.forbidden_substrings:
        if phrase.casefold() in folded:
            return False, f"forbidden phrase present: {phrase!r}", "constraint_violation"
    if expected.min_chars is not None and len(text) < expected.min_chars:
        return False, f"text too short: {len(text)} < {expected.min_chars}", "too_short"
    if expected.max_chars is not None and len(text) > expected.max_chars:
        return False, f"text too long: {len(text)} > {expected.max_chars}", "too_long"
    return True, "constraints matched", "passed"


def _query_exec_match(expected: QueryExecExpected, trace: CaseTrace) -> tuple[bool, str, str]:
    data = _submitted_data(trace)
    if data is None:
        return False, "no submitted answer object", "missing_answer"
    sql = data.get("sql")
    if not isinstance(sql, str) or not sql.strip():
        return False, "submitted field 'sql' is missing or empty", "missing_field"
    try:
        rows = run_readonly_query(expected.fixture, sql)
    except SqlFixtureError as exc:
        return False, str(exc), "invalid_sql"
    if not rows_match(expected.rows, rows, ordered=expected.ordered):
        return False, f"query rows mismatch: expected {expected.rows}, got {rows}", "wrong_rows"
    return True, "query rows matched", "passed"


def _ranking_match(expected: RankingExpected, trace: CaseTrace) -> tuple[bool, str, str]:
    data = _submitted_data(trace)
    if data is None:
        return False, "no submitted answer object", "missing_answer"
    ranking = data.get("ranking")
    if not isinstance(ranking, list) or not ranking or not all(isinstance(x, str) for x in ranking):
        return False, "submitted field 'ranking' must be a non-empty list of IDs", "missing_field"
    if any(item not in expected.candidates for item in ranking):
        return False, "ranking contains an unknown candidate id", "invalid_ranking"
    top = ranking[: expected.k]
    if expected.metric == "ndcg":

        def dcg(values: list[float]) -> float:
            return sum(value / (math.log2(index + 2)) for index, value in enumerate(values))

        gains = [expected.relevance.get(item, 0.0) for item in top]
        ideal = sorted(
            (expected.relevance.get(item, 0.0) for item in expected.candidates), reverse=True
        )[: expected.k]
        denominator = dcg(ideal)
        score = 1.0 if denominator == 0 else dcg(gains) / denominator
    else:
        relevant = [item for item in expected.candidates if expected.relevance.get(item, 0.0) > 0]
        hits = sum(1 for item in top if expected.relevance.get(item, 0.0) > 0)
        score = 1.0 if not relevant else hits / min(len(relevant), expected.k)
    if score + 1e-9 < expected.min_score:
        return (
            False,
            f"{expected.metric} {score:.3f} below threshold {expected.min_score:.3f}",
            "ranking_below_threshold",
        )
    return True, f"{expected.metric} {score:.3f} met threshold", "passed"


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
    elif isinstance(expected, ConstraintsExpected):
        passed, detail, failure_mode = _constraints_match(expected, trace)
    elif isinstance(expected, QueryExecExpected):
        passed, detail, failure_mode = _query_exec_match(expected, trace)
    elif isinstance(expected, RankingExpected):
        passed, detail, failure_mode = _ranking_match(expected, trace)
    else:  # pragma: no cover - pydantic union is exhaustive
        passed, detail, failure_mode = (
            False,
            f"unknown expected type {type(expected).__name__}",
            "unknown",
        )
    return VerifyResult(passed, detail, failure_mode)
