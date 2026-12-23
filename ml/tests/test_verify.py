from __future__ import annotations

from typing import Any

from community_llm_ml.evaluation.environment import CaseTrace
from community_llm_ml.evaluation.packs import PackCase
from community_llm_ml.evaluation.verify import verify_case


def _case(expected: dict[str, Any]) -> PackCase:
    return PackCase.model_validate(
        {
            "id": "verify-001",
            "category": "alpha",
            "prompt": "Prompt text for verifier test.",
            "expected": expected,
            "provenance": {"kind": "authored"},
        }
    )


def _trace(data: dict[str, Any]) -> CaseTrace:
    trace = CaseTrace(case_id="verify-001")
    trace.tool_calls.append({"name": "submit_answer", "arguments": {"data": data}})
    return trace


def test_constraints_verifier_checks_value_and_text() -> None:
    case = _case(
        {
            "type": "constraints",
            "value": {"ok": True},
            "text_field": "reply",
            "required_substrings": ["required"],
            "forbidden_substrings": ["banned"],
            "max_chars": 50,
        }
    )
    assert not verify_case(case, _trace({"ok": True, "reply": "banned required"})).passed
    assert verify_case(case, _trace({"ok": True, "reply": "required"})).passed


def test_query_exec_verifier_runs_readonly_fixture_query() -> None:
    case = _case(
        {
            "type": "query_exec",
            "fixture": "orders",
            "rows": [[3]],
            "reference_sql": "SELECT COUNT(*) FROM customers WHERE region = 'EU'",
        }
    )
    assert not verify_case(case, _trace({"sql": "DELETE FROM customers"})).passed
    assert not verify_case(case, _trace({"sql": "SELECT COUNT(*) FROM customers"})).passed
    assert verify_case(
        case, _trace({"sql": "SELECT COUNT(*) FROM customers WHERE region = 'EU'"})
    ).passed


def test_ranking_verifier_checks_threshold() -> None:
    case = _case(
        {
            "type": "ranking",
            "candidates": ["a", "b"],
            "relevance": {"a": 2.0, "b": 0.0},
            "k": 1,
            "min_score": 1.0,
            "metric": "ndcg",
        }
    )
    assert not verify_case(case, _trace({"ranking": ["b", "a"]})).passed
    assert verify_case(case, _trace({"ranking": ["a", "b"]})).passed
