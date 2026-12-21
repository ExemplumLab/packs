from __future__ import annotations

from community_llm_ml.evaluation.envs import create_environment
from community_llm_ml.evaluation.envs.agent_ops import AgentOpsEnvironment


def test_list_filters_and_sorting() -> None:
    env = create_environment("agent_ops", {})
    assert isinstance(env, AgentOpsEnvironment)
    result = env.call("list_items", {"status": "open", "priority": "high"})
    ids = [item["id"] for item in result["items"]]
    assert ids == ["AT-101", "AT-110", "AT-111"]
    assert ids == sorted(ids)


def test_get_missing_item_is_a_typed_error() -> None:
    env = create_environment("agent_ops", {})
    assert env.call("get_item", {"id": "AT-999"}) == {
        "error": "item_not_found",
        "id": "AT-999",
    }


def test_create_and_note_are_deterministic() -> None:
    env = create_environment("agent_ops", {})
    created = env.call(
        "create_item", {"title": "Triage alerts", "owner": "ana", "priority": "high"}
    )
    assert created["id"] == "AT-201"
    assert created["status"] == "open"
    note = env.call("add_note", {"id": "AT-201", "body": "queued"})
    assert note["noted"] is True
    events = env.call("list_events", {"item_id": "AT-201"})
    assert [event["type"] for event in events["events"]] == ["created", "note"]


def test_invalid_status_then_correct_retry() -> None:
    env = create_environment("agent_ops", {})
    invalid = env.call("update_item", {"id": "AT-106", "status": "done"})
    assert invalid["error"] == "invalid_status"
    fixed = env.call("update_item", {"id": "AT-106", "status": "closed"})
    assert fixed["status"] == "closed"


def test_closed_item_rules() -> None:
    env = create_environment("agent_ops", {})
    blocked = env.call("update_item", {"id": "AT-107", "owner": "ana"})
    assert blocked["error"] == "item_closed"
    reopened = env.call("update_item", {"id": "AT-107", "status": "open"})
    assert reopened["status"] == "open"


def test_unknown_account_is_a_typed_error() -> None:
    env = create_environment("agent_ops", {})
    result = env.call("update_item", {"id": "AT-110", "owner": "charlie"})
    assert result["error"] == "account_not_found"
    assert "ana" in result["accounts"]


def test_retryable_policy_fires_once() -> None:
    env = create_environment("agent_ops", {"update_policy": "rate_limit_once"})
    first = env.call("update_item", {"id": "AT-105", "status": "closed"})
    assert first["error"] == "rate_limited"
    assert first["retryable"] is True
    second = env.call("update_item", {"id": "AT-105", "status": "closed"})
    assert second["status"] == "closed"


def test_search_events() -> None:
    env = create_environment("agent_ops", {})
    result = env.call("search_events", {"query": "DEPLOY_TOKEN"})
    assert result["count"] == 1
    assert result["matches"][0]["item_id"] == "AT-112"


def test_unknown_tool_is_recorded_not_raised() -> None:
    env = create_environment("agent_ops", {})
    assert env.call("does_not_exist", {})["error"] == "unknown_tool"
