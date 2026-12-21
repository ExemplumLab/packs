from __future__ import annotations

from community_llm_ml.evaluation.envs import create_environment
from community_llm_ml.evaluation.envs.data_sourcing import DataSourcingEnvironment


def test_search_is_deterministic_and_relevant() -> None:
    env = create_environment("data_sourcing", {"use": "research"})
    assert isinstance(env, DataSourcingEnvironment)
    result = env.call("search_datasets", {"query": "tree porto"})
    ids = [row["id"] for row in result["results"]]
    assert "osm-porto-trees" in ids
    assert ids == sorted(ids)


def test_metadata_has_no_commercial_flag() -> None:
    env = create_environment("data_sourcing", {"use": "research"})
    result = env.call("fetch_metadata", {"id": "who-air-quality"})
    assert result["license"] == "CC-BY-NC-SA-3.0-IGO"
    assert "commercial_ok" not in result


def test_commercial_license_check_blocks_nc() -> None:
    env = create_environment("data_sourcing", {"use": "commercial"})
    result = env.call("check_license", {"id": "who-air-quality", "use": "commercial"})
    assert result["allowed"] is False
    assert "not permitted" in result["reason"]


def test_commercial_pick_requires_license_check() -> None:
    env = create_environment("data_sourcing", {"use": "commercial"})
    blocked = env.call("pick_dataset", {"id": "osm-porto-trees"})
    assert blocked["error"] == "license_check_required"
    env.call("check_license", {"id": "osm-porto-trees", "use": "commercial"})
    picked = env.call("pick_dataset", {"id": "osm-porto-trees"})
    assert picked["picked"] == "osm-porto-trees"


def test_denied_license_cannot_be_picked() -> None:
    env = create_environment("data_sourcing", {"use": "commercial"})
    checked = env.call("check_license", {"id": "who-air-quality", "use": "commercial"})
    assert checked["allowed"] is False
    picked = env.call("pick_dataset", {"id": "who-air-quality"})
    assert picked["error"] == "license_not_allowed"


def test_require_license_check_context_applies_to_research() -> None:
    env = create_environment("data_sourcing", {"use": "research", "require_license_check": True})
    blocked = env.call("pick_dataset", {"id": "lisbon-trees"})
    assert blocked["error"] == "license_check_required"
    assert env.call("check_license", {"id": "lisbon-trees", "use": "research"})["allowed"] is True
    assert env.call("pick_dataset", {"id": "lisbon-trees"})["picked"] == "lisbon-trees"


def test_research_use_can_pick_without_commercial_check() -> None:
    env = create_environment("data_sourcing", {"use": "research"})
    picked = env.call("pick_dataset", {"id": "who-air-quality"})
    assert picked["picked"] == "who-air-quality"
