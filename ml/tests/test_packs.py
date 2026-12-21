from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml
from community_llm_ml.evaluation.packs import (
    LoadedPack,
    PackError,
    load_pack,
    verify_version_lock,
    write_version_lock,
)

PACK_YAML = {
    "schema_version": 1,
    "id": "test-pack",
    "version": "2026-12",
    "title": "Test Pack",
    "description": "A pack used by unit tests.",
    "environment": {"name": "agent_ops", "config": {}},
    "protocol": {
        "system_prompt": "You are a careful test agent.",
        "tools": ["inspect", "act"],
        "max_steps": 4,
        "max_tokens": 256,
        "temperature": 0.0,
        "seed": 7,
    },
    "categories": ["alpha", "beta"],
    "scoring": {"verifier": "deterministic"},
    "provenance_policy": "authored",
    "split": "dev",
}

CASES = [
    {
        "id": "tap-001",
        "category": "alpha",
        "prompt": "Do the first thing carefully.",
        "context": {},
        "expected": {
            "type": "tool_call",
            "calls": [{"name": "inspect", "arguments": {}}],
        },
        "provenance": {"kind": "authored"},
        "difficulty": "easy",
    },
    {
        "id": "tap-002",
        "category": "beta",
        "prompt": "Do the second thing carefully.",
        "context": {},
        "expected": {"type": "no_tool"},
        "provenance": {"kind": "authored"},
        "difficulty": "medium",
    },
]


def make_pack(tmp_path: Path, cases: list[dict] | None = None, **overrides) -> Path:
    path = tmp_path / "pack"
    path.mkdir()
    spec = {**PACK_YAML, **overrides}
    (path / "pack.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    rows = cases if cases is not None else CASES
    (path / "cases.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    (path / "rubric.md").write_text("# Test rubric\n\nPass when expected behavior is observed.\n")
    return path


def make_lock(path: Path) -> None:
    pack = load_pack(path)
    write_version_lock(pack)


def test_load_valid_pack(tmp_path: Path) -> None:
    path = make_pack(tmp_path)
    make_lock(path)
    pack = load_pack(path)
    assert isinstance(pack, LoadedPack)
    assert pack.id == "test-pack"
    assert len(pack.cases) == 2
    assert pack.cases_sha256 == hashlib.sha256((path / "cases.jsonl").read_bytes()).hexdigest()
    assert verify_version_lock(pack) == []


def test_duplicate_case_id_fails(tmp_path: Path) -> None:
    path = make_pack(tmp_path, cases=[CASES[0], CASES[0]])
    with pytest.raises(PackError, match="duplicate case id"):
        load_pack(path)


def test_unknown_category_fails(tmp_path: Path) -> None:
    bad = {**CASES[0], "category": "gamma"}
    path = make_pack(tmp_path, cases=[bad, CASES[1]])
    with pytest.raises(PackError, match="not in pack.yaml"):
        load_pack(path)


def test_unused_category_fails(tmp_path: Path) -> None:
    path = make_pack(tmp_path, cases=[CASES[0]])
    with pytest.raises(PackError, match="unused categories"):
        load_pack(path)


def test_unknown_expected_tool_fails(tmp_path: Path) -> None:
    bad = {
        **CASES[0],
        "expected": {"type": "tool_call", "calls": [{"name": "nope", "arguments": {}}]},
    }
    path = make_pack(tmp_path, cases=[bad, CASES[1]])
    with pytest.raises(PackError, match="unknown tools"):
        load_pack(path)


def test_relay_task_requires_task_id(tmp_path: Path) -> None:
    bad = {**CASES[0], "provenance": {"kind": "task-derived"}}
    path = make_pack(tmp_path, cases=[bad, CASES[1]])
    with pytest.raises(PackError):
        load_pack(path)


def test_lock_drift_detected(tmp_path: Path) -> None:
    path = make_pack(tmp_path)
    make_lock(path)
    with (path / "cases.jsonl").open("a") as handle:
        handle.write(json.dumps({**CASES[0], "id": "tap-003"}) + "\n")
    pack = load_pack(path)
    errors = verify_version_lock(pack)
    assert any("cases_sha256" in error for error in errors)


def test_load_pack_rejects_symlinked_files_and_directories(tmp_path: Path) -> None:
    path = make_pack(tmp_path)
    outside = tmp_path.parent / f"{tmp_path.name}-outside.md"
    outside.write_text("SECRET")
    (path / "rubric.md").unlink()
    (path / "rubric.md").symlink_to(outside)
    with pytest.raises(PackError, match="symlink"):
        load_pack(path)

    outside_dir = tmp_path.parent / f"{tmp_path.name}-pack-link"
    target = tmp_path / "linked-pack"
    (tmp_path / "source").mkdir()
    linked_source = make_pack(tmp_path / "source")
    linked_source.rename(outside_dir)
    target.symlink_to(outside_dir, target_is_directory=True)
    with pytest.raises(PackError, match="symlink"):
        load_pack(target)


def test_temperature_must_be_zero(tmp_path: Path) -> None:
    path = make_pack(tmp_path)
    spec = yaml.safe_load((path / "pack.yaml").read_text())
    spec["protocol"]["temperature"] = 0.2
    (path / "pack.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    with pytest.raises(PackError, match="temperature"):
        load_pack(path)
