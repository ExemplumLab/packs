from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml
from community_llm_ml.recipes import RecipeError
from community_llm_ml.training_packs import (
    TrainingPackSpec,
    load_training_pack,
    validate_training_pack_assets,
    verify_training_pack_lock,
)

ROOT = Path(__file__).resolve().parents[2]
TRAINING_PACKS = ROOT / "tuning" / "training-packs"


def test_committed_training_packs_load_and_verify() -> None:
    pack_paths = sorted(TRAINING_PACKS.glob("*/*/pack.yaml"))
    assert pack_paths
    tasks_doc = yaml.safe_load((ROOT / "tuning" / "catalog" / "tasks.yaml").read_text())
    known_tasks = {task["id"] for task in tasks_doc["tasks"]}
    for pack_yaml in pack_paths:
        pack = load_training_pack(pack_yaml.parent)
        assert set(pack.task_ids) <= known_tasks
        assert pack.publisher == "community"
        assert pack.tier == "community"
        assert verify_training_pack_lock(pack_yaml.parent) == []
        assert validate_training_pack_assets(pack, ROOT) == []


def test_lock_detects_tampered_pack_yaml(tmp_path: Path) -> None:
    source = TRAINING_PACKS / "planning-basics" / "2027-01"
    target = tmp_path / "tuning" / "training-packs" / "planning-basics" / "2027-01"
    shutil.copytree(source, target)
    pack_yaml = target / "pack.yaml"
    pack_yaml.write_text(pack_yaml.read_text().replace("Planning basics", "Planning basics edited"))
    errors = verify_training_pack_lock(target)
    assert any("pack_sha256" in error for error in errors)


def test_asset_validation_detects_hash_mismatch(tmp_path: Path) -> None:
    raw = yaml.safe_load((TRAINING_PACKS / "planning-basics" / "2027-01" / "pack.yaml").read_text())
    train = tmp_path / "train.jsonl"
    train.write_text("{}\n")
    raw["data"]["train_uri"] = "train.jsonl"
    raw["data"].pop("validation_uri", None)
    raw["data"].pop("validation_sha256", None)
    raw["data"]["train_sha256"] = "0" * 64
    pack = TrainingPackSpec.model_validate(raw)
    errors = validate_training_pack_assets(pack, tmp_path)
    assert any("data.train" in error and "does not match" in error for error in errors)


def test_training_pack_rejects_unknown_constraint(tmp_path: Path) -> None:
    raw = yaml.safe_load((TRAINING_PACKS / "planning-basics" / "2027-01" / "pack.yaml").read_text())
    raw["defaults"]["constraints"]["unknown_budget"] = 4
    path = tmp_path / "pack.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(RecipeError, match="Extra inputs are not permitted"):
        load_training_pack(tmp_path)


def test_training_pack_validation_passes() -> None:
    from scripts.validate_training_packs import validate

    assert validate(ROOT) == []
