from __future__ import annotations

import json
from pathlib import Path

import pytest
from community_llm_ml.optimization.contamination import (
    eval_prompt_keys_for_tasks,
    prompt_keys_from_example,
)
from community_llm_ml.training_packs import (
    load_training_pack,
    validate_training_pack_assets,
    verify_training_pack_lock,
)

ROOT = Path(__file__).resolve().parents[2]
VERSION = "2027-08"
PACKS = {
    "agent-ops-basics": "agent-tool-use",
    "data-sourcing-basics": "data-governance",
    "unix-debugging-basics": "unix-debugging",
    "unix-admin-basics": "unix-admin",
    "unix-networking-basics": "unix-networking",
}


@pytest.mark.parametrize("pack_id", sorted(PACKS))
def test_missing_training_pack_is_clean(pack_id: str) -> None:
    path = ROOT / "tuning" / "training-packs" / pack_id / VERSION
    pack = load_training_pack(path, root=ROOT)
    assert pack.task_ids == [PACKS[pack_id]]
    assert verify_training_pack_lock(path, root=ROOT) == []
    assert validate_training_pack_assets(pack, ROOT) == []
    train = [json.loads(line) for line in (path / "train.jsonl").read_text().splitlines() if line]
    validation = [
        json.loads(line) for line in (path / "validation.jsonl").read_text().splitlines() if line
    ]
    assert len(train) == 450
    assert len(validation) == 150
    assert all(not row["template"].endswith("-v3") for row in train)
    assert all(row["template"].endswith("-v3") for row in validation)
    eval_keys = eval_prompt_keys_for_tasks(ROOT, pack.task_ids)
    train_keys = {key for row in train + validation for key in prompt_keys_from_example(row)}
    assert not train_keys & eval_keys
