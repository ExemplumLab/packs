from __future__ import annotations

import json
import shutil
from pathlib import Path

from community_llm_ml.evaluation.lint import lint_pack
from community_llm_ml.evaluation.packs import load_pack

ROOT = Path(__file__).resolve().parents[2]


def test_latest_committed_packs_pass_answerability_lint() -> None:
    packs: dict[str, Path] = {}
    for pack_yaml in sorted((ROOT / "tuning" / "evals").glob("*/*/pack.yaml")):
        pack = load_pack(pack_yaml.parent)
        current = packs.get(pack.id)
        if current is None or pack.version > load_pack(current).version:
            packs[pack.id] = pack_yaml.parent
    assert packs
    for path in packs.values():
        assert lint_pack(load_pack(path)) == [], path


def test_lint_flags_hidden_dataset_id(tmp_path: Path) -> None:
    destination = tmp_path / "data-sourcing"
    shutil.copytree(ROOT / "tuning" / "evals" / "data-sourcing" / "2027-02", destination)
    cases = [
        json.loads(line)
        for line in (destination / "cases.jsonl").read_text().splitlines()
        if line.strip()
    ]
    for case in cases:
        if case["id"] == "ds-021":
            case["expected"]["calls"] = case["expected"]["calls"][1:]
    (destination / "cases.jsonl").write_text(
        "\n".join(json.dumps(case, sort_keys=True) for case in cases) + "\n"
    )
    errors = lint_pack(load_pack(destination))
    assert any("not derivable" in error for error in errors), errors
