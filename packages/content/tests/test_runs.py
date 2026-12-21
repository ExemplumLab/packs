from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import yaml
from community_llm_content.runs import (
    MAX_RUN_BYTES,
    canonical_run_sha256,
    validate_run_file,
    validate_runs,
)
from community_llm_content.validators import validate_repository
from community_llm_ml.evaluation.packs import load_pack, write_version_lock
from community_llm_protocol.models import RunFile

REPO_ROOT = Path(__file__).resolve().parents[3]
PACK_ID = "agent-ops"
PACK_VERSION = "2027-01"
MODEL_SLUG = "granite-4.1-3b"


def _write_model(root: Path, slug: str = MODEL_SLUG) -> None:
    path = root / "models" / f"{slug}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"""schema_version: 1
slug: {slug}
name: Demo Model
base_model: org/demo-model
params_b: 3.0
quantization: bf16
kind: local
license: apache-2.0
source_url: https://huggingface.co/org/demo-model
download_url: https://huggingface.co/org/demo-model
"""
    )


def _build_run(
    pack: Any,
    *,
    model_slug: str = MODEL_SLUG,
    split: str = "dev",
    partial: bool = False,
    cases_sha256: str | None = None,
) -> dict[str, Any]:
    by_category: dict[str, dict[str, int]] = {}
    for case in pack.cases:
        entry = by_category.setdefault(case.category, {"passed": 0, "total": 0})
        entry["passed"] += 1
        entry["total"] += 1
    return {
        "schema_version": 1,
        "created_at": "2026-12-16T10:00:00Z",
        "partial": partial,
        "pack": {
            "id": pack.id,
            "version": pack.version,
            "cases_sha256": cases_sha256 or pack.cases_sha256,
            "split": split,
        },
        "harness": {
            "version": "0.1.0",
            "environment": pack.spec.environment.name,
        },
        "model": {
            "slug": model_slug,
            "revision": "abc123",
            "quantization": "bf16",
            "endpoint_kind": "vllm",
        },
        "items": [
            {
                "id": case.id,
                "category": case.category,
                "pass": True,
                "latency_ms": 100,
                "steps": 1,
                "failure_mode": "passed",
            }
            for case in pack.cases
        ],
        "summary": {
            "passed": len(pack.cases),
            "total": len(pack.cases),
            "p50_ms": 100,
            "by_category": by_category,
            "failure_modes": {"passed": len(pack.cases)},
        },
    }


def _write_run(
    root: Path,
    data: dict[str, Any],
    *,
    pack_id: str = PACK_ID,
    pack_version: str = PACK_VERSION,
    model_slug: str = MODEL_SLUG,
    filename: str | None = None,
) -> Path:
    run = RunFile.model_validate(data)
    digest = canonical_run_sha256(run)
    run_path = (
        root
        / "tuning"
        / "runs"
        / pack_id
        / pack_version
        / model_slug
        / (filename or f"{digest}.json")
    )
    run_path.parent.mkdir(parents=True, exist_ok=True)
    run_path.write_text(json.dumps(data, indent=2) + "\n")
    return run_path


def _make_sealed_dir(tmp_path: Path, prompt: str) -> Path:
    sealed_root = tmp_path / "sealed"
    pack_dir = sealed_root / f"{PACK_ID}-{PACK_VERSION}"
    shutil.copytree(REPO_ROOT / "tuning" / "evals" / PACK_ID / PACK_VERSION, pack_dir)
    pack_yaml = pack_dir / "pack.yaml"
    raw = yaml.safe_load(pack_yaml.read_text())
    raw["split"] = "sealed"
    pack_yaml.write_text(yaml.safe_dump(raw, sort_keys=False))
    cases_path = pack_dir / "cases.jsonl"
    cases = [json.loads(line) for line in cases_path.read_text().splitlines() if line.strip()]
    for index, case in enumerate(cases):
        case["id"] = f"aops-s{index:02d}"
        case["prompt"] = (
            prompt if index == 0 else f"Private holdout prompt {index} unique sealed needle text"
        )
    cases_path.write_text("\n".join(json.dumps(case, sort_keys=True) for case in cases) + "\n")
    write_version_lock(load_pack(pack_dir))
    return sealed_root


def make_valid_run_fixture(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path
    source = REPO_ROOT / "tuning" / "evals" / PACK_ID / PACK_VERSION
    destination = root / "tuning" / "evals" / PACK_ID / PACK_VERSION
    shutil.copytree(source, destination)
    _write_model(root)
    pack = load_pack(destination)
    data = _build_run(pack)
    run_path = _write_run(root, data)
    return root, run_path


def _replace_run(root: Path, old_path: Path, data: dict[str, Any], **kwargs: Any) -> Path:
    old_path.unlink()
    return _write_run(root, data, **kwargs)


def test_valid_run_report_passes(tmp_path: Path) -> None:
    root, run_path = make_valid_run_fixture(tmp_path)
    assert validate_runs(root) == []
    assert validate_run_file(root, run_path) == []


def test_run_extra_fields_and_bad_path_are_rejected(tmp_path: Path) -> None:
    root, run_path = make_valid_run_fixture(tmp_path / "extra")
    data = json.loads(run_path.read_text())
    data["verified"] = True
    run_path.write_text(json.dumps(data))
    assert any("extra" in e.lower() for e in validate_runs(root))

    bad_root, bad_run = make_valid_run_fixture(tmp_path / "path")
    wrong_path = bad_run.with_name("0" * 64 + ".json")
    bad_run.rename(wrong_path)
    errors = validate_runs(bad_root)
    assert any("hash" in e.lower() for e in errors)

    outside_shape = bad_root / "tuning" / "runs" / "not-a-valid-path.json"
    wrong_path.rename(outside_shape)
    errors = validate_runs(bad_root)
    assert any("path" in e.lower() for e in errors)


def test_run_requires_matching_hash_known_model_and_dev_split(tmp_path: Path) -> None:
    root, run_path = make_valid_run_fixture(tmp_path / "hash")
    data = json.loads(run_path.read_text())
    wrong_name = _replace_run(root, run_path, data, filename="f" * 64 + ".json")
    assert any("hash" in e.lower() for e in validate_runs(root))
    wrong_name.unlink()

    model_root, model_run = make_valid_run_fixture(tmp_path / "model")
    (model_root / "models" / f"{MODEL_SLUG}.yaml").unlink()
    model_errors = validate_runs(model_root)
    assert any("unknown model" in e.lower() for e in model_errors)
    assert model_run.exists()

    split_root, split_run = make_valid_run_fixture(tmp_path / "split")
    split_data = json.loads(split_run.read_text())
    split_data["pack"]["split"] = "sealed"
    _replace_run(split_root, split_run, split_data)
    split_errors = validate_runs(split_root)
    assert any("dev" in e.lower() or "sealed" in e.lower() for e in split_errors)

    partial_root, partial_run = make_valid_run_fixture(tmp_path / "partial")
    partial_data = json.loads(partial_run.read_text())
    partial_data["partial"] = True
    _replace_run(partial_root, partial_run, partial_data)
    assert any("partial" in e.lower() for e in validate_runs(partial_root))


def test_run_pack_reference_and_summary_are_validated(tmp_path: Path) -> None:
    cases_root, cases_run = make_valid_run_fixture(tmp_path / "cases")
    cases_data = json.loads(cases_run.read_text())
    cases_data["pack"]["cases_sha256"] = "0" * 64
    _replace_run(cases_root, cases_run, cases_data)
    assert any("cases_sha256" in e for e in validate_runs(cases_root))

    version_root, version_run = make_valid_run_fixture(tmp_path / "version")
    version_data = json.loads(version_run.read_text())
    version_data["pack"]["version"] = "2099-01"
    _replace_run(
        version_root,
        version_run,
        version_data,
        pack_version="2099-01",
    )
    version_errors = validate_runs(version_root)
    assert any("unknown" in e.lower() and "pack" in e.lower() for e in version_errors)

    summary_root, summary_run = make_valid_run_fixture(tmp_path / "summary")
    summary_data = json.loads(summary_run.read_text())
    summary_data["summary"]["total"] = 1
    _replace_run(summary_root, summary_run, summary_data)
    assert any("summary" in e.lower() for e in validate_runs(summary_root))


def test_duplicate_run_sha_is_rejected(tmp_path: Path) -> None:
    root, run_path = make_valid_run_fixture(tmp_path)
    duplicate = root / "tuning" / "runs" / PACK_ID / PACK_VERSION / "other-model" / run_path.name
    duplicate.parent.mkdir(parents=True)
    duplicate.write_text(run_path.read_text())
    errors = validate_runs(root)
    assert any("duplicate" in e.lower() for e in errors)


def test_sealed_path_and_content_markers_are_rejected(tmp_path: Path) -> None:
    root, run_path = make_valid_run_fixture(tmp_path / "path")
    secret_path = run_path.with_name("sealed.json")
    run_path.rename(secret_path)
    assert any("sealed" in e.lower() for e in validate_runs(root))

    content_root, content_run = make_valid_run_fixture(tmp_path / "content")
    content_data = json.loads(content_run.read_text())
    content_data["items"][0]["detail"] = "this mentions a sealed case"
    _replace_run(content_root, content_run, content_data)
    assert any("sealed" in e.lower() for e in validate_runs(content_root))


def test_oversized_run_report_is_rejected(tmp_path: Path) -> None:
    root, run_path = make_valid_run_fixture(tmp_path)
    original = run_path.read_bytes()
    run_path.write_bytes(original + b" " * (MAX_RUN_BYTES + 1 - len(original)))
    errors = validate_runs(root)
    assert any("size" in e.lower() or "exceeds" in e.lower() for e in errors)


def test_path_escape_and_symlink_escape_are_rejected(tmp_path: Path) -> None:
    root, run_path = make_valid_run_fixture(tmp_path / "repo")
    outside = tmp_path / "outside.json"
    outside.write_text("not even json")
    escape_link = run_path
    escape_link.unlink()
    escape_link.symlink_to(outside)

    errors = validate_runs(root)
    assert any("escape" in e.lower() or "outside" in e.lower() for e in errors)

    direct_errors = validate_run_file(root, outside)
    assert any("escape" in e.lower() or "outside" in e.lower() for e in direct_errors)


def test_canonical_run_sha256_is_stable_across_formatting(tmp_path: Path) -> None:
    _root, run_path = make_valid_run_fixture(tmp_path)
    raw = json.loads(run_path.read_text())
    run = RunFile.model_validate(raw)
    digest = canonical_run_sha256(run)
    assert digest == run_path.stem

    reformatted = RunFile.model_validate_json(json.dumps(raw, indent=4))
    assert canonical_run_sha256(reformatted) == digest


def test_runs_are_validated_through_validate_repository(tmp_path: Path) -> None:
    root, run_path = make_valid_run_fixture(tmp_path)
    report = validate_repository(root, kinds={"run"})
    assert report.ok is True

    data = json.loads(run_path.read_text())
    data["verified"] = True
    run_path.write_text(json.dumps(data))
    report = validate_repository(root, kinds={"run"})
    assert report.ok is False
    assert any(str(run_path) in error for error in report.errors)


def test_run_items_must_exist_in_referenced_dev_pack(tmp_path: Path) -> None:
    root, run_path = make_valid_run_fixture(tmp_path)
    data = json.loads(run_path.read_text())
    data["items"][0]["id"] = "aops-s99"
    _replace_run(root, run_path, data)
    errors = validate_runs(root)
    assert any("do not exist in referenced dev pack" in error for error in errors)


def test_run_overlap_with_private_sealed_corpus_is_rejected(tmp_path: Path) -> None:
    root, run_path = make_valid_run_fixture(tmp_path)
    sealed_prompt = "Private holdout needle prompt 12345"
    sealed = _make_sealed_dir(tmp_path, sealed_prompt)
    assert validate_runs(root, sealed_dir=sealed) == []

    data = json.loads(run_path.read_text())
    data["items"][0]["detail"] = sealed_prompt
    _replace_run(root, run_path, data)
    errors = validate_runs(root, sealed_dir=sealed)
    assert any("overlaps the private sealed corpus" in error for error in errors)
    assert all(sealed_prompt not in error for error in errors)
    report = validate_repository(root, kinds={"run"}, sealed_dir=sealed)
    assert report.ok is False
    assert any("overlaps the private sealed corpus" in error for error in report.errors)
