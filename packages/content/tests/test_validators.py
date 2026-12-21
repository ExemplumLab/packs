from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml
from community_llm_content.report import ValidationReport
from community_llm_content.validators import validate_repository
from community_llm_ml.evaluation.packs import PackError, load_pack, write_version_lock
from community_llm_ml.recipes import RecipeError
from community_llm_ml.training_packs import load_training_pack

REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_sealed_dir(tmp_path: Path, *, prompt: str | None = None) -> Path:
    sealed_root = tmp_path / "sealed"
    pack_dir = sealed_root / "agent-ops-2027-01"
    shutil.copytree(REPO_ROOT / "tuning" / "evals" / "agent-ops" / "2027-01", pack_dir)
    pack_yaml = pack_dir / "pack.yaml"
    raw = yaml.safe_load(pack_yaml.read_text())
    raw["split"] = "sealed"
    pack_yaml.write_text(yaml.safe_dump(raw, sort_keys=False))
    cases_path = pack_dir / "cases.jsonl"
    cases = [json.loads(line) for line in cases_path.read_text().splitlines() if line.strip()]
    for index, case in enumerate(cases):
        case["id"] = f"aops-s{index:02d}"
        case["prompt"] = (
            prompt
            if index == 0 and prompt is not None
            else f"Private holdout prompt {index} unique sealed needle text"
        )
    cases_path.write_text("\n".join(json.dumps(case, sort_keys=True) for case in cases) + "\n")
    sealed_pack = load_pack(pack_dir)
    write_version_lock(sealed_pack)
    return sealed_root


def _make_eval_root(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "eval-repo"
    pack_dir = root / "tuning" / "evals" / "agent-ops" / "2027-01"
    shutil.copytree(REPO_ROOT / "tuning" / "evals" / "agent-ops" / "2027-01", pack_dir)
    return root, pack_dir


def _make_training_root(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "training-repo"
    pack_dir = root / "tuning" / "training-packs" / "planning-basics" / "2027-01"
    shutil.copytree(
        REPO_ROOT / "tuning" / "training-packs" / "planning-basics" / "2027-01", pack_dir
    )
    shutil.copytree(
        REPO_ROOT / "tuning" / "catalog",
        root / "tuning" / "catalog",
    )
    schema_dir = root / "tuning" / "schema"
    schema_dir.mkdir(parents=True)
    shutil.copy(
        REPO_ROOT / "tuning" / "schema" / "training-pack.schema.json",
        schema_dir / "training-pack.schema.json",
    )
    return root, pack_dir


def test_validate_repository_returns_report(tmp_path: Path) -> None:
    report = validate_repository(tmp_path)
    assert isinstance(report, ValidationReport)
    assert isinstance(report.ok, bool)
    assert isinstance(report.errors, list)


def test_validation_report_derives_ok_from_errors() -> None:
    clean = ValidationReport(warnings=["heads up"])
    assert clean.ok is True
    assert clean.warnings == ["heads up"]

    failing = ValidationReport(errors=["broken"])
    assert failing.ok is False
    assert failing.errors == ["broken"]


def test_validate_repository_allows_empty_root(tmp_path: Path) -> None:
    report = validate_repository(tmp_path)
    assert report.ok is True
    assert report.errors == []
    assert report.warnings == []


def test_validate_repository_collects_eval_and_training_errors(tmp_path: Path) -> None:
    eval_pack = tmp_path / "tuning" / "evals" / "broken" / "2027-01"
    eval_pack.mkdir(parents=True)
    (eval_pack / "pack.yaml").write_text("schema_version: 1\n")
    training_pack = tmp_path / "tuning" / "training-packs" / "broken" / "2027-01"
    training_pack.mkdir(parents=True)
    (training_pack / "pack.yaml").write_text("- not a mapping\n")

    report = validate_repository(tmp_path)

    assert report.ok is False
    assert any(str(eval_pack) in error for error in report.errors)
    assert any(str(training_pack) in error for error in report.errors)

    eval_only = validate_repository(tmp_path, kinds={"eval_pack"})
    assert eval_only.ok is False
    assert any(str(eval_pack) in error for error in eval_only.errors)
    assert all(str(training_pack) not in error for error in eval_only.errors)


def test_validate_repository_rejects_unknown_kind(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown validation kind"):
        validate_repository(tmp_path, kinds={"unknown"})


def test_configured_sealed_dir_must_exist_and_contain_sealed_packs(tmp_path: Path) -> None:
    root, _eval_pack = _make_eval_root(tmp_path)
    missing = tmp_path / "missing-sealed"
    report = validate_repository(root, sealed_dir=missing)
    assert report.ok is False
    assert any("sealed_dir" in error and "does not exist" in error for error in report.errors)

    not_dir = tmp_path / "sealed-file"
    not_dir.write_text("not a directory\n")
    report = validate_repository(root, sealed_dir=not_dir, kinds={"eval_pack"})
    assert report.ok is False
    assert any("sealed_dir" in error for error in report.errors)

    empty = tmp_path / "empty-sealed"
    empty.mkdir()
    report = validate_repository(root, sealed_dir=empty, kinds={"eval_pack"})
    assert report.ok is False
    assert any("no sealed packs" in error for error in report.errors)


def test_eval_pack_dev_case_prompt_overlap_with_sealed_corpus_is_rejected(tmp_path: Path) -> None:
    root, pack_dir = _make_eval_root(tmp_path)
    first_case = json.loads((pack_dir / "cases.jsonl").read_text().splitlines()[0])
    sealed = _make_sealed_dir(tmp_path, prompt=first_case["prompt"])
    report = validate_repository(root, sealed_dir=sealed, kinds={"eval_pack"})
    assert report.ok is False
    assert any("overlaps the private sealed corpus" in error for error in report.errors)
    assert all(first_case["prompt"] not in error for error in report.errors)

    unique_sealed = _make_sealed_dir(
        tmp_path / "unique", prompt="Private holdout needle prompt 12345"
    )
    assert validate_repository(root, sealed_dir=unique_sealed, kinds={"eval_pack"}).ok is True


def test_copied_eval_and_training_fixtures_are_valid(tmp_path: Path) -> None:
    eval_root, _eval_pack = _make_eval_root(tmp_path)
    assert validate_repository(eval_root, kinds={"eval_pack"}).ok is True

    training_root, _training_pack = _make_training_root(tmp_path)
    report = validate_repository(training_root, kinds={"training_pack"})
    assert report.ok is True, report.errors


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("/dev/zero", ("absolute", "relative")),
        ("/etc/passwd", ("absolute", "relative")),
        ("../outside.jsonl", ("escape", "unsafe")),
        ("data/../../outside.jsonl", ("escape", "unsafe")),
    ],
)
def test_training_pack_rejects_unsafe_data_uris_without_reading(
    tmp_path: Path, uri: str, expected: tuple[str, ...]
) -> None:
    root, pack_dir = _make_training_root(tmp_path)
    pack_yaml = pack_dir / "pack.yaml"
    raw = yaml.safe_load(pack_yaml.read_text())
    raw["data"]["train_uri"] = uri
    pack_yaml.write_text(yaml.safe_dump(raw, sort_keys=False))

    report = validate_repository(root, kinds={"training_pack"})
    assert report.ok is False
    assert any(
        "data.train" in error and any(token in error.lower() for token in expected)
        for error in report.errors
    ), report.errors


def test_eval_pack_symlink_escapes_are_rejected_without_reading(tmp_path: Path) -> None:
    outside = tmp_path / "outside-eval"
    outside.mkdir()
    for name in ("pack.yaml", "cases.jsonl", "rubric.md", "version.lock"):
        (outside / name).write_text("this is not valid pack content: [\n")

    for name in ("pack.yaml", "cases.jsonl", "rubric.md", "version.lock"):
        root, pack_dir = _make_eval_root(tmp_path / name)
        target = pack_dir / name
        target.unlink()
        target.symlink_to(outside / name)
        report = validate_repository(root, kinds={"eval_pack"})
        assert report.ok is False
        assert any(
            "escape" in error.lower() or "symlink" in error.lower() for error in report.errors
        ), report.errors


def test_eval_pack_directory_symlink_escape_is_rejected(tmp_path: Path) -> None:
    root, pack_dir = _make_eval_root(tmp_path)
    outside_pack = tmp_path / "outside-pack"
    shutil.move(str(pack_dir), outside_pack)
    pack_dir.symlink_to(outside_pack, target_is_directory=True)
    report = validate_repository(root, kinds={"eval_pack"})
    assert report.ok is False
    assert any(
        "escape" in error.lower() or "symlink" in error.lower() for error in report.errors
    ), report.errors


def test_training_pack_symlink_escapes_are_rejected_without_reading(tmp_path: Path) -> None:
    outside = tmp_path / "outside-training"
    outside.mkdir()
    (outside / "target").write_text("not valid: [\n")
    for name in ("pack.yaml", "version.lock"):
        root, pack_dir = _make_training_root(tmp_path / name)
        target = pack_dir / name
        target.unlink()
        target.symlink_to(outside / "target")
        report = validate_repository(root, kinds={"training_pack"})
        assert report.ok is False
        assert any(
            "escape" in error.lower() or "symlink" in error.lower() for error in report.errors
        ), report.errors


def test_training_pack_data_symlink_escape_is_rejected_without_reading(tmp_path: Path) -> None:
    root, pack_dir = _make_training_root(tmp_path)
    pack_yaml = pack_dir / "pack.yaml"
    raw = yaml.safe_load(pack_yaml.read_text())
    raw["data"]["train_uri"] = "data/train.jsonl"
    raw["data"].pop("validation_uri", None)
    raw["data"].pop("validation_sha256", None)
    pack_yaml.write_text(yaml.safe_dump(raw, sort_keys=False))
    outside = tmp_path / "outside-train.jsonl"
    outside.write_text("SECRET\n")
    data_dir = root / "data"
    data_dir.mkdir()
    (data_dir / "train.jsonl").symlink_to(outside)

    report = validate_repository(root, kinds={"training_pack"})
    assert report.ok is False
    assert any(
        "data.train" in error and ("escape" in error.lower() or "symlink" in error.lower())
        for error in report.errors
    ), report.errors


def test_training_pack_schema_symlink_escape_is_rejected_without_reading(tmp_path: Path) -> None:
    root, _pack_dir = _make_training_root(tmp_path)
    schema_path = root / "tuning" / "schema" / "training-pack.schema.json"
    outside = tmp_path / "outside-schema.json"
    outside.write_text("{not valid json\n")
    schema_path.unlink()
    schema_path.symlink_to(outside)

    report = validate_repository(root, kinds={"training_pack"})
    assert report.ok is False
    assert any(
        "training-pack.schema.json" in error
        and ("escape" in error.lower() or "symlink" in error.lower())
        for error in report.errors
    ), report.errors


def test_load_pack_and_load_training_pack_reject_symlinked_files(tmp_path: Path) -> None:
    eval_root, eval_pack_dir = _make_eval_root(tmp_path)
    outside = tmp_path / "outside.yaml"
    outside.write_text("not: valid: [\n")
    (eval_pack_dir / "rubric.md").unlink()
    (eval_pack_dir / "rubric.md").symlink_to(outside)
    with pytest.raises(PackError, match="symlink"):
        load_pack(eval_pack_dir, root=eval_root)
    with pytest.raises(PackError, match="symlink"):
        load_pack(eval_pack_dir)

    training_root, training_pack_dir = _make_training_root(tmp_path)
    pack_yaml = training_pack_dir / "pack.yaml"
    pack_yaml.unlink()
    pack_yaml.symlink_to(outside)
    with pytest.raises(RecipeError, match="symlink"):
        load_training_pack(training_pack_dir, root=training_root)
    with pytest.raises(RecipeError, match="symlink"):
        load_training_pack(training_pack_dir)


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        (
            "source_url",
            "https://github.com./alice/training-pack",
            "github.com/ExemplumLab",
        ),
        (
            "maintenance_url",
            "https://user:pass@github.com/ExemplumLab/packs",
            "credentials",
        ),
        (
            "maintenance_url",
            "https://github.com/ExemplumLab/%2e%2e/alice",
            "traversal",
        ),
        (
            "support_contact",
            "https://github.com/alice/support",
            "github.com/ExemplumLab",
        ),
        (
            "support_contact",
            "alice@example.com",
            "contact details",
        ),
    ],
)
def test_training_pack_public_url_and_contact_policy(
    tmp_path: Path, field: str, value: str, expected: str
) -> None:
    root, pack_dir = _make_training_root(tmp_path)
    pack_yaml = pack_dir / "pack.yaml"
    raw = yaml.safe_load(pack_yaml.read_text())
    raw[field] = value
    pack_yaml.write_text(yaml.safe_dump(raw, sort_keys=False))
    report = validate_repository(root, kinds={"training_pack"})
    assert report.ok is False
    assert any(expected in error for error in report.errors), report.errors


def test_training_pack_allows_project_urls_and_project_contact(tmp_path: Path) -> None:
    root, pack_dir = _make_training_root(tmp_path)
    pack_yaml = pack_dir / "pack.yaml"
    raw = yaml.safe_load(pack_yaml.read_text())
    raw["source_url"] = "https://github.com/ExemplumLab/packs"
    raw["maintenance_url"] = "https://github.com/ExemplumLab/packs/issues"
    raw["support_contact"] = "hello@exemplumlab.com"
    pack_yaml.write_text(yaml.safe_dump(raw, sort_keys=False))
    loaded = load_training_pack(pack_dir, root=root)
    assert loaded.source_url == "https://github.com/ExemplumLab/packs"
    assert loaded.support_contact == "hello@exemplumlab.com"
