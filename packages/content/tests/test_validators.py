from __future__ import annotations

from pathlib import Path

import pytest
from community_llm_content.report import ValidationReport
from community_llm_content.validators import validate_repository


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
