from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from community_llm_content.validators import validate_repository
from community_llm_content.withdrawals import WithdrawalRecord, validate_withdrawals
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[3]


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _write_withdrawal(root: Path, slug: str = "privacy-demo", **overrides: Any) -> Path:
    data: dict[str, Any] = {
        "schema_version": 1,
        "target": "tuning/evals/demo/2027-01",
        "reason": "privacy",
        "requested_at": "2026-12-21T12:00:00Z",
        "notes": None,
    }
    data.update(overrides)
    path = root / "tuning" / "withdrawals" / f"{slug}.yaml"
    _write(path, yaml.safe_dump(data, sort_keys=False))
    return path


def test_withdrawal_requires_existing_target_and_allowed_reason(tmp_path: Path) -> None:
    target = tmp_path / "tuning" / "evals" / "demo" / "2027-01"
    _write(target / "pack.yaml", "schema_version: 1\n")

    _write_withdrawal(tmp_path)
    assert validate_withdrawals(tmp_path) == []

    _write_withdrawal(tmp_path, target="tuning/evals/demo/2027-01/pack.yaml")
    assert validate_withdrawals(tmp_path) == []

    _write_withdrawal(tmp_path, target="tuning/evals/missing/2027-01")
    errors = validate_withdrawals(tmp_path)
    assert any("does not exist" in error or "missing" in error for error in errors)

    _write_withdrawal(tmp_path, target="tuning/evals/demo/2027-01/pack.yaml", reason="convenience")
    errors = validate_withdrawals(tmp_path)
    assert any("reason" in error.lower() for error in errors)


def test_withdrawal_record_is_strict_and_validates_datetime() -> None:
    record = WithdrawalRecord(
        schema_version=1,
        target="tuning/evals/demo/2027-01",
        reason="license",
        requested_at="2026-12-21T12:00:00Z",
        notes="licence clarified",
    )
    assert record.requested_at.year == 2026
    assert record.notes == "licence clarified"

    with pytest.raises(ValidationError):
        WithdrawalRecord(
            schema_version=1,
            target="tuning/evals/demo/2027-01",
            reason="other",
            requested_at="2026-12-21T12:00:00Z",
        )

    with pytest.raises(ValidationError):
        WithdrawalRecord(
            schema_version=1,
            target="tuning/evals/demo/2027-01",
            reason="privacy",
            requested_at="not-a-datetime",
        )


def test_withdrawal_rejects_extra_fields_bad_path_and_bad_slug(tmp_path: Path) -> None:
    _write(tmp_path / "tuning" / "evals" / "demo" / "2027-01" / "pack.yaml", "schema_version: 1\n")

    _write_withdrawal(tmp_path, schema_version=1, extra="field")
    errors = validate_withdrawals(tmp_path)
    assert any("extra" in error.lower() or "extra_forbidden" in error for error in errors)

    _write_withdrawal(tmp_path, target="/etc/passwd")
    errors = validate_withdrawals(tmp_path)
    assert any("relative" in error.lower() or "absolute" in error.lower() for error in errors)

    _write_withdrawal(tmp_path, target="../outside/pack.yaml")
    errors = validate_withdrawals(tmp_path)
    assert any("escape" in error.lower() or ".." in error for error in errors)

    _write_withdrawal(tmp_path, slug="BadSlug")
    errors = validate_withdrawals(tmp_path)
    assert any("tuning/withdrawals/<slug>.yaml" in error for error in errors)

    nested = tmp_path / "tuning" / "withdrawals" / "nested" / "record.yaml"
    _write(nested, "schema_version: 1\n")
    errors = validate_withdrawals(tmp_path)
    assert any("tuning/withdrawals/<slug>.yaml" in error for error in errors)


def test_withdrawal_rejects_symlink_escapes_without_reading(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    outside = tmp_path / "outside"
    _write(outside / "pack.yaml", "schema_version: 1\n")
    _write(root / "tuning" / "evals" / "demo" / "2027-01" / "pack.yaml", "schema_version: 1\n")
    (root / "tuning" / "evals" / "escaped").symlink_to(outside, target_is_directory=True)

    _write_withdrawal(root, target="tuning/evals/escaped/pack.yaml")
    errors = validate_withdrawals(root)
    assert any("escape" in error.lower() or "outside" in error.lower() for error in errors)

    withdrawals = root / "tuning" / "withdrawals"
    (withdrawals / "privacy-demo.yaml").unlink()
    outside_record = outside / "record.yaml"
    _write(
        outside_record,
        yaml.safe_dump(
            {
                "schema_version": 1,
                "target": "tuning/evals/demo/2027-01",
                "reason": "privacy",
                "requested_at": "2026-12-21T12:00:00Z",
            },
            sort_keys=False,
        ),
    )
    (withdrawals / "linked.yaml").symlink_to(outside_record)
    errors = validate_withdrawals(root)
    assert any("escape" in error.lower() or "symlink" in error.lower() for error in errors)


@pytest.mark.parametrize(
    ("notes", "expected"),
    [
        ("See https://github.com./alice/demo", "github.com/ExemplumLab"),
        ("See https://GITHUB.com/alice/demo", "github.com/ExemplumLab"),
        ("See https://github.com/ExemplumLab/%2e%2e/alice", "traversal"),
        ("See https://user:pass@github.com/ExemplumLab/packs", "credentials"),
        ("See http://example.com/demo", "https"),
        ("Contact alice@example.com", "contact details"),
        ("See github.com/ExemplumLab/packs", "github.com/ExemplumLab"),
    ],
)
def test_withdrawal_notes_enforce_public_url_policy(
    tmp_path: Path, notes: str, expected: str
) -> None:
    _write(tmp_path / "tuning" / "evals" / "demo" / "2027-01" / "pack.yaml", "schema_version: 1\n")
    _write_withdrawal(tmp_path, notes=notes)
    errors = validate_withdrawals(tmp_path)
    assert errors
    assert any(expected in error or expected in error.lower() for error in errors), errors


def test_withdrawal_notes_allow_project_url_and_alias_and_limit_length(tmp_path: Path) -> None:
    _write(tmp_path / "tuning" / "evals" / "demo" / "2027-01" / "pack.yaml", "schema_version: 1\n")
    _write_withdrawal(
        tmp_path,
        notes="Project https://github.com/ExemplumLab/packs; contact hello@exemplumlab.com",
    )
    assert validate_withdrawals(tmp_path) == []

    _write_withdrawal(tmp_path, notes="x" * 2001)
    errors = validate_withdrawals(tmp_path)
    assert any("notes" in error and "2000" in error for error in errors), errors

    with pytest.raises(ValidationError):
        WithdrawalRecord(
            schema_version=1,
            target="tuning/evals/demo/2027-01",
            reason="privacy",
            requested_at="2026-12-21T12:00:00Z",
            notes="x" * 2001,
        )


def test_withdrawal_file_size_is_capped(tmp_path: Path) -> None:
    from community_llm_content.withdrawals import MAX_WITHDRAWAL_BYTES

    _write(tmp_path / "tuning" / "evals" / "demo" / "2027-01" / "pack.yaml", "schema_version: 1\n")
    path = _write_withdrawal(tmp_path)
    path.write_text("notes: " + "x" * (MAX_WITHDRAWAL_BYTES + 1) + "\n")
    errors = validate_withdrawals(tmp_path)
    assert any("exceeds maximum" in error for error in errors), errors


def test_withdrawals_are_validated_through_validate_repository(tmp_path: Path) -> None:
    _write(
        tmp_path / "models" / "demo.yaml",
        """schema_version: 1
slug: demo
name: Demo Model
quantization: bf16
kind: local
license: apache-2.0
source_url: https://huggingface.co/org/demo
""",
    )
    _write_withdrawal(
        tmp_path,
        target="models/demo.yaml",
        reason="unknown",
    )

    withdrawal_only = validate_repository(tmp_path, kinds={"withdrawal"})
    assert withdrawal_only.ok is False
    assert any("reason" in error.lower() for error in withdrawal_only.errors)

    model_only = validate_repository(tmp_path, kinds={"model"})
    assert model_only.ok is True

    _write_withdrawal(tmp_path, target="models/demo.yaml", reason="correction")
    full = validate_repository(tmp_path)
    assert full.ok is True
    assert full.errors == []


def test_workflow_uses_pinned_actions_and_no_secrets() -> None:
    text = (ROOT / ".github/workflows/validate.yml").read_text()
    assert "pull_request:" in text
    assert "types: [opened, synchronize, reopened, labeled, unlabeled]" in text
    assert "secrets." not in text
    assert "validate_content.py" in text
    assert "check_pr_scope.py" in text
    assert "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1" in text
    assert "astral-sh/setup-uv@68559e99cc807c1eb7e9238fd43a15bba460eec2" in text
    assert "github.event.pull_request.base.sha" in text
    assert "github.event.pull_request.labels" in text
    assert "uv run pytest" in text
    for line in text.splitlines():
        if "uses:" in line:
            assert re.search(r"@[0-9a-f]{40}\b", line)


def test_codeowners_protects_machinery_and_review_lanes() -> None:
    text = (ROOT / ".github/CODEOWNERS").read_text()
    for path in (
        ".github/",
        ".github/workflows/",
        "docs/",
        "ml/",
        "packages/",
        "scripts/",
        "tuning/schema/",
        "CONTRIBUTING.md",
        "README.md",
        "tuning/README.md",
        "pyproject.toml",
        "uv.lock",
        "tuning/evals/",
        "tuning/pilots/",
        "tuning/training-packs/",
        "tuning/recipes/",
        "models/",
        "tuning/runs/",
        "tuning/withdrawals/",
    ):
        assert path in text
    assert "@ExemplumLab/" in text
