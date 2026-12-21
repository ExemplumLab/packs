from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from community_llm_content.scope import check_pr_scope

import check_pr_scope as scope_cli


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"git {' '.join(args)} failed ({result.returncode}): {result.stdout}\n{result.stderr}"
        )
    return result.stdout.strip()


def _init_repo(repo: Path) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "commit.gpgsign", "false")
    return repo


def _write(repo: Path, relative: str, text: str = "value\n") -> Path:
    path = repo / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo_with_pack(tmp_path: Path) -> Path:
    repo = _init_repo(tmp_path / "repo")
    _write(repo, "tuning/evals/demo/2027-01/pack.yaml", "id: demo\n")
    _write(repo, "tuning/pilots/demo/2026-12/pack.yaml", "id: demo\n")
    _write(repo, "tuning/training-packs/demo-pack/2026-12/pack.yaml", "id: demo-pack\n")
    _write(repo, "tuning/recipes/demo-model/demo-task/v1/recipe.yaml", "schema_version: 1\n")
    _write(repo, "tuning/catalog/tasks.yaml", "tasks: []\n")
    _write(repo, "models/demo-model.yaml", "slug: demo-model\n")
    return repo


def test_modifying_existing_pack_version_is_rejected(repo_with_pack: Path) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "tuning/evals/demo/2027-01/pack.yaml", "changed\n")
    _commit(repo_with_pack, "edit")
    assert any("immutable" in e.lower() for e in check_pr_scope(repo_with_pack, base))


@pytest.mark.parametrize(
    "path",
    [
        "tuning/evals/demo/2027-01/pack.yaml",
        "tuning/pilots/demo/2026-12/pack.yaml",
        "tuning/training-packs/demo-pack/2026-12/pack.yaml",
        "tuning/recipes/demo-model/demo-task/v1/recipe.yaml",
    ],
)
def test_modifying_existing_version_is_rejected_for_each_type(
    repo_with_pack: Path, path: str
) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, path, "changed\n")
    _commit(repo_with_pack, "edit")
    assert any("immutable" in e.lower() for e in check_pr_scope(repo_with_pack, base))


def test_deleting_existing_version_file_is_rejected(repo_with_pack: Path) -> None:
    base = _commit(repo_with_pack, "base")
    (repo_with_pack / "tuning/evals/demo/2027-01/pack.yaml").unlink()
    _commit(repo_with_pack, "delete")
    assert any("immutable" in e.lower() for e in check_pr_scope(repo_with_pack, base))


def test_adding_file_to_existing_version_is_rejected(repo_with_pack: Path) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "tuning/evals/demo/2027-01/extra.yaml", "new\n")
    _commit(repo_with_pack, "add to existing version")
    errors = check_pr_scope(repo_with_pack, base)
    assert any("immutable" in e.lower() for e in errors)


def test_adding_new_version_is_allowed(repo_with_pack: Path) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "tuning/evals/demo/2027-02/pack.yaml", "id: demo\n")
    _commit(repo_with_pack, "new eval version")
    assert check_pr_scope(repo_with_pack, base) == []


def test_modifying_existing_version_while_adding_new_version_is_rejected(
    repo_with_pack: Path,
) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "tuning/evals/demo/2027-01/pack.yaml", "changed\n")
    _write(repo_with_pack, "tuning/evals/demo/2027-02/pack.yaml", "id: demo\n")
    _commit(repo_with_pack, "edit and add")
    errors = check_pr_scope(repo_with_pack, base)
    assert any("immutable" in e.lower() for e in errors)


@pytest.mark.parametrize(
    "path",
    [
        "tuning/evals/demo/2027-02/pack.yaml",
        "tuning/pilots/demo/2027-02/pack.yaml",
        "tuning/training-packs/demo-pack/2027-02/pack.yaml",
        "tuning/recipes/demo-model/demo-task/v2/recipe.yaml",
    ],
)
def test_new_version_addition_is_allowed_for_each_type(repo_with_pack: Path, path: str) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, path, "id: new\n")
    _commit(repo_with_pack, "new version")
    assert check_pr_scope(repo_with_pack, base) == []


def test_mixed_eval_and_training_lanes_are_rejected(repo_with_pack: Path) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "tuning/evals/new-pack/2027-02/pack.yaml", "id: new-pack\n")
    _write(repo_with_pack, "tuning/training-packs/new-pack/2027-02/pack.yaml", "id: new\n")
    _commit(repo_with_pack, "mixed lanes")
    errors = check_pr_scope(repo_with_pack, base)
    assert any("lane" in e.lower() for e in errors)
    assert any("mix" in e.lower() for e in errors)


def test_mixed_eval_and_model_lanes_are_rejected(repo_with_pack: Path) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "tuning/evals/new-pack/2027-02/pack.yaml", "id: new-pack\n")
    _write(repo_with_pack, "models/other-model.yaml", "slug: other-model\n")
    _commit(repo_with_pack, "mixed lanes")
    errors = check_pr_scope(repo_with_pack, base)
    assert any("lane" in e.lower() for e in errors)


def test_run_only_pr_is_allowed(repo_with_pack: Path) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "tuning/runs/demo/2027-01/demo-model/" + "a" * 64 + ".json", "{}\n")
    _commit(repo_with_pack, "run report")
    assert check_pr_scope(repo_with_pack, base) == []


def test_run_pr_with_pack_change_is_rejected(repo_with_pack: Path) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "tuning/evals/new-pack/2027-02/pack.yaml", "id: new-pack\n")
    _write(repo_with_pack, "tuning/runs/demo/2027-01/demo-model/" + "a" * 64 + ".json", "{}\n")
    _commit(repo_with_pack, "run plus pack")
    errors = check_pr_scope(repo_with_pack, base)
    assert any("lane" in e.lower() for e in errors)


def test_run_pr_with_model_change_is_rejected(repo_with_pack: Path) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "models/demo-model.yaml", "slug: demo-model\nchanged: true\n")
    _write(repo_with_pack, "tuning/runs/demo/2027-01/demo-model/" + "a" * 64 + ".json", "{}\n")
    _commit(repo_with_pack, "run plus model")
    errors = check_pr_scope(repo_with_pack, base)
    assert any("lane" in e.lower() for e in errors)


def test_modifying_or_deleting_existing_run_is_rejected(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "runs")
    run_path = "tuning/runs/demo/2027-01/demo-model/" + "a" * 64 + ".json"
    _write(repo, run_path, "{}\n")
    base = _commit(repo, "base")
    _write(repo, run_path, '{"changed": true}\n')
    _commit(repo, "edit run")
    errors = check_pr_scope(repo, base)
    assert any("run" in e.lower() and "add" in e.lower() for e in errors)


def test_withdrawal_only_pr_is_allowed(repo_with_pack: Path) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "tuning/withdrawals/demo.yaml", "schema_version: 1\n")
    _commit(repo_with_pack, "withdrawal")
    assert check_pr_scope(repo_with_pack, base) == []


def test_modifying_existing_withdrawal_is_rejected(repo_with_pack: Path) -> None:
    withdrawal = repo_with_pack / "tuning/withdrawals/demo.yaml"
    _write(repo_with_pack, "tuning/withdrawals/demo.yaml", "schema_version: 1\n")
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "tuning/withdrawals/demo.yaml", "schema_version: 1\nnotes: edited\n")
    _commit(repo_with_pack, "edit withdrawal")
    errors = check_pr_scope(repo_with_pack, base)
    assert any("immutable" in e.lower() and "withdrawal" in e.lower() for e in errors)
    assert withdrawal.exists()


def test_deleting_existing_withdrawal_is_rejected(repo_with_pack: Path) -> None:
    _write(repo_with_pack, "tuning/withdrawals/demo.yaml", "schema_version: 1\n")
    base = _commit(repo_with_pack, "base")
    (repo_with_pack / "tuning/withdrawals/demo.yaml").unlink()
    _commit(repo_with_pack, "delete withdrawal")
    errors = check_pr_scope(repo_with_pack, base)
    assert any("immutable" in e.lower() and "withdrawal" in e.lower() for e in errors)


def test_withdrawal_with_other_lane_is_rejected(repo_with_pack: Path) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "tuning/withdrawals/demo.yaml", "schema_version: 1\n")
    _write(repo_with_pack, "tuning/evals/new-pack/2027-02/pack.yaml", "id: new-pack\n")
    _commit(repo_with_pack, "withdrawal plus eval")
    errors = check_pr_scope(repo_with_pack, base)
    assert any("lane" in e.lower() for e in errors)


def test_catalog_may_accompany_eval_or_training(repo_with_pack: Path) -> None:
    eval_base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "tuning/catalog/tasks.yaml", "tasks: [demo]\n")
    _write(repo_with_pack, "tuning/evals/new-pack/2027-02/pack.yaml", "id: new-pack\n")
    _commit(repo_with_pack, "eval with catalog")
    assert check_pr_scope(repo_with_pack, eval_base) == []

    training_repo = repo_with_pack.parent / "training"
    _init_repo(training_repo)
    _write(training_repo, "tuning/catalog/tasks.yaml", "tasks: []\n")
    base = _commit(training_repo, "base")
    _write(training_repo, "tuning/catalog/tasks.yaml", "tasks: [demo]\n")
    _write(training_repo, "tuning/training-packs/new-pack/2027-02/pack.yaml", "id: new\n")
    _commit(training_repo, "training with catalog")
    assert check_pr_scope(training_repo, base) == []


def test_catalog_rules_reject_mixing_and_unsupported_lanes(repo_with_pack: Path) -> None:
    mixed_base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "tuning/catalog/tasks.yaml", "tasks: [demo]\n")
    _write(repo_with_pack, "tuning/evals/new-pack/2027-02/pack.yaml", "id: new-pack\n")
    _write(repo_with_pack, "tuning/training-packs/new-pack/2027-02/pack.yaml", "id: new\n")
    _commit(repo_with_pack, "mixed catalogs")
    mixed_errors = check_pr_scope(repo_with_pack, mixed_base)
    assert any("lane" in e.lower() for e in mixed_errors)

    run_repo = repo_with_pack.parent / "run-catalog"
    _init_repo(run_repo)
    _write(run_repo, "tuning/catalog/tasks.yaml", "tasks: []\n")
    base = _commit(run_repo, "base")
    _write(run_repo, "tuning/catalog/tasks.yaml", "tasks: [demo]\n")
    _write(run_repo, "tuning/runs/demo/2027-01/demo-model/" + "a" * 64 + ".json", "{}\n")
    _commit(run_repo, "run with catalog")
    run_errors = check_pr_scope(run_repo, base)
    assert any("catalog" in e.lower() for e in run_errors)


def test_catalog_only_change_is_rejected(repo_with_pack: Path) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "tuning/catalog/tasks.yaml", "tasks: [demo]\n")
    _commit(repo_with_pack, "catalog only")
    errors = check_pr_scope(repo_with_pack, base)
    assert any("catalog" in e.lower() for e in errors)


@pytest.mark.parametrize(
    "path",
    [
        ".github/CODEOWNERS",
        ".github/PULL_REQUEST_TEMPLATE.md",
        ".github/workflows/validate.yml",
        "docs/notes.md",
        "ml/src/community_llm_ml/training_packs.py",
        "ml/tests/test_training_packs.py",
        "scripts/build_sealed_split.py",
        "scripts/validate_packs.py",
        "scripts/validate_content.py",
        "scripts/check_pr_scope.py",
        "packages/content/src/community_llm_content/scope.py",
        "tuning/schema/training-pack.schema.json",
        "CONTRIBUTING.md",
        "README.md",
        "tuning/README.md",
        "CODE_OF_CONDUCT.md",
        "SECURITY.md",
        "pyproject.toml",
        "uv.lock",
    ],
)
def test_protected_path_requires_maintainer_label(repo_with_pack: Path, path: str) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, path, "changed\n")
    _commit(repo_with_pack, "protected change")
    errors = check_pr_scope(repo_with_pack, base)
    assert any("protected" in e.lower() for e in errors)
    assert any(path in e for e in errors)

    assert check_pr_scope(repo_with_pack, base, labels={"maintainer-schema-change"}) == []


def test_maintainer_label_does_not_weaken_content_lane_separation(
    repo_with_pack: Path,
) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "docs/notes.md", "notes\n")
    _write(repo_with_pack, "tuning/evals/new-pack/2027-02/pack.yaml", "id: new-pack\n")
    _write(repo_with_pack, "tuning/training-packs/new-pack/2027-02/pack.yaml", "id: new\n")
    _commit(repo_with_pack, "mixed with maintenance")
    errors = check_pr_scope(repo_with_pack, base, labels={"maintainer-schema-change"})
    assert any("lane" in e.lower() and "mix" in e.lower() for e in errors)


def test_out_of_scope_path_is_rejected(repo_with_pack: Path) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "notes.md", "notes\n")
    _commit(repo_with_pack, "unrelated file")
    errors = check_pr_scope(repo_with_pack, base)
    assert any("out of scope" in e.lower() for e in errors)


def test_missing_base_ref_fails_closed(repo_with_pack: Path) -> None:
    _commit(repo_with_pack, "base")
    errors = check_pr_scope(repo_with_pack, "refs/heads/does-not-exist")
    assert errors
    assert any("base" in e.lower() for e in errors)


def test_missing_head_ref_fails_closed(repo_with_pack: Path) -> None:
    base = _commit(repo_with_pack, "base")
    errors = check_pr_scope(repo_with_pack, base, "refs/heads/does-not-exist")
    assert errors
    assert any("head" in e.lower() for e in errors)


def test_non_git_directory_fails_closed(tmp_path: Path) -> None:
    not_a_repo = tmp_path / "not-a-repo"
    not_a_repo.mkdir()
    errors = check_pr_scope(not_a_repo, "HEAD")
    assert errors
    assert any("git" in e.lower() or "repository" in e.lower() for e in errors)


def test_empty_diff_passes(repo_with_pack: Path) -> None:
    base = _commit(repo_with_pack, "base")
    assert check_pr_scope(repo_with_pack, base) == []


def test_cli_exits_with_errors_and_accepts_labels(repo_with_pack: Path, capsys: Any) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, ".github/workflows/validate.yml", "name: Validate\n")
    head = _commit(repo_with_pack, "workflow change")

    assert scope_cli.main(["--root", str(repo_with_pack), "--base", base, "--head", head]) == 1
    captured = capsys.readouterr()
    assert "protected" in captured.err.lower()
    assert "scope check failed" in captured.out.lower()

    assert (
        scope_cli.main(
            [
                "--root",
                str(repo_with_pack),
                "--base",
                base,
                "--head",
                head,
                "--labels",
                "other, maintainer-schema-change",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "scope check passed" in captured.out.lower()


def test_cli_defaults_to_current_git_repository(
    repo_with_pack: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    base = _commit(repo_with_pack, "base")
    _write(repo_with_pack, "tuning/evals/demo/2027-02/pack.yaml", "id: demo\n")
    _commit(repo_with_pack, "new version")
    monkeypatch.chdir(repo_with_pack)

    assert scope_cli.main(["--base", base]) == 0
    captured = capsys.readouterr()
    assert "scope check passed" in captured.out.lower()
