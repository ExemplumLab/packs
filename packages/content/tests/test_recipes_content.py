from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from community_llm_content.recipes_content import validate_recipes
from community_llm_content.validators import validate_repository

import validate_content

TRAIN_ASSET_PATH = "data/train.jsonl"
TRAIN_ASSET_TEXT = '{"messages": [{"role": "user", "content": "demo"}]}\n'
EVAL_CASES_PATH = "tuning/evals/issue-tracker/2026-11/cases.jsonl"
EVAL_CASES_TEXT = '{"id": "demo"}\n'
EVAL_RUBRIC_PATH = "tuning/evals/issue-tracker/2026-11/rubric.md"
EVAL_RUBRIC_TEXT = "# Demo rubric\n"
TRAIN_SHA = hashlib.sha256(TRAIN_ASSET_TEXT.encode()).hexdigest()
EVAL_CASES_SHA = hashlib.sha256(EVAL_CASES_TEXT.encode()).hexdigest()
EVAL_RUBRIC_SHA = hashlib.sha256(EVAL_RUBRIC_TEXT.encode()).hexdigest()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _write_default_assets(root: Path) -> None:
    _write(root / TRAIN_ASSET_PATH, TRAIN_ASSET_TEXT)
    _write(root / EVAL_CASES_PATH, EVAL_CASES_TEXT)
    _write(root / EVAL_RUBRIC_PATH, EVAL_RUBRIC_TEXT)


def _write_model(
    root: Path,
    *,
    model: str = "demo-model",
    slug: str = "demo-model",
    base_model: str = "org/demo-model",
) -> None:
    _write(
        root / "models" / f"{model}.yaml",
        f"""schema_version: 1
slug: {slug}
name: Demo Model
base_model: {base_model}
params_b: 3.0
quantization: bf16
kind: local
license: apache-2.0
source_url: https://huggingface.co/{base_model}
download_url: https://huggingface.co/{base_model}
""",
    )


def _write_catalog(root: Path, tasks: tuple[str, ...] = ("structured-output",)) -> None:
    _write(
        root / "tuning" / "catalog" / "tasks.yaml",
        yaml.safe_dump(
            {
                "schema_version": 1,
                "tasks": [{"id": task, "title": task} for task in tasks],
            },
            sort_keys=False,
        ),
    )


def _recipe_data(
    *,
    base_model_id: str = "org/demo-model",
    visibility: str = "public",
    train_uri: str = TRAIN_ASSET_PATH,
    validation_uri: str | None = None,
    cases_uri: str = EVAL_CASES_PATH,
    rubric_uri: str | None = EVAL_RUBRIC_PATH,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "name": "demo-recipe-v3",
        "base_model": {"id": base_model_id, "revision": "abc123def456"},
        "dataset": {
            "train_uri": train_uri,
            "train_sha256": TRAIN_SHA,
            "validation_uri": validation_uri,
            "validation_sha256": "2" * 64 if validation_uri is not None else None,
            "license": "Apache-2.0",
        },
        "eval": {
            "id": "issue-tracker",
            "version": "2026-11",
            "cases_uri": cases_uri,
            "cases_sha256": EVAL_CASES_SHA,
            "rubric_uri": rubric_uri,
            "rubric_sha256": EVAL_RUBRIC_SHA if rubric_uri is not None else None,
        },
        "training": {
            "method": "qlora",
            "max_seq_length": 4096,
            "max_steps": 50,
            "learning_rate": 0.00001,
            "batch_size": 1,
            "gradient_accumulation_steps": 4,
            "seed": 42,
            "validation_fraction": 0.05,
        },
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05},
        "output": {"adapter_name": "demo-recipe-v3", "save_steps": 25},
        "visibility": visibility,
        "license": "Apache-2.0",
    }


def _write_recipe(
    root: Path,
    *,
    model: str = "demo-model",
    task: str = "structured-output",
    version: str = "v3",
    recipe_sha256: str | None = None,
    manifest_updates: dict[str, Any] | None = None,
    **recipe_kwargs: Any,
) -> Path:
    recipe_dir = root / "tuning" / "recipes" / model / task / version
    recipe_path = recipe_dir / "recipe.yaml"
    recipe_path.parent.mkdir(parents=True, exist_ok=True)
    recipe_text = yaml.safe_dump(_recipe_data(**recipe_kwargs), sort_keys=False)
    recipe_path.write_text(recipe_text)
    recipe = _recipe_data(**recipe_kwargs)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "recipe_sha256": recipe_sha256 or hashlib.sha256(recipe_text.encode("utf-8")).hexdigest(),
        "base_model": dict(recipe["base_model"]),
        "dataset": {
            "train_uri": recipe["dataset"]["train_uri"],
            "train_sha256": recipe["dataset"]["train_sha256"],
            "validation_uri": recipe["dataset"]["validation_uri"],
            "validation_sha256": recipe["dataset"]["validation_sha256"],
        },
        "eval": {
            "id": recipe["eval"]["id"],
            "version": recipe["eval"]["version"],
            "cases_uri": recipe["eval"]["cases_uri"],
            "cases_sha256": recipe["eval"]["cases_sha256"],
        },
        "runner_version": "community-llm-ml 0.1.0",
        "image_digest": "local-dev",
        "licenses": {
            "base_model": "Apache-2.0",
            "dataset": "Apache-2.0",
            "eval": "Apache-2.0",
        },
        "created_at": "2026-12-21T00:00:00+00:00",
    }
    if manifest_updates:
        manifest.update(manifest_updates)
    _write(recipe_dir / "manifest.lock", yaml.safe_dump(manifest, sort_keys=False))
    return recipe_dir


def _make_valid_root(
    tmp_path: Path,
    *,
    base_model_id: str = "org/demo-model",
    model_base: str = "org/demo-model",
    tasks: tuple[str, ...] = ("structured-output",),
) -> Path:
    root = tmp_path
    _write_model(root, base_model=model_base)
    _write_catalog(root, tasks=tasks)
    _write_default_assets(root)
    _write_recipe(root, base_model_id=base_model_id)
    return root


def test_missing_recipe_manifest_is_rejected(tmp_path: Path) -> None:
    recipe = tmp_path / "tuning" / "recipes" / "m" / "t" / "v1"
    recipe.mkdir(parents=True)
    (recipe / "recipe.yaml").write_text("schema_version: 1\n")
    errors = validate_recipes(tmp_path)
    assert any("manifest.lock" in e for e in errors)


def test_valid_recipe_is_included_in_repository_report(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path)
    assert validate_recipes(root) == []

    recipe_report = validate_repository(root, kinds={"recipe"})
    assert recipe_report.ok is True
    assert recipe_report.errors == []

    full_report = validate_repository(root)
    assert full_report.ok is True
    assert full_report.errors == []


def test_recipe_layout_requires_model_task_version_paths(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path)
    bad = root / "tuning" / "recipes" / "wrong" / "recipe.yaml"
    _write(bad, yaml.safe_dump(_recipe_data(), sort_keys=False))
    errors = validate_recipes(root)
    assert any(
        str(bad) in error and "tuning/recipes/<model>/<task>/<version>" in error for error in errors
    )

    nesting_root = _make_valid_root(tmp_path / "nested")
    nested = (
        nesting_root
        / "tuning"
        / "recipes"
        / "demo-model"
        / "structured-output"
        / "v3"
        / "extra"
        / "recipe.yaml"
    )
    _write(nested, yaml.safe_dump(_recipe_data(), sort_keys=False))
    errors = validate_recipes(nesting_root)
    assert any("path must match" in error for error in errors)

    orphan_root = _make_valid_root(tmp_path / "orphan")
    orphan = orphan_root / "tuning" / "recipes" / "demo-model" / "other-task" / "v1"
    _write(orphan / "manifest.lock", "{}\n")
    errors = validate_recipes(orphan_root)
    assert any(str(orphan) in error and "recipe.yaml" in error for error in errors)


def test_recipe_references_existing_model_and_catalog_task(tmp_path: Path) -> None:
    missing_model_root = _make_valid_root(tmp_path / "missing-model")
    (missing_model_root / "models" / "demo-model.yaml").unlink()
    errors = validate_recipes(missing_model_root)
    assert any("unknown model" in error and "demo-model" in error for error in errors)

    unknown_task_root = _make_valid_root(tmp_path / "unknown-task")
    _write_catalog(unknown_task_root, tasks=("other-task",))
    errors = validate_recipes(unknown_task_root)
    assert any("unknown task" in error and "structured-output" in error for error in errors)

    missing_catalog_root = _make_valid_root(tmp_path / "missing-catalog")
    (missing_catalog_root / "tuning" / "catalog" / "tasks.yaml").unlink()
    errors = validate_recipes(missing_catalog_root)
    assert any("tasks.yaml" in error for error in errors)


def test_recipe_base_model_must_match_model_slug_or_base_model(tmp_path: Path) -> None:
    base_match = _make_valid_root(tmp_path / "base-match")
    assert validate_recipes(base_match) == []

    slug_match = _make_valid_root(
        tmp_path / "slug-match",
        base_model_id="demo-model",
        model_base="org/other-model",
    )
    assert validate_recipes(slug_match) == []

    mismatch = _make_valid_root(tmp_path / "mismatch", base_model_id="org/other-model")
    errors = validate_recipes(mismatch)
    assert any("base_model.id" in error and "slug" in error for error in errors)


def test_private_recipe_visibility_is_rejected(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path)
    _write_recipe(root, visibility="private")
    errors = validate_recipes(root)
    assert any("visibility" in error and "public" in error for error in errors)


def test_manifest_hash_and_lock_consistency_are_enforced(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path / "hash")
    _write_recipe(root, recipe_sha256="0" * 64)
    errors = validate_recipes(root)
    assert any("recipe_sha256" in error for error in errors)

    root = _make_valid_root(tmp_path / "lock")
    _write_recipe(
        root,
        manifest_updates={"base_model": {"id": "org/other-model", "revision": "abc123def456"}},
    )
    errors = validate_recipes(root)
    assert any("base model" in error.lower() for error in errors)

    root = _make_valid_root(tmp_path / "malformed")
    (
        root / "tuning" / "recipes" / "demo-model" / "structured-output" / "v3" / "manifest.lock"
    ).write_text("not: [valid\n")
    errors = validate_recipes(root)
    assert any("manifest.lock" in error for error in errors)


def test_absolute_and_escaping_asset_uris_are_rejected(tmp_path: Path) -> None:
    for label, kwargs, expected in (
        ("train_absolute", {"train_uri": "/etc/passwd"}, "absolute"),
        ("train_escape", {"train_uri": "../outside.jsonl"}, "escape"),
        ("train_nested_escape", {"train_uri": "data/../../outside.jsonl"}, "escape"),
        ("cases_escape", {"cases_uri": "tuning/../../cases.jsonl"}, "escape"),
        ("rubric_escape", {"rubric_uri": "../rubric.md"}, "escape"),
        ("validation_absolute", {"validation_uri": "/tmp/validation.jsonl"}, "absolute"),
        ("file_uri", {"train_uri": "file:///etc/passwd"}, "absolute"),
    ):
        root = _make_valid_root(tmp_path / label)
        _write_recipe(root, **kwargs)
        errors = validate_recipes(root)
        assert any(
            expected in error.lower() or "relative repository path" in error.lower()
            for error in errors
        ), errors


def test_control_characters_in_asset_uris_are_rejected(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path / "nul-train")
    _write_recipe(root, train_uri="data/\x00/x")
    errors = validate_recipes(root)
    assert any(
        "control characters" in error and "dataset.train_uri" in error for error in errors
    ), errors

    eval_root = _make_valid_root(tmp_path / "nul-eval")
    _write_recipe(eval_root, cases_uri="tuning/\x00/cases.jsonl")
    errors = validate_recipes(eval_root)
    assert any("control characters" in error and "eval.cases_uri" in error for error in errors), (
        errors
    )


def test_invalid_utf8_catalog_and_model_yaml_are_reported(tmp_path: Path) -> None:
    catalog_root = _make_valid_root(tmp_path / "catalog")
    (catalog_root / "tuning" / "catalog" / "tasks.yaml").write_bytes(b"\xff\xfe\x00")
    errors = validate_recipes(catalog_root)
    assert any("tasks.yaml" in error for error in errors), errors

    model_root = _make_valid_root(tmp_path / "model")
    (model_root / "models" / "demo-model.yaml").write_bytes(b"\xff\xfe\x00")
    errors = validate_recipes(model_root)
    assert any("demo-model.yaml" in error for error in errors), errors


def test_symlink_asset_escape_is_rejected_without_reading(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path / "repo")
    outside = tmp_path / "outside-secret.jsonl"
    outside.write_text("SECRET")
    asset = root / TRAIN_ASSET_PATH
    asset.unlink()
    asset.symlink_to(outside)

    errors = validate_recipes(root)
    assert any("escape" in error.lower() or "outside" in error.lower() for error in errors), errors


def test_local_assets_must_exist_and_match_recipe_and_manifest_hashes(tmp_path: Path) -> None:
    missing_root = _make_valid_root(tmp_path / "missing")
    (missing_root / TRAIN_ASSET_PATH).unlink()
    errors = validate_recipes(missing_root)
    assert any("dataset.train" in error and "missing file" in error for error in errors), errors

    tampered_root = _make_valid_root(tmp_path / "tampered")
    (tampered_root / TRAIN_ASSET_PATH).write_text("tampered\n")
    errors = validate_recipes(tampered_root)
    assert any(
        "dataset.train" in error and "sha256" in error and "does not match" in error
        for error in errors
    ), errors

    manifest_root = _make_valid_root(tmp_path / "manifest")
    manifest_path = (
        manifest_root
        / "tuning"
        / "recipes"
        / "demo-model"
        / "structured-output"
        / "v3"
        / "manifest.lock"
    )
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["dataset"]["train_sha256"] = "f" * 64
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False))
    errors = validate_recipes(manifest_root)
    assert any("train_sha256" in error and "manifest" in error.lower() for error in errors), errors


def test_remote_recipe_assets_follow_public_url_policy(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path / "remote-valid")
    _write_recipe(
        root,
        train_uri="https://huggingface.co/datasets/org/demo/resolve/main/train.jsonl",
        cases_uri="https://github.com/ExemplumLab/packs/raw/main/cases.jsonl",
        rubric_uri="https://example.com/rubric.md",
    )
    assert validate_recipes(root) == []

    for label, kwargs, expected in (
        (
            "trailing-dot-personal",
            {"train_uri": "https://github.com./alice/demo/train.jsonl"},
            "github.com/ExemplumLab",
        ),
        (
            "encoded-traversal",
            {"cases_uri": "https://github.com/ExemplumLab/%2e%2e/alice/cases.jsonl"},
            "traversal",
        ),
        (
            "credentials",
            {"rubric_uri": "https://user:pass@example.com/rubric.md"},
            "credentials",
        ),
        (
            "http",
            {"train_uri": "http://example.com/train.jsonl"},
            "https",
        ),
    ):
        bad_root = _make_valid_root(tmp_path / label)
        _write_recipe(bad_root, **kwargs)
        errors = validate_recipes(bad_root)
        assert any(expected in error.lower() or expected in error for error in errors), errors


def test_symlinked_recipe_file_escape_is_rejected_without_reading(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path / "repo")
    outside = tmp_path / "outside-recipe.yaml"
    outside.write_text("this: is: not: valid: [yaml\n")
    recipe_path = (
        root / "tuning" / "recipes" / "demo-model" / "structured-output" / "v3" / "recipe.yaml"
    )
    recipe_path.unlink()
    recipe_path.symlink_to(outside)

    errors = validate_recipes(root)
    assert any("escape" in error.lower() or "outside" in error.lower() for error in errors), errors


def test_validate_repository_selects_recipe_kind(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path)
    _write_recipe(root, visibility="private")

    model_only = validate_repository(root, kinds={"model"})
    assert model_only.ok is True

    recipe_only = validate_repository(root, kinds={"recipe"})
    assert recipe_only.ok is False
    assert any("visibility" in error for error in recipe_only.errors)

    full = validate_repository(root)
    assert full.ok is False
    assert any("visibility" in error for error in full.errors)


def test_combined_report_includes_recipe_and_model_errors(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path)
    _write_recipe(root, visibility="private")
    _write(
        root / "models" / "demo-model.yaml",
        """schema_version: 1
slug: demo-model
name: Demo Model
base_model: org/demo-model
params_b: 3.0
quantization: bf16
kind: local
license: apache-2.0
source_url: https://github.com/alice/demo-model
download_url: https://huggingface.co/org/demo-model
""",
    )
    report = validate_repository(root)
    assert report.ok is False
    assert any("visibility" in error for error in report.errors)
    assert any("github.com/ExemplumLab" in error for error in report.errors)


def test_cli_json_and_text_output_for_recipe_validation(tmp_path: Path, capsys: Any) -> None:
    valid_root = _make_valid_root(tmp_path / "valid")

    assert validate_content.main(["--root", str(valid_root), "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"ok": True, "errors": [], "warnings": []}
    assert captured.err == ""

    assert validate_content.main(["--root", str(valid_root)]) == 0
    captured = capsys.readouterr()
    assert "content validation passed" in captured.out
    assert captured.err == ""

    invalid_root = _make_valid_root(tmp_path / "invalid")
    _write_recipe(invalid_root, visibility="private")

    assert validate_content.main(["--root", str(invalid_root), "--json"]) == 1
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    assert payload["warnings"] == []
    assert any("visibility" in error for error in payload["errors"])
    assert captured.err == ""

    assert validate_content.main(["--root", str(invalid_root), "--kinds", "model", "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["ok"] is True

    assert validate_content.main(["--root", str(invalid_root)]) == 1
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert "visibility" in captured.err
    assert "content validation failed (1 error(s))" in captured.out
