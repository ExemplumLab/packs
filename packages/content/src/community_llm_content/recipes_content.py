"""Validation for public tuning recipes."""

from __future__ import annotations

import os
import posixpath
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import yaml
from community_llm_ml.evaluation.packs import load_pack
from community_llm_ml.optimization.contamination import (
    check_contamination,
    normalize_prompt_text,
)
from community_llm_ml.public_urls import has_unsafe_path_segments, validate_public_url
from community_llm_ml.recipes import (
    load_manifest,
    load_recipe,
    sha256_file,
    validate_local_assets,
    validate_manifest,
)

_RECIPE_PATH_PATTERN = re.compile(
    r"^tuning/recipes/(?P<model>[^/]+)/(?P<task>[^/]+)/(?P<version>[^/]+)/recipe\.yaml\Z"
)
_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_SCHEME_PATTERN = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*):")
_REMOTE_SCHEMES = frozenset({"http", "https"})


def _contained_path(root_resolved: Path, path: Path) -> Path | None:
    try:
        resolved = path.resolve(strict=False)
    except (OSError, RuntimeError):
        return None
    if not resolved.is_relative_to(root_resolved):
        return None
    return resolved


def _discover_recipe_files(root: Path, root_resolved: Path) -> tuple[list[Path], list[str]]:
    recipes_root = root / "tuning" / "recipes"
    if not recipes_root.exists() and not recipes_root.is_symlink():
        return [], []
    resolved_root = _contained_path(root_resolved, recipes_root)
    if resolved_root is None:
        return [], [f"{recipes_root}: path escapes repository root"]
    if not resolved_root.is_dir():
        return [], [f"{recipes_root}: expected a directory"]

    recipe_paths: list[Path] = []
    errors: list[str] = []
    walk_root = Path(os.path.abspath(recipes_root))
    for dirpath, dirnames, filenames in os.walk(walk_root, followlinks=False):
        base = Path(dirpath)
        for name in sorted(dirnames):
            child = base / name
            if child.is_symlink():
                if _contained_path(root_resolved, child) is None:
                    errors.append(f"{child}: path escapes repository root")
                else:
                    errors.append(
                        f"{child}: symlinked directories are not allowed under tuning/recipes"
                    )
        dirnames[:] = sorted(name for name in dirnames if not (base / name).is_symlink())
        has_recipe = "recipe.yaml" in filenames
        if has_recipe:
            recipe_paths.append(base / "recipe.yaml")
        elif "manifest.lock" in filenames:
            errors.append(f"{base}: missing recipe.yaml")
    return sorted(recipe_paths), errors


def _load_task_ids(root: Path, root_resolved: Path) -> tuple[set[str] | None, list[str]]:
    catalog_path = root / "tuning" / "catalog" / "tasks.yaml"
    resolved = _contained_path(root_resolved, catalog_path)
    if resolved is None:
        return None, [f"{catalog_path}: path escapes repository root"]
    if not resolved.is_file():
        return None, [f"missing task catalog: {catalog_path}"]
    try:
        raw = yaml.safe_load(resolved.read_text())
    except yaml.YAMLError as exc:
        return None, [f"{catalog_path}: invalid YAML: {exc}"]
    except (OSError, UnicodeError, ValueError) as exc:
        return None, [f"{catalog_path}: cannot read file: {exc}"]
    if not isinstance(raw, dict) or not isinstance(raw.get("tasks"), list):
        return None, [f"{catalog_path}: expected a mapping with a 'tasks' list"]

    task_ids: set[str] = set()
    for entry in raw["tasks"]:
        if isinstance(entry, dict) and isinstance(entry.get("id"), str):
            task_ids.add(entry["id"])
        elif isinstance(entry, str):
            task_ids.add(entry)
    if not task_ids:
        return None, [f"{catalog_path}: no task ids found"]
    return task_ids, []


def _load_model_references(root: Path, root_resolved: Path) -> tuple[set[str], list[str]]:
    references: set[str] = set()
    errors: list[str] = []
    models_root = root / "models"
    if not models_root.exists() and not models_root.is_symlink():
        return references, errors
    resolved_models = _contained_path(root_resolved, models_root)
    if resolved_models is None or not resolved_models.is_dir():
        return references, errors
    for path in sorted(models_root.glob("*.yaml")):
        resolved = _contained_path(root_resolved, path)
        if resolved is None or not resolved.is_file():
            continue
        try:
            raw: Any = yaml.safe_load(resolved.read_text())
        except yaml.YAMLError as exc:
            errors.append(f"{path}: invalid model YAML: {exc}")
            continue
        except (OSError, UnicodeError, ValueError) as exc:
            errors.append(f"{path}: cannot read model YAML: {exc}")
            continue
        if not isinstance(raw, dict):
            continue
        for key in ("slug", "base_model"):
            value = raw.get(key)
            if isinstance(value, str) and value:
                references.add(value)
    return references, errors


def _validate_asset_uri(
    root: Path,
    root_resolved: Path,
    recipe_path: Path,
    label: str,
    uri: str,
) -> list[str]:
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in uri):
        return [f"{recipe_path}: {label} URI must not contain control characters (got {uri!r})"]
    if uri != uri.strip():
        return [
            (
                f"{recipe_path}: {label} URI must not contain leading or trailing "
                f"whitespace (got {uri!r})"
            )
        ]
    if not uri:
        return [f"{recipe_path}: {label} URI must not be empty"]
    if "://" in uri:
        scheme = uri.split("://", 1)[0].lower()
        if scheme in _REMOTE_SCHEMES:
            try:
                validate_public_url(uri, label)
            except ValueError as exc:
                return [f"{recipe_path}: {exc}"]
            return []
        return [
            (
                f"{recipe_path}: {label} URI must not be an absolute URI with scheme "
                f"{scheme!r}; use a relative repository path (got {uri!r})"
            )
        ]
    if (
        uri.startswith(("/", "\\", "~"))
        or PurePosixPath(uri).is_absolute()
        or PureWindowsPath(uri).is_absolute()
        or os.path.isabs(uri)
    ):
        return [
            (
                f"{recipe_path}: {label} URI must not be absolute; "
                f"use a relative repository path (got {uri!r})"
            )
        ]
    scheme_match = _SCHEME_PATTERN.match(uri)
    if scheme_match is not None:
        return [
            (
                f"{recipe_path}: {label} URI must not use URI scheme "
                f"{scheme_match.group(1)!r}; use a relative repository path (got {uri!r})"
            )
        ]

    normalized = uri.replace("\\", "/")
    parts = PurePosixPath(normalized).parts
    if any(part == ".." for part in parts) or has_unsafe_path_segments("/" + normalized):
        return [f"{recipe_path}: {label} URI escapes repository root (got {uri!r})"]
    normalized_path = posixpath.normpath(normalized)
    if normalized_path in {"", ".", ".."} or normalized_path.startswith("../"):
        return [f"{recipe_path}: {label} URI escapes repository root (got {uri!r})"]

    root_lexical = Path(os.path.abspath(root))
    candidate_lexical = Path(os.path.abspath(root / normalized_path))
    if not candidate_lexical.is_relative_to(root_lexical):
        return [f"{recipe_path}: {label} URI escapes repository root (got {uri!r})"]
    try:
        resolved = candidate_lexical.resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return [f"{recipe_path}: {label} URI cannot be resolved (got {uri!r})"]
    if not resolved.is_relative_to(root_resolved):
        return [f"{recipe_path}: {label} URI escapes repository root via symlink (got {uri!r})"]
    return []


def _validate_recipe_file(
    root: Path,
    root_resolved: Path,
    recipe_path: Path,
    task_ids: set[str] | None,
    model_references: set[str],
    sealed_dir: Path | None = None,
) -> list[str]:
    errors: list[str] = []
    root_lexical = Path(os.path.abspath(root))
    candidate_lexical = Path(os.path.abspath(recipe_path))
    try:
        relative = candidate_lexical.relative_to(root_lexical).as_posix()
    except ValueError:
        return [f"{recipe_path}: path escapes repository root"]

    match = _RECIPE_PATH_PATTERN.fullmatch(relative)
    model: str | None = None
    task: str | None = None
    version: str | None = None
    if match is None:
        errors.append(
            f"{recipe_path}: path must match tuning/recipes/<model>/<task>/<version>/recipe.yaml"
        )
        parts = PurePosixPath(relative).parts
        if len(parts) == 6 and parts[:2] == ("tuning", "recipes"):
            model, task, version = parts[2], parts[3], parts[4]
    else:
        model = match.group("model")
        task = match.group("task")
        version = match.group("version")
    if version is not None and _SEGMENT_PATTERN.fullmatch(version) is None:
        errors.append(f"{recipe_path}: invalid recipe version {version!r}")

    resolved_recipe = _contained_path(root_resolved, recipe_path)
    if resolved_recipe is None:
        errors.append(f"{recipe_path}: path escapes repository root")
        return errors
    if not resolved_recipe.is_file():
        errors.append(f"{recipe_path}: expected a regular file")
        return errors

    recipe = None
    manifest = None
    try:
        recipe = load_recipe(resolved_recipe)
    except Exception as exc:  # noqa: BLE001 - malformed content must not crash validation
        errors.append(f"{recipe_path}: {exc}")

    manifest_path = recipe_path.with_name("manifest.lock")
    resolved_manifest = _contained_path(root_resolved, manifest_path)
    if resolved_manifest is None:
        errors.append(f"{manifest_path}: path escapes repository root")
    elif not resolved_manifest.is_file():
        errors.append(f"{recipe_path}: missing manifest.lock")
    else:
        try:
            manifest = load_manifest(resolved_manifest)
        except Exception as exc:  # noqa: BLE001 - malformed content must not crash validation
            errors.append(f"{manifest_path}: {exc}")

    if recipe is not None and manifest is not None:
        try:
            digest = sha256_file(resolved_recipe)
        except OSError as exc:
            errors.append(f"{recipe_path}: cannot hash recipe file: {exc}")
            digest = None
        if digest is not None:
            if digest != manifest.recipe_sha256:
                errors.append(
                    f"{manifest_path}: recipe_sha256 {manifest.recipe_sha256} does not match "
                    f"recipe.yaml sha256 {digest}"
                )
            else:
                try:
                    validate_manifest(recipe, manifest, resolved_recipe)
                except Exception as exc:  # noqa: BLE001 - manifest errors stay reportable
                    errors.append(f"{manifest_path}: {exc}")

    if recipe is None:
        return errors

    if recipe.visibility != "public":
        errors.append(f"{recipe_path}: visibility must be 'public' (got {recipe.visibility!r})")
    for label, uri in (
        ("dataset.train_uri", recipe.dataset.train_uri),
        ("dataset.validation_uri", recipe.dataset.validation_uri),
        ("eval.cases_uri", recipe.eval.cases_uri),
        ("eval.rubric_uri", recipe.eval.rubric_uri),
    ):
        if uri is not None:
            errors.extend(_validate_asset_uri(root, root_resolved, recipe_path, label, uri))
    errors.extend(f"{recipe_path}: {error}" for error in validate_local_assets(recipe, root))

    if sealed_dir is not None:
        eval_keys: set[str] = set()
        eval_pack_dir = root / "tuning" / "evals" / recipe.eval.id / recipe.eval.version
        resolved_eval_pack = _contained_path(root_resolved, eval_pack_dir)
        if resolved_eval_pack is not None and resolved_eval_pack.is_dir():
            try:
                pack = load_pack(resolved_eval_pack)
            except Exception:  # noqa: BLE001 - eval-pack validator reports malformed packs
                pack = None
            if pack is not None:
                eval_keys = {
                    normalize_prompt_text(case.prompt)
                    for case in pack.cases
                    if normalize_prompt_text(case.prompt)
                }
        for label, uri in (
            ("dataset.train_uri", recipe.dataset.train_uri),
            ("dataset.validation_uri", recipe.dataset.validation_uri),
        ):
            if not uri or "://" in uri:
                continue
            data_path = _contained_path(root_resolved, root / uri)
            if data_path is None or not data_path.is_file():
                continue
            try:
                check_contamination(data_path, eval_keys, sealed_dirs=[sealed_dir])
            except Exception as exc:  # noqa: BLE001 - contamination failures are validation errors
                errors.append(f"{recipe_path} [{label}]: {exc}")

    if model is not None:
        model_path = root / "models" / f"{model}.yaml"
        resolved_model = _contained_path(root_resolved, model_path)
        if resolved_model is None:
            errors.append(f"{recipe_path}: model path {model_path} escapes repository root")
        elif not resolved_model.is_file():
            errors.append(f"{recipe_path}: unknown model {model!r}: missing models/{model}.yaml")
    if recipe.base_model.id not in model_references:
        errors.append(
            f"{recipe_path}: base_model.id {recipe.base_model.id!r} does not match any "
            "model YAML slug or base_model"
        )
    if task is not None and task_ids is not None and task not in task_ids:
        errors.append(f"{recipe_path}: unknown task {task!r} in tuning/catalog/tasks.yaml")
    return errors


def validate_recipes(root: Path, *, sealed_dir: Path | None = None) -> list[str]:
    """Validate every public tuning recipe under ``tuning/recipes``."""
    root = Path(root)
    root_resolved = root.resolve(strict=False)
    recipe_paths, errors = _discover_recipe_files(root, root_resolved)
    if not recipe_paths:
        return errors

    task_ids, catalog_errors = _load_task_ids(root, root_resolved)
    errors.extend(catalog_errors)
    model_references, model_errors = _load_model_references(root, root_resolved)
    errors.extend(model_errors)
    for recipe_path in recipe_paths:
        errors.extend(
            _validate_recipe_file(
                root,
                root_resolved,
                recipe_path,
                task_ids,
                model_references,
                sealed_dir=sealed_dir,
            )
        )
    return errors
