"""Repository-level validation entry point for public content."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from community_llm_ml.evaluation.envs import ENVIRONMENTS
from community_llm_ml.evaluation.lint import lint_pack
from community_llm_ml.evaluation.packs import LoadedPack, PackError, load_pack, verify_version_lock
from community_llm_ml.optimization.contamination import (
    check_contamination,
    eval_prompt_keys_for_tasks,
    task_pack_ids,
)
from community_llm_ml.recipes import RecipeError
from community_llm_ml.training_packs import (
    load_training_pack,
    training_pack_schema_json,
    validate_training_pack_assets,
    verify_training_pack_lock,
)

from .models_content import validate_models
from .recipes_content import validate_recipes
from .report import ValidationReport
from .runs import validate_runs
from .withdrawals import validate_withdrawals

_KIND_ORDER: tuple[str, ...] = (
    "eval_pack",
    "training_pack",
    "recipe",
    "model",
    "run",
    "withdrawal",
)
VALIDATOR_KINDS: frozenset[str] = frozenset(_KIND_ORDER)


def _validate_eval_packs(root: Path) -> list[str]:
    evals = root / "tuning" / "evals"
    pilots = root / "tuning" / "pilots"
    if not evals.exists() and not pilots.exists():
        return []

    errors: list[str] = []
    loaded: dict[str, list[tuple[Path, LoadedPack]]] = {}
    pack_paths: list[Path] = []
    if evals.exists():
        pack_paths.extend(sorted(evals.glob("*/*/pack.yaml")))
    if pilots.exists():
        pack_paths.extend(sorted(pilots.glob("*/*/pack.yaml")))

    for pack_yaml in pack_paths:
        path = pack_yaml.parent
        try:
            pack = load_pack(path)
        except PackError as exc:
            errors.append(str(exc))
            continue
        except Exception as exc:  # noqa: BLE001 - malformed content must not crash validation
            errors.append(f"{path}: {exc}")
            continue
        errors.extend(f"{path}: {error}" for error in verify_version_lock(pack))
        loaded.setdefault(pack.spec.id, []).append((path, pack))
        if pack.spec.split == "sealed":
            errors.append(f"{path}: sealed packs must not be committed")
        if pack.spec.environment.name not in ENVIRONMENTS:
            errors.append(
                f"{path}: unknown environment {pack.spec.environment.name!r} "
                f"(known: {sorted(ENVIRONMENTS)})"
            )
        kinds = {case.provenance.kind for case in pack.cases}
        policy = pack.spec.provenance_policy
        if policy == "authored" and kinds - {"authored"}:
            errors.append(f"{path}: authored policy but found {sorted(kinds - {'authored'})}")
        if policy == "task-derived" and kinds - {"task-derived"}:
            errors.append(
                f"{path}: task-derived policy but found {sorted(kinds - {'task-derived'})}"
            )
        if policy == "mixed" and kinds - {"authored", "task-derived", "funded"}:
            errors.append(f"{path}: mixed policy has unknown provenance")

    for versions in loaded.values():
        path, pack = max(versions, key=lambda item: item[1].spec.version)
        if pack.spec.environment.name not in ENVIRONMENTS:
            continue
        try:
            errors.extend(f"{path}: {error}" for error in lint_pack(pack))
        except Exception as exc:  # noqa: BLE001 - keep validating other packs
            errors.append(f"{path}: answerability lint failed: {exc}")
    return errors


def _validate_training_packs(root: Path, sealed_dir: Path | None) -> list[str]:
    training_root = root / "tuning" / "training-packs"
    if not training_root.exists():
        return []

    errors: list[str] = []
    pack_paths = sorted(training_root.glob("*/*/pack.yaml"))
    seen: set[tuple[str, str]] = set()
    for pack_yaml in pack_paths:
        pack_path = pack_yaml.parent
        try:
            pack = load_training_pack(pack_path)
        except RecipeError as exc:
            errors.append(str(exc))
            continue
        except Exception as exc:  # noqa: BLE001 - malformed content must not crash validation
            errors.append(f"{pack_path}: {exc}")
            continue
        key = (pack.id, pack.version)
        if key in seen:
            errors.append(f"{pack_path}: duplicate training pack {key!r}")
        seen.add(key)
        errors.extend(f"{pack_path}: {error}" for error in verify_training_pack_lock(pack_path))
        errors.extend(
            f"{pack_path}: {error}" for error in validate_training_pack_assets(pack, root)
        )
        try:
            for task_id in pack.task_ids:
                task_pack_ids(root, task_id)
        except (OSError, ValueError) as exc:
            errors.append(f"{pack_path}: {exc}")
            continue
        try:
            eval_keys = eval_prompt_keys_for_tasks(root, pack.task_ids)
        except Exception as exc:  # noqa: BLE001 - keep validating other packs
            errors.append(f"{pack_path}: {exc}")
            continue
        sealed_dirs = [sealed_dir] if sealed_dir and sealed_dir.exists() else None
        for label, uri in (
            ("train", pack.data.train_uri),
            ("validation", pack.data.validation_uri),
        ):
            if not uri or "://" in uri:
                continue
            data_path = Path(uri)
            if not data_path.is_absolute():
                data_path = root / data_path
            if not data_path.exists():
                continue
            try:
                check_contamination(data_path, eval_keys, sealed_dirs=sealed_dirs)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{pack_path} [{label}]: {exc}")

    schema_path = root / "tuning" / "schema" / "training-pack.schema.json"
    if not schema_path.exists():
        errors.append(f"missing schema: {schema_path}")
    elif schema_path.read_text() != training_pack_schema_json():
        errors.append(f"{schema_path}: schema is stale; run --write-schema")
    return errors


def _validate_recipes(root: Path, _sealed_dir: Path | None) -> list[str]:
    return validate_recipes(root)


def _validate_models(root: Path, _sealed_dir: Path | None) -> list[str]:
    return validate_models(root)


def _validate_runs(root: Path, _sealed_dir: Path | None) -> list[str]:
    return validate_runs(root)


def _validate_withdrawals(root: Path, _sealed_dir: Path | None) -> list[str]:
    return validate_withdrawals(root)


_VALIDATORS: dict[str, Callable[[Path, Path | None], list[str]]] = {
    "eval_pack": lambda root, _sealed_dir: _validate_eval_packs(root),
    "training_pack": _validate_training_packs,
    "recipe": _validate_recipes,
    "model": _validate_models,
    "run": _validate_runs,
    "withdrawal": _validate_withdrawals,
}


def validate_repository(
    root: Path,
    *,
    sealed_dir: Path | None = None,
    kinds: set[str] | None = None,
) -> ValidationReport:
    """Validate selected content kinds under ``root`` and collect every error."""
    root = Path(root)
    if kinds is None:
        selected = set(VALIDATOR_KINDS)
    else:
        selected = set(kinds)
        unknown = selected - VALIDATOR_KINDS
        if unknown:
            raise ValueError(
                f"unknown validation kind(s): {', '.join(sorted(unknown))}; "
                f"expected one of {', '.join(_KIND_ORDER)}"
            )

    report = ValidationReport()
    if not root.is_dir():
        report.add_error(f"repository root does not exist or is not a directory: {root}")
        return report

    for kind in _KIND_ORDER:
        if kind not in selected:
            continue
        try:
            report.extend(errors=_VALIDATORS[kind](root, sealed_dir))
        except Exception as exc:  # noqa: BLE001 - report failures instead of raising
            report.add_error(f"{kind}: validation failed: {exc}")
    return report
