"""Repository-level validation entry point for public content."""

from __future__ import annotations

import os
import stat
from collections.abc import Callable
from pathlib import Path

from community_llm_ml.evaluation.envs import ENVIRONMENTS
from community_llm_ml.evaluation.lint import lint_pack
from community_llm_ml.evaluation.packs import LoadedPack, PackError, load_pack, verify_version_lock
from community_llm_ml.optimization.contamination import (
    check_contamination,
    eval_prompt_keys_for_tasks,
    normalize_prompt_text,
    task_pack_ids,
)
from community_llm_ml.recipes import RecipeError
from community_llm_ml.training_packs import (
    load_training_pack,
    resolve_training_pack_asset,
    validate_training_pack_assets,
    validate_training_pack_schema,
    verify_training_pack_lock,
)

from .models_content import validate_models
from .recipes_content import validate_recipes
from .report import ValidationReport
from .runs import validate_runs
from .sealed import load_sealed_corpus, prompt_overlaps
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


def _contained_path(root_resolved: Path, path: Path) -> Path | None:
    try:
        resolved = path.resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return None
    if not resolved.is_relative_to(root_resolved):
        return None
    return resolved


def _lexically_contained(root_lexical: Path, path: Path) -> bool:
    return Path(os.path.abspath(path)).is_relative_to(root_lexical)


def _symlink_error(root_resolved: Path, path: Path) -> str:
    if _contained_path(root_resolved, path) is None:
        return f"{path}: path escapes repository root via symlink"
    return f"{path}: symlinked files and directories are not allowed"


def _scan_pack_tree_for_symlinks(
    root_resolved: Path,
    pack_dir: Path,
) -> list[str]:
    errors: list[str] = []
    for dirpath, dirnames, filenames in os.walk(pack_dir, followlinks=False):
        base = Path(dirpath)
        for name in sorted(dirnames):
            child = base / name
            if child.is_symlink():
                errors.append(_symlink_error(root_resolved, child))
        dirnames[:] = sorted(name for name in dirnames if not (base / name).is_symlink())
        for name in sorted(filenames):
            child = base / name
            if child.is_symlink():
                errors.append(_symlink_error(root_resolved, child))
    return errors


def _discover_pack_directories(
    root: Path,
    root_resolved: Path,
    root_lexical: Path,
    base: Path,
) -> tuple[list[Path], list[str]]:
    if not base.exists() and not base.is_symlink():
        return [], []
    if not _lexically_contained(root_lexical, base):
        return [], [f"{base}: path escapes repository root"]
    if base.is_symlink():
        if _contained_path(root_resolved, base) is None:
            return [], [f"{base}: path escapes repository root via symlink"]
        return [], [f"{base}: symlinked directories are not allowed"]
    resolved_base = _contained_path(root_resolved, base)
    if resolved_base is None:
        return [], [f"{base}: path escapes repository root"]
    if not resolved_base.is_dir():
        return [], [f"{base}: expected a directory"]

    errors: list[str] = []
    pack_dirs: list[Path] = []
    try:
        id_entries = sorted(os.scandir(base), key=lambda entry: entry.name)
    except OSError as exc:
        return [], [f"{base}: cannot list directory: {exc}"]
    for id_entry in id_entries:
        id_path = Path(id_entry.path)
        if id_entry.is_symlink():
            errors.append(_symlink_error(root_resolved, id_path))
            continue
        if not id_entry.is_dir(follow_symlinks=False):
            continue
        try:
            version_entries = sorted(os.scandir(id_path), key=lambda entry: entry.name)
        except OSError as exc:
            errors.append(f"{id_path}: cannot list directory: {exc}")
            continue
        for version_entry in version_entries:
            version_path = Path(version_entry.path)
            if version_entry.is_symlink():
                errors.append(_symlink_error(root_resolved, version_path))
                continue
            if not version_entry.is_dir(follow_symlinks=False):
                continue
            if os.path.lexists(version_path / "pack.yaml"):
                pack_dirs.append(version_path)
    return sorted(pack_dirs), errors


def _require_pack_files(
    root: Path,
    root_resolved: Path,
    root_lexical: Path,
    pack_dir: Path,
    names: tuple[str, ...],
) -> tuple[list[str], bool]:
    errors: list[str] = []
    ok = True
    for name in names:
        file_path = pack_dir / name
        if not _lexically_contained(root_lexical, file_path):
            errors.append(f"{file_path}: path escapes repository root")
            ok = False
            continue
        if file_path.is_symlink():
            errors.append(_symlink_error(root_resolved, file_path))
            ok = False
            continue
        resolved = _contained_path(root_resolved, file_path)
        if resolved is None:
            errors.append(f"{file_path}: path escapes repository root")
            ok = False
            continue
        try:
            mode = file_path.lstat().st_mode
        except FileNotFoundError:
            continue
        except OSError as exc:
            errors.append(f"{file_path}: cannot stat file: {exc}")
            ok = False
            continue
        if not stat.S_ISREG(mode):
            errors.append(f"{file_path}: expected a regular file")
            ok = False
    return errors, ok


def _validate_pack_directory(
    root_resolved: Path,
    root_lexical: Path,
    pack_dir: Path,
) -> tuple[list[str], bool]:
    if not _lexically_contained(root_lexical, pack_dir):
        return [f"{pack_dir}: path escapes repository root"], False
    if pack_dir.is_symlink():
        return [_symlink_error(root_resolved, pack_dir)], False
    resolved = _contained_path(root_resolved, pack_dir)
    if resolved is None:
        return [f"{pack_dir}: path escapes repository root"], False
    if not resolved.is_dir():
        return [f"{pack_dir}: expected a directory"], False
    errors = _scan_pack_tree_for_symlinks(root_resolved, pack_dir)
    return errors, not errors


def _validate_eval_packs(root: Path, sealed_dir: Path | None = None) -> list[str]:
    root = Path(root)
    root_resolved = root.resolve(strict=False)
    root_lexical = Path(os.path.abspath(root))
    evals = root / "tuning" / "evals"
    pilots = root / "tuning" / "pilots"
    if (
        not evals.exists()
        and not evals.is_symlink()
        and not pilots.exists()
        and not pilots.is_symlink()
    ):
        return []

    errors: list[str] = []
    sealed_corpus, sealed_errors = load_sealed_corpus(sealed_dir)
    errors.extend(sealed_errors)
    loaded: dict[str, list[tuple[Path, LoadedPack]]] = {}
    pack_paths: list[Path] = []
    for base in (evals, pilots):
        discovered, discovery_errors = _discover_pack_directories(
            root, root_resolved, root_lexical, base
        )
        errors.extend(discovery_errors)
        pack_paths.extend(discovered)

    for path in sorted(pack_paths):
        directory_errors, directory_ok = _validate_pack_directory(root_resolved, root_lexical, path)
        errors.extend(directory_errors)
        if not directory_ok:
            continue
        file_errors, files_ok = _require_pack_files(
            root,
            root_resolved,
            root_lexical,
            path,
            ("pack.yaml", "cases.jsonl", "rubric.md", "version.lock"),
        )
        errors.extend(file_errors)
        if not files_ok:
            continue
        try:
            pack = load_pack(path, root=root)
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
        if sealed_corpus is not None:
            for case in pack.cases:
                if case.id in sealed_corpus.case_ids or prompt_overlaps(
                    normalize_prompt_text(case.prompt), sealed_corpus.prompt_keys
                ):
                    errors.append(f"{path}: case {case.id!r} overlaps the private sealed corpus")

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
    root = Path(root)
    root_resolved = root.resolve(strict=False)
    root_lexical = Path(os.path.abspath(root))
    training_root = root / "tuning" / "training-packs"
    if not training_root.exists() and not training_root.is_symlink():
        return []

    errors: list[str] = []
    pack_paths, discovery_errors = _discover_pack_directories(
        root, root_resolved, root_lexical, training_root
    )
    errors.extend(discovery_errors)
    seen: set[tuple[str, str]] = set()
    for pack_path in pack_paths:
        directory_errors, directory_ok = _validate_pack_directory(
            root_resolved, root_lexical, pack_path
        )
        errors.extend(directory_errors)
        if not directory_ok:
            continue
        file_errors, files_ok = _require_pack_files(
            root,
            root_resolved,
            root_lexical,
            pack_path,
            ("pack.yaml", "version.lock"),
        )
        errors.extend(file_errors)
        if not files_ok:
            continue
        try:
            pack = load_training_pack(pack_path, root=root)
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
        errors.extend(
            f"{pack_path}: {error}" for error in verify_training_pack_lock(pack_path, root=root)
        )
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
        sealed_dirs = [sealed_dir] if sealed_dir is not None else None
        for label, uri in (
            ("train", pack.data.train_uri),
            ("validation", pack.data.validation_uri),
        ):
            if not uri or "://" in uri:
                continue
            data_path, resolve_error = resolve_training_pack_asset(uri, root)
            if resolve_error is not None or data_path is None:
                continue
            try:
                check_contamination(data_path, eval_keys, sealed_dirs=sealed_dirs)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{pack_path} [{label}]: {exc}")

    errors.extend(validate_training_pack_schema(root))
    return errors


def _validate_recipes(root: Path, sealed_dir: Path | None) -> list[str]:
    return validate_recipes(root, sealed_dir=sealed_dir)


def _validate_models(root: Path, _sealed_dir: Path | None) -> list[str]:
    return validate_models(root)


def _validate_runs(root: Path, sealed_dir: Path | None) -> list[str]:
    return validate_runs(root, sealed_dir=sealed_dir)


def _validate_withdrawals(root: Path, _sealed_dir: Path | None) -> list[str]:
    return validate_withdrawals(root)


_VALIDATORS: dict[str, Callable[[Path, Path | None], list[str]]] = {
    "eval_pack": _validate_eval_packs,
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
    if sealed_dir is not None:
        _corpus, sealed_errors = load_sealed_corpus(Path(sealed_dir))
        if sealed_errors:
            report.errors.extend(sealed_errors)
            return report

    for kind in _KIND_ORDER:
        if kind not in selected:
            continue
        try:
            report.extend(errors=_VALIDATORS[kind](root, sealed_dir))
        except Exception as exc:  # noqa: BLE001 - report failures instead of raising
            report.add_error(f"{kind}: validation failed: {exc}")
    return report
