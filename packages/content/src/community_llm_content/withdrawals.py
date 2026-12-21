"""Validation for public content withdrawal records."""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

import yaml
from community_llm_ml.public_urls import validate_public_text
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

WITHDRAWAL_SLUG_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}\Z")
MAX_WITHDRAWAL_BYTES = 64 * 1024
MAX_WITHDRAWAL_NOTES_LENGTH = 2000
_TARGET_PREFIXES: tuple[str, ...] = (
    "tuning/evals/",
    "tuning/pilots/",
    "tuning/training-packs/",
    "tuning/recipes/",
    "models/",
    "tuning/runs/",
)
_SCHEME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _validate_target_format(value: str) -> str:
    if value != value.strip():
        raise ValueError("target must not contain leading or trailing whitespace")
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in value):
        raise ValueError("target must not contain control characters")
    if "\\" in value:
        raise ValueError("target must use '/' path separators")
    if (
        value.startswith(("/", "~"))
        or PurePosixPath(value).is_absolute()
        or PureWindowsPath(value).is_absolute()
        or os.path.isabs(value)
    ):
        raise ValueError("target must be a repository-relative path, not absolute")
    if "://" in value or _SCHEME_PATTERN.match(value):
        raise ValueError("target must be a repository-relative path without a URI scheme")
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("target must not contain empty, '.', or '..' path segments")
    if not any(
        value.startswith(prefix) and len(value) > len(prefix) for prefix in _TARGET_PREFIXES
    ):
        raise ValueError(
            "target must be a repository-relative path under public content directories "
            f"({', '.join(prefix.rstrip('/') for prefix in _TARGET_PREFIXES)})"
        )
    return value


class WithdrawalRecord(BaseModel):
    """A maintainer-authored withdrawal record for public content."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    target: str = Field(min_length=1, max_length=500)
    reason: Literal["privacy", "license", "safety", "correction"]
    requested_at: datetime
    notes: str | None = Field(default=None, max_length=MAX_WITHDRAWAL_NOTES_LENGTH)

    @field_validator("target")
    @classmethod
    def _target(cls, value: str) -> str:
        return _validate_target_format(value)

    @field_validator("notes")
    @classmethod
    def _notes(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_public_text(value, "notes", max_length=MAX_WITHDRAWAL_NOTES_LENGTH)


def _contained_path(root_resolved: Path, path: Path) -> Path | None:
    try:
        resolved = path.resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return None
    if not resolved.is_relative_to(root_resolved):
        return None
    return resolved


def _validate_target_exists(
    root: Path,
    root_resolved: Path,
    root_lexical: Path,
    withdrawal_path: Path,
    target: str,
) -> list[str]:
    candidate_lexical = Path(os.path.abspath(root / target))
    if not candidate_lexical.is_relative_to(root_lexical):
        return [f"{withdrawal_path}: target {target!r} escapes repository root"]
    try:
        resolved = candidate_lexical.resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return [f"{withdrawal_path}: target {target!r} cannot be resolved"]
    if not resolved.is_relative_to(root_resolved):
        return [f"{withdrawal_path}: target {target!r} escapes repository root via symlink"]
    if not resolved.exists():
        return [f"{withdrawal_path}: target {target!r} does not exist"]
    if not (resolved.is_file() or resolved.is_dir()):
        return [f"{withdrawal_path}: target {target!r} must be a file or directory"]
    return []


def _read_mapping(path: Path, resolved: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not resolved.is_file():
        return None, "expected a YAML file"
    try:
        size = resolved.stat().st_size
    except OSError as exc:
        return None, f"cannot stat file: {exc}"
    if size > MAX_WITHDRAWAL_BYTES:
        return None, f"file size {size} exceeds maximum {MAX_WITHDRAWAL_BYTES} bytes"
    try:
        raw_bytes = resolved.read_bytes()
    except OSError as exc:
        return None, f"cannot read file: {exc}"
    if len(raw_bytes) > MAX_WITHDRAWAL_BYTES:
        return None, f"file size {len(raw_bytes)} exceeds maximum {MAX_WITHDRAWAL_BYTES} bytes"
    try:
        raw = yaml.safe_load(raw_bytes.decode("utf-8"))
    except UnicodeDecodeError as exc:
        return None, f"cannot read file: {exc}"
    except yaml.YAMLError as exc:
        return None, f"invalid YAML: {exc}"
    except (OSError, ValueError) as exc:
        return None, f"cannot read file: {exc}"
    if not isinstance(raw, dict):
        return None, "expected a YAML mapping"
    return raw, None


def validate_withdrawals(root: Path) -> list[str]:
    """Validate ``tuning/withdrawals/<slug>.yaml`` records under ``root``."""
    root = Path(root)
    root_resolved = root.resolve(strict=False)
    root_lexical = Path(os.path.abspath(root))
    errors: list[str] = []

    withdrawals_root = root / "tuning" / "withdrawals"
    if not withdrawals_root.exists() and not withdrawals_root.is_symlink():
        return []
    resolved_withdrawals = _contained_path(root_resolved, withdrawals_root)
    if resolved_withdrawals is None:
        return [f"{withdrawals_root}: path escapes repository root"]
    if not resolved_withdrawals.is_dir():
        return [f"{withdrawals_root}: expected a directory"]

    try:
        entries = sorted(withdrawals_root.iterdir())
    except OSError as exc:
        return [f"{withdrawals_root}: cannot list directory: {exc}"]

    withdrawal_files: list[Path] = []
    for entry in entries:
        if entry.is_symlink():
            if _contained_path(root_resolved, entry) is None:
                errors.append(f"{entry}: path escapes repository root")
            else:
                errors.append(f"{entry}: symlinked files are not allowed under tuning/withdrawals")
            continue
        if entry.name == ".gitkeep" and entry.is_file():
            continue
        try:
            candidate_lexical = Path(os.path.abspath(entry))
            relative = candidate_lexical.relative_to(root_lexical).as_posix()
        except ValueError:
            errors.append(f"{entry}: path escapes repository root")
            continue
        if (
            entry.is_dir()
            or not entry.is_file()
            or relative != f"tuning/withdrawals/{entry.name}"
            or entry.suffix != ".yaml"
            or WITHDRAWAL_SLUG_PATTERN.fullmatch(entry.stem) is None
        ):
            errors.append(
                f"{entry}: withdrawal file path must match tuning/withdrawals/<slug>.yaml"
            )
            continue
        withdrawal_files.append(entry)

    seen_targets: dict[str, Path] = {}
    for path in withdrawal_files:
        resolved = _contained_path(root_resolved, path)
        if resolved is None:
            errors.append(f"{path}: path escapes repository root")
            continue
        raw, read_error = _read_mapping(path, resolved)
        if read_error is not None:
            errors.append(f"{path}: {read_error}")
            continue
        assert raw is not None
        try:
            record = WithdrawalRecord.model_validate(raw)
        except ValidationError as exc:
            errors.append(f"{path}: {exc}")
            continue

        errors.extend(
            _validate_target_exists(root, root_resolved, root_lexical, path, record.target)
        )
        first = seen_targets.get(record.target)
        if first is not None:
            errors.append(
                f"{path}: duplicate withdrawal target {record.target!r} (already withdrawn by {first})"
            )
        else:
            seen_targets[record.target] = path
    return errors
