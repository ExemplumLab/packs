from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from community_llm_ml.optimization.recipe import (
    CompressionSpec,
    OptimizationConstraints,
    OptimizationTrainingSpec,
    Provenance,
)
from community_llm_ml.public_urls import (
    has_unsafe_path_segments,
    validate_public_reference,
    validate_public_text,
)
from community_llm_ml.recipes import LoraSpec, RecipeError

HEX64 = r"^[0-9a-f]{64}$"
PACK_ID = r"^[a-z0-9][a-z0-9-]{2,63}$"
PACK_VERSION = r"^[0-9]{4}-[0-9]{2}$"
_SCHEME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
Tier = Literal["community", "official", "private"]


class TrainingPackData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train_uri: str = Field(min_length=1)
    train_sha256: str = Field(pattern=HEX64)
    validation_uri: str | None = None
    validation_sha256: str | None = Field(default=None, pattern=HEX64)

    @model_validator(mode="after")
    def _validation_pair(self) -> TrainingPackData:
        if (self.validation_uri is None) != (self.validation_sha256 is None):
            raise ValueError("validation_uri and validation_sha256 must be provided together")
        return self


class TrainingPackDefaults(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal["sft_lora"] = "sft_lora"
    lora: LoraSpec
    training: OptimizationTrainingSpec
    compression: CompressionSpec = Field(default_factory=CompressionSpec)
    constraints: OptimizationConstraints = Field(default_factory=OptimizationConstraints)


class TrainingPackSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    id: str = Field(pattern=PACK_ID)
    version: str = Field(pattern=PACK_VERSION)
    title: str = Field(min_length=3, max_length=100)
    description: str = Field(min_length=10, max_length=800)
    task_ids: list[str] = Field(min_length=1)
    publisher: str = Field(default="community", min_length=1, max_length=100)
    tier: Tier = "community"
    partner_id: str | None = Field(default=None, max_length=64)
    partner_name: str | None = Field(default=None, max_length=100)
    maintenance_url: str | None = Field(default=None, max_length=500)
    support_contact: str | None = Field(default=None, max_length=200)
    license: str = Field(min_length=1)
    provenance: Provenance
    source_url: str | None = None
    data: TrainingPackData
    defaults: TrainingPackDefaults

    @field_validator("maintenance_url")
    @classmethod
    def _maintenance_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_public_reference(value, "maintenance_url")

    @field_validator("source_url")
    @classmethod
    def _source_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_public_reference(value, "source_url")

    @field_validator("support_contact")
    @classmethod
    def _support_contact(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_public_text(value, "support_contact")

    @model_validator(mode="after")
    def _unique_tasks(self) -> TrainingPackSpec:
        if len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("task_ids must be unique")
        return self


class TrainingPackLock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    id: str
    version: str
    pack_sha256: str = Field(pattern=HEX64)
    train_sha256: str = Field(pattern=HEX64)
    validation_sha256: str | None = Field(default=None, pattern=HEX64)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _lexically_contained(path: Path, root: Path) -> bool:
    return Path(os.path.abspath(path)).is_relative_to(Path(os.path.abspath(root)))


def _resolve_contained(path: Path, root: Path) -> Path | None:
    try:
        resolved = path.resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return None
    if not resolved.is_relative_to(root.resolve(strict=False)):
        return None
    return resolved


def _require_regular_file(
    file_path: Path,
    *,
    root: Path | None,
    missing_message: str,
) -> None:
    if root is not None:
        if not _lexically_contained(file_path, root):
            raise RecipeError(f"{file_path}: path escapes repository root")
        if _resolve_contained(file_path, root) is None:
            raise RecipeError(f"{file_path}: path escapes repository root via symlink")
    try:
        mode = file_path.lstat().st_mode
    except FileNotFoundError:
        raise RecipeError(missing_message) from None
    except OSError as exc:
        raise RecipeError(f"{file_path}: cannot stat file: {exc}") from exc
    if stat.S_ISLNK(mode):
        raise RecipeError(f"{file_path}: symlinked files are not allowed")
    if not stat.S_ISREG(mode):
        raise RecipeError(f"{file_path}: expected a regular file")


def load_training_pack(path: Path, *, root: Path | None = None) -> TrainingPackSpec:
    path = Path(path)
    if path.is_symlink():
        raise RecipeError(f"{path}: symlinked pack directories are not allowed")
    if root is not None and (
        not _lexically_contained(path, root) or _resolve_contained(path, root) is None
    ):
        raise RecipeError(f"{path}: path escapes repository root")
    pack_path = path / "pack.yaml"
    _require_regular_file(
        pack_path,
        root=root,
        missing_message=f"{path}: missing pack.yaml",
    )
    try:
        raw = yaml.safe_load(pack_path.read_text())
    except yaml.YAMLError as exc:
        raise RecipeError(f"{pack_path}: invalid YAML: {exc}") from exc
    except OSError as exc:
        raise RecipeError(f"{pack_path}: cannot read file: {exc}") from exc
    if not isinstance(raw, dict):
        raise RecipeError(f"{pack_path}: expected a YAML mapping")
    try:
        return TrainingPackSpec.model_validate(raw)
    except Exception as exc:  # pydantic ValidationError
        raise RecipeError(f"{pack_path}: {exc}") from exc


def load_training_pack_lock(path: Path, *, root: Path | None = None) -> TrainingPackLock:
    path = Path(path)
    if path.is_symlink():
        raise RecipeError(f"{path}: symlinked pack directories are not allowed")
    lock_path = path / "version.lock"
    if not lock_path.exists() and not lock_path.is_symlink():
        raise RecipeError(f"{path}: missing version.lock")
    _require_regular_file(
        lock_path,
        root=root,
        missing_message=f"{path}: missing version.lock",
    )
    try:
        return TrainingPackLock.model_validate(yaml.safe_load(lock_path.read_text()))
    except Exception as exc:
        raise RecipeError(f"{lock_path}: {exc}") from exc


def write_training_pack_lock(path: Path) -> TrainingPackLock:
    pack = load_training_pack(path)
    lock = TrainingPackLock(
        schema_version=1,
        id=pack.id,
        version=pack.version,
        pack_sha256=sha256_file(path / "pack.yaml"),
        train_sha256=pack.data.train_sha256,
        validation_sha256=pack.data.validation_sha256,
    )
    (path / "version.lock").write_text(yaml.safe_dump(lock.model_dump(), sort_keys=False))
    return lock


def verify_training_pack_lock(pack_path: Path, *, root: Path | None = None) -> list[str]:
    errors: list[str] = []
    try:
        pack = load_training_pack(pack_path, root=root)
        lock = load_training_pack_lock(pack_path, root=root)
    except RecipeError as exc:
        return [str(exc)]
    if lock.id != pack.id or lock.version != pack.version:
        errors.append("version.lock id/version does not match pack.yaml")
    if lock.pack_sha256 != sha256_file(pack_path / "pack.yaml"):
        errors.append("version.lock pack_sha256 does not match pack.yaml")
    if lock.train_sha256 != pack.data.train_sha256:
        errors.append("version.lock train_sha256 does not match pack.yaml")
    if lock.validation_sha256 != pack.data.validation_sha256:
        errors.append("version.lock validation_sha256 does not match pack.yaml")
    return errors


def resolve_training_pack_asset(uri: str, root: Path) -> tuple[Path | None, str | None]:
    """Resolve a local training-pack asset URI safely inside ``root``."""
    if not isinstance(uri, str) or not uri:
        return None, "URI must not be empty"
    if uri != uri.strip() or any(
        ord(char) < 0x20 or ord(char) == 0x7F or char.isspace() for char in uri
    ):
        return None, "URI must not contain whitespace or control characters"
    if "://" in uri:
        return None, "URI must be a relative repository path, not a URI"
    if _SCHEME_PATTERN.match(uri):
        return None, "URI must not use a URI scheme"
    if "\\" in uri:
        return None, "URI must use '/' path separators"
    if (
        uri.startswith(("/", "~"))
        or PurePosixPath(uri).is_absolute()
        or PureWindowsPath(uri).is_absolute()
        or os.path.isabs(uri)
    ):
        return None, "URI must be a relative repository path, not absolute"
    if has_unsafe_path_segments("/" + uri):
        return None, "URI escapes repository root or contains unsafe path segments"

    root = Path(root)
    root_lexical = Path(os.path.abspath(root))
    root_resolved = root.resolve(strict=False)
    candidate_lexical = Path(os.path.abspath(root / uri))
    if not candidate_lexical.is_relative_to(root_lexical):
        return None, "URI escapes repository root"
    try:
        resolved = candidate_lexical.resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return None, "URI cannot be resolved"
    if not resolved.is_relative_to(root_resolved):
        return None, "URI escapes repository root via symlink"
    if candidate_lexical.is_symlink():
        return None, "symlinked asset files are not allowed"
    if not resolved.exists():
        return None, f"missing file {candidate_lexical}"
    if not resolved.is_file():
        return None, f"expected a regular file {candidate_lexical}"
    return resolved, None


def validate_training_pack_assets(pack: TrainingPackSpec, root: Path) -> list[str]:
    errors: list[str] = []

    def check(uri: str | None, expected: str | None, label: str) -> None:
        if not uri or not expected:
            return
        if "://" in uri:
            scheme = uri.split("://", 1)[0].lower()
            if scheme == "file":
                errors.append(f"{label}: file:// URIs are not allowed")
            return
        path, error = resolve_training_pack_asset(uri, root)
        if error is not None or path is None:
            errors.append(f"{label}: {error or 'invalid asset path'}")
            return
        actual = sha256_file(path)
        if actual != expected:
            errors.append(f"{label}: sha256 {actual} does not match {expected}")

    check(pack.data.train_uri, pack.data.train_sha256, "data.train")
    check(pack.data.validation_uri, pack.data.validation_sha256, "data.validation")
    return errors


def training_pack_schema_json() -> str:
    return json.dumps(TrainingPackSpec.model_json_schema(), indent=2, sort_keys=True) + "\n"


def validate_training_pack_schema(root: Path) -> list[str]:
    root = Path(root)
    schema_path = root / "tuning" / "schema" / "training-pack.schema.json"
    if not schema_path.exists() and not schema_path.is_symlink():
        return [f"missing schema: {schema_path}"]
    if not _lexically_contained(schema_path, root):
        return [f"{schema_path}: path escapes repository root"]
    resolved = _resolve_contained(schema_path, root)
    if resolved is None:
        return [f"{schema_path}: path escapes repository root via symlink"]
    if schema_path.is_symlink():
        return [f"{schema_path}: symlinked files are not allowed"]
    if not resolved.is_file():
        return [f"{schema_path}: expected a regular file"]
    try:
        text = resolved.read_text()
    except OSError as exc:
        return [f"{schema_path}: cannot read schema: {exc}"]
    if text != training_pack_schema_json():
        return [f"{schema_path}: schema is stale; run --write-schema"]
    return []
