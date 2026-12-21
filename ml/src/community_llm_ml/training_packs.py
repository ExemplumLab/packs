from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from community_llm_ml.optimization.recipe import (
    CompressionSpec,
    OptimizationConstraints,
    OptimizationTrainingSpec,
    Provenance,
)
from community_llm_ml.recipes import LoraSpec, RecipeError

HEX64 = r"^[0-9a-f]{64}$"
PACK_ID = r"^[a-z0-9][a-z0-9-]{2,63}$"
PACK_VERSION = r"^[0-9]{4}-[0-9]{2}$"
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


def load_training_pack(path: Path) -> TrainingPackSpec:
    pack_path = path / "pack.yaml"
    try:
        raw = yaml.safe_load(pack_path.read_text())
    except yaml.YAMLError as exc:
        raise RecipeError(f"{pack_path}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise RecipeError(f"{pack_path}: expected a YAML mapping")
    try:
        return TrainingPackSpec.model_validate(raw)
    except Exception as exc:  # pydantic ValidationError
        raise RecipeError(f"{pack_path}: {exc}") from exc


def load_training_pack_lock(path: Path) -> TrainingPackLock:
    lock_path = path / "version.lock"
    if not lock_path.exists():
        raise RecipeError(f"{path}: missing version.lock")
    try:
        return TrainingPackLock.model_validate(yaml.safe_load(lock_path.read_text()))
    except Exception as exc:  # noqa: BLE001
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


def verify_training_pack_lock(pack_path: Path) -> list[str]:
    errors: list[str] = []
    try:
        pack = load_training_pack(pack_path)
        lock = load_training_pack_lock(pack_path)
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


def validate_training_pack_assets(pack: TrainingPackSpec, root: Path) -> list[str]:
    errors: list[str] = []

    def check(uri: str | None, expected: str | None, label: str) -> None:
        if not uri or not expected or "://" in uri:
            return
        path = Path(uri)
        if not path.is_absolute():
            path = root / path
        if not path.exists():
            errors.append(f"{label}: missing file {path}")
            return
        actual = sha256_file(path)
        if actual != expected:
            errors.append(f"{label}: sha256 {actual} does not match {expected}")

    check(pack.data.train_uri, pack.data.train_sha256, "data.train")
    check(pack.data.validation_uri, pack.data.validation_sha256, "data.validation")
    return errors


def training_pack_schema_json() -> str:
    return json.dumps(TrainingPackSpec.model_json_schema(), indent=2, sort_keys=True) + "\n"
