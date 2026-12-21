from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from community_llm_ml.recipes import BaseModelSpec, LoraSpec, OutputSpec, RecipeError, sha256_file

HEX64 = r"^[0-9a-f]{64}$"
RECIPE_ID = r"^[a-z0-9][a-z0-9-]{2,63}$"

Method = Literal["sft_lora", "distill", "quantize", "prune", "pipeline"]
Quantization = Literal["none", "awq_int4", "gptq_int4", "gguf_q4_k_m", "gguf_q8_0"]
Pruning = Literal["none", "structured_heads", "structured_layers", "movement"]
Provenance = Literal["synthetic", "authored", "licensed", "mixed"]


class OptimizationDatasetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train_uri: str = Field(min_length=1)
    train_sha256: str = Field(pattern=HEX64)
    validation_uri: str | None = None
    validation_sha256: str | None = Field(default=None, pattern=HEX64)
    license: str = Field(min_length=1)
    provenance: Provenance

    @model_validator(mode="after")
    def _validation_pair(self) -> OptimizationDatasetSpec:
        if (self.validation_uri is None) != (self.validation_sha256 is None):
            raise ValueError("validation_uri and validation_sha256 must be provided together")
        return self


class TaskDatasetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1, max_length=64)
    train_uri: str = Field(min_length=1)
    train_sha256: str = Field(pattern=HEX64)
    validation_uri: str | None = None
    validation_sha256: str | None = Field(default=None, pattern=HEX64)
    license: str = Field(min_length=1)
    provenance: Provenance
    weight: float = Field(default=1.0, gt=0)

    @model_validator(mode="after")
    def _validation_pair(self) -> TaskDatasetSpec:
        if (self.validation_uri is None) != (self.validation_sha256 is None):
            raise ValueError("validation_uri and validation_sha256 must be provided together")
        return self


class OptimizationTrainingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_seq_length: int = Field(gt=0)
    max_steps: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    batch_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    seed: int
    validation_fraction: float = Field(default=0.05, ge=0, lt=1)


class CompressionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quantization: Quantization = "none"
    pruning: Pruning = "none"
    iterative: bool = False
    calibration_uri: str | None = None
    calibration_sha256: str | None = Field(default=None, pattern=HEX64)

    @model_validator(mode="after")
    def _calibration_pair(self) -> CompressionSpec:
        if (self.calibration_uri is None) != (self.calibration_sha256 is None):
            raise ValueError("calibration_uri and calibration_sha256 must be provided together")
        return self


class OptimizationConstraints(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_vram_gb: float | None = Field(default=None, gt=0)
    max_p50_ms: int | None = Field(default=None, gt=0)
    target_task_rate: float | None = Field(default=None, ge=0, le=1)


class OptimizationEvaluationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str | None = None
    sealed_gate: bool = True


class OptimizationRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[2]
    id: str = Field(pattern=RECIPE_ID)
    name: str = Field(min_length=1)
    task_id: str | None = None
    task_ids: list[str] | None = None
    bundle_id: str | None = None
    base_model: BaseModelSpec
    method: Method
    teacher: BaseModelSpec | None = None
    student: BaseModelSpec | None = None
    dataset: OptimizationDatasetSpec | None = None
    mixtures: list[TaskDatasetSpec] | None = None
    training: OptimizationTrainingSpec
    lora: LoraSpec | None = None
    output: OutputSpec
    compression: CompressionSpec = Field(default_factory=CompressionSpec)
    constraints: OptimizationConstraints = Field(default_factory=OptimizationConstraints)
    evaluation: OptimizationEvaluationSpec
    license: str = Field(min_length=1)
    visibility: Literal["public", "private"] = "public"

    @model_validator(mode="after")
    def _method_requirements(self) -> OptimizationRecipe:
        if self.task_ids is None:
            if self.task_id:
                self.task_ids = [self.task_id]
            else:
                raise ValueError("provide task_ids (or legacy task_id)")
        elif self.task_id and self.task_id not in self.task_ids:
            raise ValueError("task_id must be listed in task_ids")
        if len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("task_ids must be unique")
        if self.evaluation.task_id and self.evaluation.task_id not in self.task_ids:
            raise ValueError("evaluation.task_id must be one of task_ids")
        if self.dataset is None and not self.mixtures:
            raise ValueError("provide dataset (single-task) or mixtures (multi-task)")
        if len(self.task_ids) > 1:
            if self.dataset is not None:
                raise ValueError("multi-task recipes must use mixtures instead of dataset")
            if not self.mixtures:
                raise ValueError("multi-task recipes require mixtures with one entry per task")
        if self.mixtures:
            mixture_tasks = [entry.task_id for entry in self.mixtures]
            if len(set(mixture_tasks)) != len(mixture_tasks):
                raise ValueError("mixture task ids must be unique")
            if set(mixture_tasks) != set(self.task_ids):
                raise ValueError("mixtures must cover exactly task_ids")
        if self.method in {"sft_lora", "pipeline"} and self.lora is None:
            raise ValueError(f"method {self.method} requires lora settings")
        if self.method == "distill":
            if self.teacher is None or self.student is None:
                raise ValueError("method distill requires teacher and student model refs")
            if (self.teacher.id, self.teacher.revision) == (
                self.student.id,
                self.student.revision,
            ):
                raise ValueError("distillation requires distinct teacher and student models")
        if self.method == "quantize" and self.compression.quantization == "none":
            raise ValueError("method quantize requires a quantization setting")
        if self.method == "prune" and self.compression.pruning == "none":
            raise ValueError("method prune requires a pruning setting")
        return self


def load_optimization_recipe(path: Path) -> OptimizationRecipe:
    try:
        raw: Any = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise RecipeError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise RecipeError(f"{path}: expected a YAML mapping")
    try:
        return OptimizationRecipe.model_validate(raw)
    except Exception as exc:  # pydantic ValidationError
        raise RecipeError(f"{path}: {exc}") from exc


def recipe_sha256(path: Path) -> str:
    return sha256_file(path)


def optimization_recipe_schema_json() -> str:
    return json.dumps(OptimizationRecipe.model_json_schema(), indent=2, sort_keys=True) + "\n"


def validate_local_optimization_assets(
    recipe: OptimizationRecipe,
    root: Path,
) -> list[str]:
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
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            errors.append(f"{label}: sha256 {actual} does not match {expected}")

    if recipe.dataset is not None:
        check(recipe.dataset.train_uri, recipe.dataset.train_sha256, "dataset.train")
        check(recipe.dataset.validation_uri, recipe.dataset.validation_sha256, "dataset.validation")
    for index, mixture in enumerate(recipe.mixtures or []):
        check(mixture.train_uri, mixture.train_sha256, f"mixtures[{index}].train")
        check(
            mixture.validation_uri,
            mixture.validation_sha256,
            f"mixtures[{index}].validation",
        )
    check(
        recipe.compression.calibration_uri,
        recipe.compression.calibration_sha256,
        "compression.calibration",
    )
    return errors
