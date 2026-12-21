"""Validation for public model metadata and serving profiles."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

MODEL_SLUG = r"^[a-z0-9][a-z0-9.-]{1,40}$"
PROFILE_ID = r"^[a-z0-9][a-z0-9._-]{0,79}$"
ALLOWED_GITHUB_PREFIX = "https://github.com/ExemplumLab/"
_GITHUB_URL_RE = re.compile(r"(?:https?://)?(?:www\.)?github\.com/\S*", re.IGNORECASE)


def _validate_public_url(value: str, label: str) -> str:
    if value != value.strip():
        raise ValueError(f"{label} must not contain leading or trailing whitespace")
    parsed = urlsplit(value)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"{label} must be an http(s) URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{label} must not include credentials")
    host = parsed.hostname.lower()
    if (host == "github.com" or host == "www.github.com" or host.endswith(".github.com")) and (
        not value.startswith(ALLOWED_GITHUB_PREFIX) or ".." in parsed.path.split("/")
    ):
        raise ValueError(
            f"{label} github.com URLs must be project URLs under {ALLOWED_GITHUB_PREFIX}"
        )
    return value


class ModelMetadata(BaseModel):
    """Metadata for a public local model or hosted model reference."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    slug: str = Field(pattern=MODEL_SLUG)
    name: str = Field(min_length=1, max_length=100)
    base_model: str | None = Field(default=None, min_length=1, max_length=200)
    params_b: float | None = Field(default=None, gt=0)
    quantization: str = Field(min_length=1, max_length=30)
    kind: Literal["local", "hosted"]
    license: str = Field(min_length=1, max_length=100)
    source_url: str = Field(min_length=1, max_length=500)
    download_url: str | None = Field(default=None, min_length=1, max_length=500)
    notes: str | None = None
    variant_of_model_slug: str | None = Field(default=None, pattern=MODEL_SLUG)
    variant_method: str | None = Field(default=None, min_length=1, max_length=30)
    variant_status: str | None = Field(default=None, min_length=1, max_length=20)

    @field_validator("source_url")
    @classmethod
    def _source_url(cls, value: str) -> str:
        return _validate_public_url(value, "source_url")

    @field_validator("download_url")
    @classmethod
    def _download_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_public_url(value, "download_url")

    @field_validator("notes")
    @classmethod
    def _notes_urls(cls, value: str | None) -> str | None:
        if value is None:
            return None
        for match in _GITHUB_URL_RE.finditer(value):
            if not match.group(0).startswith(ALLOWED_GITHUB_PREFIX):
                raise ValueError(
                    f"notes github.com URLs must be project URLs under {ALLOWED_GITHUB_PREFIX}"
                )
        return value

    @model_validator(mode="after")
    def _variant_consistency(self) -> ModelMetadata:
        if self.variant_of_model_slug is None:
            if self.variant_method is not None or self.variant_status is not None:
                raise ValueError("variant_method and variant_status require variant_of_model_slug")
        else:
            if self.variant_of_model_slug == self.slug:
                raise ValueError("variant_of_model_slug must not reference the model itself")
            if self.kind == "hosted":
                raise ValueError("hosted models cannot be variants")
        return self


class ServingProfile(BaseModel):
    """Runtime and quantization profile for serving a public model."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    model_slug: str = Field(pattern=MODEL_SLUG)
    profile_id: str = Field(pattern=PROFILE_ID)
    runtime: str = Field(min_length=1, max_length=50)
    runtime_version: str = Field(min_length=1, max_length=50)
    quantization: str = Field(min_length=1, max_length=30)
    context_len: int = Field(gt=0)
    tool_parser: str = Field(min_length=1, max_length=50)
    config: dict[str, Any] = Field(default_factory=dict)
    vram_gb: float | None = Field(default=None, gt=0)
    vram_recommended_gb: float | None = Field(default=None, gt=0)
    vram_source: Literal["estimated", "measured"]
    is_default: bool = False
    notes: str | None = None

    @field_validator("notes")
    @classmethod
    def _notes_urls(cls, value: str | None) -> str | None:
        if value is None:
            return None
        for match in _GITHUB_URL_RE.finditer(value):
            if not match.group(0).startswith(ALLOWED_GITHUB_PREFIX):
                raise ValueError(
                    f"notes github.com URLs must be project URLs under {ALLOWED_GITHUB_PREFIX}"
                )
        return value


def model_metadata_schema_json() -> str:
    """Return the deterministic JSON schema for ``ModelMetadata``."""
    return json.dumps(ModelMetadata.model_json_schema(), indent=2, sort_keys=True) + "\n"


def write_model_metadata_schema(path: Path) -> None:
    """Write the deterministic ``ModelMetadata`` JSON schema to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model_metadata_schema_json())


def _contained_path(root_resolved: Path, path: Path) -> Path | None:
    try:
        resolved = path.resolve(strict=False)
    except (OSError, RuntimeError):
        return None
    if not resolved.is_relative_to(root_resolved):
        return None
    return resolved


def _read_mapping(path: Path, resolved: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not resolved.is_file():
        return None, "expected a YAML file"
    try:
        raw = yaml.safe_load(resolved.read_text())
    except yaml.YAMLError as exc:
        return None, f"invalid YAML: {exc}"
    except OSError as exc:
        return None, f"cannot read file: {exc}"
    if not isinstance(raw, dict):
        return None, "expected a YAML mapping"
    return raw, None


def _validate_schema_if_present(root: Path, root_resolved: Path, errors: list[str]) -> None:
    schema_path = root / "tuning" / "schema" / "model.schema.json"
    if not schema_path.exists() and not schema_path.is_symlink():
        return
    resolved_schema = _contained_path(root_resolved, schema_path)
    if resolved_schema is None:
        errors.append(f"{schema_path}: path escapes repository root")
        return
    try:
        text = resolved_schema.read_text()
    except OSError as exc:
        errors.append(f"{schema_path}: cannot read schema: {exc}")
        return
    if text != model_metadata_schema_json():
        errors.append(f"{schema_path}: schema is stale; run --write-schema")


def validate_models(root: Path) -> list[str]:
    """Validate ``models/*.yaml`` and ``models/profiles/*.yaml`` under ``root``."""
    root = Path(root)
    root_resolved = root.resolve(strict=False)
    errors: list[str] = []

    models_root = root / "models"
    models_by_slug: dict[str, tuple[Path, ModelMetadata]] = {}
    if models_root.exists() or models_root.is_symlink():
        resolved_models = _contained_path(root_resolved, models_root)
        if resolved_models is None:
            errors.append(f"{models_root}: path escapes repository root")
        elif not resolved_models.is_dir():
            errors.append(f"{models_root}: expected a directory")
        else:
            for path in sorted(models_root.glob("*.yaml")):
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
                    model = ModelMetadata.model_validate(raw)
                except ValidationError as exc:
                    errors.append(f"{path}: {exc}")
                    continue
                if model.slug != path.stem:
                    errors.append(
                        f"{path}: model slug {model.slug!r} does not match filename "
                        f"stem {path.stem!r}"
                    )
                if model.slug in models_by_slug:
                    errors.append(f"{path}: duplicate model slug {model.slug!r}")
                else:
                    models_by_slug[model.slug] = (path, model)

            for path, model in models_by_slug.values():
                if model.variant_of_model_slug is None:
                    continue
                base_entry = models_by_slug.get(model.variant_of_model_slug)
                if base_entry is None:
                    errors.append(
                        f"{path}: unknown base model {model.variant_of_model_slug!r} "
                        "for variant_of_model_slug"
                    )
                    continue
                _base_path, base = base_entry
                if base.variant_of_model_slug is not None:
                    errors.append(
                        f"{path}: variant base model {base.slug!r} must not itself be a variant"
                    )
                if base.kind != "local":
                    errors.append(f"{path}: variant base model {base.slug!r} must be local")
                if (
                    model.base_model is not None
                    and base.base_model is not None
                    and model.base_model != base.base_model
                ):
                    errors.append(
                        f"{path}: base_model {model.base_model!r} is inconsistent with "
                        f"variant base model {base.base_model!r}"
                    )

            profiles_root = models_root / "profiles"
            if profiles_root.exists() or profiles_root.is_symlink():
                resolved_profiles = _contained_path(root_resolved, profiles_root)
                if resolved_profiles is None:
                    errors.append(f"{profiles_root}: path escapes repository root")
                elif not resolved_profiles.is_dir():
                    errors.append(f"{profiles_root}: expected a directory")
                else:
                    default_profiles: dict[str, Path] = {}
                    for path in sorted(profiles_root.glob("*.yaml")):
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
                            profile = ServingProfile.model_validate(raw)
                        except ValidationError as exc:
                            errors.append(f"{path}: {exc}")
                            continue
                        if profile.profile_id != path.stem:
                            errors.append(
                                f"{path}: profile_id {profile.profile_id!r} does not match "
                                f"file stem {path.stem!r}"
                            )
                        if profile.model_slug not in models_by_slug:
                            errors.append(f"{path}: unknown model {profile.model_slug!r}")
                        if profile.is_default:
                            existing = default_profiles.get(profile.model_slug)
                            if existing is not None:
                                errors.append(
                                    f"{path}: multiple default profiles for model "
                                    f"{profile.model_slug!r} (already {existing})"
                                )
                            else:
                                default_profiles[profile.model_slug] = path

    _validate_schema_if_present(root, root_resolved, errors)
    return errors
