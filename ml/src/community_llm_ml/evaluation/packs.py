from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

PACK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,40}$")
PACK_VERSION_RE = re.compile(r"^[0-9]{4}-[0-9]{2}$")
HEX64 = r"^[0-9a-f]{64}$"
PROVENANCE_KINDS = ("authored", "task-derived", "funded")


class PackError(ValueError):
    """Raised when a pack is invalid."""


class EnvironmentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    config: dict[str, Any] = Field(default_factory=dict)


class ProtocolSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system_prompt: str = Field(min_length=10)
    tools: list[str] = Field(min_length=1)
    max_steps: int = Field(ge=1, le=24)
    max_tokens: int = Field(ge=64, le=8192)
    temperature: float = Field(ge=0, le=1)
    seed: int

    @model_validator(mode="after")
    def _stage_one_deterministic(self) -> ProtocolSpec:
        if self.temperature != 0.0:
            raise ValueError("Stage 1 packs require temperature 0.0")
        if len(set(self.tools)) != len(self.tools):
            raise ValueError("protocol.tools must be unique")
        return self


class ScoringSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verifier: Literal["deterministic"]


class PackSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    id: str = Field(pattern=PACK_ID_RE.pattern)
    version: str = Field(pattern=PACK_VERSION_RE.pattern)
    title: str = Field(min_length=3, max_length=80)
    description: str = Field(min_length=10, max_length=600)
    environment: EnvironmentSpec
    protocol: ProtocolSpec
    categories: list[str] = Field(min_length=1)
    scoring: ScoringSpec
    provenance_policy: Literal["task-derived", "authored", "mixed", "funded"]
    split: Literal["dev", "sealed"]

    @model_validator(mode="after")
    def _categories(self) -> PackSpec:
        if len(set(self.categories)) != len(self.categories):
            raise ValueError("categories must be unique")
        return self


class ToolCallExpectation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolCallExpected(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["tool_call"]
    calls: list[ToolCallExpectation] = Field(default_factory=list)


class JsonExpected(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    type: Literal["json"]
    json_schema: dict[str, Any] = Field(alias="schema", default_factory=dict)
    value: dict[str, Any] = Field(default_factory=dict)


class ExactExpected(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["exact"]
    value: str
    normalize: Literal["strict", "loose"] = "strict"


class NoToolExpected(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["no_tool"]


class ConstraintsExpected(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["constraints"]
    value: dict[str, Any] = Field(default_factory=dict)
    text_field: str = "reply"
    required_substrings: list[str] = Field(default_factory=list)
    forbidden_substrings: list[str] = Field(default_factory=list)
    min_chars: int | None = Field(default=None, ge=0)
    max_chars: int | None = Field(default=None, gt=0)


class DialogueExpected(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["dialogue"]
    story_beat: str = Field(min_length=1)
    trust_delta: Literal[-1, 0, 1]
    allowed_emotions: list[str] = Field(min_length=1)
    allowed_temperaments: list[str] = Field(min_length=1)
    allowed_next_actions: list[str] = Field(min_length=1)
    allowed_memory: list[str] = Field(default_factory=list)
    required_memory: list[str] = Field(default_factory=list)
    forbidden_memory: list[str] = Field(default_factory=list)
    required_substrings: list[str] = Field(default_factory=list)
    forbidden_substrings: list[str] = Field(default_factory=list)
    min_chars: int = Field(default=1, ge=1)
    max_chars: int = Field(gt=0)

    @model_validator(mode="after")
    def _consistent_sets(self) -> DialogueExpected:
        for name in (
            "allowed_emotions",
            "allowed_temperaments",
            "allowed_next_actions",
            "allowed_memory",
            "required_memory",
            "forbidden_memory",
        ):
            values = getattr(self, name)
            if len(set(values)) != len(values):
                raise ValueError(f"{name} must not contain duplicates")
        allowed = set(self.allowed_memory)
        required = set(self.required_memory)
        forbidden = set(self.forbidden_memory)
        if not required <= allowed:
            raise ValueError("required_memory must be a subset of allowed_memory")
        if required & forbidden:
            raise ValueError("required_memory must not overlap forbidden_memory")
        return self


class QueryExecExpected(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["query_exec"]
    fixture: str = Field(min_length=1)
    rows: list[list[Any]] = Field(default_factory=list)
    ordered: bool = False
    reference_sql: str | None = None


class OfficeSlideExpected(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    body: list[str] = Field(default_factory=list)
    notes: str = ""


class OfficeArtifactExpected(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["office_artifact"]
    slides: list[OfficeSlideExpected] = Field(min_length=1)


class RankingExpected(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["ranking"]
    candidates: list[str] = Field(min_length=1)
    relevance: dict[str, float] = Field(default_factory=dict)
    k: int = Field(default=3, ge=1)
    min_score: float = Field(default=0.75, ge=0, le=1)
    metric: Literal["ndcg", "recall"] = "ndcg"


Expected = Annotated[
    ToolCallExpected
    | JsonExpected
    | ExactExpected
    | NoToolExpected
    | ConstraintsExpected
    | DialogueExpected
    | QueryExecExpected
    | RankingExpected
    | OfficeArtifactExpected,
    Field(discriminator="type"),
]
EXPECTED_ADAPTER: TypeAdapter[Expected] = TypeAdapter(Expected)


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["authored", "task-derived", "funded"]
    task_id: str | None = None

    @model_validator(mode="after")
    def _task_id(self) -> Provenance:
        if self.kind in {"task-derived", "funded"} and not self.task_id:
            raise ValueError(f"provenance.kind={self.kind} requires task_id")
        return self


class PackCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,63}$")
    category: str = Field(min_length=1)
    prompt: str = Field(min_length=10)
    context: dict[str, Any] = Field(default_factory=dict)
    expected: Expected
    provenance: Provenance
    difficulty: Literal["easy", "medium", "hard"] = "medium"


class VersionLock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    version: str
    cases_sha256: str = Field(pattern=HEX64)
    rubric_sha256: str = Field(pattern=HEX64)
    sealed_cases_sha256: str | None = Field(default=None, pattern=HEX64)
    sealed_count: int | None = Field(default=None, ge=0)


@dataclass(frozen=True)
class LoadedPack:
    path: Path
    spec: PackSpec
    cases: list[PackCase]
    cases_sha256: str
    rubric_sha256: str
    pack_sha256: str

    @property
    def id(self) -> str:
        return self.spec.id

    @property
    def version(self) -> str:
        return self.spec.version

    @property
    def split(self) -> str:
        return self.spec.split


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resolve_contained(path: Path, root: Path) -> Path | None:
    try:
        resolved = path.resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return None
    if not resolved.is_relative_to(Path(root).resolve(strict=False)):
        return None
    return resolved


def _lexically_contained(path: Path, root: Path) -> bool:
    return Path(os.path.abspath(path)).is_relative_to(Path(os.path.abspath(root)))


def _require_regular_file(
    file_path: Path,
    *,
    root: Path | None,
    missing_message: str,
) -> None:
    if root is not None:
        if not _lexically_contained(file_path, root):
            raise PackError(f"{file_path}: path escapes repository root")
        if _resolve_contained(file_path, root) is None:
            raise PackError(f"{file_path}: path escapes repository root via symlink")
    try:
        mode = file_path.lstat().st_mode
    except FileNotFoundError:
        raise PackError(missing_message) from None
    except OSError as exc:
        raise PackError(f"{file_path}: cannot stat file: {exc}") from exc
    if stat.S_ISLNK(mode):
        raise PackError(f"{file_path}: symlinked files are not allowed")
    if not stat.S_ISREG(mode):
        raise PackError(f"{file_path}: expected a regular file")


def load_pack(path: Path, *, root: Path | None = None) -> LoadedPack:
    path = Path(path)
    if path.is_symlink():
        raise PackError(f"{path}: symlinked pack directories are not allowed")
    if root is not None and (
        not _lexically_contained(path, root) or _resolve_contained(path, root) is None
    ):
        raise PackError(f"{path}: path escapes repository root")
    spec_path = path / "pack.yaml"
    cases_path = path / "cases.jsonl"
    rubric_path = path / "rubric.md"
    for required in (spec_path, cases_path, rubric_path):
        _require_regular_file(
            required,
            root=root,
            missing_message=f"{path}: missing {required.name}",
        )

    try:
        spec = PackSpec.model_validate(yaml.safe_load(spec_path.read_text()))
    except ValidationError as exc:
        raise PackError(f"{spec_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise PackError(f"{spec_path}: invalid yaml: {exc}") from exc
    except OSError as exc:
        raise PackError(f"{spec_path}: cannot read file: {exc}") from exc

    cases: list[PackCase] = []
    seen: set[str] = set()
    try:
        cases_text = cases_path.read_text()
    except OSError as exc:
        raise PackError(f"{cases_path}: cannot read file: {exc}") from exc
    for line_number, line in enumerate(cases_text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            case = PackCase.model_validate(raw)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise PackError(f"{cases_path}:{line_number}: {exc}") from exc
        if case.id in seen:
            raise PackError(f"{cases_path}:{line_number}: duplicate case id {case.id}")
        seen.add(case.id)
        if case.category not in spec.categories:
            raise PackError(
                f"{cases_path}:{line_number}: category {case.category!r} is not in pack.yaml"
            )
        if isinstance(case.expected, ToolCallExpected):
            unknown = {call.name for call in case.expected.calls} - set(spec.protocol.tools)
            if unknown:
                raise PackError(
                    f"{cases_path}:{line_number}: expected calls unknown tools {sorted(unknown)}"
                )
        cases.append(case)

    if not cases:
        raise PackError(f"{cases_path}: no cases")
    used = {case.category for case in cases}
    unused = set(spec.categories) - used
    if unused:
        raise PackError(f"{spec_path}: unused categories {sorted(unused)}")

    try:
        cases_sha256 = sha256_file(cases_path)
        rubric_sha256 = sha256_file(rubric_path)
        pack_sha256 = sha256_file(spec_path)
    except OSError as exc:
        raise PackError(f"{path}: cannot hash pack files: {exc}") from exc
    return LoadedPack(
        path=path,
        spec=spec,
        cases=cases,
        cases_sha256=cases_sha256,
        rubric_sha256=rubric_sha256,
        pack_sha256=pack_sha256,
    )


def load_version_lock(path: Path, *, root: Path | None = None) -> VersionLock:
    path = Path(path)
    if path.is_symlink():
        raise PackError(f"{path}: symlinked pack directories are not allowed")
    lock_path = path / "version.lock"
    if not lock_path.exists() and not lock_path.is_symlink():
        raise PackError(f"{path}: missing version.lock")
    _require_regular_file(
        lock_path,
        root=root,
        missing_message=f"{path}: missing version.lock",
    )
    try:
        return VersionLock.model_validate(yaml.safe_load(lock_path.read_text()))
    except (ValidationError, yaml.YAMLError) as exc:
        raise PackError(f"{lock_path}: {exc}") from exc
    except OSError as exc:
        raise PackError(f"{lock_path}: cannot read file: {exc}") from exc


def verify_version_lock(pack: LoadedPack) -> list[str]:
    errors: list[str] = []
    try:
        lock = load_version_lock(pack.path)
    except PackError as exc:
        return [str(exc)]
    if lock.id != pack.spec.id:
        errors.append(f"version.lock id {lock.id!r} != pack id {pack.spec.id!r}")
    if lock.version != pack.spec.version:
        errors.append(f"version.lock version {lock.version!r} != {pack.spec.version!r}")
    if lock.cases_sha256 != pack.cases_sha256:
        errors.append("version.lock cases_sha256 does not match cases.jsonl")
    if lock.rubric_sha256 != pack.rubric_sha256:
        errors.append("version.lock rubric_sha256 does not match rubric.md")
    if (lock.sealed_cases_sha256 is None) != (lock.sealed_count is None):
        errors.append("version.lock must set both sealed_cases_sha256 and sealed_count, or neither")
    return errors


def write_version_lock(
    pack: LoadedPack,
    *,
    sealed_cases_sha256: str | None = None,
    sealed_count: int | None = None,
) -> None:
    lock_path = pack.path / "version.lock"
    existing: VersionLock | None = None
    if lock_path.exists():
        try:
            existing = load_version_lock(pack.path)
        except PackError:
            existing = None
    if sealed_cases_sha256 is None and existing is not None:
        sealed_cases_sha256 = existing.sealed_cases_sha256
        sealed_count = existing.sealed_count
    lock = VersionLock(
        id=pack.spec.id,
        version=pack.spec.version,
        cases_sha256=pack.cases_sha256,
        rubric_sha256=pack.rubric_sha256,
        sealed_cases_sha256=sealed_cases_sha256,
        sealed_count=sealed_count,
    )
    text = yaml.safe_dump(lock.model_dump(exclude_none=True), sort_keys=False)
    lock_path.write_text(text)
