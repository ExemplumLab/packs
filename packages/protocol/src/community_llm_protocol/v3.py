"""Resource-oriented Model Index v3 registry read models.

The v3 contract replaces the monolithic ``/v1/index`` payload with paginated, faceted resource
endpoints. These models are intentionally small summaries: full payloads (cases, run items, recipe
YAML/manifests) live in content-addressed artifacts and are fetched on demand.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .models import JobPublic, OptimizationRunPublic

ArtifactVisibility = Literal["public", "private", "sealed"]


class FacetValue(BaseModel):
    value: str
    label: str | None = None
    count: int


class Facet(BaseModel):
    key: str
    values: list[FacetValue] = Field(default_factory=list)


class ArtifactRef(BaseModel):
    sha256: str
    size_bytes: int
    media_type: str
    visibility: ArtifactVisibility = "public"


class TaskSummary(BaseModel):
    id: str
    title: str
    family: str
    description: str
    tags: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    pack_count: int = 0
    training_pack_count: int = 0
    model_count: int = 0
    top_model_slug: str | None = None
    top_model_name: str | None = None
    top_profile_id: str | None = None
    top_passed: int | None = None
    top_total: int | None = None
    top_rate: float | None = None
    top_p50_ms: int | None = None


class TaskPackRef(BaseModel):
    id: str
    version: str
    title: str
    cases: int
    categories: list[str] = Field(default_factory=list)
    provenance_policy: str | None = None
    split: str = "dev"


class TaskModelScore(BaseModel):
    task_id: str
    model_slug: str
    model_name: str
    profile_id: str
    runtime: str = ""
    runtime_version: str = ""
    quantization: str = ""
    context_len: int = 0
    vram_gb: float | None = None
    vram_recommended_gb: float | None = None
    vram_source: str = "estimated"
    params_b: float | None = None
    license: str | None = None
    passed: int
    total: int
    rate: float
    p50_ms: int | None = None
    pack_count: int = 0


class TaskDetail(BaseModel):
    task: TaskSummary
    packs: list[TaskPackRef] = Field(default_factory=list)
    training_packs: list[TrainingPackSummary] = Field(default_factory=list)
    top_models: list[TaskModelScore] = Field(default_factory=list)


class TaskListResponse(BaseModel):
    items: list[TaskSummary] = Field(default_factory=list)
    next_cursor: str | None = None
    total: int = 0
    facets: list[Facet] = Field(default_factory=list)


class TaskModelsResponse(BaseModel):
    task: TaskSummary
    items: list[TaskModelScore] = Field(default_factory=list)
    next_cursor: str | None = None
    total: int = 0
    facets: list[Facet] = Field(default_factory=list)


class ProfileInfo(BaseModel):
    profile_id: str
    quantization: str
    runtime: str
    runtime_version: str
    context_len: int
    tool_parser: str
    config: dict[str, Any] = Field(default_factory=dict)
    config_sha256: str
    vram_gb: float | None = None
    vram_recommended_gb: float | None = None
    vram_source: str = "estimated"
    is_default: bool = False
    notes: str | None = None


class ModelSummary(BaseModel):
    slug: str
    name: str
    kind: str = "local"
    family: str | None = None
    provider: str | None = None
    base_model: str | None = None
    params_b: float | None = None
    license: str
    modalities: list[str] = Field(default_factory=lambda: ["text"])
    tags: list[str] = Field(default_factory=list)
    source_url: str | None = None
    download_url: str | None = None
    variant_of_slug: str | None = None
    variant_method: str | None = None
    variant_status: str | None = None
    profile_count: int = 0
    run_count: int = 0
    default_profile: ProfileInfo | None = None


class ModelRunResult(BaseModel):
    pack: str
    pack_version: str
    profile_id: str
    passed: int
    total: int
    rate: float
    p50_ms: int | None = None
    state: str = "verified"
    run_id: UUID


class ModelRunSummary(BaseModel):
    id: UUID
    model_slug: str
    pack_id: str
    pack_version: str
    profile_id: str
    split: str
    status: str
    state: str
    passed: int
    total: int
    p50_ms: int | None = None
    cases_sha256: str
    protocol_fingerprint: str | None = None
    harness_version: str
    run_sha256: str
    created_at: datetime
    finished_at: datetime | None = None


class ModelDetail(BaseModel):
    model: ModelSummary
    profiles: list[ProfileInfo] = Field(default_factory=list)
    variants: list[ModelSummary] = Field(default_factory=list)
    best: list[ModelRunResult] = Field(default_factory=list)
    recent_runs: list[ModelRunSummary] = Field(default_factory=list)


class ModelListResponse(BaseModel):
    items: list[ModelSummary] = Field(default_factory=list)
    next_cursor: str | None = None
    total: int = 0
    facets: list[Facet] = Field(default_factory=list)


class ModelResultsResponse(BaseModel):
    model: ModelSummary
    items: list[ModelRunResult] = Field(default_factory=list)
    next_cursor: str | None = None
    total: int = 0
    facets: list[Facet] = Field(default_factory=list)


class ModelRunsResponse(BaseModel):
    model: ModelSummary
    items: list[ModelRunSummary] = Field(default_factory=list)
    next_cursor: str | None = None
    total: int = 0


class PackSummary(BaseModel):
    id: str
    version: str
    title: str
    description: str
    cases: int
    categories: list[str] = Field(default_factory=list)
    provenance_policy: str | None = None
    split: str = "dev"
    environment: str | None = None
    protocol_fingerprint: str | None = None
    cases_sha256: str
    sealed: bool = False
    sealed_count: int | None = None
    task_ids: list[str] = Field(default_factory=list)
    version_count: int = 1
    artifact: ArtifactRef | None = None


class PackDetail(BaseModel):
    pack: PackSummary
    protocol: dict[str, Any] = Field(default_factory=dict)
    environment: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    rubric_artifact: ArtifactRef | None = None
    model_count: int = 0


class PackModelRow(BaseModel):
    model_slug: str
    model_name: str
    params_b: float | None = None
    license: str | None = None
    profile_id: str
    runtime: str = ""
    runtime_version: str = ""
    quantization: str = ""
    context_len: int = 0
    vram_gb: float | None = None
    vram_recommended_gb: float | None = None
    vram_source: str = "estimated"
    passed: int
    total: int
    rate: float
    p50_ms: int | None = None
    state: str = "verified"
    run_id: UUID


class PackListResponse(BaseModel):
    items: list[PackSummary] = Field(default_factory=list)
    next_cursor: str | None = None
    total: int = 0
    facets: list[Facet] = Field(default_factory=list)


class PackModelsResponse(BaseModel):
    pack: PackSummary
    items: list[PackModelRow] = Field(default_factory=list)
    next_cursor: str | None = None
    total: int = 0
    facets: list[Facet] = Field(default_factory=list)


class PackCaseSummary(BaseModel):
    case_id: str
    category: str
    difficulty: str = "medium"
    provenance_kind: str
    task_id: str | None = None
    prompt_preview: str
    expected_type: str | None = None


class PackCaseDetail(BaseModel):
    case_id: str
    category: str
    difficulty: str = "medium"
    provenance: dict[str, Any] = Field(default_factory=dict)
    prompt: str
    context: dict[str, Any] = Field(default_factory=dict)
    expected: dict[str, Any] = Field(default_factory=dict)


class PackCasesResponse(BaseModel):
    pack: PackSummary
    items: list[PackCaseSummary] = Field(default_factory=list)
    next_cursor: str | None = None
    total: int = 0
    facets: list[Facet] = Field(default_factory=list)


class SuiteSummary(BaseModel):
    id: str
    version: str
    title: str
    description: str
    status: str = "published"
    published_at: datetime | None = None
    pack_count: int = 0
    task_count: int = 0


class SuiteListResponse(BaseModel):
    items: list[SuiteSummary] = Field(default_factory=list)


class LeaderboardEntry(BaseModel):
    rank: int
    model_slug: str
    model_name: str
    family: str | None = None
    params_b: float | None = None
    license: str | None = None
    profile_id: str
    runtime: str = ""
    runtime_version: str = ""
    quantization: str = ""
    context_len: int = 0
    vram_gb: float | None = None
    vram_recommended_gb: float | None = None
    vram_source: str = "estimated"
    passed: int
    total: int
    rate: float
    p50_ms: int | None = None
    pack_count: int = 0
    packs_total: int = 0
    coverage: float = 0.0
    state: str = "verified"


class LeaderboardResponse(BaseModel):
    suite: SuiteSummary
    items: list[LeaderboardEntry] = Field(default_factory=list)
    next_cursor: str | None = None
    total: int = 0
    facets: list[Facet] = Field(default_factory=list)


class RecipeModelRef(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    revision: str


class RecipeSummary(BaseModel):
    id: str
    name: str
    method: str
    task_ids: list[str] = Field(default_factory=list)
    bundle_id: str | None = None
    base_model: RecipeModelRef
    teacher: RecipeModelRef | None = None
    student: RecipeModelRef | None = None
    license: str
    visibility: str = "public"
    schema_version: int = 2
    recipe_sha256: str
    manifest_sha256: str | None = None
    path: str | None = None
    status: str = "published"


class RecipeDetail(RecipeSummary):
    recipe: dict[str, Any] = Field(default_factory=dict)
    manifest: dict[str, Any] = Field(default_factory=dict)
    yaml: str = ""
    manifest_artifact: ArtifactRef | None = None
    yaml_artifact: ArtifactRef | None = None


class RecipeListResponse(BaseModel):
    items: list[RecipeSummary] = Field(default_factory=list)
    next_cursor: str | None = None
    total: int = 0
    facets: list[Facet] = Field(default_factory=list)


class TrainingPackSummary(BaseModel):
    id: str
    title: str
    description: str
    publisher: str
    tier: str
    partner_id: str | None = None
    partner_name: str | None = None
    maintenance_url: str | None = None
    support_contact: str | None = None
    license: str
    provenance: str
    source_url: str | None = None
    latest_version: str
    task_ids: list[str] = Field(default_factory=list)
    version_count: int = 1


class TrainingPackVersionPublic(BaseModel):
    version: str
    task_ids: list[str] = Field(default_factory=list)
    license: str
    provenance: str
    pack_sha256: str
    train_uri: str
    train_sha256: str
    train_count: int | None = None
    validation_uri: str | None = None
    validation_sha256: str | None = None
    validation_count: int | None = None
    defaults: dict[str, Any] = Field(default_factory=dict)
    train_artifact: ArtifactRef | None = None
    validation_artifact: ArtifactRef | None = None


class TrainingPackListResponse(BaseModel):
    items: list[TrainingPackSummary] = Field(default_factory=list)
    next_cursor: str | None = None
    total: int = 0
    facets: list[Facet] = Field(default_factory=list)


class TrainingPackDetail(BaseModel):
    pack: TrainingPackSummary
    version: TrainingPackVersionPublic


class StudySummary(BaseModel):
    id: UUID
    name: str
    description: str | None = None
    method: str
    task_ids: list[str] = Field(default_factory=list)
    base_model_slug: str | None = None
    status: str = "draft"
    objective: dict[str, Any] = Field(default_factory=dict)
    search_space: dict[str, Any] = Field(default_factory=dict)
    best_trial_id: UUID | None = None
    best_metrics: dict[str, Any] = Field(default_factory=dict)
    trial_count: int = 0
    owner_login: str | None = None
    created_at: datetime
    updated_at: datetime


class StudyListResponse(BaseModel):
    items: list[StudySummary] = Field(default_factory=list)
    next_cursor: str | None = None
    total: int = 0
    facets: list[Facet] = Field(default_factory=list)


class TrialSummary(BaseModel):
    id: UUID
    study_id: UUID | None = None
    base_model_slug: str | None = None
    method: str
    task_ids: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    resolved_params: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    status: str = "queued"
    recipe_sha256: str | None = None
    manifest_sha256: str | None = None
    parent_trial_id: UUID | None = None
    created_at: datetime
    updated_at: datetime


class StudyDetail(BaseModel):
    study: StudySummary
    best_trial: TrialSummary | None = None


class TrialListResponse(BaseModel):
    study: StudySummary | None = None
    items: list[TrialSummary] = Field(default_factory=list)
    next_cursor: str | None = None
    total: int = 0
    facets: list[Facet] = Field(default_factory=list)


class TrialCompareResponse(BaseModel):
    trials: list[TrialSummary] = Field(default_factory=list)
    differing_params: dict[str, list[Any]] = Field(default_factory=dict)
    differing_metrics: dict[str, list[Any]] = Field(default_factory=dict)


class SearchHit(BaseModel):
    type: Literal["task", "model", "pack", "recipe", "training_pack", "study"]
    id: str
    title: str
    subtitle: str | None = None
    path: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchGroup(BaseModel):
    type: str
    total: int
    items: list[SearchHit] = Field(default_factory=list)


class SearchResponse(BaseModel):
    query: str
    groups: list[SearchGroup] = Field(default_factory=list)


class StudyCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    method: Literal["sft_lora", "distill", "quantize", "prune", "pipeline"] = "sft_lora"
    task_ids: list[str] = Field(min_length=1)
    base_model_slug: str | None = Field(default=None, max_length=100)
    objective: dict[str, Any] = Field(default_factory=dict)
    search_space: dict[str, Any] = Field(default_factory=dict)

    @field_validator("task_ids")
    @classmethod
    def _unique_tasks(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("task_ids must be unique")
        if any(not item.strip() for item in value):
            raise ValueError("task_ids must not contain empty values")
        return value


class StudyUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    status: Literal["draft", "running", "completed", "failed", "cancelled"] | None = None
    objective: dict[str, Any] | None = None
    search_space: dict[str, Any] | None = None


class TrialCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_model_slug: str | None = Field(default=None, max_length=100)
    task_ids: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    status: Literal["queued", "running", "completed", "failed", "cancelled"] = "queued"
    recipe_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    manifest_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    parent_trial_id: UUID | None = None


class TrialUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    params: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None
    status: Literal["queued", "running", "completed", "failed", "cancelled"] | None = None
    recipe_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    manifest_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class TrialLaunchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recipe_ref: dict[str, Any] | None = None
    recipe_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    manifest_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    config: dict[str, Any] = Field(default_factory=dict)


class TrialLaunchResponse(BaseModel):
    trial: TrialSummary
    run: OptimizationRunPublic
    job: JobPublic | None = None


class ContributionArtifactPublic(BaseModel):
    sha256: str
    size_bytes: int
    media_type: str
    visibility: ArtifactVisibility
    filename: str | None = None
    kind: str | None = None
    deduplicated: bool = False


# Resolve forward references used by TaskDetail/TrainingPack models.
TaskDetail.model_rebuild()
