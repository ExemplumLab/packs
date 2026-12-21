from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str = Field(default="ok")
    service: str


class MetaResponse(BaseModel):
    name: str
    version: str
    environment: str
    framework_version: str | None = None
    schema_versions: dict[str, str] = Field(default_factory=dict)
    extension_points: list[dict[str, str]] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error: str
    message: str
    request_id: str | None = None


class UserPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    login: str
    name: str | None = None
    email: str | None = None
    avatar_url: str | None = None
    is_admin: bool = False


class Scope(StrEnum):
    INFERENCE_WRITE = "inference:write"
    JOBS_READ = "jobs:read"
    JOBS_WRITE = "jobs:write"
    SUBMISSIONS_WRITE = "submissions:write"
    TUNING_WRITE = "tuning:write"


class ApiKeyCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    scopes: list[Scope] = Field(min_length=1)


class ApiKeyPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    prefix: str
    scopes: list[Scope]
    created_at: datetime
    last_used_at: datetime | None = None
    revoked_at: datetime | None = None
    expires_at: datetime | None = None


class ApiKeyCreated(BaseModel):
    api_key: ApiKeyPublic
    token: str


WorkerStatus = Literal["pending", "approved", "revoked"]


class WorkerCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class WorkerPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    status: WorkerStatus
    created_at: datetime
    approved_at: datetime | None = None
    last_heartbeat_at: datetime | None = None


class WorkerCreated(BaseModel):
    worker: WorkerPublic
    token: str


class MeResponse(BaseModel):
    user: UserPublic
    csrf_token: str | None = None
    auth_method: Literal["session", "api_key"] = "session"


class JobKind(StrEnum):
    BENCHMARK = "benchmark"
    EVAL = "eval"
    LORA_FINETUNE = "lora_finetune"
    TUNING = "tuning"


class RecipeRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repository: str = Field(min_length=1)
    commit: str = Field(pattern=r"^[0-9a-f]{7,40}$")
    path: str = Field(min_length=1)
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class JobStatus(StrEnum):
    QUEUED = "queued"
    ASSIGNED = "assigned"
    RUNNING = "running"
    UPLOADED = "uploaded"
    VERIFIED = "verified"
    PAID = "paid"
    FAILED = "failed"
    REJECTED = "rejected"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


class JobCreate(BaseModel):
    kind: JobKind
    spec: dict[str, Any] = Field(default_factory=dict)
    recipe_ref: RecipeRef | None = None


class JobPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID
    kind: JobKind
    status: JobStatus
    spec: dict[str, Any]
    recipe_ref: RecipeRef | None = None
    created_at: datetime
    updated_at: datetime
    cancelled_at: datetime | None = None


class JobAttemptStatus(StrEnum):
    ASSIGNED = "assigned"
    RUNNING = "running"
    UPLOADED = "uploaded"
    FAILED = "failed"
    EXPIRED = "expired"


class JobAttemptPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    job_id: UUID
    attempt_number: int
    worker_id: UUID | None = None
    status: JobAttemptStatus
    started_at: datetime | None = None
    finished_at: datetime | None = None
    lease_expires_at: datetime | None = None
    error: str | None = None
    created_at: datetime


class JobAssignment(BaseModel):
    job: JobPublic
    attempt: JobAttemptPublic
    lease_expires_at: datetime | None = None


class WorkerJobComplete(BaseModel):
    logs: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class WorkerJobFail(BaseModel):
    error: str = Field(min_length=1, max_length=1000)
    logs: str | None = None


class JobArtifactPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    job_id: UUID
    name: str
    uri: str
    sha256: str
    size_bytes: int
    content_type: str | None = None
    created_at: datetime


class JobResultPublic(BaseModel):
    logs: str | None = None
    metrics: dict[str, Any] | None = None
    error: str | None = None


class LedgerTransactionType(StrEnum):
    GRANT = "grant"
    SPEND = "spend"
    HOLD = "hold"
    SETTLE = "settle"
    RELEASE = "release"
    REFUND = "refund"
    ADJUSTMENT = "adjustment"


class LedgerEntryPublic(BaseModel):
    account: str
    direction: Literal["debit", "credit"]
    amount: int


class LedgerTransactionPublic(BaseModel):
    id: UUID
    type: LedgerTransactionType
    description: str | None = None
    created_at: datetime
    entries: list[LedgerEntryPublic]


class PointsBalance(BaseModel):
    available: int
    held: int


class AdminGrantCreate(BaseModel):
    user_id: UUID
    amount: int = Field(gt=0)
    reason: str = Field(min_length=1, max_length=500)
    idempotency_key: str = Field(min_length=1, max_length=100)


class AdminGrantResponse(BaseModel):
    transaction_id: UUID
    available: int


class LedgerReconciliation(BaseModel):
    ok: bool
    transactions: int
    unbalanced_transactions: int
    negative_accounts: int
    total_debits: int
    total_credits: int


class ReleaseMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primary_metric: float
    baseline_metric: float
    general_regression: float = Field(ge=0)
    safety_pass: bool
    sample_size: int = Field(gt=0)
    latency_p95_ms: float | None = None
    cost_per_million_tokens: float | None = None


class ModelVersionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    base_model: str = Field(min_length=1)
    base_revision: str = Field(pattern=r"^[0-9a-f]{7,40}$")
    recipe_ref: RecipeRef
    adapter_uri: str = Field(min_length=1)
    adapter_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    metrics: ReleaseMetrics
    model_card: str = Field(min_length=1)


class ModelVersionPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    version: str
    base_model: str
    base_revision: str
    recipe_ref: RecipeRef
    status: Literal["candidate", "released", "rejected"]
    adapter_uri: str
    adapter_sha256: str
    metrics: ReleaseMetrics
    model_card: str
    created_by_user_id: UUID
    created_at: datetime
    released_at: datetime | None = None
    rejected_at: datetime | None = None


class ModelVersionReject(BaseModel):
    reason: str = Field(min_length=1, max_length=500)


# --- Model Index -----------------------------------------------------------


class ModelKind(StrEnum):
    LOCAL = "local"
    HOSTED = "hosted"


class VerificationState(StrEnum):
    SELF_REPORTED = "self_reported"
    VERIFIED = "verified"
    DISPUTED = "disputed"
    PARTIAL = "partial"


class RunItem(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: str
    category: str
    passed: bool = Field(alias="pass")
    latency_ms: int = Field(ge=0)
    steps: int = Field(ge=0)
    error: str | None = None
    failure_mode: str | None = None
    detail: str | None = None


class RunCategorySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: int = Field(ge=0)
    total: int = Field(ge=0)


class RunSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: int = Field(ge=0)
    total: int = Field(ge=0)
    p50_ms: int = Field(ge=0)
    by_category: dict[str, RunCategorySummary] = Field(default_factory=dict)
    failure_modes: dict[str, int] = Field(default_factory=dict)


class RunPackRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,40}$")
    version: str = Field(pattern=r"^[0-9]{4}-[0-9]{2}$")
    cases_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split: Literal["dev", "sealed"] = "dev"


class RunHarnessRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    environment: str = Field(min_length=1)
    protocol_fingerprint: str | None = None


class RunModelRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slug: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]{1,40}$")
    revision: str = Field(min_length=1)
    quantization: str = Field(min_length=1)
    profile_id: str = Field(default="bf16-vllm", min_length=1, max_length=80)
    endpoint_kind: str = Field(default="vllm")
    served_model: str | None = None


class RunFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    created_at: datetime
    partial: bool = False
    pack: RunPackRef
    harness: RunHarnessRef
    model: RunModelRef
    items: list[RunItem] = Field(min_length=1)
    summary: RunSummary

    def validate_summary(self) -> list[str]:
        errors: list[str] = []
        if self.summary.total != len(self.items):
            errors.append("summary.total does not match items")
        actual_passed = sum(1 for item in self.items if item.passed)
        if self.summary.passed != actual_passed:
            errors.append("summary.passed does not match items")
        item_ids = [item.id for item in self.items]
        if len(set(item_ids)) != len(item_ids):
            errors.append("summary contains duplicate item ids")
        categories = {item.category for item in self.items}
        if set(self.summary.by_category) != categories:
            errors.append("summary.by_category does not match item categories")
        for category, summary in self.summary.by_category.items():
            category_items = [item for item in self.items if item.category == category]
            if summary.total != len(category_items):
                errors.append(f"summary.by_category[{category}].total does not match items")
            if summary.passed != sum(1 for item in category_items if item.passed):
                errors.append(f"summary.by_category[{category}].passed does not match items")
        return errors


class IndexModelCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slug: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]{1,40}$")
    name: str = Field(min_length=1, max_length=100)
    base_model: str | None = None
    params_b: float | None = Field(default=None, gt=0)
    quantization: str = Field(min_length=1, max_length=30)
    kind: ModelKind = ModelKind.LOCAL
    license: str = Field(min_length=1, max_length=100)
    source_url: str | None = None
    download_url: str | None = None
    model_version_id: UUID | None = None
    notes: str | None = None
    variant_of_model_id: UUID | None = None
    variant_method: str | None = Field(default=None, max_length=30)
    variant_status: str | None = Field(default=None, max_length=20)


class IndexModelPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    slug: str
    name: str
    base_model: str | None
    params_b: float | None
    quantization: str
    kind: ModelKind
    license: str
    source_url: str | None
    download_url: str | None
    model_version_id: UUID | None
    notes: str | None
    variant_of_model_id: UUID | None = None
    variant_of_model_slug: str | None = None
    variant_method: str | None = None
    variant_status: str | None = None
    created_at: datetime
    updated_at: datetime


class VerificationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample: int | Literal["all"]
    matched: int = Field(ge=0)
    mismatched: int = Field(ge=0)
    tolerance: int = Field(ge=0)
    result: Literal["verified", "disputed"]
    by_user_id: UUID | None = None
    at: datetime
    notes: str | None = None


class VerificationInfo(BaseModel):
    state: VerificationState
    checks: int = Field(ge=0)
    last_check_at: datetime | None = None


class PackRunPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    model_id: UUID
    pack_id: str
    pack_version: str
    split: str
    state: VerificationState
    passed: int
    total: int
    p50_ms: int | None
    run_sha256: str
    submitted_at: datetime
    created_at: datetime


class IndexPackInfo(BaseModel):
    id: str
    version: str
    title: str
    cases: int
    categories: list[str]


class IndexResult(BaseModel):
    pack: str
    pack_version: str
    profile_id: str = "bf16-vllm"
    passed: int
    total: int
    p50_ms: int | None
    verification: VerificationInfo
    run_id: UUID


class IndexModelRow(IndexModelPublic):
    results: list[IndexResult] = Field(default_factory=list)


class IndexTaskInfo(BaseModel):
    id: str
    title: str
    family: str
    description: str
    packs: list[str] = Field(default_factory=list)


class IndexBundleInfo(BaseModel):
    id: str
    title: str
    description: str
    tasks: list[str] = Field(default_factory=list)


class IndexProfileInfo(BaseModel):
    profile_id: str
    model_slug: str
    quantization: str
    runtime: str
    runtime_version: str
    context_len: int
    tool_parser: str
    vram_gb: float | None = None
    vram_recommended_gb: float | None = None
    vram_source: str = "estimated"
    notes: str | None = None
    variant_of_model_slug: str | None = None


class IndexTasksPayload(BaseModel):
    generated_at: datetime
    tasks: list[IndexTaskInfo] = Field(default_factory=list)
    bundles: list[IndexBundleInfo] = Field(default_factory=list)
    profiles: list[IndexProfileInfo] = Field(default_factory=list)


class IndexTrainingPackVersion(BaseModel):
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


class IndexTrainingPackInfo(BaseModel):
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
    versions: list[IndexTrainingPackVersion] = Field(default_factory=list)


class IndexTrainingPacksPayload(BaseModel):
    generated_at: datetime
    training_packs: list[IndexTrainingPackInfo] = Field(default_factory=list)


class IndexTrainingPackDetail(BaseModel):
    pack: IndexTrainingPackInfo
    version: IndexTrainingPackVersion


class IndexRecipeModelRef(BaseModel):
    id: str
    revision: str


class IndexRecipeInfo(BaseModel):
    id: str
    name: str
    method: str
    task_ids: list[str] = Field(default_factory=list)
    bundle_id: str | None = None
    base_model: IndexRecipeModelRef
    teacher: IndexRecipeModelRef | None = None
    student: IndexRecipeModelRef | None = None
    license: str
    visibility: str = "public"
    schema_version: int = 2
    recipe_sha256: str
    path: str | None = None


class IndexRecipeDetail(IndexRecipeInfo):
    recipe: dict[str, Any] = Field(default_factory=dict)
    yaml: str = ""
    manifest: dict[str, Any] = Field(default_factory=dict)


class IndexRecipesPayload(BaseModel):
    generated_at: datetime
    recipes: list[IndexRecipeInfo] = Field(default_factory=list)


class IndexRecommendationPack(BaseModel):
    pack: str
    pack_version: str
    passed: int
    total: int
    p50_ms: int | None
    verification: VerificationInfo
    run_id: UUID


class IndexRecommendation(BaseModel):
    rank: int
    model_slug: str
    model_name: str
    profile_id: str
    quantization: str
    runtime: str
    runtime_version: str
    context_len: int
    vram_gb: float | None
    vram_recommended_gb: float | None
    vram_source: str
    passed: int
    total: int
    rate: float
    p50_ms: int | None
    packs: list[IndexRecommendationPack] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


class IndexRecommendPayload(BaseModel):
    task: IndexTaskInfo | None = None
    bundle: IndexBundleInfo | None = None
    tasks: list[IndexTaskInfo] = Field(default_factory=list)
    max_vram_gb: float | None = None
    runtime: str | None = None
    quantization: str | None = None
    results: list[IndexRecommendation] = Field(default_factory=list)


class IndexPayload(BaseModel):
    schema_version: Literal[2] = 2
    generated_at: datetime
    tasks: list[IndexTaskInfo] = Field(default_factory=list)
    bundles: list[IndexBundleInfo] = Field(default_factory=list)
    profiles: list[IndexProfileInfo] = Field(default_factory=list)
    training_packs: list[IndexTrainingPackInfo] = Field(default_factory=list)
    recipes: list[IndexRecipeDetail] = Field(default_factory=list)
    packs: list[IndexPackInfo] = Field(default_factory=list)
    models: list[IndexModelRow] = Field(default_factory=list)
    variants: list[IndexModelRow] = Field(default_factory=list)
    references: list[IndexModelRow] = Field(default_factory=list)
    snapshot: bool = False


class OptimizationRunCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str | None = Field(default=None, min_length=1, max_length=64)
    task_ids: list[str] | None = None
    bundle_id: str | None = Field(default=None, max_length=64)
    base_model_slug: str = Field(min_length=1, max_length=64)
    teacher_model_slug: str | None = Field(default=None, max_length=64)
    student_model_slug: str | None = Field(default=None, max_length=64)
    method: Literal["sft_lora", "distill", "quantize", "prune", "pipeline"]
    recipe_ref: dict[str, Any]
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    config: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    parent_run_id: UUID | None = None


class OptimizationRunUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["queued", "running", "evaluating", "candidate", "released", "rejected"]
    metrics: dict[str, Any] | None = None
    variant_model_slug: str | None = Field(default=None, max_length=64)


class RecipePreviewTrainingPackRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64)
    version: str | None = Field(default=None, pattern=r"^[0-9]{4}-[0-9]{2}$")
    weight: float = Field(default=1.0, gt=0)


class RecipePreviewConstraints(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_vram_gb: float | None = Field(default=None, gt=0)
    max_p50_ms: int | None = Field(default=None, gt=0)
    target_task_rate: float | None = Field(default=None, ge=0, le=1)


class RecipePreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_ids: list[str] | None = None
    bundle_id: str | None = Field(default=None, max_length=64)
    training_packs: list[RecipePreviewTrainingPackRef] | None = None
    method: Literal["sft_lora", "distill", "quantize", "prune", "pipeline"] = "sft_lora"
    base_model_slug: str | None = Field(default=None, max_length=64)
    teacher_model_slug: str | None = Field(default=None, max_length=64)
    student_model_slug: str | None = Field(default=None, max_length=64)
    constraints: RecipePreviewConstraints | None = None
    quantization: str | None = None
    pruning: str | None = None
    iterative: bool | None = None
    recipe_id: str | None = None
    name: str | None = None
    visibility: Literal["public", "private"] = "public"


class RecipeModelEvidence(BaseModel):
    pack: str
    pack_version: str
    passed: int
    total: int
    p50_ms: int | None = None


class RecipeModelRecommendation(BaseModel):
    rank: int
    model_slug: str
    model_name: str
    profile_id: str
    quantization: str = ""
    runtime: str = ""
    runtime_version: str = ""
    params_b: float | None = None
    license: str | None = None
    vram_gb: float | None = None
    vram_recommended_gb: float | None = None
    vram_source: str = "estimated"
    passed: int
    total: int
    rate: float
    p50_ms: int | None = None
    rationale: str
    evidence: list[RecipeModelEvidence] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


class RecipeModelSelection(BaseModel):
    model_slug: str
    model_name: str
    profile_id: str | None = None
    quantization: str | None = None
    runtime: str | None = None
    runtime_version: str | None = None
    vram_gb: float | None = None
    vram_recommended_gb: float | None = None
    vram_source: str | None = None
    passed: int | None = None
    total: int | None = None
    rate: float | None = None
    p50_ms: int | None = None
    overridden: bool = False
    caveats: list[str] = Field(default_factory=list)


class RecipePreviewValidation(BaseModel):
    valid: bool
    errors: list[str] = Field(default_factory=list)


class LabRecipePreviewResponse(BaseModel):
    recipe: dict[str, Any]
    yaml: str
    plan: dict[str, Any]
    recipe_sha256: str = ""
    manifest: dict[str, Any] = Field(default_factory=dict)
    recommendations: list[RecipeModelRecommendation] = Field(default_factory=list)
    selected_model: RecipeModelSelection
    teacher_model: RecipeModelSelection | None = None
    student_model: RecipeModelSelection | None = None
    warnings: list[str] = Field(default_factory=list)
    validation: RecipePreviewValidation
    commands: list[str] = Field(default_factory=list)


class SubmissionKind(StrEnum):
    EVAL_PACK = "eval_pack"
    TRAINING_PACK = "training_pack"
    MODEL = "model"
    RUN = "run"


class SubmissionStatus(StrEnum):
    DRAFT = "draft"
    SUBMITTED = "submitted"
    NEEDS_CHANGES = "needs_changes"
    IN_REVIEW = "in_review"
    APPROVED = "approved"
    REJECTED = "rejected"
    PUBLISHED = "published"


class SubmissionValidationReport(BaseModel):
    ok: bool = False
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    job: dict[str, Any] | None = None


class SubmissionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: SubmissionKind
    title: str = Field(min_length=1, max_length=200)
    summary: str | None = Field(default=None, max_length=2000)
    payload: dict[str, Any] = Field(default_factory=dict)


class SubmissionUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, min_length=1, max_length=200)
    summary: str | None = Field(default=None, max_length=2000)
    payload: dict[str, Any] | None = None


class SubmissionReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "needs_changes", "reject"]
    notes: str = Field(default="", max_length=4000)
    verification_state: Literal["self_reported", "verified"] | None = None


class SubmissionPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    kind: SubmissionKind
    status: SubmissionStatus
    title: str
    summary: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    validation: SubmissionValidationReport = Field(default_factory=SubmissionValidationReport)
    result: dict[str, Any] = Field(default_factory=dict)
    review_notes: str | None = None
    submitted_by_user_id: UUID
    reviewed_by_user_id: UUID | None = None
    created_at: datetime
    updated_at: datetime
    submitted_at: datetime | None = None
    reviewed_at: datetime | None = None


class OptimizationRunPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    task_id: str
    task_ids: list[str]
    bundle_id: str | None
    base_model_slug: str
    teacher_model_slug: str | None
    student_model_slug: str | None
    method: str
    status: str
    variant_model_slug: str | None = None
    recipe_ref: dict[str, Any]
    manifest_sha256: str
    config: dict[str, Any]
    metrics: dict[str, Any]
    parent_run_id: UUID | None
    created_at: datetime
    updated_at: datetime
