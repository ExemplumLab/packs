"""Framework versioning, schema registry, and extension-point contracts.

Minor framework releases are additive: new optional fields, new extension points, and new
provider implementations may appear without breaking existing clients. Breaking changes to any
registered contract require a new major framework version or a new contract version.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel

FRAMEWORK_NAME = "ExemplumLab"
FRAMEWORK_VERSION = "0.2.0"

SCHEMA_VERSIONS: dict[str, str] = {
    "api": "1",
    "index": "2",
    "run": "1",
    "task": "1",
    "eval_pack": "1",
    "training_pack": "1",
    "recipe": "2",
    "verifier": "1",
    "x402": "2",
}


class ExtensionPoint(StrEnum):
    VERIFIERS = "verifiers"
    MODEL_RUNTIMES = "model_runtimes"
    DATA_ADAPTERS = "data_adapters"
    TRAINING_BACKENDS = "training_backends"
    AUTH_PROVIDERS = "auth_providers"
    STORAGE_PROVIDERS = "storage_providers"
    PAYMENT_PROVIDERS = "payment_providers"


class ExtensionPointInfo(BaseModel):
    id: ExtensionPoint
    description: str
    contract_version: str
    status: str = "stable"


EXTENSION_POINTS: list[ExtensionPointInfo] = [
    ExtensionPointInfo(
        id=ExtensionPoint.VERIFIERS,
        description="Deterministic task verifiers: tool-call, JSON, exact-match, and static fixtures.",
        contract_version="1",
    ),
    ExtensionPointInfo(
        id=ExtensionPoint.MODEL_RUNTIMES,
        description="Serving runtimes and pinned model profiles (vLLM, llama.cpp, MLX, and others).",
        contract_version="1",
    ),
    ExtensionPointInfo(
        id=ExtensionPoint.DATA_ADAPTERS,
        description="Training-pack and dataset import/export adapters with provenance and hash locks.",
        contract_version="1",
    ),
    ExtensionPointInfo(
        id=ExtensionPoint.TRAINING_BACKENDS,
        description="Recipe execution backends for LoRA, distillation, quantization, and compression.",
        contract_version="1",
    ),
    ExtensionPointInfo(
        id=ExtensionPoint.AUTH_PROVIDERS,
        description="OAuth2/OIDC sign-in providers such as GitHub and Google.",
        contract_version="1",
    ),
    ExtensionPointInfo(
        id=ExtensionPoint.STORAGE_PROVIDERS,
        description="Artifact storage backends behind the content-hash and manifest contract.",
        contract_version="1",
    ),
    ExtensionPointInfo(
        id=ExtensionPoint.PAYMENT_PROVIDERS,
        description="Optional agent payment adapters such as x402; separate from Community Points.",
        contract_version="1",
    ),
]
