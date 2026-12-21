from __future__ import annotations

import json
from pathlib import Path

import pytest
from community_llm_content.models_content import (
    ModelMetadata,
    ServingProfile,
    model_metadata_schema_json,
    validate_models,
)
from community_llm_content.validators import validate_repository

REPO_ROOT = Path(__file__).resolve().parents[3]


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _valid_model_yaml(
    *,
    slug: str = "demo-1b",
    base_model: str = "org/demo-1b",
    source_url: str = "https://huggingface.co/org/demo-1b",
    extra: str = "",
) -> str:
    return f"""schema_version: 1
slug: {slug}
name: Demo 1B
base_model: {base_model}
params_b: 1.0
quantization: bf16
kind: local
license: apache-2.0
source_url: {source_url}
download_url: https://huggingface.co/org/demo-1b
{extra}"""


def _valid_profile_yaml(
    *,
    model_slug: str = "demo-1b",
    profile_id: str = "bf16-vllm",
    is_default: bool = True,
    extra: str = "",
) -> str:
    return f"""schema_version: 1
model_slug: {model_slug}
profile_id: {profile_id}
runtime: vllm
runtime_version: "0.10.2"
quantization: bf16
context_len: 4096
tool_parser: hermes
config: {{}}
vram_gb: 8.0
vram_recommended_gb: 10.0
vram_source: measured
is_default: {"true" if is_default else "false"}
{extra}"""


def test_valid_model_and_profile_pass(tmp_path: Path) -> None:
    _write(
        tmp_path / "models" / "demo-1b.yaml",
        """schema_version: 1
slug: demo-1b
name: Demo 1B
base_model: org/demo-1b
params_b: 1.0
quantization: bf16
kind: local
license: apache-2.0
source_url: https://huggingface.co/org/demo-1b
download_url: https://huggingface.co/org/demo-1b
""",
    )
    _write(
        tmp_path / "models" / "profiles" / "bf16-vllm.yaml",
        """schema_version: 1
model_slug: demo-1b
profile_id: bf16-vllm
runtime: vllm
runtime_version: "0.10.2"
quantization: bf16
context_len: 4096
tool_parser: hermes
config: {}
vram_gb: 8.0
vram_recommended_gb: 10.0
vram_source: measured
is_default: true
""",
    )
    assert validate_models(tmp_path) == []


def test_model_rejects_extra_field_and_personal_github_url(tmp_path: Path) -> None:
    _write(
        tmp_path / "models" / "demo-1b.yaml",
        """schema_version: 1
slug: demo-1b
name: Demo 1B
quantization: bf16
kind: local
license: apache-2.0
source_url: https://github.com/alice/demo-1b
verified: true
""",
    )
    errors = validate_models(tmp_path)
    assert any("extra" in e.lower() or "extra_forbidden" in e for e in errors)
    assert any("github.com/ExemplumLab" in e for e in errors)


def test_profile_requires_existing_model_and_one_default(tmp_path: Path) -> None:
    profile = """schema_version: 1
model_slug: missing
profile_id: p1
runtime: vllm
runtime_version: "1"
quantization: bf16
context_len: 4096
tool_parser: hermes
vram_source: estimated
is_default: true
"""
    _write(tmp_path / "models" / "profiles" / "p1.yaml", profile)
    errors = validate_models(tmp_path)
    assert any("unknown model" in e for e in errors)


def test_urls_require_http_scheme_and_allow_project_github_urls(tmp_path: Path) -> None:
    _write(
        tmp_path / "models" / "demo-1b.yaml",
        _valid_model_yaml(source_url="https://github.com/ExemplumLab/packs"),
    )
    assert validate_models(tmp_path) == []

    _write(
        tmp_path / "models" / "demo-1b.yaml",
        _valid_model_yaml(source_url="ftp://example.com/demo-1b"),
    )
    assert any("http" in error.lower() for error in validate_models(tmp_path))

    _write(
        tmp_path / "models" / "demo-1b.yaml",
        _valid_model_yaml(source_url="http://github.com/ExemplumLab/packs"),
    )
    assert any("github.com/ExemplumLab" in error for error in validate_models(tmp_path))


def test_model_slug_must_match_filename(tmp_path: Path) -> None:
    _write(tmp_path / "models" / "other.yaml", _valid_model_yaml(slug="demo-1b"))
    errors = validate_models(tmp_path)
    assert any("slug" in error.lower() and "filename" in error.lower() for error in errors)


def test_profile_id_must_match_filename(tmp_path: Path) -> None:
    _write(tmp_path / "models" / "demo-1b.yaml", _valid_model_yaml())
    _write(
        tmp_path / "models" / "profiles" / "actual.yaml",
        _valid_profile_yaml(profile_id="different"),
    )
    errors = validate_models(tmp_path)
    assert any("profile_id" in error and "stem" in error for error in errors)


def test_shared_profile_id_uses_model_prefixed_filename(tmp_path: Path) -> None:
    _write(tmp_path / "models" / "demo-1b.yaml", _valid_model_yaml())
    _write(tmp_path / "models" / "other-1b.yaml", _valid_model_yaml(slug="other-1b"))
    _write(
        tmp_path / "models" / "profiles" / "demo-1b--bf16-vllm.yaml",
        _valid_profile_yaml(model_slug="demo-1b", profile_id="bf16-vllm"),
    )
    _write(
        tmp_path / "models" / "profiles" / "other-1b--bf16-vllm.yaml",
        _valid_profile_yaml(model_slug="other-1b", profile_id="bf16-vllm"),
    )
    assert validate_models(tmp_path) == []


def test_duplicate_default_profiles_for_model_are_rejected(tmp_path: Path) -> None:
    _write(tmp_path / "models" / "demo-1b.yaml", _valid_model_yaml())
    _write(
        tmp_path / "models" / "profiles" / "bf16-vllm.yaml",
        _valid_profile_yaml(profile_id="bf16-vllm"),
    )
    _write(
        tmp_path / "models" / "profiles" / "bf16-vllm-b.yaml",
        _valid_profile_yaml(profile_id="bf16-vllm-b"),
    )
    errors = validate_models(tmp_path)
    assert any("default" in error.lower() for error in errors)


def test_variant_relationships_are_validated(tmp_path: Path) -> None:
    variant_fields = """variant_of_model_slug: missing-base
variant_method: sft_lora
variant_status: candidate
"""
    _write(
        tmp_path / "models" / "demo-variant.yaml",
        _valid_model_yaml(slug="demo-variant", extra=variant_fields),
    )
    assert any("unknown base model" in error for error in validate_models(tmp_path))

    variant_fields = """variant_method: sft_lora
variant_status: candidate
"""
    _write(
        tmp_path / "models" / "demo-variant.yaml",
        _valid_model_yaml(slug="demo-variant", extra=variant_fields),
    )
    errors = validate_models(tmp_path)
    assert any("variant_of_model_slug" in error for error in errors)

    _write(tmp_path / "models" / "demo-1b.yaml", _valid_model_yaml())
    _write(
        tmp_path / "models" / "demo-variant.yaml",
        _valid_model_yaml(
            slug="demo-variant",
            extra="""variant_of_model_slug: demo-1b
variant_method: sft_lora
variant_status: candidate
""",
        ),
    )
    assert validate_models(tmp_path) == []

    _write(
        tmp_path / "models" / "demo-variant-2.yaml",
        _valid_model_yaml(
            slug="demo-variant-2",
            extra="""variant_of_model_slug: demo-variant
variant_method: sft_lora
variant_status: candidate
""",
        ),
    )
    errors = validate_models(tmp_path)
    assert any("base" in error.lower() and "variant" in error.lower() for error in errors)


@pytest.mark.parametrize("status", ["released", "verified", "arbitrary"])
def test_variant_status_only_allows_candidate(tmp_path: Path, status: str) -> None:
    _write(tmp_path / "models" / "demo-1b.yaml", _valid_model_yaml())
    _write(
        tmp_path / "models" / "demo-variant.yaml",
        _valid_model_yaml(
            slug="demo-variant",
            extra=f"""variant_of_model_slug: demo-1b
variant_method: sft_lora
variant_status: {status}
""",
        ),
    )
    errors = validate_models(tmp_path)
    assert any("variant_status" in error for error in errors)
    assert any("candidate" in error for error in errors)


def test_variant_rejects_hosted_kind_and_base_model_mismatch(tmp_path: Path) -> None:
    _write(tmp_path / "models" / "demo-1b.yaml", _valid_model_yaml())
    hosted = _valid_model_yaml(
        slug="demo-variant",
        extra="""variant_of_model_slug: demo-1b
variant_method: sft_lora
""",
    ).replace("kind: local", "kind: hosted")
    _write(tmp_path / "models" / "demo-variant.yaml", hosted)
    errors = validate_models(tmp_path)
    assert any("hosted" in error.lower() for error in errors)

    mismatch = _valid_model_yaml(
        slug="demo-variant",
        base_model="org/other-model",
        extra="""variant_of_model_slug: demo-1b
variant_method: sft_lora
""",
    )
    _write(tmp_path / "models" / "demo-variant.yaml", mismatch)
    errors = validate_models(tmp_path)
    assert any("base_model" in error and "variant" in error.lower() for error in errors)


def test_models_reject_extra_fields_on_profile(tmp_path: Path) -> None:
    _write(tmp_path / "models" / "demo-1b.yaml", _valid_model_yaml())
    _write(
        tmp_path / "models" / "profiles" / "bf16-vllm.yaml",
        _valid_profile_yaml(extra="verified: true\n"),
    )
    errors = validate_models(tmp_path)
    assert any("extra" in error.lower() or "extra_forbidden" in error for error in errors)


def test_schema_json_is_deterministic_and_strict() -> None:
    text = model_metadata_schema_json()
    assert text == model_metadata_schema_json()
    assert text.endswith("\n")
    schema = json.loads(text)
    assert schema["additionalProperties"] is False
    assert "slug" in schema["properties"]
    assert "variant_of_model_slug" in schema["properties"]
    assert "source_url" in schema["required"]
    committed = REPO_ROOT / "tuning" / "schema" / "model.schema.json"
    assert committed.read_text() == text


def test_models_are_validated_through_validate_repository(tmp_path: Path) -> None:
    _write(
        tmp_path / "models" / "demo-1b.yaml",
        _valid_model_yaml(source_url="https://github.com/alice/demo-1b"),
    )
    report = validate_repository(tmp_path)
    assert any("github.com/ExemplumLab" in error for error in report.errors)

    eval_only = validate_repository(tmp_path, kinds={"eval_pack"})
    assert eval_only.ok is True


def test_stale_committed_schema_is_rejected_when_present(tmp_path: Path) -> None:
    _write(tmp_path / "models" / "demo-1b.yaml", _valid_model_yaml())
    _write(tmp_path / "tuning" / "schema" / "model.schema.json", "{}\n")
    errors = validate_models(tmp_path)
    assert any("stale" in error.lower() for error in errors)


def test_symlink_escape_is_rejected_without_reading(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    outside_file = outside / "escaped.yaml"
    outside_file.write_text(_valid_model_yaml())
    models = tmp_path / "models"
    models.mkdir()
    (models / "escaped.yaml").symlink_to(outside_file)

    errors = validate_models(tmp_path)
    assert any("escape" in error.lower() or "outside" in error.lower() for error in errors)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://github.com./alice/demo-1b", "github.com/ExemplumLab"),
        ("https://GITHUB.COM/alice/demo-1b", "github.com/ExemplumLab"),
        ("https://www.github.com/alice/demo-1b", "github.com/ExemplumLab"),
        ("https://api.github.com/users/alice", "github.com/ExemplumLab"),
        ("https://alice.github.io/demo-1b", "github.com/ExemplumLab"),
        ("https://raw.githubusercontent.com/alice/demo/main/model.gguf", "github.com/ExemplumLab"),
        ("https://github.com/ExemplumLab/%2e%2e/alice/demo-1b", "traversal"),
        ("https://github.com/ExemplumLab/packs%2f..%2f..%2falice", "traversal"),
        ("https://user:pass@huggingface.co/org/demo-1b", "credentials"),
        ("https://user@github.com/ExemplumLab/packs", "credentials"),
        ("http://huggingface.co/org/demo-1b", "https"),
    ],
)
def test_model_url_policy_rejects_bypasses(tmp_path: Path, url: str, expected: str) -> None:
    _write(tmp_path / "models" / "demo-1b.yaml", _valid_model_yaml(source_url=url))
    errors = validate_models(tmp_path)
    assert any(expected in error or expected in error.lower() for error in errors), errors


@pytest.mark.parametrize(
    "notes",
    [
        "See https://github.com./alice/demo-1b",
        "See https://www.GITHUB.com/alice/demo-1b",
        "See https://alice.github.io/demo-1b",
        "See https://github.com/ExemplumLab/%2e%2e/alice/demo-1b",
        "See https://user:pass@github.com/ExemplumLab/packs",
        "See http://example.com/demo-1b",
        "Contact alice@example.com",
        "See github.com/ExemplumLab/packs without scheme",
    ],
)
def test_model_and_profile_notes_reject_policy_bypasses(tmp_path: Path, notes: str) -> None:
    _write(
        tmp_path / "models" / "demo-1b.yaml",
        _valid_model_yaml(extra=f"notes: {json.dumps(notes)}\n"),
    )
    errors = validate_models(tmp_path)
    assert errors

    profile_root = tmp_path / "profile"
    _write(profile_root / "models" / "demo-1b.yaml", _valid_model_yaml())
    _write(
        profile_root / "models" / "profiles" / "bf16-vllm.yaml",
        _valid_profile_yaml(extra=f"notes: {json.dumps(notes)}\n"),
    )
    assert validate_models(profile_root)


def test_model_and_profile_notes_allow_project_urls_and_alias(tmp_path: Path) -> None:
    notes = "Project https://github.com/ExemplumLab/packs; contact hello@exemplumlab.com"
    _write(
        tmp_path / "models" / "demo-1b.yaml",
        _valid_model_yaml(extra=f"notes: {json.dumps(notes)}\n"),
    )
    _write(
        tmp_path / "models" / "profiles" / "bf16-vllm.yaml",
        _valid_profile_yaml(extra=f"notes: {json.dumps(notes)}\n"),
    )
    assert validate_models(tmp_path) == []


def test_pydantic_models_are_importable_and_strict() -> None:
    model = ModelMetadata(
        schema_version=1,
        slug="demo-1b",
        name="Demo 1B",
        quantization="bf16",
        kind="local",
        license="apache-2.0",
        source_url="https://huggingface.co/org/demo-1b",
    )
    assert model.base_model is None
    profile = ServingProfile(
        schema_version=1,
        model_slug="demo-1b",
        profile_id="p1",
        runtime="vllm",
        runtime_version="1",
        quantization="bf16",
        context_len=4096,
        tool_parser="hermes",
        vram_source="estimated",
    )
    assert profile.is_default is False
    assert profile.config == {}
