# Model and serving profile format (normative)

Status: Current (schema v1)  
Last updated: 2026-12-21  
Verified against: working tree  
Reference implementation: `packages/content/src/community_llm_content/models_content.py`  
Schema: `tuning/schema/model.schema.json`

This repository holds public model metadata and serving profiles. Model weights, adapters, and
other artifacts live on Hugging Face (or another immutable distribution URL) and are not committed
here. Files are declarative data and are validated strictly with `extra="forbid"`.

Paths:

```text
models/<slug>.yaml
models/profiles/<profile-id>.yaml
models/profiles/<model-slug>--<profile-id>.yaml  # when profile_id is shared across models
```

Model metadata and profiles are in the **model** PR lane (`models/**`). They must not be mixed
with eval, training, run, or withdrawal changes in one pull request.

## Model metadata

Example `models/demo-1b.yaml`:

```yaml
schema_version: 1
slug: demo-1b
name: Demo 1B
base_model: org/demo-1b
params_b: 1.0
quantization: bf16
kind: local
license: apache-2.0
source_url: https://huggingface.co/org/demo-1b
download_url: https://huggingface.co/org/demo-1b
notes: null
```

Normative rules:

- `schema_version` MUST be `1`.
- `slug` MUST match `^[a-z0-9][a-z0-9.-]{1,40}$` and MUST equal the file name stem.
- `name` MUST be 1–100 characters.
- `base_model` is optional (1–200 characters).
- `params_b` is optional and MUST be greater than `0` when present.
- `quantization` MUST be 1–30 characters.
- `kind` MUST be `local` or `hosted`.
- `license` MUST be 1–100 characters.
- `source_url` is required (1–500 characters) and MUST be a safe `https` URL without embedded
  credentials or `.`/`..` path traversal (including percent-encoded traversal). Any GitHub host
  (normalized for case and trailing dots, including `www.github.com`, `*.github.com`, GitHub
  Pages, and GitHubusercontent hosts) MUST be a project URL under
  `https://github.com/ExemplumLab/`; personal GitHub links and contact details are rejected.
- `download_url` is optional (1–500 characters) and follows the same URL rules.
- `notes` is optional free text; any URL in it follows the same HTTPS/project-only policy, and any
  GitHub reference MUST be a full project URL under `https://github.com/ExemplumLab/`. Non-project
  contact details are rejected.
- Variants set `variant_of_model_slug` to an existing local model that is not itself a variant and
  is not the model itself. `variant_method` (1–30 characters) and optional `variant_status`
  require `variant_of_model_slug`; hosted models cannot be variants. Public metadata may only set
  `variant_status: candidate` (or omit it); `released` and arbitrary values are rejected because
  variant release is platform-owned operational state set through the admin Model Lab release gate,
  never by a content PR. If both the variant and its base declare `base_model`, they MUST match.
- Unknown fields are rejected; do not add verification, ranking, or private platform-state fields
  to public metadata.

## Serving profiles

Example `models/profiles/bf16-vllm.yaml`:

```yaml
schema_version: 1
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
notes: null
```

Normative rules:

- `schema_version` MUST be `1`.
- `model_slug` MUST reference an existing `models/<slug>.yaml`.
- `profile_id` MUST match `^[a-z0-9][a-z0-9._-]{0,79}$` and MUST equal the file name stem.
  When several models share a `profile_id` (for example `bf16-vllm`), the file name stem MUST be
  `<model_slug>--<profile_id>` so each model/profile pair has a unique path.
- `runtime`, `runtime_version`, and `tool_parser` MUST be 1–50 characters; `quantization` 1–30
  characters.
- `context_len` MUST be greater than `0`.
- `config` is a JSON-compatible mapping and defaults to `{}`.
- `vram_gb` and `vram_recommended_gb` are optional and MUST be greater than `0` when present.
- `vram_source` MUST be `measured` or `estimated`.
- `is_default` defaults to `false`; at most one profile per `model_slug` may be the default.
- `notes` is optional and follows the same GitHub project-URL rule as model metadata.
- Unknown fields are rejected.

## Schema and validation

`tuning/schema/model.schema.json` commits the deterministic JSON schema for model metadata. If the
file exists it must match the validator's generated schema; stale schemas fail validation and are
maintainer-owned paths.

Run the content validator:

```sh
uv sync --all-packages
uv run python scripts/validate_content.py
# or only model/profile checks:
uv run python scripts/validate_content.py --kinds model
```

Repository-wide PR checks also run `uv run python scripts/check_pr_scope.py --base origin/main`
and `uv run pytest`. See [CONTRIBUTING](../CONTRIBUTING.md) for the fork/PR workflow and review
lanes.

## Related documents

- [Pack format](pack-format.md)
- [Run format](run-format.md)
- [Contributing](../CONTRIBUTING.md)
