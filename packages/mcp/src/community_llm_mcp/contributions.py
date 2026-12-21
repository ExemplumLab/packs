"""Local validation, scaffolding, and contribution-guide helpers for the MCP server.

These helpers are read-only with respect to the content checkout. Validation uses the
canonical public content validators; scaffolding returns file contents in memory and never
writes to disk.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from community_llm_content.validators import validate_repository

CONTRIBUTION_KINDS: tuple[str, ...] = (
    "eval_pack",
    "training_pack",
    "recipe",
    "model",
    "run",
    "withdrawal",
)

KIND_PREFIXES: dict[str, str] = {
    "eval_pack": "tuning/evals",
    "training_pack": "tuning/training-packs",
    "recipe": "tuning/recipes",
    "model": "models",
    "run": "tuning/runs",
    "withdrawal": "tuning/withdrawals",
}

_PACK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,40}$")
_TRAINING_PACK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,63}$")
_PACK_VERSION_RE = re.compile(r"^[0-9]{4}-[0-9]{2}$")
_MODEL_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{1,40}$")
_WITHDRAWAL_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_RECIPE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

_ZERO_SHA256 = "0" * 64


class ContributionError(ValueError):
    """Raised for invalid contribution arguments, paths, or scaffolding targets."""


def _validated_kind(kind: str) -> str:
    if kind not in KIND_PREFIXES:
        expected = ", ".join(CONTRIBUTION_KINDS)
        raise ContributionError(f"unknown contribution kind {kind!r}; expected one of: {expected}")
    return kind


def _relative_path_under_root(
    content_root: Path,
    relative: str,
    *,
    label: str,
) -> tuple[Path, Path]:
    """Resolve a safe relative POSIX path inside the content root.

    Rejects absolute paths, ``.``/``..``/empty segments, backslashes, NUL bytes, and
    symlink escapes. The lexical candidate is constructed only from the resolved root and
    already-validated segments, so no filesystem reads outside the root can occur.
    """
    root_resolved = Path(content_root).resolve(strict=False)
    if not isinstance(relative, str) or not relative:
        raise ContributionError(f"{label} must be a non-empty relative path under the content root")
    if "\x00" in relative or "\\" in relative:
        raise ContributionError(f"{label} must be a POSIX path under the content root")
    if (
        relative.startswith("/")
        or PurePosixPath(relative).is_absolute()
        or PureWindowsPath(relative).is_absolute()
    ):
        raise ContributionError(
            f"{label} must be a relative POSIX path under the content root, not absolute"
        )
    parts = relative.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ContributionError(
            f"{label} {relative!r} escapes the content root: '.', '..', and empty segments "
            "are not allowed"
        )
    candidate = root_resolved / relative
    try:
        resolved = candidate.resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ContributionError(
            f"{label} {relative!r} cannot be resolved under the content root: {exc}"
        ) from exc
    if not resolved.is_relative_to(root_resolved):
        raise ContributionError(f"{label} {relative!r} escapes the content root via symlink")
    return candidate, resolved


def validate_contribution(content_root: Path, *, kind: str, path: str) -> dict[str, Any]:
    """Validate one contribution path using the canonical content validators."""
    kind = _validated_kind(kind)
    _candidate, resolved = _relative_path_under_root(content_root, path, label="path")
    prefix = KIND_PREFIXES[kind]
    if not path.startswith(f"{prefix}/"):
        raise ContributionError(
            f"path {path!r} does not match kind {kind!r}; expected a path under {prefix}/ "
            "inside the content root"
        )
    if not resolved.exists():
        raise ContributionError(f"path {path!r} does not exist under the content root")

    report = validate_repository(
        Path(content_root).resolve(strict=False),
        kinds={kind},
    )
    return {
        "ok": report.ok,
        "errors": list(report.errors),
        "warnings": list(report.warnings),
    }


def _require_id(kind: str, value: str, pattern: re.Pattern[str]) -> str:
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise ContributionError(f"invalid id {value!r} for kind {kind!r}")
    return value


def _require_version(kind: str, value: str | None, *, required: bool) -> str | None:
    if value is None:
        if required:
            raise ContributionError(f"version is required for kind {kind!r}")
        return None
    if not isinstance(value, str) or _PACK_VERSION_RE.fullmatch(value) is None:
        raise ContributionError(f"invalid version {value!r} for kind {kind!r}; expected YYYY-MM")
    return value


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ensure_new_target(content_root: Path, relative_target: str, *, kind: str) -> None:
    candidate, resolved = _relative_path_under_root(
        content_root,
        relative_target,
        label="scaffold target",
    )
    if os.path.lexists(candidate) or resolved.exists():
        raise ContributionError(
            f"target {relative_target!r} for kind {kind!r} already exists under the content root"
        )


def _title_for(contribution_id: str) -> str:
    return f"{contribution_id} pack"


def _scaffold_eval_pack(
    content_root: Path,
    contribution_id: str,
    version: str,
) -> dict[str, str]:
    target = f"tuning/evals/{contribution_id}/{version}"
    _ensure_new_target(content_root, target, kind="eval_pack")
    title = _title_for(contribution_id)
    pack_yaml = f"""schema_version: 1
id: {contribution_id}
version: {version}
title: {title}
description: Replace this description with a summary of the eval pack and its task.
environment:
  name: workbench
  config: {{}}
protocol:
  system_prompt: You are a careful deterministic assistant. Read the task and submit exactly one answer using submit_answer.
  tools:
  - submit_answer
  max_steps: 2
  max_tokens: 512
  temperature: 0.0
  seed: 0
categories:
- example
scoring:
  verifier: deterministic
provenance_policy: authored
split: dev
"""
    case = {
        "id": f"{contribution_id}-001",
        "category": "example",
        "prompt": ("Submit a JSON object with the key answer set to example using submit_answer."),
        "context": {},
        "expected": {
            "type": "tool_call",
            "calls": [
                {
                    "name": "submit_answer",
                    "arguments": {"data": {"answer": "example"}},
                }
            ],
        },
        "provenance": {"kind": "authored"},
        "difficulty": "easy",
    }
    cases_jsonl = json.dumps(case, sort_keys=True) + "\n"
    rubric = f"""# {title} — Rubric v{version}

Describe what each category measures, the exact matching rules, provenance, and fixture
limitations here. State that there is no LLM judge and that the pack is immutable once merged
and must not be trained on. Do not include sealed cases or sealed outputs.
"""
    version_lock = f"""id: {contribution_id}
version: {version}
cases_sha256: {_sha256_text(cases_jsonl)}
rubric_sha256: {_sha256_text(rubric)}
"""
    return {
        f"{target}/pack.yaml": pack_yaml,
        f"{target}/cases.jsonl": cases_jsonl,
        f"{target}/rubric.md": rubric,
        f"{target}/version.lock": version_lock,
    }


def _scaffold_training_pack(
    content_root: Path,
    contribution_id: str,
    version: str,
) -> dict[str, str]:
    target = f"tuning/training-packs/{contribution_id}/{version}"
    _ensure_new_target(content_root, target, kind="training_pack")
    title = _title_for(contribution_id)
    train_uri = f"{target}/train.jsonl"
    validation_uri = f"{target}/validation.jsonl"
    train_example = {
        "messages": [
            {
                "role": "system",
                "content": "You are a careful assistant. Follow the user's instructions.",
            },
            {
                "role": "user",
                "content": "Replace this synthetic training example with a license-cleared task.",
            },
            {"role": "assistant", "content": "replace-me"},
        ]
    }
    validation_example = {
        "messages": [
            {
                "role": "system",
                "content": "You are a careful assistant. Follow the user's instructions.",
            },
            {
                "role": "user",
                "content": "Replace this synthetic validation example with a held-back task.",
            },
            {"role": "assistant", "content": "replace-me"},
        ]
    }
    train_jsonl = json.dumps(train_example, sort_keys=True) + "\n"
    validation_jsonl = json.dumps(validation_example, sort_keys=True) + "\n"
    train_sha256 = _sha256_text(train_jsonl)
    validation_sha256 = _sha256_text(validation_jsonl)
    pack_yaml = f"""schema_version: 1
id: {contribution_id}
version: {version}
title: {title}
description: Replace this description with training data provenance, license, and task details.
task_ids:
- api-integration
publisher: community
tier: community
license: apache-2.0
provenance: synthetic
data:
  train_uri: {train_uri}
  train_sha256: {train_sha256}
  validation_uri: {validation_uri}
  validation_sha256: {validation_sha256}
defaults:
  method: sft_lora
  lora:
    r: 16
    alpha: 32
    dropout: 0.05
  training:
    max_seq_length: 4096
    max_steps: 60
    learning_rate: 0.0001
    batch_size: 1
    gradient_accumulation_steps: 16
    seed: 42
    validation_fraction: 0.25
  compression:
    quantization: none
    pruning: none
    iterative: false
  constraints:
    max_vram_gb: 10
    max_p50_ms: 2000
    target_task_rate: 0.7
"""
    version_lock = f"""schema_version: 1
id: {contribution_id}
version: {version}
pack_sha256: {_sha256_text(pack_yaml)}
train_sha256: {train_sha256}
validation_sha256: {validation_sha256}
"""
    readme = f"""# {title}

Describe the task, provenance, license, data rights, and any limitations for `{contribution_id}`
version `{version}`. State that the data is license-cleared, contains no PII, and was not
derived from public dev or private sealed eval cases.
"""
    return {
        f"{target}/pack.yaml": pack_yaml,
        f"{target}/train.jsonl": train_jsonl,
        f"{target}/validation.jsonl": validation_jsonl,
        f"{target}/version.lock": version_lock,
        f"{target}/README.md": readme,
    }


def _recipe_segments(contribution_id: str) -> tuple[str, str]:
    if "/" in contribution_id:
        parts = contribution_id.split("/")
        if len(parts) != 2 or any(_RECIPE_SEGMENT_RE.fullmatch(part) is None for part in parts):
            raise ContributionError(
                f"invalid id {contribution_id!r} for kind 'recipe'; expected <model>/<task>"
            )
        return parts[0], parts[1]
    if _RECIPE_SEGMENT_RE.fullmatch(contribution_id) is None:
        raise ContributionError(f"invalid id {contribution_id!r} for kind 'recipe'")
    return contribution_id, "replace-me"


def _scaffold_recipe(
    content_root: Path,
    contribution_id: str,
    version: str,
) -> dict[str, str]:
    model, task = _recipe_segments(contribution_id)
    target = f"tuning/recipes/{model}/{task}/{version}"
    _ensure_new_target(content_root, target, kind="recipe")
    name = f"{model} {task} recipe"
    adapter_name = f"{model}-{task}-lora"
    train_uri = "https://huggingface.co/datasets/community/replace-me/train.jsonl"
    cases_uri = "https://huggingface.co/datasets/community/replace-me/cases.jsonl"
    revision = "replace-with-pinned-revision"
    recipe_yaml = f"""schema_version: 1
name: {name}
base_model:
  id: {model}
  revision: {revision}
dataset:
  train_uri: {train_uri}
  train_sha256: "{_ZERO_SHA256}"
  license: apache-2.0
eval:
  id: replace-me
  version: 2027-01
  cases_uri: {cases_uri}
  cases_sha256: "{_ZERO_SHA256}"
training:
  method: qlora
  max_seq_length: 4096
  max_steps: 100
  learning_rate: 0.0001
  batch_size: 1
  gradient_accumulation_steps: 16
  seed: 42
  validation_fraction: 0.1
lora:
  r: 16
  alpha: 32
  dropout: 0.05
output:
  adapter_name: {adapter_name}
  save_steps: 50
visibility: public
license: apache-2.0
"""
    manifest_lock = f"""schema_version: 1
recipe_sha256: {_sha256_text(recipe_yaml)}
base_model:
  id: {model}
  revision: {revision}
dataset:
  train_uri: {train_uri}
  train_sha256: "{_ZERO_SHA256}"
eval:
  id: replace-me
  version: 2027-01
  cases_uri: {cases_uri}
  cases_sha256: "{_ZERO_SHA256}"
runner_version: 0.1.0
image_digest: replace-me
licenses:
  base_model: apache-2.0
  dataset: apache-2.0
  eval: apache-2.0
created_at: '2026-12-21T00:00:00Z'
"""
    return {
        f"{target}/recipe.yaml": recipe_yaml,
        f"{target}/manifest.lock": manifest_lock,
    }


def _scaffold_model(content_root: Path, contribution_id: str) -> dict[str, str]:
    target = f"models/{contribution_id}.yaml"
    _ensure_new_target(content_root, target, kind="model")
    title = contribution_id.replace("-", " ").replace(".", " ").title()
    model_yaml = f"""schema_version: 1
slug: {contribution_id}
name: {title}
base_model: null
params_b: null
quantization: bf16
kind: local
license: apache-2.0
source_url: https://huggingface.co/org/{contribution_id}
download_url: null
notes: null
"""
    return {target: model_yaml}


def _run_segments(
    contribution_id: str,
    version: str | None,
) -> tuple[str, str, str]:
    parts = contribution_id.split("/")
    embedded_version: str | None = None
    if len(parts) == 3:
        pack, embedded_version, model = parts
    elif len(parts) == 2:
        pack, model = parts
    elif len(parts) == 1:
        pack, model = parts[0], "replace-me"
    else:
        raise ContributionError(
            f"invalid id {contribution_id!r} for kind 'run'; expected <pack>/<model>"
        )
    _require_id("run", pack, _PACK_ID_RE)
    _require_id("run", model, _MODEL_SLUG_RE)
    if embedded_version is not None:
        if _PACK_VERSION_RE.fullmatch(embedded_version) is None:
            raise ContributionError(f"invalid version {embedded_version!r} for kind 'run'")
        if version is not None and version != embedded_version:
            raise ContributionError(
                f"version {version!r} does not match version {embedded_version!r} in id"
            )
        resolved_version = embedded_version
    else:
        if version is None:
            raise ContributionError("version is required for kind 'run'")
        resolved_version = version
    return pack, resolved_version, model


def _scaffold_run(
    content_root: Path,
    contribution_id: str,
    version: str | None,
) -> dict[str, str]:
    pack, pack_version, model = _run_segments(contribution_id, version)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "created_at": "2026-12-21T00:00:00Z",
        "partial": False,
        "pack": {
            "id": pack,
            "version": pack_version,
            "cases_sha256": _ZERO_SHA256,
            "split": "dev",
        },
        "harness": {
            "version": "0.1.0",
            "environment": "workbench",
            "protocol_fingerprint": _ZERO_SHA256,
        },
        "model": {
            "slug": model,
            "revision": "replace-with-pinned-revision",
            "quantization": "bf16",
            "profile_id": "bf16-vllm",
            "endpoint_kind": "vllm",
            "served_model": None,
        },
        "items": [
            {
                "id": f"{pack}-001",
                "category": "example",
                "pass": True,
                "latency_ms": 0,
                "steps": 1,
                "error": None,
                "failure_mode": "passed",
                "detail": "replace with a real run result",
            }
        ],
        "summary": {
            "passed": 1,
            "total": 1,
            "p50_ms": 0,
            "by_category": {"example": {"passed": 1, "total": 1}},
            "failure_modes": {"passed": 1},
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = _sha256_text(canonical)
    target = f"tuning/runs/{pack}/{pack_version}/{model}/{digest}.json"
    _ensure_new_target(content_root, target, kind="run")
    content = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    return {target: content}


def _scaffold_withdrawal(content_root: Path, contribution_id: str) -> dict[str, str]:
    target = f"tuning/withdrawals/{contribution_id}.yaml"
    _ensure_new_target(content_root, target, kind="withdrawal")
    withdrawal_yaml = """schema_version: 1
target: tuning/evals/replace-me/2027-01
reason: correction
requested_at: '2026-12-21T12:00:00Z'
notes: null
"""
    return {target: withdrawal_yaml}


def scaffold_contribution(
    content_root: Path,
    *,
    kind: str,
    id: str,
    version: str | None = None,
) -> dict[str, Any]:
    """Return template files for a new contribution without writing to the checkout."""
    kind = _validated_kind(kind)
    contribution_id = id
    if kind == "eval_pack":
        contribution_id = _require_id(kind, contribution_id, _PACK_ID_RE)
        resolved_version = _require_version(kind, version, required=True)
        assert resolved_version is not None
        files = _scaffold_eval_pack(content_root, contribution_id, resolved_version)
    elif kind == "training_pack":
        contribution_id = _require_id(kind, contribution_id, _TRAINING_PACK_ID_RE)
        resolved_version = _require_version(kind, version, required=True)
        assert resolved_version is not None
        files = _scaffold_training_pack(content_root, contribution_id, resolved_version)
    elif kind == "recipe":
        resolved_version = _require_version(kind, version, required=True)
        assert resolved_version is not None
        files = _scaffold_recipe(content_root, contribution_id, resolved_version)
    elif kind == "model":
        contribution_id = _require_id(kind, contribution_id, _MODEL_SLUG_RE)
        _require_version(kind, version, required=False)
        files = _scaffold_model(content_root, contribution_id)
    elif kind == "run":
        if version is not None:
            _require_version(kind, version, required=False)
        files = _scaffold_run(content_root, contribution_id, version)
    else:  # withdrawal
        contribution_id = _require_id(kind, contribution_id, _WITHDRAWAL_SLUG_RE)
        _require_version(kind, version, required=False)
        files = _scaffold_withdrawal(content_root, contribution_id)
    return {"files": files}


CONTRIBUTION_GUIDE = """# Contributing content to ExemplumLab/packs

Public content lives in https://github.com/ExemplumLab/packs. Contribute by forking the
repository and opening a pull request with your own Git/GitHub credentials; no maintainer
invitation, platform account, upload form, or platform API key is required.

## Fork and pull request steps

1. Fork https://github.com/ExemplumLab/packs on GitHub and clone your fork:
   `git clone https://github.com/<you>/packs.git && cd packs`
2. Authenticate `git`/`gh` with your own GitHub account: run `gh auth login`, then
   `gh auth setup-git` if you push over HTTPS (or configure SSH keys with `git`). Never commit
   credentials or tokens.
3. Create a branch from `main`: `git switch -c <lane>/<name> main`.
4. Add content in exactly one content lane (eval, training/recipe, model, run, or withdrawal)
   using the layouts documented in `CONTRIBUTING.md` and `docs/`. Never edit, delete, or add
   files inside an existing merged version directory.
5. Validate locally with the commands below, then commit and push to your fork:
   `git add <files> && git commit -m "<message>" && git push -u origin <branch>`
6. Open a pull request against `ExemplumLab/packs:main` using
   `gh pr create --repo ExemplumLab/packs --base main --head <you>:<branch> --fill` or the GitHub
   web UI. Fill in the PR template and CI runs with a read-only token and no repository secrets.

## Validation commands

```sh
uv sync --all-packages
uv run python scripts/validate_content.py
uv run python scripts/check_pr_scope.py --base origin/main
uv run pytest
```

Contributor MCP helpers are available from a content checkout:

```sh
uv run --package community-llm-mcp exemplumlab-mcp --api-url http://127.0.0.1:8000 --content-root .
```

- `validate_contribution(kind, path)` validates a relative path under the content root using
  the same validators as CI (rejects `..`, absolute paths, and symlink escapes).
- `scaffold_contribution(kind, id, version)` returns template files in memory without writing
  them; it refuses targets that already exist. Recipe ids use `<model>/<task>`, and run ids use
  `<pack>/<model>` with the pack `version`.
- `get_contribution_guide()` returns this guide.

## Runs and verification

Merged run reports from pull requests remain unverified community content
(`state: self_reported`, `source: community_pr`) until platform admin verification is recorded
through the platform admin workflow. Merging a PR never promotes a run to `verified`; never
edit a merged run report to claim verification.

## PR checklist

- [ ] One content lane only; no existing merged version or withdrawal record was modified.
- [ ] New pack/training/recipe version did not already exist; no target was overwritten.
- [ ] `validate_content.py`, `check_pr_scope.py`, and `pytest` pass locally.
- [ ] No sealed eval cases, sealed run outputs, secrets, personal data, or private data.
- [ ] License, provenance, and data rights are documented.
- [ ] Public URLs are project URLs only (`https://github.com/ExemplumLab/...`).
- [ ] Run reports are clearly unverified (`self_reported`) and not marked verified.
- [ ] Withdrawals are maintainer-authored append-only records under `tuning/withdrawals/`.
- [ ] I have reviewed AI-assisted changes and can explain them.
"""


def get_contribution_guide() -> str:
    """Return concise markdown PR workflow and validation guidance."""
    return CONTRIBUTION_GUIDE
