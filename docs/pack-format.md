# Pack format (normative)

Status: Current (schema v1)  
Last updated: 2026-12-17  
Verified against: working tree  
Reference implementation: `ml/src/community_llm_ml/evaluation/packs.py`

A pack is a directory under `tuning/evals/<pack-id>/<version>/` containing exactly:

```text
pack.yaml
cases.jsonl
rubric.md
version.lock
```

`load_pack()` rejects a missing file, an invalid schema, duplicate case ids, an unknown category,
an unknown tool in an expected call, and unused categories.

## `pack.yaml`

```yaml
schema_version: 1
id: agent-ops
version: 2027-01
title: Agent Ops
description: Operating a service through tools...
environment:
  name: agent_ops
  config: {}
protocol:
  system_prompt: You are a careful service-operations agent...
  tools: [list_items, get_item, list_events, search_events, create_item, update_item, add_note, list_accounts]
  max_steps: 6
  max_tokens: 512
  temperature: 0.0
  seed: 44
categories: [tool-call, multi-step, recovery, diagnosis]
scoring:
  verifier: deterministic
provenance_policy: authored
split: dev
```

Normative rules:

- `schema_version` MUST be `1`.
- `id` MUST match `^[a-z0-9][a-z0-9-]{1,40}$`.
- `version` MUST match `^[0-9]{4}-[0-9]{2}$`.
- `title` MUST be 3–80 characters; `description` 10–600.
- `environment.name` MUST be registered in `evaluation.envs.ENVIRONMENTS`.
- `protocol.tools` MUST be unique, non-empty, and every expected call MUST use a listed tool.
- `protocol.max_steps` MUST be 1–24; `max_tokens` 64–8192.
- `protocol.temperature` MUST be `0.0` for Stage 1. `seed` is required.
- `categories` MUST be unique. Every category MUST be used by at least one case.
- `scoring.verifier` MUST be `deterministic`.
- `provenance_policy` MUST be one of `task-derived`, `authored`, `mixed`, `funded`.
- `split` MUST be `dev` in the public tree. Sealed packs live outside the repository; only the
  commitment (`sealed_cases_sha256` and `sealed_count`) is committed in `version.lock`. Never commit
  sealed `pack.yaml`, `cases.jsonl`, or sealed run output; sealed outputs are counts-only and are not
  published or stored in the registry currently.

## `cases.jsonl`

One JSON object per line:

```json
{
  "id": "aops-001",
  "category": "tool-call",
  "prompt": "List the open high-priority items.",
  "context": {},
  "expected": {
    "type": "tool_call",
    "calls": [
      {"name": "list_items", "arguments": {"status": "open", "priority": "high"}}
    ]
  },
  "provenance": {"kind": "authored"},
  "difficulty": "easy"
}
```

Case rules:

- `id` MUST match `^[a-z0-9][a-z0-9-]{2,63}$` and be unique within the pack.
- `category` MUST appear in `pack.yaml`.
- `prompt` MUST be at least 10 characters.
- `context` is merged over `environment.config` for that case.
- `difficulty` is `easy`, `medium`, or `hard` (default `medium`).
- `provenance.kind` is `authored`, `task-derived`, or `funded`; the latter two require `task_id`.
- The case MUST be answerable from the deterministic environment. A case requiring live data or
  an LLM judge is invalid.

## Expected result types

### `tool_call`

Matches the recorded tool-call sequence **exactly**:

- same number of calls, same order, same tool names;
- expected arguments are a subset: every expected key must exist and match recursively;
- extra argument keys in the actual call are ignored;
- extra calls fail the case;
- the final assistant message is not scored.

### `json`

Parses the final assistant message as JSON, validates against the optional JSON Schema
(`schema` key), and checks that the expected `value` is a recursive subset.

### `exact`

Compares the final message to `value`, either `strict` (strip surrounding whitespace) or `loose`
(case-fold, collapse whitespace, remove punctuation).

### `no_tool`

Passes only when the model makes no tool calls. Used for refusal/clarification cases.

### `office_artifact`

Reopens the base64-encoded `deck.pptx` artifact exported by the `office_artifacts` environment
with the pinned `python-pptx` parser and compares normalized slide titles, body lines, and speaker
notes against the ordered `slides` list. Missing, corrupt, or unreadable packages fail cleanly;
extra or missing slides fail with a slide-count mismatch. No visual rendering or aesthetic judge
is used.

## `rubric.md`

Human-readable scoring and provenance policy. It MUST state:

- what each category measures;
- the exact matching rules;
- that there is no LLM judge;
- provenance and any fixture limitations;
- that the pack is immutable once used for a release and must not be trained on.

## `version.lock`

```yaml
id: agent-ops
version: 2027-01
cases_sha256: <sha256 of cases.jsonl>
rubric_sha256: <sha256 of rubric.md>
sealed_cases_sha256: <optional commitment>
sealed_count: <optional, required with the hash>
```

`verify_version_lock()` fails if id/version, hashes, or the sealed pair do not match. Regenerate
the lock whenever `cases.jsonl` or `rubric.md` changes.

## Environment contract

An environment MUST:

- be deterministic: no clock, network, or unseeded randomness;
- expose OpenAI-style function schemas from `tools()`;
- return typed `{"error": "..."}` objects instead of raising;
- record tool calls for verification;
- be constructible from a JSON-compatible context;
- artifact-backed environments export final files via `export_artifacts()`; the harness stores them
  base64-encoded in `CaseTrace.artifacts` for deterministic verifiers.

Fixtures live with the environment package, not inside the pack, so packs remain declarative.

## Related documents

- [Run format](run-format.md)
- [Pack splits](pack-splits.md)
- [Pack author guide](pack-author.md)
