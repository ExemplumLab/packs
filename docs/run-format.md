# Run format and publication (normative)

Status: Current (schema v1)  
Last updated: 2026-12-21  
Verified against: working tree  
Reference schema: `packages/protocol/src/community_llm_protocol/models.py::RunFile`

A run is one model evaluated against one pack version. It is the only input accepted by the public
index publisher. Community run reports are contributed through pull requests at
`tuning/runs/<pack>/<version>/<model>/<run_sha256>.json`.

## `run.json`

```json
{
  "schema_version": 1,
  "created_at": "2026-12-16T10:00:00Z",
  "partial": false,
  "pack": {
    "id": "agent-ops",
    "version": "2027-01",
    "cases_sha256": "64-hex",
    "split": "dev"
  },
  "harness": {
    "version": "0.1.0",
    "environment": "agent_ops",
    "protocol_fingerprint": "64-hex"
  },
  "model": {
    "slug": "granite-4.1-3b",
    "revision": "pinned-revision",
    "quantization": "bf16",
    "endpoint_kind": "vllm",
    "served_model": "ibm-granite/granite-4.1-3b"
  },
  "items": [
    {
      "id": "aops-001",
      "category": "tool-call",
      "pass": true,
      "latency_ms": 812,
      "steps": 2,
      "error": null,
      "failure_mode": "passed",
      "detail": "tool calls matched"
    }
  ],
  "summary": {
    "passed": 18,
    "total": 30,
    "p50_ms": 1120,
    "by_category": {"tool-call": {"passed": 8, "total": 10}},
    "failure_modes": {"passed": 18, "wrong_tool": 7}
  }
}
```

## Publisher validation

The publisher rejects a run unless all of the following hold:

1. `schema_version == 1` and the payload validates against `RunFile` (`extra="forbid"`).
2. `summary.total == len(items)`.
3. `summary.passed == number of items with pass=true`.
4. Item ids are unique; `summary.by_category` keys equal the set of item categories and each
   category's `total`/`passed` counts match its items.
5. `pack.split == "dev"`. Sealed runs are rejected by the public endpoint.
6. The model slug already exists in `index_models`.
7. `cases_sha256` is present. `protocol_fingerprint` is optional in the schema but should be
   recorded; runs without it cannot be compared to fingerprinted runs.

`run_sha256` is `sha256` of the canonical JSON (`sort_keys`, compact separators, aliases). It is
unique in `pack_runs`, so republishing the same payload returns the existing row.

## Content repository PR validation

Run reports live in the content repository at:

```text
tuning/runs/<pack>/<version>/<model>/<run_sha256>.json
```

A run PR may only add new run files; it may not modify or delete existing run files or mix in pack,
model, training, recipe, or withdrawal changes. The files are validated by
`scripts/validate_content.py` with data-only checks:

1. `schema_version == 1` and strict `RunFile` validation (`extra="forbid"`); the file cannot
   assert verification or add arbitrary metadata.
2. The path matches `tuning/runs/<pack>/<version>/<model>/<run_sha256>.json`, and its pack,
   version, model, and file name hash match the payload and canonical `run_sha256`.
3. `partial` is `false`, `pack.split == "dev"`, and `summary` matches `items` (counts, unique item
   ids, categories).
4. The referenced dev pack version exists at `tuning/evals/<pack>/<version>` and
   `pack.cases_sha256` matches that pack version; every run item id exists in that dev pack.
5. The referenced model exists at `models/<slug>.yaml` and is valid model metadata.
6. Files are at most 2 MiB and must not contain a `sealed` marker in the path or content.
7. Canonical `run_sha256` duplicates anywhere under `tuning/runs/` are rejected.
8. When `scripts/validate_content.py` is run with an existing `--sealed-dir` private sealed corpus,
   eval-pack and run content must not overlap sealed prompts/case ids and missing/empty sealed
   directories fail closed; see the platform ingestion runbook for the full accepted scope.

Run verification is separate from PR validation. A community run report merged from a pull
request is unverified community content: ingestion records it as `verification.state =
self_reported` with `source = community_pr` and the content commit/path. Merge and PR checks never
promote a run to `verified`. Verification and spot-check evidence are platform operational records
(admin actor, evidence, audit events) in the platform database, not repository files. Official
platform runs keep their existing verified provenance; never edit a merged run file to change its
status. Sealed runs are never accepted.

Local checks for a run PR:

```sh
uv sync --all-packages
uv run python scripts/validate_content.py
uv run python scripts/check_pr_scope.py --base origin/main
uv run pytest
```

See [Contributing](../CONTRIBUTING.md) for the fork/PR workflow.

## Lifecycle fields

`run.json` carries `partial` and `pack.split`. The remaining lifecycle fields are **registry-only**
and are assigned by the API, not produced by the harness:

| Field | Where | Meaning |
|---|---|---|
| `partial` | `run.json` | `--limit` run; stored but excluded from the index |
| `status` | registry | `completed` or `partial` |
| `state` | registry | `verified`, `self_reported`, `disputed`, `partial` |
| `split` | `run.json` (`pack.split`) | `dev` or `sealed`; only `dev` is public |
| `run_sha256` | registry | Canonical hash used for idempotent publishing |
| `verification` | registry/public payload | `{state, checks, last_check_at}` |

Platform operational runs created by an operator or worker remain platform-owned (`source =
platform`) and may be `verified`. Run reports merged from content-repository pull requests are
imported as unverified `self_reported` content (`source = community_pr`) with content commit/path
provenance, and are never promoted to `verified` by merging. An allowlisted platform admin can
verify a self-reported run later through the admin operations API. Sealed runs are rejected by
validation and are not stored in the registry currently.

## Selection

For each model × pack version, the index chooses among completed dev runs:

1. the best `verified` run by pass rate, then lower p50;
2. otherwise the best `self_reported` run;
3. never partial, sealed, disputed, or non-completed runs.

The payload exposes `verification:{state, checks, last_check_at}` so consumers can see which rule
was used.

## Comparability

Two runs are comparable only when:

- `pack.id` and `pack.version` match;
- `pack.cases_sha256` matches;
- `harness.protocol_fingerprint` matches;
- the model revision and quantization are recorded.

Changing the system prompt, tools, or seed changes the fingerprint. A model change without a new
run is not a result.

## Publishing and verification

Merge the validated run PR into the public content repository, then have a platform operator
ingest that commit (`scripts/ingest_content_repo.py` in the platform repository). The legacy
`POST /v1/index/runs` endpoint and admin HTTP publisher were removed. Merged PR runs stay
`self_reported` until an allowlisted admin verifies them through the platform admin operations API.
See the platform index-publish protocol and runbook for the ingestion flow.

## Related documents

- [Pack format](pack-format.md)
- [Model format](model-format.md)
- [Contributing](../CONTRIBUTING.md)
- [Evaluation](../architecture/evaluation.md)
- [Index contract](../architecture/index-contract.md)
