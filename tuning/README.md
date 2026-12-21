# Tuning packs

This directory holds the canonical public content for ExemplumLab. Model metadata lives in the
sibling `models/` directory.

```text
tuning/
  evals/<pack>/<version>/          # public Model Index eval packs (dev split only)
    pack.yaml
    cases.jsonl
    rubric.md
    version.lock
  pilots/<pack>/<version>/         # unpublished eval pilots
  training-packs/<pack>/<version>/ # license-cleared training data and locks
  recipes/<model>/<task>/<version>/# public tuning recipes and manifests
  runs/<pack>/<version>/<model>/<run_sha256>.json  # community dev run reports
  withdrawals/<slug>.yaml          # maintainer-authored withdrawal records
  schema/                          # JSON schemas
  catalog/tasks.yaml               # task and pack mapping used by validators
  catalog/suites.yaml              # curated suites

models/
  <slug>.yaml                      # public model/variant metadata and provenance
  profiles/<profile-id>.yaml       # serving profiles and VRAM estimates/measurements
```

## Rules

- Eval packs, training packs, and recipes are declarative data; execution environments live in the
  validation library.
- Eval pack, pilot, training-pack, and recipe versions are immutable once merged. Fixes create a
  new version directory; PR scope checks reject edits, deletions, or additions inside an existing
  version directory.
- Never commit sealed eval cases or sealed run outputs. Only the commitment belongs in
  `version.lock`.
- Training data must be license-cleared, free of PII, and documented with provenance and hashes.
- Do not train on eval cases; validation checks for prompt overlap.
- Keep content changes in one PR lane: eval (`tuning/evals`, `tuning/pilots`), training
  (`tuning/training-packs`, `tuning/recipes`), model (`models`), run (`tuning/runs`), or withdrawal
  (`tuning/withdrawals`). Eval and training changes must not share a PR.
- `tuning/catalog/**` changes may accompany an eval or training PR only, matching that lane. Docs,
  tests, and validation machinery are maintainer-owned maintenance paths (`.github/**`, `docs/**`,
  `ml/**`, `packages/**`, `scripts/**`, `tuning/schema/**`, and top-level docs/config files); they
  are not part of contributor content PRs and require a PR carrying the
  `maintainer-schema-change` label. See `../CONTRIBUTING.md`.
- Run reports may only add new dev-split files referencing a pack version and model that already
  exist on the target branch. Community PR runs are unverified (`self_reported`) and merge never
  promotes them to `verified`. See [run format](../docs/run-format.md).
- Public URLs in content must be safe HTTPS project URLs
  (`https://github.com/ExemplumLab/...`), not personal GitHub links or contact details.
- Withdrawal records are maintainer-authored and live at `tuning/withdrawals/<slug>.yaml`:
  ```yaml
  schema_version: 1
  target: tuning/evals/<pack>/<version>
  reason: privacy        # privacy | license | safety | correction
  requested_at: 2026-12-21T12:00:00Z
  notes: null
  ```
  `target` must be an existing repository-relative public content path, and withdrawal PRs may
  contain only `tuning/withdrawals/**` files. Do not edit immutable versions to withdraw them and
  never put personal data in withdrawal notes.

## Validation

```sh
uv sync --all-packages
uv run python scripts/validate_content.py
uv run python scripts/preflight_pack.py <pack-directory>
uv run python scripts/check_pr_scope.py --base origin/main
uv run pytest
```

See the root [README](../README.md), [CONTRIBUTING](../CONTRIBUTING.md),
[model format](../docs/model-format.md), and [run format](../docs/run-format.md).
