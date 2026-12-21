# Contributing packs

Thanks for helping build a community-owned small-model lab. All public content is contributed
through GitHub pull requests in this repository and checked by data-only validation before human
review. Contributions are accepted under the repository's Apache-2.0 license and per-content
license metadata.

## Repository layout

```text
tuning/
  evals/<pack>/<version>/          # public Model Index evaluation packs (dev split)
  pilots/<pack>/<version>/         # unpublished eval pilots
  training-packs/<pack>/<version>/ # license-cleared training data and locks
  recipes/<model>/<task>/<version>/# public tuning recipes and manifests
  runs/<pack>/<version>/<model>/<run_sha256>.json
  withdrawals/<slug>.yaml          # maintainer-authored withdrawal records
  schema/                          # content JSON schemas (maintainer-owned)
  catalog/tasks.yaml               # task taxonomy and pack mapping
  catalog/suites.yaml              # curated suites
models/
  <slug>.yaml                      # public model/variant metadata and provenance
  profiles/<profile-id>.yaml       # serving profiles and VRAM estimates/measurements
```

## Before you start

- You do not need a maintainer invitation or a platform account. Fork the public repository, use
  your own Git/GitHub login, and open a pull request from your fork.
- For a new eval pack idea, open a **Pack proposal** issue first.
- Read [docs/pack-format.md](docs/pack-format.md), [docs/pack-splits.md](docs/pack-splits.md),
  [docs/run-format.md](docs/run-format.md), [docs/model-format.md](docs/model-format.md), and
  `tuning/README.md`.
- Never include secrets, credentials, personal data, private conversations, sealed eval content,
  sealed run outputs, or unlicensed material. Public content uses safe HTTPS project URLs only
  (`https://github.com/ExemplumLab/...`), not personal GitHub links or contact details.
- Merged eval, training-pack, and recipe versions are immutable. Fixes create a new version; do not
  edit, delete, or add files inside an existing version directory.
- Withdrawal records under `tuning/withdrawals/` are append-only: add a new record and never edit,
  rename, or delete an existing one.
- Keep content lanes separate: an eval change, a training/recipe change, a model change, a run
  report, and a withdrawal must be in separate pull requests.

## Pull request workflow

1. Fork `ExemplumLab/packs` and create a branch from `main`.
2. Change content in **one** lane:
   - **eval**: `tuning/evals/**` or `tuning/pilots/**`;
   - **training**: `tuning/training-packs/**` or `tuning/recipes/**`;
   - **model**: `models/**`;
   - **run**: `tuning/runs/**` (new run files only);
   - **withdrawal**: `tuning/withdrawals/**` (maintainer-authored).
3. Run the local checks:
   ```sh
   uv sync --all-packages
   uv run python scripts/validate_content.py
   uv run python scripts/check_pr_scope.py --base origin/main
   uv run pytest
   ```
4. Open the pull request using the template. CI runs from the checked-out PR with **no
   repository secrets** and a read-only token. It runs pinned GitHub Actions, locked dependencies,
   `scripts/validate_content.py`, the PR-scope check on `pull_request` events, and `pytest`.
   Fork pull-request runs receive no secrets and never run untrusted content against live services
   or credentialed systems.
5. Address review from the path owners in `.github/CODEOWNERS`. Merging is restricted to
   maintainers; PR authors cannot self-merge. For eval pack and run PRs, maintainers also run the
   platform's private sealed/overlap check before merging because public fork CI cannot see the
   private sealed corpus. The same check runs again at platform ingestion with an operator-supplied
   existing `--sealed-dir` (missing or empty directories fail closed): dev eval prompts/ids, run
   report items/details, and training-pack or recipe datasets are checked against the private
   sealed corpus without echoing sealed prompts or ids in errors. Public CI without `--sealed-dir`
   cannot prove absence of sealed overlap; pattern checks only reject sealed markers/paths.

### Scope rules and protected files

`scripts/check_pr_scope.py` enforces the lane rules on every pull request:

- A PR may contain changes from only one content lane.
- `tuning/catalog/**` changes may only accompany an eval or training PR (not a model, run, or
  withdrawal PR, and not a PR that mixes eval and training). Open catalog changes in the same lane
  as the content they describe.
- Run PRs may contain only new `tuning/runs/**` files. Withdrawal PRs may contain only new
  `tuning/withdrawals/**` files; modifying, renaming, or deleting an existing record is rejected.
- Maintainer-owned maintenance paths — `.github/**`, `docs/**`, `ml/**`, `packages/**`,
  `scripts/**`, `tuning/schema/**`, `CONTRIBUTING.md`, `README.md`, `tuning/README.md`,
  `CODE_OF_CONDUCT.md`, `LICENSE`, `SECURITY.md`, `.gitignore`, `pyproject.toml`, and `uv.lock` —
  are not part of contributor content PRs. CI requires the `maintainer-schema-change` label for
  changes to those paths, and CODEOWNERS requires maintainer review. Maintainers can update docs,
  templates, validators, tests, and schemas in a labeled PR; contributors should open an issue or
  ask a maintainer to make the change.

Validator, test, workflow, and schema files must not be changed by contributor content PRs. If you
believe a validator has a gap or docs need an update, open an issue or a separate
maintainer-approved machinery PR carrying the `maintainer-schema-change` label.

## Evaluation packs

1. Prototype a 10-item pilot under `tuning/pilots/<pack>/<version>/` when the pack is new.
2. Grow a supported pack to 30 dev items under `tuning/evals/<pack>/<version>/` with
   `pack.yaml`, `cases.jsonl`, `rubric.md`, and `version.lock`.
3. Add a scripted fake-client expected-sequence test under `ml/tests/` proving the pack runs
   without a GPU. Because `ml/**` is maintainer-owned machinery, contribute that test either in a
   separate maintainer-approved machinery PR carrying the `maintainer-schema-change` label, or
   coordinate with maintainers so it is added only under that label; do not mix `ml/**` into an
   unlabeled content-lane PR.
4. Run validation and preflight:
   ```sh
   uv sync --all-packages
   uv run python scripts/validate_content.py
   uv run python scripts/preflight_pack.py tuning/evals/<pack>/<version>
   uv run python scripts/check_pr_scope.py --base origin/main
   uv run pytest
   ```
5. Sealed holdouts are maintainer-controlled: do not put sealed cases or sealed run outputs in a
   PR. Only the commitment (`sealed_cases_sha256`, `sealed_count`) belongs in `version.lock`.

## Training packs and recipes

1. Add `tuning/training-packs/<pack>/<version>/` with `pack.yaml`, train/validation data (or
   immutable URIs), `version.lock`, and `README.md`, or add a public recipe under
   `tuning/recipes/<model>/<task>/<version>/` with `recipe.yaml` and `manifest.lock`.
2. Declare license, provenance, task ids, and data rights. Data must be license-cleared and free of
   PII. Recipes must be public and reference existing models and catalog tasks.
3. Ensure training prompts do not overlap committed eval prompts.
4. Validate:
   ```sh
   uv run python scripts/validate_content.py
   uv run python scripts/preflight_pack.py tuning/training-packs/<pack>/<version>
   uv run python scripts/check_pr_scope.py --base origin/main
   uv run pytest
   ```

## Model metadata and serving profiles

Add public model metadata under `models/<slug>.yaml` and serving profiles under
`models/profiles/<profile-id>.yaml` in a model-lane PR. Model weights and adapters stay on Hugging
Face; do not commit artifacts, and do not include personal GitHub links or contact details. See
[docs/model-format.md](docs/model-format.md) for the fields, URL policy, variant rules, and
validation.

## Run reports

Community run reports are added as new files at
`tuning/runs/<pack>/<version>/<model>/<run_sha256>.json` in a run-only PR. The referenced dev pack
version and model YAML must already exist on the target branch, the filename hash must match the
canonical run hash, summaries and categories must be internally consistent, partial/sealed runs
are rejected, and duplicate run hashes are rejected. Run reports from pull requests are unverified
community content (`self_reported`); merge and PR checks never promote a run to `verified`. See
[docs/run-format.md](docs/run-format.md).

## Withdrawals

Withdrawal records are maintainer-authored records under `tuning/withdrawals/<slug>.yaml`. They
retract public content from the platform index without editing or deleting immutable merged
versions. A record has:

```yaml
schema_version: 1
target: tuning/evals/<pack>/<version>  # existing repository-relative public content path
reason: privacy                       # privacy | license | safety | correction
requested_at: 2026-12-21T12:00:00Z    # ISO-8601 timestamp
notes: null                           # optional; never include personal data
```

Open a withdrawal PR in the withdrawal lane only, or report a privacy, license, or safety concern
to maintainers through a repository issue (or the private channel in `SECURITY.md` for security
issues). Withdrawal PRs are append-only: add a new record; modifying, renaming, or deleting an
existing record is rejected because platform ingestion retains withdrawn targets and treats removal
as non-retraction. Do not publish personal data in the record or issue.

## Local validation and contributor MCP

In addition to the repository scripts and tests, the public content checkout includes a
read-only contributor MCP server (`community-llm-mcp` under `packages/mcp/`). It requires no
platform API key or repository write credentials and never writes to your checkout:

```sh
uv sync --all-packages
uv run --package community-llm-mcp exemplumlab-mcp \
  --api-url http://127.0.0.1:8000 \
  --content-root .
```

Its local helpers are:

- `validate_contribution(kind, path)` — validate a relative path under the content root with
  the same validators as CI; absolute paths, `..` traversal, and symlink escapes are rejected.
- `scaffold_contribution(kind, id, version)` — return template files in memory without writing
  them; refuses targets that already exist. Recipe ids use `<model>/<task>` and run ids use
  `<pack>/<model>` with the pack version.
- `get_contribution_guide()` — concise PR checklist, fork/branch steps, validation commands,
  `git`/`gh` GitHub-auth instructions, and verification policy.

Merged community run reports remain unverified (`self_reported` / `community_pr`) until a
platform admin verifies them; merging a PR never marks a run verified. `uv run pytest` includes
the package tests under `packages/mcp/tests`. See
[packages/mcp/README.md](packages/mcp/README.md) for installation, stdio, and HTTP mode details.

## Pull request checklist

- [ ] The PR is focused, in one content lane, and does not modify an existing merged version.
- [ ] Content validation, PR scope check, and tests pass locally.
- [ ] No sealed content, secrets, personal data, or private data is included.
- [ ] License, provenance, and data rights are documented.
- [ ] Public URLs are project URLs only.
- [ ] `tuning/catalog` changes accompany the same eval or training lane; docs/tests/machinery
      changes are left to maintainers or made only in a `maintainer-schema-change` labeled PR.
- [ ] Community run reports are not marked verified.
- [ ] I have reviewed AI-assisted changes and can explain them.

By contributing, you agree your contribution may be distributed under the repository's
Apache-2.0 license and the per-pack license metadata. Report conduct concerns as described in
`CODE_OF_CONDUCT.md`.
