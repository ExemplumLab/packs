# Contributing packs

Thanks for helping build a community-owned small-model lab. Contributions are reviewed through
pull requests with automated validation before human review.

## Before you start

- For a new pack idea, open a **Pack proposal** issue first.
- Read [docs/pack-format.md](docs/pack-format.md), [docs/pack-splits.md](docs/pack-splits.md),
  and `tuning/README.md`.
- Never include secrets, personal data, private conversations, sealed eval content, or unlicensed
  material.
- Eval pack versions are immutable once merged; fixes create a new version.
- Keep an eval change and a training-pack change in separate pull requests.

## Evaluation packs

1. Prototype a 10-item pilot under `tuning/pilots/<pack>/<version>/` when the pack is new.
2. Grow a supported pack to 30 dev items under `tuning/evals/<pack>/<version>/` with
   `pack.yaml`, `cases.jsonl`, `rubric.md`, and `version.lock`.
3. Add a scripted fake-client expected-sequence test under `ml/tests/` proving the pack runs
   without a GPU.
4. Run validation and preflight:
   ```sh
   uv sync --all-packages
   uv run python scripts/validate_packs.py
   uv run python scripts/preflight_pack.py tuning/evals/<pack>/<version>
   uv run pytest
   ```
5. Sealed holdouts are maintainer-controlled: do not put sealed cases or sealed run outputs in a
   PR. Only the commitment (`sealed_cases_sha256`, `sealed_count`) belongs in `version.lock`.

## Training packs

1. Add `tuning/training-packs/<pack>/<version>/` with `pack.yaml`, train/validation data (or
   immutable URIs), `version.lock`, and `README.md`.
2. Declare license, provenance, task ids, and data rights. Data must be license-cleared and free of
   PII.
3. Ensure training prompts do not overlap committed eval prompts.
4. Validate:
   ```sh
   uv run python scripts/validate_training_packs.py
   uv run python scripts/preflight_pack.py tuning/training-packs/<pack>/<version>
   uv run pytest
   ```

## Pull request checklist

- [ ] The PR is focused and does not modify an existing merged pack version.
- [ ] Validation, preflight, and tests pass locally.
- [ ] No sealed content, secrets, personal data, or private data is included.
- [ ] License, provenance, and data rights are documented.
- [ ] Eval and training changes are not mixed in one PR.
- [ ] I have reviewed AI-assisted changes and can explain them.

By contributing, you agree your contribution may be distributed under the repository's
Apache-2.0 license and the per-pack license metadata. Report conduct concerns to
`hello@exemplumlab.com`.
