# Tuning packs

This directory holds the canonical public packs for ExemplumLab.

```text
tuning/
  evals/<pack>/<version>/          # public Model Index eval packs (dev split only)
    pack.yaml
    cases.jsonl
    rubric.md
    version.lock
  pilots/<pack>/<version>/         # unpublished eval pilots
  training-packs/<pack>/<version>/ # license-cleared training data and locks
  schema/                          # JSON schemas
  catalog/tasks.yaml               # task and pack mapping used by validators
```

## Rules

- Eval packs are declarative data; execution environments live in the validation library.
- Pack versions are immutable once merged.
- Never commit sealed eval cases or sealed run outputs. Only the commitment belongs in
  `version.lock`.
- Training data must be license-cleared, free of PII, and documented with provenance and hashes.
- Do not train on eval cases; validation checks for prompt overlap.
- Keep eval and training changes in separate pull requests.

## Validation

```sh
uv run python scripts/validate_packs.py
uv run python scripts/validate_training_packs.py
uv run python scripts/preflight_pack.py <pack-directory>
```

See the root [README](../README.md) and [CONTRIBUTING](../CONTRIBUTING.md).
