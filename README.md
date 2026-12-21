# ExemplumLab Packs

Community-owned evaluation packs and training packs for [ExemplumLab](https://exemplumlab.com).

This repository is the source of truth for public, deterministic Model Index packs and
license-cleared training data. The platform consumes pinned releases from this repository; pack
files are reviewed here through pull requests rather than stored only in the platform database.

## Layout

```text
tuning/
  evals/<pack>/<version>/          # public Model Index evaluation packs
    pack.yaml
    cases.jsonl
    rubric.md
    version.lock
  pilots/<pack>/<version>/         # unpublished eval pilots
  training-packs/<pack>/<version>/ # training data, locks, README
  schema/                          # JSON schemas
  catalog/tasks.yaml               # task and pack mapping used by validators
ml/                                # vendored validation/loading library and tests
packages/content/                  # canonical content validators shared with CI
packages/mcp/                      # public contributor MCP server (community-llm-mcp)
packages/protocol/                 # shared protocol models used by the library
scripts/                           # validation and preflight scripts
docs/                              # pack format and splits documentation
```

## Quick start

Requirements: Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```sh
uv sync --all-packages
uv run python scripts/validate_packs.py
uv run python scripts/validate_training_packs.py
uv run pytest
```

Focused preflight for one pack:

```sh
uv run python scripts/preflight_pack.py tuning/evals/<pack>/<version>
# or
uv run python scripts/preflight_pack.py tuning/training-packs/<pack>/<version>
```

Optional local contributor MCP server for anonymous v3 reads plus read-only validation,
scaffolding, and PR-guide tools (no platform API key or repository write token required):

```sh
uv run --package community-llm-mcp exemplumlab-mcp \
  --api-url http://127.0.0.1:8000 \
  --content-root .
```

See [packages/mcp/README.md](packages/mcp/README.md) for tool details and HTTP mode flags.

## Rules

- Pack versions are immutable once merged. Fixes create a new version.
- Never commit sealed eval cases, sealed run outputs, secrets, personal data, private
  conversations, or unlicensed content. Only sealed commitments/hashes belong in `version.lock`.
- Do not train on dev or sealed eval cases; training packs are checked for eval prompt overlap.
- Eval changes and training-pack changes belong in separate pull requests.
- Every contribution must document provenance, license, and data rights.
- Eval pack sealed holdouts remain maintainer-controlled.

See [CONTRIBUTING.md](CONTRIBUTING.md), [docs/pack-format.md](docs/pack-format.md), and
[docs/pack-splits.md](docs/pack-splits.md).

## Status

Seed migration from the ExemplumLab platform repository (`5e374a2`, 2026-12-21). Model weights
and adapters live on Hugging Face, not in this repository. Questions: `hello@exemplumlab.com`.
