# community-llm-mcp

Public contributor MCP server for ExemplumLab. It provides anonymous v3 analysis reads plus
local, read-only validation, scaffolding, and contribution-guide tools for a content checkout.
It needs no platform API key and holds no repository write credentials; fork, branch, commit,
push, and pull-request actions use your own `git`/`gh` login.

## Installation and run

Run from a checkout of the public content repository (`ExemplumLab/packs`):

```sh
uv sync --all-packages
uv run --package community-llm-mcp exemplumlab-mcp \
  --api-url http://127.0.0.1:8000 \
  --content-root .
```

The default transport is stdio, which is suitable for MCP clients. Local HTTP mode defaults to
`127.0.0.1:8765` and accepts only localhost origins unless additional origins are explicitly
allowed:

```sh
uv run --package community-llm-mcp exemplumlab-mcp \
  --transport http \
  --host 127.0.0.1 \
  --port 8765 \
  --allowed-origin http://localhost:3000 \
  --api-url http://127.0.0.1:8000 \
  --content-root .
```

Useful options: `--content-root` (default `.`), `--docs-root` (default `<content-root>/docs`),
`--allowed-origin` (repeatable), and `--verbose`.

## Tools

### Public v3 analysis (anonymous reads)

`list_tasks`, `get_task`, `list_models`, `get_model`, `get_model_runs`, `list_packs`, `get_pack`,
`get_pack_cases`, `get_pack_case`, `list_training_packs`, `get_training_pack`, `list_recipes`,
`get_recipe`, `get_recipe_manifest`, `list_suites`, `get_leaderboard`, `search`, and
`get_agent_manifest`. Responses preserve verification `state` and `source` so agents can
distinguish verified platform records from unverified community pull-request submissions.

### Validation and scaffolding (local, read-only)

- `validate_contribution(kind, path)` validates a relative POSIX path under the configured content
  root using the same canonical validators as content CI. `kind` is one of `eval_pack`,
  `training_pack`, `recipe`, `model`, `run`, or `withdrawal`, and `path` must exist and match the
  kind prefix (`tuning/evals`, `tuning/training-packs`, `tuning/recipes`, `models`, `tuning/runs`,
  `tuning/withdrawals`). Absolute paths, `..` traversal, and symlink escapes are rejected with a
  tool error. Returns a JSON ValidationReport (`ok`, `errors`, `warnings`).
- `scaffold_contribution(kind, id, version=None)` returns `{"files": {relative_path: content}}`
  templates for a new contribution without writing any files. `id` and `version` formats are
  validated; versions are `YYYY-MM`; recipe ids are `<model>/<task>` and run ids are
  `<pack>/<model>` (or `<pack>/<version>/<model>`). If the target path already exists, the tool
  returns a tool error containing `already exists` and never overwrites or mutates the checkout.
- `get_contribution_guide()` returns concise markdown with fork/PR steps, the local validation
  commands, the PR checklist, `git`/`gh` GitHub-auth instructions, and the verification policy.

## PR workflow and verification

Public content changes go through pull requests to
[https://github.com/ExemplumLab/packs](https://github.com/ExemplumLab/packs). Authenticate with
your own GitHub account (`gh auth login` or SSH keys), keep one content lane per PR, and never
commit sealed content, sealed outputs, secrets, personal data, or credentials.

Merged community run reports remain unverified (`state: self_reported`,
`source: community_pr`) until a platform admin verifies them through the platform admin workflow.
Merging a pull request never promotes a run to `verified`. Admin verification, denylist, and
ingestion operations are not exposed through this MCP server.

## Development

```sh
cd packs
uv run pytest packages/mcp/tests
```

Content validation for the whole repository:

```sh
uv run python scripts/validate_content.py
```

See [CONTRIBUTING.md](../../CONTRIBUTING.md) and [docs/](../../docs/) for content formats and
repository rules.
