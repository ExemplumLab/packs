# Pack splits and the sealed release gate

A pack has two splits:

- **dev** — public, committed under `tuning/evals/<pack>/<version>/`. Used for development,
  dashboards, and the public index run.
- **sealed** — private, authored separately for the release gate. Never committed. Used to answer
  "does this result hold on cases the model builder could not see?"

Only the commitment to the sealed split is public.

## Why a separate authored set

The sealed split is **not** a deterministic sample of the dev cases. Sampling dev cases would
reuse items the model may have seen during training or tuning, so a high sealed score would not
mean much. Instead, each pack's sealed split is a small, separately authored set (5–10 items) that
tests the same categories and protocol with fresh prompts and fixtures.

Consequences:

- writing the sealed set is part of the pack author's job, not a build step;
- the sealed set can be written once and then frozen for the release;
- the dev pack stays untouched when the sealed split is built.

## Storage

Keep sealed packs outside the public tree, for example:

```
/private/model-commons-sealed/agent-ops-2027-02/
  pack.yaml          # same spec, split: sealed
  cases.jsonl        # private authored cases
  rubric.md          # copy of the public rubric
  version.lock
```

A private repository or an encrypted volume is fine. Do **not** commit sealed `pack.yaml` or
`cases.jsonl`, and do not let CI cache the private directory.

The public repository only contains, in the dev pack's `version.lock`:

```yaml
sealed_cases_sha256: <sha256 of the sealed cases.jsonl>
sealed_count: <number of sealed cases>
```

## Building a sealed split

1. Author 5–10 cases in the normal `cases.jsonl` shape, with ids that do not collide with the dev
   pack and categories/tools that exist in the pack spec.
2. Build the private pack and update the public commitment:

   ```bash
   python scripts/build_sealed_split.py \
     --pack tuning/evals/agent-ops/2027-02 \
     --source /private/sealed/agent-ops.jsonl \
     --output /private/sealed/agent-ops-2027-02
   ```

   `--dry-run` validates the source and prints the commitment without writing anything.
   `--force` overwrites a non-empty output directory.

3. Commit only the updated public `version.lock`. The builder refuses to write sealed output under
   `tuning/evals/`.

The builder checks the case count, category and tool references, duplicate ids, and collisions
with dev ids. It writes the private pack, writes a private `version.lock`, and then updates the
public commitment.

## Current commitments

| Pack | Version | Sealed cases | Notes |
|---|---|---:|---|
| `agent-ops` | 2027-02 | 5 | Repaired version; commitment added after the 2027-01 gate |
| `data-sourcing` | 2027-02 | 5 | Repaired version; commitment added after the 2027-01 gate |
| `agent-ops` | 2027-01 | 5 | Historical version; frozen for the first gate |
| `structured-extraction` | 2027-01 | 5 | Frozen for the first gate |
| `semantic-match` | 2027-01 | 5 | Frozen for the first gate |
| `log-parsing` | 2027-01 | 5 | Frozen for the first gate |
| `http-api` | 2027-01 | 5 | Frozen for the first gate |
| `planning` | 2027-01 | 5 | Frozen for the first gate |

`data-sourcing` 2026-12 has no sealed split. The six `2027-01` commitments were authored separately
from the dev cases and frozen before the first internal gate run on 2026-12-17. The `config-ops`
pilot has no sealed commitment and is not part of the public gate.

## Running the sealed gate

```bash
python -m community_llm_ml.evaluation.run_pack \
  --pack tuning/evals/agent-ops/2027-02 \
  --sealed /private/sealed/agent-ops-2027-02 \
  --base-url http://127.0.0.1:8000/v1 \
  --model <served-model> --model-slug <slug> \
  --output /private/runs/agent-ops-sealed.json
```

The runner:

- refuses a dev pack passed as `--sealed`, or a sealed pack run without `--sealed`;
- checks the sealed pack's id/version against the public pack;
- checks the sealed `cases.jsonl` hash and count against the public commitment;
- records `pack.split: "sealed"` in the run.

`run_pack(..., split=...)` also refuses to label a run with a split that differs from the pack's
declared split, so a dev number cannot be published as a sealed number.

## Publication

- Public index rows use dev runs only.
- Sealed runs are an internal release gate. They are not published to `/v1/index` and are not
  stored in the run registry currently; the public API rejects `split != "dev"`. Keep sealed run
  files with the private sealed pack.
- Sealed outputs are counts-only in any private status note; never commit sealed run files, prompts,
  or case details, and never paste them into issues or PRs.
- A change to sealed cases requires rebuilding the commitment and invalidates the previous gate
  result. Treat a sealed set like a released test set: freeze it for the release.
