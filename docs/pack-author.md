# Pack author guide

Status: Current  
Last updated: 2026-12-17  
Verified against: working tree

This guide takes you from an empty directory to a validated pack that CI can run without a GPU.
For contribution rules and the current/planned submission flow, see
[contributing packs](../contributing/packs.md) and [running evals](../contributing/running-evals.md).

## 1. Pick an environment

Existing environments live in `ml/src/community_llm_ml/evaluation/envs/`:

| Environment | Use for |
|---|---|
| `workbench` | Prompt → JSON/tool submission using `submit_answer`; used by pilots and one-turn packs |
| `agent_ops` | Service operations: tool calls, multi-step work, recovery, diagnosis |
| `data_sourcing` | Dataset selection, licences, formats, freshness |
| `office_artifacts` | Deterministic tool-driven editing of slide decks; verifier reopens the exported `.pptx` artifact |

If the task needs a new deterministic world, add an `Environment` subclass, a fixture under
`envs/fixtures/`, registration in `envs/__init__.py`, and unit tests. Fixtures belong with the
environment, not the pack.

## 2. Pilot first (10 items)

Before authoring a full pack, create a 10-item pilot under
`tuning/pilots/<pack>/<version>/` (current versions use `2027-02`). Back a one-turn JSON answer
pack with the shared `workbench` environment. Run three diverse models — for example Granite 4.1
3B, Qwen3 4B, and Qwen2.5 3B — and apply the portfolio rule: keep when mean pass is 30–85% and
spread is at least 20 points; revise if clustered/saturated; drop if nobody clears 20%.

Pilots are public tree content but unpublished and never enter the index. Only survivors move to
`tuning/evals/`. See the [benchmark portfolio](../plans/model-index/benchmark-portfolio.md) and
[wave-1 pilot](../plans/model-index/wave1-pilot.md).

```bash
# Example: run a pilot without publishing (pack-root points at tuning/pilots)
just index-run-matrix --pack-root tuning/pilots --packs config-ops \
  --models granite-4.1-3b --output-dir runs/pilots
```

`config-ops` remains at `tuning/pilots/config-ops/2027-02/` until its discrimination check passes.

## 3. Create the public pack directory

```bash
mkdir -p tuning/evals/my-pack/2027-02
```

Create `pack.yaml`, `cases.jsonl`, and `rubric.md`. The normative schema is
[pack format](pack-format.md). Start with the surviving pilot items and grow to 30
across at least three categories. Categories should map to distinct skills, not difficulty labels.

## 4. Write cases

Rules of thumb:

- The prompt alone should make the required output vocabulary clear.
- Every fact must be derivable from the environment fixture.
- Expected tool calls should be the shortest correct path, in a deterministic order.
- Prefer `tool_call` when the tool sequence is the answer; use `json` when the final structured
  answer is the product.
- Include traps (wrong licence, keyword match, empty account) but make them unambiguous.
- Do not include a case that needs live RPC, the clock, or an LLM judge.

Example:

```json
{"id":"ds-001","category":"select","prompt":"Find an openly licensed dataset of individual tree points for Porto. Select it.","context":{"use":"research"},"expected":{"type":"tool_call","calls":[{"name":"search_datasets","arguments":{}},{"name":"pick_dataset","arguments":{"id":"osm-porto-trees"}}]},"provenance":{"kind":"authored"},"difficulty":"easy"}
```

## 5. Validate and lint

For fast feedback on just your pack:

```bash
just preflight-pack tuning/evals/my-pack/2027-02
```

Then run the repository checks:

```bash
just validate-packs
```

This checks schema, hashes, categories, tools, and the sealed-content rule. It also runs the static
answerability lint on the latest version of each pack (expected sequences fit the step budget,
non-recovery calls do not error, hidden fixture ids are observable, prompts are not near-duplicates).
Run only the lint test to iterate faster:

```bash
pytest -q ml/tests/test_answerability.py
```

The lint is conservative; newer/older historical versions are not rewritten. Regenerate the lock
after any case/rubric edit:

```bash
uv run python - <<'PY'
from pathlib import Path
from community_llm_ml.evaluation.packs import load_pack, write_version_lock
pack = load_pack(Path("tuning/evals/my-pack/2027-02"))
write_version_lock(pack)
PY
```

## 6. Prove it runs

Add a scripted expected-sequence test in `ml/tests/test_my_pack.py` (copy an existing pack test).
The fake client returns each expected call in order, so a pass proves the environment, verifier,
and pack agree. No model or GPU is involved. Because `ml/**` is maintainer-owned machinery, the
test must be added in a separate maintainer-approved machinery PR or in a PR carrying the
`maintainer-schema-change` label; do not mix `ml/**` into an unlabeled content-lane PR.

```bash
uv run pytest -q ml/tests/test_my_pack.py
```

## 7. Record a real run (GPU)

Serve with the pinned [lineup](../index/lineup.md) rules (bf16, vLLM 0.10.2, `hermes` parser for
Granite 4.1; no `granite4` parser), then run:

```bash
just pack-run \
  --pack tuning/evals/my-pack/2027-02 \
  --base-url http://127.0.0.1:8000/v1 \
  --model ibm-granite/granite-4.1-3b \
  --model-slug granite-4.1-3b \
  --revision <pinned-commit> \
  --quantization bf16 \
  --output runs/my-pack-granite.json
```

Read failures honestly. Fix a broken item with a new pack version; never rewrite the rubric to
match a model.

## 8. Seal the release gate

Author 5–10 private cases with fresh ids and build the sealed pack:

```bash
just pack-seal \
  --pack tuning/evals/my-pack/2027-02 \
  --source /private/sealed/my-pack.jsonl \
  --output /private/sealed/my-pack-2027-02
```

Commit only the updated `version.lock` commitment. Never commit sealed cases or sealed run output;
sealed outputs are counts-only and are not stored in the registry currently. See
[pack splits](pack-splits.md) and the
[sealed gate runbook](../runbooks/sealed-gate.md).

## 9. Publish

Create the model in `index_models`, publish the run, and rebuild the snapshot. See
[index publishing](../protocols/index-publish.md) and the
[index publish runbook](../runbooks/index-publish.md). The current publish path is admin-only.

## Checklist

- [ ] 30 cases across at least three categories.
- [ ] Every expected call uses a declared tool.
- [ ] Traps are unambiguous and derivable.
- [ ] `just validate-packs` green (includes answerability lint).
- [ ] Fake-client test green.
- [ ] Rubric states no LLM judge and fixture limits.
- [ ] Sealed set authored privately; only commitment committed.
- [ ] Honest GPU run recorded before publishing.
