# Data Sourcing — Rubric v2026-12

Real-world dataset selection against a deterministic catalogue.

## Categories

- `select` — find the dataset that matches the brief and select it.
- `license` — determine whether the intended use is permitted before selecting.
- `format` — match the required file format.
- `freshness` — match the required update window.

## Scoring

A case passes when the recorded tool-call sequence matches the expected sequence exactly:

- same calls, in the same order;
- expected arguments must be present and equal (search queries are deliberately unconstrained);
- extra tool calls fail the case;
- for commercial-use cases, selecting before checking the licence is an error in the environment
  and will not match the expected sequence.

The final answer is not scored in this version. All checks are deterministic; no LLM judge.

## Provenance

Items derived from a real research task are marked `task-derived` with its id. The rest are
authored against the same real-world patterns.

## Rules

- This pack is immutable once used for a release.
- Do not train on these prompts or use the sealed split for training.
- Do not tune items to make a model look good; publish the honest result.
