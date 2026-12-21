# Structured Extraction — Rubric v2027-01

Committed pack, grown from a 10-item pilot that passed the discrimination check.

## Categories

- `schema`
- `fields`
- `normalize`
- `missing`

## Scoring

A case passes when the model calls `submit_answer` once with a `data` object that contains the
expected fields. Expected values are a subset match; arrays must match exactly. Extra fields in
the submitted object are ignored. There is no LLM judge.

## Rules

- The prompt is self-contained; no network, no external data.
- Missing values must be `null` and listed under `missing` when the schema asks.
- This pack is immutable once used for a release. Do not train on it or the sealed split.
