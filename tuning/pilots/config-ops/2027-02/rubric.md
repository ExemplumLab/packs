# Config Ops — Rubric v2027-02

Revised 30-item pilot: multi-file and chained-precedence cases. Stays private until it passes the discrimination check.

## Categories

- `detect`
- `patch`
- `precedence`
- `compose`

## Scoring

A case passes when the model calls `submit_answer` once with a `data` object that contains the
expected fields. Expected values are a subset match; arrays must match exactly. Extra fields in
the submitted object are ignored. There is no LLM judge.

## Rules

- The prompt is self-contained; no network, no external data.
- Missing values must be `null` and listed under `missing` when the schema asks.
- Pilot content; do not train on it.
