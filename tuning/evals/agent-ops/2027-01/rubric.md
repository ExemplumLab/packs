# Agent Ops — Rubric v2027-01

Operating a small service through tools against a deterministic synthetic snapshot (accounts,
items, events). No network, no payments, no clock.

## Categories

- `tool-call` — choose the right tool and exact arguments for one step.
- `multi-step` — chain dependent calls: find, decide, act, verify.
- `recovery` — read an error and retry correctly, or stop when the error is terminal.
- `diagnosis` — read event history, identify the cause, and record or apply the fix.

## Scoring

A case passes when the recorded tool-call sequence matches the expected sequence exactly:

- same calls, in the same order, same tool names;
- expected arguments must be present and equal (a subset match);
- extra tool calls fail the case;
- the final message is not scored; every answer is an action or a read.

All checks are deterministic. There is no LLM judge.

## Rules

- The fixture is synthetic; ids, owners, and events are fixed.
- A closed item can be reopened but its owner cannot be changed.
- `rate_limit_once` and `conflict_once` contexts make the first update retryable; a second
  identical call succeeds.
- This pack is immutable once used for a release. Do not train on it or the sealed split.
