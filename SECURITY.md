# Security Policy

## Reporting a vulnerability

Do not open a public issue for a security problem, and never include secrets, sealed eval cases,
private prompts, or personal data in a report.

Use GitHub's private vulnerability reporting for this repository (Security → Report a
vulnerability). If private reporting is unavailable, contact `hello@exemplumlab.com`.

## Scope

In scope for this repository:

- accidental committed secrets or private/sealed pack content;
- malicious or unsafe pack content, fixture code, or validation tooling;
- dependency or workflow supply-chain issues;
- prompt-contamination or provenance-integrity bypasses in pack validation.

Model outputs and benchmark scores are research measurements rather than security guarantees; report
concrete platform or validation bypasses instead.

This is a volunteer beta project and does not offer a bug bounty.
