# Logs and incident response distillation basics

Teacher-labeled two-task distillation corpus covering log anomaly explanation and incident root-cause/runbook selection.

- Prompt source: `scripts/build_distill_bundle_prompts.py --bundle logs-incident` reading validated Training Packs (log-anomaly-basics@2027-04, incident-response-basics@2027-04).
- Teacher adapter: `logs-incident-sft-lora-v1` (SHA-256 `06000a6e3a3f991b90d246d09f50b69b72bafb69185a18a41162a4f9a6ee9076`; dev gate passed; sealed gate completed (29/30 counts-only)).
- Teacher labeling: `scripts/generate_teacher_completions.py` with deterministic verifier filtering; only matching `submit_answer` calls are kept.
- Student recipe: `tuning/optimization/logs-incident-distill-qwen25-1p5b-v1/recipe.yaml` (Qwen2.5 1.5B LoRA).
- Teacher generation stats: 900 train / 300 validation accepted (model `logs-incident-teacher`).
- Apache-2.0 synthetic data; compiled from Training Packs that are disjoint from public dev and private sealed eval cases.
