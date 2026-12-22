# Documents and redaction distillation basics

Teacher-labeled two-task distillation corpus covering document extraction and PII detection/redaction.

- Prompt source: `scripts/build_distill_bundle_prompts.py --bundle documents-redaction` reading validated Training Packs (document-extraction-basics@2027-04, pii-redaction-basics@2027-04).
- Teacher adapter: `documents-redaction-sft-lora-v1` (SHA-256 `b232c62c11ae1d24dfe8994c5e0e729b4fbad825fe5b2fc2264d288711b3f278`; dev gate passed; sealed gate completed (19/25 counts-only)).
- Teacher labeling: `scripts/generate_teacher_completions.py` with deterministic verifier filtering; only matching `submit_answer` calls are kept.
- Student recipe: `tuning/optimization/documents-redaction-distill-qwen25-1p5b-v1/recipe.yaml` (Qwen2.5 1.5B LoRA).
- Teacher generation stats: 900 train / 201 validation accepted (model `documents-redaction-teacher`).
- Apache-2.0 synthetic data; compiled from Training Packs that are disjoint from public dev and private sealed eval cases.
