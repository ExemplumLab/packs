# Ops JSON bundle distillation basics

Teacher-labeled multi-task distillation corpus covering structured extraction, semantic routing, log parsing, HTTP API recovery, and task planning.

- Prompt source: `scripts/build_distill_bundle_prompts.py --bundle ops-json` reading validated Training Packs (structured-extraction-basics@2027-04, semantic-routing-basics@2027-02, log-parsing-basics@2027-02, http-api-basics@2027-02, planning-basics@2027-02).
- Teacher adapter: `granite-4.1-3b-ops-json-lora` (SHA-256 `b73ad6812051b3de0ecd2921153ae8764de89206302ea2ac037eee3be8c83d15`; released (Hugging Face v1)).
- Teacher labeling: `scripts/generate_teacher_completions.py` with deterministic verifier filtering; only matching `submit_answer` calls are kept.
- Student recipe: `tuning/optimization/ops-json-distill-qwen25-1p5b-v1/recipe.yaml` (Qwen2.5 1.5B LoRA).
- Teacher generation stats: 2134 train / 686 validation accepted (model `ops-json-teacher`).
- Apache-2.0 synthetic data; compiled from Training Packs that are disjoint from public dev and private sealed eval cases.
