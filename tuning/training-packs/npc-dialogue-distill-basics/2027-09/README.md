# NPC dialogue distillation basics

Teacher-labeled single-task NPC dialogue distillation corpus with character cards, story state, fact recall, and interaction boundaries.

- Prompt source: `scripts/build_npc_dialogue_distill_prompts.py` reading `npc-dialogue-basics@2027-09`.
- Teacher recipe/adapter: `npc-dialogue-sft-lora-v1` / adapter `granite-4.1-3b-npc-dialogue-lora` (SHA-256 `13a92aa3a2ff6e9cb3ff55b67a695082fb66efa1e85ad120e95c3bf62cc8fd42`).
- Teacher labeling: `scripts/generate_npc_dialogue_teacher_completions.py` with deterministic dialogue-verifier filtering; only valid submissions are kept.
- Student recipe: `tuning/optimization/npc-dialogue-distill-qwen25-1p5b-v1/recipe.yaml` (Qwen2.5 1.5B LoRA).
- Teacher generation stats: 437 train / 146 validation accepted (model `granite-4.1-3b-npc-dialogue-lora`).
- Apache-2.0 synthetic data; compiled from clean-room Training Packs disjoint from public dev and private sealed eval cases.
