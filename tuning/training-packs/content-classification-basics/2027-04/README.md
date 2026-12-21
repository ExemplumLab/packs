# Content classification basics

Independent synthetic training pack for `intent-content-classification`.

- 450 train / 150 template-held-out validation examples.
- Generated from the task protocol by `scripts/generate_applied_training_packs.py`.
- Not derived from public dev or private sealed eval cases; no eval prompts or fixtures are read.
- Apache-2.0 synthetic data; do not train on Model Index dev or sealed cases.
