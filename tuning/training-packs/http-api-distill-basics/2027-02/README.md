# HTTP API distillation basics training pack

Teacher-labeled HTTP API distillation corpus for the `api-integration` task.

- Prompt source: `scripts/generate_http_api_distill_prompts.py` (800 fresh synthetic prompts: 600 train / 200 held-out-template validation; zero overlap with public or sealed eval prompts).
- Teacher: released `granite-4.1-3b-http-api-lora` specialist (base Granite 4.1 3B revision `c0650403e44e78ec0262dab1c90914c65b196c4e`, adapter SHA-256 `85fbf743d9318deccc057975ac0d01eb0dc9e197148c9153904ef3aa96c6be79`), served with vLLM 0.10.2 and `hermes` tool parser.
- Teacher generation: `scripts/generate_teacher_completions.py` with deterministic verifier filtering. Accepted 598/600 train prompts and 195/200 validation prompts; rejected 7 wrong-data tool calls.
- Student training uses teacher-generated tool calls only; each row has system/user, teacher tool call, tool result, and a post-tool `Submitted.` stop turn.
