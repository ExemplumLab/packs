Each case passes only when the model makes exactly one `submit_answer` call with the
required seven-field object and satisfies the case's deterministic dialogue constraints:
allowed emotion, temperament, story beat, trust delta, next action, known/required/forbidden
memory facts, reply length, and required/forbidden reply phrases. No LLM judge is used.
