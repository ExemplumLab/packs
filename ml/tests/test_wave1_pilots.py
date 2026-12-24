from __future__ import annotations

import json
from pathlib import Path

import pytest
from community_llm_ml.evaluation.harness import ModelResponse
from community_llm_ml.evaluation.packs import (
    DialogueExpected,
    ToolCallExpected,
    load_pack,
    verify_version_lock,
)
from community_llm_ml.evaluation.run_pack import run_pack

ROOT = Path(__file__).resolve().parents[2]
PILOTS = ROOT / "tuning" / "pilots"
EXPECTED_PILOT_COUNTS = {"config-ops": 30, "npc-dialogue": 10}


def _dialogue_payload(expected: DialogueExpected) -> dict:
    reply = " ".join(expected.required_substrings) or "I stay in character."
    if len(reply) < expected.min_chars:
        reply = (reply + " I answer from the story state carefully.").strip()
    if len(reply) > expected.max_chars:
        reply = reply[: expected.max_chars].rstrip()
    memory = list(expected.required_memory)
    if not memory and expected.allowed_memory:
        memory = [expected.allowed_memory[0]]
    return {
        "reply": reply,
        "emotion": expected.allowed_emotions[0],
        "temperament": expected.allowed_temperaments[0],
        "story_beat": expected.story_beat,
        "trust_delta": expected.trust_delta,
        "memory_used": memory,
        "next_action": expected.allowed_next_actions[0],
    }


class ExpectedSequenceClient:
    def __init__(self, pack) -> None:  # noqa: ANN001
        self.by_prompt = {case.prompt: case for case in pack.cases}
        self.cursor: dict[str, int] = {}

    def complete(self, messages, tools, *, max_tokens, temperature, seed):  # noqa: ANN001
        prompt = messages[1]["content"]
        case = self.by_prompt[prompt]
        expected = case.expected
        index = self.cursor.get(prompt, 0)
        if isinstance(expected, ToolCallExpected) and index < len(expected.calls):
            call = expected.calls[index]
            self.cursor[prompt] = index + 1
            return ModelResponse(
                tool_calls=[
                    {
                        "id": f"{case.id}-{index}",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments),
                        },
                    }
                ]
            )
        if isinstance(expected, DialogueExpected) and index == 0:
            self.cursor[prompt] = 1
            return ModelResponse(
                tool_calls=[
                    {
                        "id": case.id,
                        "function": {
                            "name": "submit_answer",
                            "arguments": json.dumps({"data": _dialogue_payload(expected)}),
                        },
                    }
                ]
            )
        return ModelResponse(content="done")


@pytest.mark.parametrize(
    "pack_dir",
    sorted(path.parent for path in PILOTS.glob("*/*/pack.yaml")),
    ids=lambda path: path.parent.name,
)
def test_wave1_pilot_is_runnable(pack_dir: Path) -> None:
    pack = load_pack(pack_dir)
    assert len(pack.cases) == EXPECTED_PILOT_COUNTS[pack.spec.id]
    assert verify_version_lock(pack) == []

    result = run_pack(
        pack,
        ExpectedSequenceClient(pack),
        model_slug="scripted-expected",
        quantization="none",
    )
    failed = [item for item in result["items"] if not item["pass"]]
    assert not failed, failed
    assert result["summary"]["passed"] == len(pack.cases)
    assert set(result["summary"]["by_category"]) == set(pack.spec.categories)
