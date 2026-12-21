from __future__ import annotations

import json
from pathlib import Path

from community_llm_ml.evaluation.harness import ModelResponse
from community_llm_ml.evaluation.packs import ToolCallExpected, load_pack
from community_llm_ml.evaluation.run_pack import run_pack

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "tuning" / "evals" / "agent-ops" / "2027-02"


class ExpectedSequenceClient:
    """A deterministic stand-in model that emits each case's expected tool calls."""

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
        return ModelResponse(content="done")


def test_agent_ops_pack_is_runnable_and_all_expected_paths_pass() -> None:
    pack = load_pack(PACK)
    result = run_pack(
        pack,
        ExpectedSequenceClient(pack),
        model_slug="scripted-expected",
        quantization="none",
    )
    failed = [item for item in result["items"] if not item["pass"]]
    assert not failed, failed
    assert result["summary"]["passed"] == 30
    assert result["summary"]["total"] == 30
    assert result["summary"]["by_category"] == {
        "tool-call": {"passed": 8, "total": 8},
        "multi-step": {"passed": 8, "total": 8},
        "recovery": {"passed": 7, "total": 7},
        "diagnosis": {"passed": 7, "total": 7},
    }
