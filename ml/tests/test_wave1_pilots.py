from __future__ import annotations

import json
from pathlib import Path

import pytest
from community_llm_ml.evaluation.harness import ModelResponse
from community_llm_ml.evaluation.packs import ToolCallExpected, load_pack, verify_version_lock
from community_llm_ml.evaluation.run_pack import run_pack

ROOT = Path(__file__).resolve().parents[2]
PILOTS = ROOT / "tuning" / "pilots"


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
        return ModelResponse(content="done")


@pytest.mark.parametrize(
    "pack_dir",
    sorted(path.parent for path in PILOTS.glob("*/*/pack.yaml")),
    ids=lambda path: path.parent.name,
)
def test_wave1_pilot_is_runnable(pack_dir: Path) -> None:
    pack = load_pack(pack_dir)
    assert len(pack.cases) == 30, "the revised config-ops pilot is 30 items"
    assert verify_version_lock(pack) == []

    result = run_pack(
        pack,
        ExpectedSequenceClient(pack),
        model_slug="scripted-expected",
        quantization="none",
    )
    failed = [item for item in result["items"] if not item["pass"]]
    assert not failed, failed
    assert result["summary"]["passed"] == 30
    assert set(result["summary"]["by_category"]) == set(pack.spec.categories)
