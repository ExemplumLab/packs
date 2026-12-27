from __future__ import annotations

import base64
import io
import zipfile
from pathlib import Path
from typing import Any

from community_llm_ml.evaluation.envs import create_environment
from community_llm_ml.evaluation.harness import ModelResponse, run_case
from community_llm_ml.evaluation.packs import LoadedPack, PackCase, PackSpec
from community_llm_ml.evaluation.verify import verify_case

INITIAL_DECK = {
    "slides": [
        {"title": "Quarterly review", "body": ["Revenue grew", "Costs held"], "notes": "Intro"},
        {"title": "Next steps", "body": ["Ship pilot", "Measure adoption"], "notes": "Close"},
    ]
}

FINAL_DECK = {
    "slides": [
        {"title": "Next steps", "body": ["Ship pilot", "Measure adoption"], "notes": "Close"},
        {
            "title": "Quarterly review",
            "body": ["Revenue grew 12%", "Costs held flat"],
            "notes": "Lead with margin",
        },
    ]
}

PROTOCOL = {
    "system_prompt": "Edit the slide deck with the office tools.",
    "tools": ["list_slides", "set_slide_text", "set_notes", "move_slide"],
    "max_steps": 6,
    "max_tokens": 512,
    "temperature": 0.0,
    "seed": 1,
}


def make_pack(max_steps: int = 6) -> LoadedPack:
    spec = PackSpec.model_validate(
        {
            "schema_version": 1,
            "id": "office-artifacts",
            "version": "2027-10",
            "title": "Office Artifacts",
            "description": "Edit a slide deck to match a brief.",
            "environment": {"name": "office_artifacts"},
            "protocol": {**PROTOCOL, "max_steps": max_steps},
            "categories": ["mixed"],
            "scoring": {"verifier": "deterministic"},
            "provenance_policy": "authored",
            "split": "dev",
        }
    )
    case = PackCase.model_validate(
        {
            "id": "office-001",
            "category": "mixed",
            "prompt": "Update the deck to the requested final state.",
            "context": {"deck": INITIAL_DECK},
            "expected": {"type": "office_artifact", "slides": FINAL_DECK["slides"]},
            "provenance": {"kind": "authored"},
        }
    )
    return LoadedPack(
        path=Path("."),
        spec=spec,
        cases=[case],
        cases_sha256="0" * 64,
        rubric_sha256="0" * 64,
        pack_sha256="0" * 64,
    )


class ScriptedClient:
    def __init__(self, responses: list[ModelResponse]) -> None:
        self.responses = list(responses)

    def complete(self, messages, tools, *, max_tokens, temperature, seed):  # noqa: ANN001
        return self.responses.pop(0) if self.responses else ModelResponse(content="done")


def tool_call(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    import json

    return {
        "id": f"call_{name}",
        "function": {"name": name, "arguments": json.dumps(arguments or {})},
    }


def make_case(expected: dict[str, Any]) -> PackCase:
    return PackCase.model_validate(
        {
            "id": "office-001",
            "category": "mixed",
            "prompt": "Edit the deck.",
            "context": {"deck": INITIAL_DECK},
            "expected": expected,
            "provenance": {"kind": "authored"},
        }
    )


def test_office_environment_lists_and_edits_deck() -> None:
    env = create_environment("office_artifacts", {"deck": INITIAL_DECK})
    assert [tool["function"]["name"] for tool in env.tools()] == PROTOCOL["tools"]

    listed = env.call("list_slides", {})
    assert [slide["index"] for slide in listed["slides"]] == [1, 2]
    assert listed["slides"][0]["title"] == "Quarterly review"

    updated = env.call(
        "set_slide_text",
        {"index": 1, "title": "Quarterly review", "body": ["Revenue grew 12%", "Costs held flat"]},
    )
    assert updated == {"index": 1, "updated": "text"}
    noted = env.call("set_notes", {"index": 1, "notes": "Lead with margin"})
    assert noted == {"index": 1, "updated": "notes"}
    moved = env.call("move_slide", {"from_index": 2, "to_index": 1})
    assert moved == {"moved": 2, "to_index": 1}

    listed = env.call("list_slides", {})
    assert [slide["title"] for slide in listed["slides"]] == [
        "Next steps",
        "Quarterly review",
    ]
    assert listed["slides"][1]["body"] == ["Revenue grew 12%", "Costs held flat"]
    assert listed["slides"][1]["notes"] == "Lead with margin"


def test_office_environment_rejects_bad_indices_without_crashing() -> None:
    env = create_environment("office_artifacts", {"deck": INITIAL_DECK})
    assert env.call("set_notes", {"index": 99, "notes": "x"})["error"] == "slide_not_found"
    assert env.call("move_slide", {"from_index": 0, "to_index": 1})["error"] == "invalid_index"
    assert env.call("set_slide_text", {"index": 1})["error"] == "invalid_arguments"


def test_run_case_exports_verifiable_ppt_artifact() -> None:
    pack = make_pack()
    env = create_environment("office_artifacts", {"deck": INITIAL_DECK})
    client = ScriptedClient(
        [
            ModelResponse(tool_calls=[tool_call("list_slides")]),
            ModelResponse(
                tool_calls=[
                    tool_call(
                        "set_slide_text",
                        {
                            "index": 1,
                            "title": "Quarterly review",
                            "body": ["Revenue grew 12%", "Costs held flat"],
                        },
                    )
                ]
            ),
            ModelResponse(
                tool_calls=[tool_call("set_notes", {"index": 1, "notes": "Lead with margin"})]
            ),
            ModelResponse(tool_calls=[tool_call("move_slide", {"from_index": 2, "to_index": 1})]),
            ModelResponse(content="Deck updated."),
        ]
    )
    trace = run_case(pack, pack.cases[0], env, client)

    assert trace.error is None
    assert set(trace.artifacts) == {"deck.pptx"}
    raw = base64.b64decode(trace.artifacts["deck.pptx"])
    assert zipfile.is_zipfile(io.BytesIO(raw))
    assert verify_case(pack.cases[0], trace).passed


def test_office_verifier_rejects_wrong_order_and_unexpected_edits() -> None:
    pack = make_pack()
    env = create_environment("office_artifacts", {"deck": FINAL_DECK})
    trace = run_case(pack, pack.cases[0], env, ScriptedClient([ModelResponse(content="done")]))
    assert verify_case(pack.cases[0], trace).passed

    wrong = make_case(
        {
            "type": "office_artifact",
            "slides": [
                {"title": "Next steps", "body": ["Ship pilot"], "notes": "Close"},
                {
                    "title": "Quarterly review",
                    "body": ["Revenue grew 12%", "Costs held flat"],
                    "notes": "Lead with margin",
                },
            ],
        }
    )
    result = verify_case(wrong, trace)
    assert not result.passed
    assert result.failure_mode == "slide_mismatch"


def test_office_verifier_handles_corrupt_and_missing_artifacts() -> None:
    pack = make_pack()
    case = pack.cases[0]

    corrupt = run_case(pack, case, create_environment("office_artifacts", {}), ScriptedClient([]))
    corrupt.artifacts["deck.pptx"] = base64.b64encode(b"not a pptx").decode("ascii")
    result = verify_case(case, corrupt)
    assert not result.passed
    assert result.failure_mode == "invalid_artifact"

    missing = run_case(pack, case, create_environment("office_artifacts", {}), ScriptedClient([]))
    missing.artifacts.clear()
    result = verify_case(case, missing)
    assert not result.passed
    assert result.failure_mode == "missing_artifact"


def test_office_verifier_normalizes_surrounding_whitespace() -> None:
    pack = make_pack()
    env = create_environment("office_artifacts", {"deck": INITIAL_DECK})
    env.call(
        "set_slide_text",
        {
            "index": 1,
            "title": "  Quarterly   review ",
            "body": [" Revenue grew 12% ", "Costs held flat  "],
        },
    )
    env.call("set_notes", {"index": 1, "notes": " Lead   with margin "})
    env.call("move_slide", {"from_index": 2, "to_index": 1})
    trace = run_case(pack, pack.cases[0], env, ScriptedClient([]))

    assert verify_case(pack.cases[0], trace).passed
