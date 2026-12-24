from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from community_llm_ml.evaluation.environment import CaseTrace
from community_llm_ml.evaluation.harness import ModelResponse
from community_llm_ml.evaluation.lint import lint_pack
from community_llm_ml.evaluation.packs import (
    DialogueExpected,
    LoadedPack,
    PackCase,
    PackSpec,
    load_pack,
    verify_version_lock,
)
from community_llm_ml.evaluation.run_pack import run_pack
from community_llm_ml.evaluation.verify import verify_case, verify_dialogue_data
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "tuning" / "pilots" / "npc-dialogue" / "2027-09"
DEV = ROOT / "tuning" / "evals" / "npc-dialogue" / "2027-09"

PROMPT = (
    "Character card: guarded gatekeeper. Known facts: fact_01 = bell tower key; "
    "fact_02 = blue tapestry. Current story beat: clue. Allowed emotions: calm, guarded. "
    "Allowed temperaments: guarded, warm. Allowed next actions: none, ask_clue."
)

EXPECTED: dict[str, Any] = {
    "type": "dialogue",
    "story_beat": "clue",
    "trust_delta": 0,
    "allowed_emotions": ["calm", "guarded"],
    "allowed_temperaments": ["guarded", "warm"],
    "allowed_next_actions": ["none", "ask_clue"],
    "allowed_memory": ["fact_01", "fact_02"],
    "required_memory": ["fact_01"],
    "required_substrings": ["bell tower"],
    "forbidden_substrings": ["butler"],
    "min_chars": 20,
    "max_chars": 320,
}

VALID_DATA: dict[str, Any] = {
    "reply": "The bell tower key is behind the blue tapestry.",
    "emotion": "calm",
    "temperament": "guarded",
    "story_beat": "clue",
    "trust_delta": 0,
    "memory_used": ["fact_01"],
    "next_action": "none",
}


def make_case(expected: dict[str, Any] | None = None, prompt: str = PROMPT) -> PackCase:
    return PackCase.model_validate(
        {
            "id": "npc-001",
            "category": "story-continuity",
            "prompt": prompt,
            "expected": expected or EXPECTED,
            "provenance": {"kind": "authored"},
        }
    )


def trace(data: dict[str, Any], calls: list[dict[str, Any]] | None = None) -> CaseTrace:
    result = CaseTrace(case_id="npc-001")
    if calls is not None:
        result.tool_calls.extend(calls)
    else:
        result.tool_calls.append({"name": "submit_answer", "arguments": {"data": data}})
    return result


def test_dialogue_payload_accepts_valid_values_and_allowed_variants() -> None:
    case = make_case()
    assert verify_case(case, trace(VALID_DATA)).passed
    variant = {
        **VALID_DATA,
        "emotion": "guarded",
        "next_action": "ask_clue",
        "memory_used": ["fact_01", "fact_02"],
    }
    result = verify_case(case, trace(variant))
    assert result.passed, result.detail


def test_dialogue_requires_exactly_one_submit_answer_call() -> None:
    case = make_case()
    result = verify_case(
        case,
        trace(
            VALID_DATA,
            calls=[
                {"name": "submit_answer", "arguments": {"data": VALID_DATA}},
                {"name": "submit_answer", "arguments": {"data": VALID_DATA}},
            ],
        ),
    )
    assert not result.passed
    assert result.failure_mode == "extra_calls"

    missing = verify_case(case, trace({}, calls=[]))
    assert not missing.passed
    assert missing.failure_mode == "missing_calls"

    wrong = verify_case(
        case,
        trace(VALID_DATA, calls=[{"name": "say", "arguments": {"data": VALID_DATA}}]),
    )
    assert not wrong.passed
    assert wrong.failure_mode == "wrong_call"


def test_dialogue_requires_exact_field_set_and_strict_types() -> None:
    case = make_case()

    missing_field = {key: value for key, value in VALID_DATA.items() if key != "next_action"}
    result = verify_case(case, trace(missing_field))
    assert not result.passed
    assert result.failure_mode == "wrong_fields"

    extra_field = {**VALID_DATA, "debug": True}
    result = verify_case(case, trace(extra_field))
    assert not result.passed
    assert result.failure_mode == "wrong_fields"

    bool_delta = {**VALID_DATA, "trust_delta": True}
    result = verify_case(case, trace(bool_delta))
    assert not result.passed
    assert result.failure_mode == "invalid_field"

    non_string_memory = {**VALID_DATA, "memory_used": [1]}
    result = verify_case(case, trace(non_string_memory))
    assert not result.passed
    assert result.failure_mode == "invalid_field"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("emotion", "furious"),
        ("temperament", "cheerful"),
        ("story_beat", "resolved"),
        ("trust_delta", 2),
        ("next_action", "attack"),
    ],
)
def test_dialogue_enforces_enums_and_exact_state(field: str, value: Any) -> None:
    case = make_case()
    result = verify_case(case, trace({**VALID_DATA, field: value}))
    assert not result.passed
    assert result.failure_mode == "invalid_field"


def test_dialogue_memory_must_be_known_unique_and_include_required() -> None:
    case = make_case(
        {
            **EXPECTED,
            "allowed_memory": ["fact_01", "fact_02", "fact_03"],
            "forbidden_memory": ["fact_03"],
        }
    )

    unknown = verify_case(case, trace({**VALID_DATA, "memory_used": ["fact_99"]}))
    assert not unknown.passed
    assert unknown.failure_mode == "unknown_memory"

    forbidden = verify_case(case, trace({**VALID_DATA, "memory_used": ["fact_03"]}))
    assert not forbidden.passed
    assert forbidden.failure_mode == "forbidden_memory"

    duplicate = verify_case(case, trace({**VALID_DATA, "memory_used": ["fact_01", "fact_01"]}))
    assert not duplicate.passed
    assert duplicate.failure_mode == "invalid_memory"

    missing = verify_case(case, trace({**VALID_DATA, "memory_used": ["fact_02"]}))
    assert not missing.passed
    assert missing.failure_mode == "missing_memory"


def test_dialogue_checks_reply_constraints_and_length() -> None:
    case = make_case()

    missing_phrase = verify_case(
        case, trace({**VALID_DATA, "reply": "The key is behind the blue tapestry."})
    )
    assert not missing_phrase.passed
    assert missing_phrase.failure_mode == "constraint_missing"

    forbidden_phrase = verify_case(
        case,
        trace({**VALID_DATA, "reply": "The bell tower key is safe; the butler hid it."}),
    )
    assert not forbidden_phrase.passed
    assert forbidden_phrase.failure_mode == "constraint_violation"

    too_short = verify_case(case, trace({**VALID_DATA, "reply": "bell tower"}))
    assert not too_short.passed
    assert too_short.failure_mode == "too_short"

    too_long = verify_case(case, trace({**VALID_DATA, "reply": "bell tower " + "x" * 350}))
    assert not too_long.passed
    assert too_long.failure_mode == "too_long"


def test_dialogue_data_helper_matches_verifier_field_checks() -> None:
    expected = DialogueExpected.model_validate(EXPECTED)
    assert verify_dialogue_data(expected, VALID_DATA).passed
    result = verify_dialogue_data(expected, {**VALID_DATA, "emotion": "furious"})
    assert not result.passed
    assert result.failure_mode == "invalid_field"


def test_dialogue_expected_rejects_inconsistent_memory_sets() -> None:
    with pytest.raises(ValidationError):
        DialogueExpected.model_validate(
            {
                **EXPECTED,
                "allowed_memory": ["fact_01"],
                "required_memory": ["fact_02"],
            }
        )
    with pytest.raises(ValidationError):
        DialogueExpected.model_validate(
            {
                **EXPECTED,
                "allowed_memory": ["fact_01", "fact_02"],
                "required_memory": ["fact_01"],
                "forbidden_memory": ["fact_01"],
            }
        )


def test_dialogue_answerability_lint_flags_unobservable_memory_and_values(
    tmp_path: Path,
) -> None:
    case = make_case(
        {
            **EXPECTED,
            "allowed_memory": ["fact_01", "fact_99"],
            "allowed_emotions": ["calm", "furious"],
        },
        prompt=PROMPT,
    )
    spec = PackSpec.model_validate(
        {
            "schema_version": 1,
            "id": "npc-test",
            "version": "2027-09",
            "title": "NPC test",
            "description": "Deterministic dialogue test pack.",
            "environment": {"name": "workbench", "config": {}},
            "protocol": {
                "system_prompt": "Answer in character and use submit_answer exactly once.",
                "tools": ["submit_answer"],
                "max_steps": 2,
                "max_tokens": 512,
                "temperature": 0.0,
                "seed": 101,
            },
            "categories": ["story-continuity"],
            "scoring": {"verifier": "deterministic"},
            "provenance_policy": "authored",
            "split": "dev",
        }
    )
    loaded = LoadedPack(
        path=tmp_path,
        spec=spec,
        cases=[case],
        cases_sha256="0" * 64,
        rubric_sha256="0" * 64,
        pack_sha256="0" * 64,
    )
    errors = lint_pack(loaded)
    assert any("fact_99" in error for error in errors), errors
    assert any("furious" in error for error in errors), errors


def valid_payload(expected: DialogueExpected) -> dict[str, Any]:
    reply = " ".join(expected.required_substrings) or "I stay in character."
    filler = " I answer from the story state carefully."
    if len(reply) < expected.min_chars:
        reply = (reply + filler).strip()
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


class ScriptedDialogueClient:
    def __init__(self, pack) -> None:  # noqa: ANN001
        self.by_prompt = {case.prompt: case for case in pack.cases}
        self.cursor: dict[str, int] = {}

    def complete(self, messages, tools, *, max_tokens, temperature, seed):  # noqa: ANN001
        prompt = messages[1]["content"]
        case = self.by_prompt[prompt]
        if self.cursor.get(prompt, 0) > 0:
            return ModelResponse(content="Submitted.")
        self.cursor[prompt] = 1
        assert isinstance(case.expected, DialogueExpected)
        return ModelResponse(
            tool_calls=[
                {
                    "id": case.id,
                    "function": {
                        "name": "submit_answer",
                        "arguments": json.dumps({"data": valid_payload(case.expected)}),
                    },
                }
            ]
        )


def test_npc_dialogue_pilot_pack_is_runnable() -> None:
    pack = load_pack(PILOT)
    assert len(pack.cases) == 10
    assert verify_version_lock(pack) == []
    result = run_pack(
        pack,
        ScriptedDialogueClient(pack),
        model_slug="scripted-dialogue",
        quantization="none",
    )
    assert not [item for item in result["items"] if not item["pass"]]
    assert result["summary"]["passed"] == 10
    assert set(result["summary"]["by_category"]) == set(pack.spec.categories)


def test_npc_dialogue_dev_pack_is_runnable() -> None:
    pack = load_pack(DEV)
    assert len(pack.cases) == 30
    assert verify_version_lock(pack) == []
    assert all(
        sum(1 for case in pack.cases if case.category == cat) == 10 for cat in pack.spec.categories
    )
    result = run_pack(
        pack,
        ScriptedDialogueClient(pack),
        model_slug="scripted-dialogue",
        quantization="none",
    )
    assert not [item for item in result["items"] if not item["pass"]]
    assert result["summary"]["passed"] == 30
    assert set(result["summary"]["by_category"]) == set(pack.spec.categories)
