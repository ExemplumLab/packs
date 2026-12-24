"""Static answerability checks for Model Index packs.

These checks catch the most common pack-authoring failures without needing a model:
- expected sequences longer than the protocol step budget;
- expected sequences that return errors outside recovery categories;
- hidden fixture facts (for example dataset/item ids) used before the model can observe them;
- duplicate prompts;
- prompt vocabulary that is not observable from the prompt, tool schemas, or earlier calls.

The lint is intentionally conservative. It executes each expected sequence against a fresh
deterministic environment, so it also verifies that the environment and expected calls agree.
"""

from __future__ import annotations

import json
import re
from typing import Any

from community_llm_ml.evaluation.envs import create_environment
from community_llm_ml.evaluation.packs import (
    DialogueExpected,
    JsonExpected,
    LoadedPack,
    PackCase,
    ToolCallExpected,
)

ID_LIKE = re.compile(r"^[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+$|^[A-Z]{2,}-\d+$")
RECOVERY_CATEGORIES = {"recovery", "error"}


def _json_strings(value: Any) -> set[str]:
    strings: set[str] = set()
    if isinstance(value, str):
        strings.add(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            strings.add(str(key))
            strings.update(_json_strings(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            strings.update(_json_strings(item))
    return strings


def _schema_strings(tool: dict[str, Any]) -> set[str]:
    strings: set[str] = set()

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            for key in ("enum", "const"):
                value = node.get(key)
                if isinstance(value, list):
                    strings.update(str(item) for item in value)
                elif value is not None:
                    strings.add(str(value))
            for item in node.values():
                visit(item)
        elif isinstance(node, list):
            for item in node:
                visit(item)

    visit(tool.get("function", {}).get("parameters", {}))
    return strings


def _prompt_text(case: PackCase, pack: LoadedPack) -> str:
    return f"{pack.spec.protocol.system_prompt}\n{case.prompt}"


def _observable_text(parts: list[str]) -> str:
    return "\n".join(parts).casefold()


def _near_duplicate(left: str, right: str) -> bool:
    # Keep this conservative: templated packs intentionally reuse wording with different
    # structured inputs (graphs, timestamps), so only indistinguishable prompts are flagged.
    return " ".join(left.casefold().split()) == " ".join(right.casefold().split())


def _exercise_arguments(call: Any, calls: list[Any], call_index: int) -> dict[str, Any]:
    """Fill empty expected tool arguments enough to execute a reachability check.

    Packs often write ``search_datasets`` with ``arguments: {}`` because the model chooses the
    query. The lint still needs a query that returns the target id so later calls are validated.
    """
    arguments = dict(call.arguments)
    if arguments:
        return arguments
    for later in calls[call_index + 1 :]:
        for value in later.arguments.values():
            if isinstance(value, str) and value:
                return {"query": value}
    return arguments


def lint_pack(pack: LoadedPack) -> list[str]:
    errors: list[str] = []
    prompts = [(case.id, case.prompt) for case in pack.cases]
    for index, (left_id, left_prompt) in enumerate(prompts):
        for right_id, right_prompt in prompts[index + 1 :]:
            if _near_duplicate(left_prompt, right_prompt):
                errors.append(f"{left_id}/{right_id}: prompts are near-duplicates")

    tools = {
        tool["function"]["name"]: tool
        for tool in (
            create_environment(pack.spec.environment.name, {**pack.spec.environment.config}).tools()
        )
    }
    schema_vocab = {
        name: {value.casefold() for value in _schema_strings(tool)} for name, tool in tools.items()
    }

    for case in pack.cases:
        if isinstance(case.expected, ToolCallExpected):
            if len(case.expected.calls) > pack.spec.protocol.max_steps:
                errors.append(
                    f"{case.id}: expected {len(case.expected.calls)} calls exceeds "
                    f"max_steps={pack.spec.protocol.max_steps}"
                )
            context = {**pack.spec.environment.config, **case.context}
            context.setdefault("case_suffix", case.id)
            environment = create_environment(pack.spec.environment.name, context)
            prior_outputs: list[str] = []
            prompt_lower = _prompt_text(case, pack).casefold()
            for call_index, call in enumerate(case.expected.calls):
                tool = tools.get(call.name)
                if tool is None:
                    errors.append(f"{case.id}: call {call_index} uses unknown tool {call.name!r}")
                    continue
                # Check ID-like arguments before executing, against everything visible so far:
                # prompt, schema vocabulary, and previous tool outputs (which appear below).
                visible_outputs = _observable_text(prior_outputs)
                for arg_key, arg_value in call.arguments.items():
                    if isinstance(arg_value, str):
                        values = [arg_value]
                    else:
                        values = [
                            item for item in _json_strings(arg_value) if isinstance(item, str)
                        ]
                    for value in values:
                        if len(value) < 3 or value.isdigit():
                            continue
                        lowered = value.casefold()
                        in_prompt = lowered in prompt_lower
                        in_output = lowered in visible_outputs
                        in_schema = lowered in schema_vocab.get(call.name, set())
                        if not (in_prompt or in_output or in_schema) and ID_LIKE.match(value):
                            errors.append(
                                f"{case.id}: call {call_index} ({call.name}) argument "
                                f"{arg_key}={value!r} is not derivable from the prompt, "
                                "schema vocabulary, or earlier tool output"
                            )
                exec_arguments = _exercise_arguments(call, case.expected.calls, call_index)
                result = environment.call(call.name, exec_arguments)
                if (
                    isinstance(result, dict)
                    and result.get("error")
                    and case.category not in RECOVERY_CATEGORIES
                ):
                    errors.append(
                        f"{case.id}: call {call_index} ({call.name}) returned error "
                        f"{result.get('error')!r} in a non-recovery case"
                    )
                prior_outputs.append(json.dumps(result, sort_keys=True))
        elif isinstance(case.expected, JsonExpected) and not case.prompt.strip():
            errors.append(f"{case.id}: JSON case has an empty prompt")
        elif isinstance(case.expected, DialogueExpected):
            prompt_lower = _prompt_text(case, pack).casefold()
            for label, values in (
                ("story_beat", [case.expected.story_beat]),
                ("emotion", case.expected.allowed_emotions),
                ("temperament", case.expected.allowed_temperaments),
                ("next_action", case.expected.allowed_next_actions),
            ):
                for value in values:
                    if value.casefold() not in prompt_lower:
                        errors.append(
                            f"{case.id}: dialogue {label} value {value!r} is not stated in the prompt"
                        )
            for fact_id in dict.fromkeys(
                [*case.expected.allowed_memory, *case.expected.required_memory]
            ):
                if fact_id.casefold() not in prompt_lower:
                    errors.append(
                        f"{case.id}: memory id {fact_id!r} is not derivable from the prompt"
                    )
    return errors
