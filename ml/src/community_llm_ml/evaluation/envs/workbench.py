from __future__ import annotations

from typing import Any

from community_llm_ml.evaluation.environment import Environment


class WorkbenchEnvironment(Environment):
    """A tool surface for prompt → JSON packs.

    The case carries its own document, config, log, or task list in the prompt; the only action is
    submitting the structured answer. This keeps the pilot packs declarative and lets the verifier
    compare the submitted data deterministically.
    """

    name = "workbench"

    def __init__(self, context: dict[str, Any] | None = None) -> None:
        super().__init__(context)
        self.answer: dict[str, Any] | None = None

    def tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "submit_answer",
                    "description": "Submit the final structured answer as a JSON object.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "data": {
                                "type": "object",
                                "description": "The answer object described by the task.",
                            }
                        },
                        "required": ["data"],
                    },
                },
            }
        ]

    def _call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "submit_answer":
            data = arguments.get("data")
            if not isinstance(data, dict):
                return {"error": "invalid_data"}
            self.answer = data
            return {"submitted": True}
        return {"error": "unknown_tool", "tool": name}
