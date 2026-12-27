from __future__ import annotations

from typing import Any

from community_llm_ml.evaluation.environment import Environment
from community_llm_ml.evaluation.office_pptx import (
    ARTIFACT_NAME,
    build_presentation,
    describe_presentation,
    export_presentation,
    move_slide,
    set_slide_notes,
    set_slide_text,
)


class OfficeArtifactsEnvironment(Environment):
    """Deterministic slide-deck editing environment.

    Context keys:
      deck: {"slides": [{"title": str, "body": [str, ...], "notes": str}]}
        Initial deck; slide indexes exposed to the model are 1-based.
    """

    name = "office_artifacts"

    def __init__(self, context: dict[str, Any] | None = None) -> None:
        super().__init__(context)
        raw_deck = self.context.get("deck")
        deck = raw_deck if isinstance(raw_deck, dict) else {"slides": []}
        self.presentation = build_presentation(deck)

    def tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_slides",
                    "description": "List all slides in order with their title, body lines, and notes.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "set_slide_text",
                    "description": (
                        "Replace a slide's title and/or body lines. Indexes are 1-based. "
                        "Omitted fields stay unchanged."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer", "minimum": 1},
                            "title": {"type": "string"},
                            "body": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["index"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "set_notes",
                    "description": "Replace a slide's speaker notes. Indexes are 1-based.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer", "minimum": 1},
                            "notes": {"type": "string"},
                        },
                        "required": ["index", "notes"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "move_slide",
                    "description": (
                        "Move a slide to a new position in the deck. Indexes are 1-based and "
                        "refer to the deck order."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "from_index": {"type": "integer", "minimum": 1},
                            "to_index": {"type": "integer", "minimum": 1},
                        },
                        "required": ["from_index", "to_index"],
                    },
                },
            },
        ]

    def _slide_count(self) -> int:
        return len(self.presentation.slides)

    def _validate_index(self, value: Any) -> tuple[int | None, dict[str, Any] | None]:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            return None, {"error": "invalid_index"}
        if value > self._slide_count():
            return None, {"error": "slide_not_found", "index": value}
        return value, None

    def _call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "list_slides":
            return {"slides": describe_presentation(self.presentation)}
        if name == "set_slide_text":
            index, error = self._validate_index(arguments.get("index"))
            if error is not None or index is None:
                return error or {"error": "invalid_index"}
            has_title = "title" in arguments
            has_body = "body" in arguments
            if not has_title and not has_body:
                return {"error": "invalid_arguments"}
            title = arguments.get("title") if has_title else None
            body = arguments.get("body") if has_body else None
            if has_title and not isinstance(title, str):
                return {"error": "invalid_title"}
            if has_body and (
                not isinstance(body, list) or not all(isinstance(line, str) for line in body)
            ):
                return {"error": "invalid_body"}
            set_slide_text(self.presentation, index, title=title, body=body)
            return {"index": index, "updated": "text"}
        if name == "set_notes":
            index, error = self._validate_index(arguments.get("index"))
            if error is not None or index is None:
                return error or {"error": "invalid_index"}
            notes = arguments.get("notes")
            if not isinstance(notes, str):
                return {"error": "invalid_notes"}
            set_slide_notes(self.presentation, index, notes)
            return {"index": index, "updated": "notes"}
        if name == "move_slide":
            from_index, from_error = self._validate_index(arguments.get("from_index"))
            to_index, to_error = self._validate_index(arguments.get("to_index"))
            if from_error is not None or from_index is None:
                return from_error or {"error": "invalid_index"}
            if to_error is not None or to_index is None:
                error_payload = dict(to_error or {"error": "invalid_index"})
                error_payload["field"] = "to_index"
                return error_payload
            move_slide(self.presentation, from_index, to_index)
            return {"moved": from_index, "to_index": to_index}
        return {"error": "unknown_tool", "tool": name}

    def export_artifacts(self) -> dict[str, bytes]:
        return {ARTIFACT_NAME: export_presentation(self.presentation)}
