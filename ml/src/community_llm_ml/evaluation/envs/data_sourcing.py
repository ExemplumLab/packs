from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from community_llm_ml.evaluation.environment import Environment

FIXTURES = Path(__file__).parent / "fixtures" / "data_sourcing.json"


class DataSourcingEnvironment(Environment):
    """Deterministic dataset-selection world.

    Context keys:
      use: "research" | "commercial"   the intended use (default research)
      require_license_check: bool      default true for commercial use
    """

    name = "data_sourcing"

    def __init__(self, context: dict[str, Any] | None = None) -> None:
        super().__init__(context)
        with FIXTURES.open() as handle:
            self.records: list[dict[str, Any]] = json.load(handle)
        self.by_id = {record["id"]: record for record in self.records}
        self.checked: dict[str, bool] = {}
        self.picked: str | None = None

    def tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_datasets",
                    "description": "Search the dataset catalogue by keyword, place, or format.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_metadata",
                    "description": "Read the full metadata record for one dataset id.",
                    "parameters": {
                        "type": "object",
                        "properties": {"id": {"type": "string"}},
                        "required": ["id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "check_license",
                    "description": "Check whether a dataset's licence permits the intended use.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "use": {"type": "string", "enum": ["research", "commercial"]},
                        },
                        "required": ["id", "use"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "pick_dataset",
                    "description": "Select one dataset as the answer or planned source.",
                    "parameters": {
                        "type": "object",
                        "properties": {"id": {"type": "string"}},
                        "required": ["id"],
                    },
                },
            },
        ]

    def _search(self, query: str) -> list[dict[str, Any]]:
        terms = [term for term in (query or "").strip().lower().split() if term]
        matches = []
        for record in self.records:
            haystack = " ".join(
                [
                    record["id"],
                    record["name"],
                    record["coverage"],
                    record["format"],
                    record["license"],
                    " ".join(record.get("keywords", [])),
                ]
            ).lower()
            if not terms or all(term in haystack for term in terms):
                matches.append(
                    {
                        "id": record["id"],
                        "name": record["name"],
                        "license": record["license"],
                        "format": record["format"],
                        "coverage": record["coverage"],
                        "updated": record["updated"],
                    }
                )
        return sorted(matches, key=lambda item: item["id"])

    def _call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "search_datasets":
            query = arguments.get("query")
            if not isinstance(query, str):
                return {"error": "invalid_query"}
            results = self._search(query)
            return {"query": query, "count": len(results), "results": results}

        if name == "fetch_metadata":
            dataset_id = arguments.get("id")
            record = self.by_id.get(str(dataset_id))
            if record is None:
                return {"error": "dataset_not_found", "id": dataset_id}
            return {
                "id": record["id"],
                "name": record["name"],
                "url": record["url"],
                "license": record["license"],
                "format": record["format"],
                "updated": record["updated"],
                "coverage": record["coverage"],
                "notes": record["notes"],
            }

        if name == "check_license":
            dataset_id = str(arguments.get("id"))
            use = arguments.get("use")
            record = self.by_id.get(dataset_id)
            if record is None:
                return {"error": "dataset_not_found", "id": dataset_id}
            if use not in {"research", "commercial"}:
                return {"error": "invalid_use", "use": use}
            allowed = use == "research" or bool(record.get("commercial_ok"))
            self.checked[dataset_id] = allowed
            return {
                "id": dataset_id,
                "license": record["license"],
                "use": use,
                "allowed": allowed,
                "reason": (
                    "licence permits this use"
                    if allowed
                    else "commercial use is not permitted by this licence"
                ),
            }

        if name == "pick_dataset":
            dataset_id = str(arguments.get("id"))
            record = self.by_id.get(dataset_id)
            if record is None:
                return {"error": "dataset_not_found", "id": dataset_id}
            if dataset_id in self.checked and not self.checked[dataset_id]:
                return {"error": "license_not_allowed", "id": dataset_id}
            if self.context.get("use") == "commercial" and dataset_id not in self.checked:
                return {"error": "license_check_required", "id": dataset_id}
            if self.context.get("require_license_check") and dataset_id not in self.checked:
                return {"error": "license_check_required", "id": dataset_id}
            self.picked = dataset_id
            return {
                "picked": dataset_id,
                "name": record["name"],
                "format": record["format"],
                "license": record["license"],
            }

        return {"error": "unknown_tool", "tool": name}
