from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCallRecord:
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    step: int


class Environment(ABC):
    """Deterministic world exposed to a model through tool calls.

    Implementations must be pure with respect to their case context: no clock, no network, no
    randomness outside a seed fixed in the context. Tool failures are returned as
    ``{"error": "..."}`` results so the model can recover; they must not raise.
    """

    name: str

    def __init__(self, context: dict[str, Any] | None = None) -> None:
        self.context = context or {}
        self._calls: list[ToolCallRecord] = []
        self._step = 0

    @property
    def calls(self) -> list[ToolCallRecord]:
        return list(self._calls)

    @abstractmethod
    def tools(self) -> list[dict[str, Any]]:
        """OpenAI-style function tool schemas."""

    @abstractmethod
    def _call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute one tool call. Return a structured result or an error object."""

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self._step += 1
        if name not in {tool["function"]["name"] for tool in self.tools()}:
            result = {"error": "unknown_tool", "tool": name}
        else:
            try:
                result = self._call(name, arguments or {})
            except Exception as exc:  # defensive: environments must not crash a run
                result = {"error": "environment_error", "detail": str(exc)}
        self._calls.append(
            ToolCallRecord(
                name=name,
                arguments=arguments or {},
                result=result,
                step=self._step,
            )
        )
        return result

    def export_artifacts(self) -> dict[str, bytes]:
        """Return final file artifacts for artifact-backed environments."""
        return {}


@dataclass
class CaseTrace:
    case_id: str
    final_text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: int = 0
    error: str | None = None
    artifacts: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "final_text": self.final_text,
            "tool_calls": self.tool_calls,
            "steps": self.steps,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "artifacts": self.artifacts,
        }
