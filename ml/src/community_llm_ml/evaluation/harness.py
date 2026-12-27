from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from community_llm_ml.evaluation.environment import CaseTrace, Environment
from community_llm_ml.evaluation.packs import LoadedPack, PackCase


@dataclass
class ModelResponse:
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class ModelClient(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        seed: int,
    ) -> ModelResponse: ...


def _normalize_tool_call(call: Any) -> dict[str, Any]:
    if isinstance(call, dict):
        function = call.get("function") or {}
        name = function.get("name") or call.get("name")
        arguments = function.get("arguments") if "function" in call else call.get("arguments")
        call_id = call.get("id") or f"call_{name}"
    else:
        function = getattr(call, "function", None)
        name = getattr(function, "name", None) or getattr(call, "name", None)
        arguments = getattr(function, "arguments", None)
        call_id = getattr(call, "id", None) or f"call_{name}"
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {"__unparsed__": arguments}
    if not isinstance(arguments, dict):
        arguments = {}
    return {"id": call_id, "name": name, "arguments": arguments}


def run_case(
    pack: LoadedPack,
    case: PackCase,
    environment: Environment,
    client: ModelClient,
) -> CaseTrace:
    protocol = pack.spec.protocol
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": protocol.system_prompt},
        {"role": "user", "content": case.prompt},
    ]
    trace = CaseTrace(case_id=case.id)
    started = time.perf_counter()
    final_text = ""
    try:
        for step in range(protocol.max_steps):
            step_started = time.perf_counter()
            response = client.complete(
                messages,
                environment.tools(),
                max_tokens=protocol.max_tokens,
                temperature=protocol.temperature,
                seed=protocol.seed,
            )
            step_latency = int((time.perf_counter() - step_started) * 1000)
            raw_calls = [_normalize_tool_call(call) for call in response.tool_calls]
            if not raw_calls:
                final_text = response.content or ""
                trace.steps.append(
                    {
                        "step": step,
                        "content": final_text,
                        "tool_calls": [],
                        "latency_ms": step_latency,
                    }
                )
                break

            assistant_calls = []
            executed: list[dict[str, Any]] = []
            for call in raw_calls:
                result = environment.call(call["name"], call["arguments"])
                trace.tool_calls.append({"name": call["name"], "arguments": call["arguments"]})
                executed.append(
                    {
                        "name": call["name"],
                        "arguments": call["arguments"],
                        "result": result,
                    }
                )
                assistant_calls.append(
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(call["arguments"]),
                        },
                    }
                )
            messages.append(
                {
                    "role": "assistant",
                    "content": response.content or "",
                    "tool_calls": assistant_calls,
                }
            )
            for call, record in zip(raw_calls, executed, strict=True):
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps(record["result"]),
                    }
                )
            trace.steps.append(
                {
                    "step": step,
                    "content": response.content or "",
                    "tool_calls": executed,
                    "latency_ms": step_latency,
                }
            )
        else:
            trace.error = "max_steps_exceeded"
    except Exception as exc:
        trace.error = f"harness_error: {exc}"
    trace.final_text = final_text
    trace.latency_ms = int((time.perf_counter() - started) * 1000)
    try:
        exported = environment.export_artifacts()
    except Exception as exc:  # defensive: artifact export must not crash a run
        trace.error = trace.error or f"artifact_export_error: {exc}"
    else:
        trace.artifacts = {
            name: base64.b64encode(data).decode("ascii") for name, data in sorted(exported.items())
        }
    return trace
