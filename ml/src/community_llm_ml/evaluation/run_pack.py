#!/usr/bin/env python3
"""Run a Model Index pack against any OpenAI-compatible endpoint.

This is the generic runner:

    python -m community_llm_ml.evaluation.run_pack \
      --pack tuning/evals/agent-ops/2026-12 \
      --base-url http://127.0.0.1:8000/v1 \
      --model ibm-granite/granite-4.1-3b \
      --model-slug granite-4.1-3b \
      --output runs/agent-ops-granite.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from community_llm_ml.evaluation.envs import create_environment
from community_llm_ml.evaluation.harness import ModelClient, ModelResponse, run_case
from community_llm_ml.evaluation.packs import (
    LoadedPack,
    PackError,
    load_pack,
    load_version_lock,
    verify_version_lock,
)
from community_llm_ml.evaluation.verify import verify_case

HARNESS_VERSION = "0.1.0"


class OpenAIChatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "local",
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> None:
        from openai import OpenAI

        self.model = model
        self.chat_template_kwargs = chat_template_kwargs
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        seed: int,
    ) -> ModelResponse:
        extra_body: dict[str, Any] = {}
        if self.chat_template_kwargs:
            extra_body["chat_template_kwargs"] = self.chat_template_kwargs
        response = self.client.chat.completions.create(  # type: ignore[call-overload]
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            **({"extra_body": extra_body} if extra_body else {}),
        )
        message = response.choices[0].message
        tool_calls = []
        for call in message.tool_calls or []:
            tool_calls.append(
                {
                    "id": call.id,
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
            )
        return ModelResponse(content=message.content or "", tool_calls=tool_calls)


def protocol_fingerprint(pack: LoadedPack) -> str:
    payload = json.dumps(pack.spec.protocol.model_dump(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _p50(values: list[int]) -> int:
    if not values:
        return 0
    return int(statistics.median(values))


def run_pack(
    pack: LoadedPack,
    client: ModelClient,
    *,
    model_slug: str,
    revision: str = "unpinned",
    quantization: str = "unknown",
    profile_id: str = "bf16-vllm",
    served_model: str | None = None,
    limit: int | None = None,
    split: str | None = None,
    progress: bool = False,
) -> dict[str, Any]:
    if split is not None and split != pack.spec.split:
        raise ValueError(
            f"pack {pack.id} is split={pack.spec.split!r}; refusing to record it as {split!r}"
        )
    cases = pack.cases[:limit] if limit else pack.cases
    is_sealed = (split or pack.spec.split) == "sealed"
    items: list[dict[str, Any]] = []
    by_category: dict[str, dict[str, int]] = {}
    failure_modes: dict[str, int] = {}
    latencies: list[int] = []

    for index, case in enumerate(cases, start=1):
        context = {**pack.spec.environment.config, **case.context}
        context.setdefault("case_suffix", case.id)
        environment = create_environment(pack.spec.environment.name, context)
        trace = run_case(pack, case, environment, client)
        verified = verify_case(case, trace)
        latencies.append(trace.latency_ms)
        failure_mode = "passed" if verified.passed else verified.failure_mode or "failed"
        failure_modes[failure_mode] = failure_modes.get(failure_mode, 0) + 1
        items.append(
            {
                "id": case.id,
                "category": case.category,
                "pass": verified.passed,
                "latency_ms": trace.latency_ms,
                "steps": len(trace.steps),
                "error": trace.error,
                "failure_mode": failure_mode,
                "detail": ("passed" if verified.passed else "failed")
                if is_sealed
                else verified.detail,
            }
        )
        bucket = by_category.setdefault(case.category, {"passed": 0, "total": 0})
        bucket["total"] += 1
        if verified.passed:
            bucket["passed"] += 1
        if progress:
            mark = "pass" if verified.passed else "FAIL"
            if is_sealed:
                print(f"[{index}/{len(cases)}] {case.id:<16} {mark}")
            else:
                print(f"[{index}/{len(cases)}] {case.id:<16} {mark}  {verified.detail}")
                if not verified.passed:
                    print(f"    final: {trace.final_text[:200]!r}")

    passed = sum(1 for item in items if item["pass"])
    return {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "partial": bool(limit),
        "pack": {
            "id": pack.spec.id,
            "version": pack.spec.version,
            "cases_sha256": pack.cases_sha256,
            "split": split or pack.spec.split,
        },
        "harness": {
            "version": HARNESS_VERSION,
            "environment": pack.spec.environment.name,
            "protocol_fingerprint": protocol_fingerprint(pack),
        },
        "model": {
            "slug": model_slug,
            "revision": revision,
            "quantization": quantization,
            "profile_id": profile_id,
            "endpoint_kind": "vllm",
            "served_model": served_model or model_slug,
        },
        "items": items,
        "summary": {
            "passed": passed,
            "total": len(items),
            "p50_ms": _p50(latencies),
            "by_category": by_category,
            "failure_modes": dict(sorted(failure_modes.items())),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True, help="Path to a pack directory")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True, help="Served model id")
    parser.add_argument("--model-slug", required=True, help="Index model slug")
    parser.add_argument("--revision", default="unpinned")
    parser.add_argument("--quantization", default="unknown")
    parser.add_argument("--profile-id", default="bf16-vllm")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sealed", type=Path, default=None, help="Private sealed pack path")
    parser.add_argument("--json", action="store_true", help="Print the run JSON")
    args = parser.parse_args()

    if args.sealed:
        public_pack = load_pack(args.pack)
        errors = verify_version_lock(public_pack)
        if errors:
            for error in errors:
                print(f"pack lock error: {error}", file=sys.stderr)
            return 2
        pack = load_pack(args.sealed)
        if public_pack.spec.split != "dev":
            print(f"pack error: {args.pack} is not a dev pack", file=sys.stderr)
            return 2
        if pack.spec.split != "sealed":
            print(f"sealed error: {args.sealed} does not declare split: sealed", file=sys.stderr)
            return 2
        if (pack.id, pack.version) != (public_pack.id, public_pack.version):
            print(
                "sealed error: sealed pack id/version does not match the public pack",
                file=sys.stderr,
            )
            return 2
        try:
            lock = load_version_lock(public_pack.path)
        except PackError as exc:
            print(f"sealed error: {exc}", file=sys.stderr)
            return 2
        if lock.sealed_cases_sha256 is None or lock.sealed_count is None:
            print("sealed error: public version.lock has no sealed commitment", file=sys.stderr)
            return 2
        if pack.cases_sha256 != lock.sealed_cases_sha256:
            print(
                "sealed error: sealed cases do not match the public commitment",
                file=sys.stderr,
            )
            return 2
        if len(pack.cases) != lock.sealed_count:
            print(
                f"sealed error: expected {lock.sealed_count} cases, got {len(pack.cases)}",
                file=sys.stderr,
            )
            return 2
        split = "sealed"
    else:
        pack = load_pack(args.pack)
        if pack.spec.split != "dev":
            print(f"pack error: {args.pack} is sealed; run it with --sealed", file=sys.stderr)
            return 2
        errors = verify_version_lock(pack)
        if errors:
            for error in errors:
                print(f"pack lock error: {error}", file=sys.stderr)
            return 2
        split = "dev"

    client = OpenAIChatClient(args.base_url, args.model)
    result = run_pack(
        pack,
        client,
        model_slug=args.model_slug,
        revision=args.revision,
        quantization=args.quantization,
        profile_id=args.profile_id,
        served_model=args.model,
        limit=args.limit,
        split=split,
        progress=True,
    )

    output = args.output
    if output is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        output = Path("runs") / f"{pack.spec.id}-{args.model_slug}-{stamp}.json"
    if output.is_dir():
        output = output / "run.json"
    if split == "sealed":
        resolved = output.resolve()
        if (
            "tuning" in resolved.parts
            and "evals" in resolved.parts
            and resolved.parts.index("tuning") + 1 == resolved.parts.index("evals")
        ):
            print("sealed error: output must not live under tuning/evals", file=sys.stderr)
            return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    summary = result["summary"]
    print(
        f"\n{pack.spec.id} {pack.spec.version} · {args.model_slug}: "
        f"{summary['passed']}/{summary['total']} ({summary['p50_ms']}ms p50)"
    )
    print(f"wrote {output}")
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
