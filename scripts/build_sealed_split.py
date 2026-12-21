#!/usr/bin/env python3
"""Build a private sealed split from an authored case file.

The sealed split is a separate authored set, not a sample of the public dev cases. This avoids
contaminating the release gate with items the model may have already seen.

Usage:

    python scripts/build_sealed_split.py \
      --pack tuning/evals/agent-ops/2027-01 \
      --source /private/sealed/agent-ops.jsonl \
      --output /private/sealed/agent-ops-2027-01

The source file is JSONL in the same shape as ``cases.jsonl``. The builder writes a sealed
pack, records ``sealed_cases_sha256`` and ``sealed_count`` in the public pack's
``version.lock``, and prints the commitment. Only the commitment is committed publicly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml
from community_llm_ml.evaluation.packs import (
    PackCase,
    PackError,
    ToolCallExpected,
    load_pack,
    sha256_text,
    verify_version_lock,
    write_version_lock,
)
from pydantic import ValidationError

SEALED_MIN = 5
SEALED_MAX = 10


def _read_cases(source: Path) -> list[PackCase]:
    cases: list[PackCase] = []
    seen: set[str] = set()
    for line_number, line in enumerate(source.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = PackCase.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise PackError(f"{source}:{line_number}: {exc}") from exc
        if case.id in seen:
            raise PackError(f"{source}:{line_number}: duplicate case id {case.id}")
        seen.add(case.id)
        cases.append(case)
    return cases


def build_sealed_split(
    pack_path: Path,
    source: Path,
    output: Path,
    *,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    pack_path = Path(pack_path)
    pack = load_pack(pack_path)
    if pack.spec.split != "dev":
        raise PackError(f"{pack_path}: only a dev pack can receive a sealed split")

    cases = _read_cases(Path(source))
    if not SEALED_MIN <= len(cases) <= SEALED_MAX:
        raise PackError(
            f"{source}: sealed split needs {SEALED_MIN}-{SEALED_MAX} cases, got {len(cases)}"
        )

    dev_ids = {case.id for case in pack.cases}
    for case in cases:
        if case.id in dev_ids:
            raise PackError(f"{source}: sealed case id {case.id!r} also exists in the dev pack")
        if case.category not in pack.spec.categories:
            raise PackError(f"{source}: category {case.category!r} is not in pack.yaml")
        if isinstance(case.expected, ToolCallExpected):
            unknown = {call.name for call in case.expected.calls} - set(pack.spec.protocol.tools)
            if unknown:
                raise PackError(f"{source}: case {case.id!r} uses unknown tools {sorted(unknown)}")

    sealed_spec = pack.spec.model_copy(update={"split": "sealed"})
    spec_text = yaml.safe_dump(sealed_spec.model_dump(mode="json"), sort_keys=False)
    cases_text = (
        "\n".join(
            json.dumps(
                case.model_dump(mode="json", by_alias=True, exclude_none=True),
                sort_keys=True,
            )
            for case in cases
        )
        + "\n"
    )
    cases_sha256 = sha256_text(cases_text)

    if not dry_run:
        output = Path(output)
        resolved_pack = pack_path.resolve()
        is_public_pack = (
            len(resolved_pack.parents) >= 3
            and resolved_pack.parents[1].name == "evals"
            and resolved_pack.parents[2].name == "tuning"
        )
        if is_public_pack:
            try:
                output.resolve().relative_to(resolved_pack.parents[2])
            except ValueError:
                pass
            else:
                raise PackError(
                    f"{output}: sealed output must not live under tuning/evals (use a private dir)"
                )
        if output.exists() and any(output.iterdir()) and not force:
            raise PackError(f"{output}: not empty (pass --force to overwrite)")
        output.mkdir(parents=True, exist_ok=True)
        (output / "pack.yaml").write_text(spec_text)
        (output / "cases.jsonl").write_text(cases_text)
        (output / "rubric.md").write_text((pack_path / "rubric.md").read_text())

        sealed_pack = load_pack(output)
        write_version_lock(sealed_pack)
        write_version_lock(
            pack,
            sealed_cases_sha256=cases_sha256,
            sealed_count=len(cases),
        )
        errors = verify_version_lock(pack)
        if errors:
            raise PackError("; ".join(errors))

    return {
        "id": pack.spec.id,
        "version": pack.spec.version,
        "count": len(cases),
        "sealed_cases_sha256": cases_sha256,
        "output": None if dry_run else str(Path(output)),
        "dry_run": dry_run,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True, help="Public dev pack directory")
    parser.add_argument(
        "--source", type=Path, required=True, help="Private authored sealed cases.jsonl"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Private output directory (required unless dry-run)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate and print without writing")
    parser.add_argument("--force", action="store_true", help="Overwrite a non-empty output dir")
    args = parser.parse_args()
    if args.output is None and not args.dry_run:
        parser.error("--output is required unless --dry-run is set")

    try:
        result = build_sealed_split(
            args.pack,
            args.source,
            args.output or Path("/nonexistent"),
            dry_run=args.dry_run,
            force=args.force,
        )
    except PackError as exc:
        print(f"sealed split error: {exc}", file=sys.stderr)
        return 2

    print(f"{result['id']} {result['version']}: sealed split with {result['count']} case(s)")
    print(f"sealed_cases_sha256: {result['sealed_cases_sha256']}")
    print(f"sealed_count: {result['count']}")
    if result["dry_run"]:
        print("dry run: nothing written")
    else:
        print(f"wrote {result['output']}")
        print("public version.lock updated with the commitment")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
