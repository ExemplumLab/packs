#!/usr/bin/env python3
"""Validate every committed Model Index pack.

Run with `just validate-packs` (or `python scripts/validate_packs.py`).
"""

from __future__ import annotations

import sys
from pathlib import Path

from community_llm_ml.evaluation.envs import ENVIRONMENTS
from community_llm_ml.evaluation.lint import lint_pack
from community_llm_ml.evaluation.packs import PackError, load_pack, verify_version_lock

ROOT = Path(__file__).resolve().parents[1]
EVALS = ROOT / "tuning" / "evals"
PILOTS = ROOT / "tuning" / "pilots"


def main() -> int:
    errors: list[str] = []
    rows: list[tuple[str, str, int, str, str]] = []
    loaded: dict[str, list] = {}
    if not EVALS.exists():
        print("no tuning/evals directory", file=sys.stderr)
        return 1
    pack_paths = sorted(EVALS.glob("*/*/pack.yaml"))
    if PILOTS.exists():
        pack_paths += sorted(PILOTS.glob("*/*/pack.yaml"))

    for pack_yaml in pack_paths:
        path = pack_yaml.parent
        try:
            pack = load_pack(path, root=ROOT)
        except PackError as exc:
            errors.append(str(exc))
            continue
        errors.extend(f"{path}: {error}" for error in verify_version_lock(pack))
        loaded.setdefault(pack.spec.id, []).append((path, pack))
        if pack.spec.split == "sealed":
            errors.append(f"{path}: sealed packs must not be committed")
        if pack.spec.environment.name not in ENVIRONMENTS:
            errors.append(
                f"{path}: unknown environment {pack.spec.environment.name!r} "
                f"(known: {sorted(ENVIRONMENTS)})"
            )
        kinds = {case.provenance.kind for case in pack.cases}
        policy = pack.spec.provenance_policy
        if policy == "authored" and kinds - {"authored"}:
            errors.append(f"{path}: authored policy but found {sorted(kinds - {'authored'})}")
        if policy == "task-derived" and kinds - {"task-derived"}:
            errors.append(
                f"{path}: task-derived policy but found {sorted(kinds - {'task-derived'})}"
            )
        if policy == "mixed" and kinds - {"authored", "task-derived", "funded"}:
            errors.append(f"{path}: mixed policy has unknown provenance")
        rows.append(
            (
                pack.spec.id,
                pack.spec.version,
                len(pack.cases),
                pack.spec.provenance_policy,
                ",".join(pack.spec.categories),
            )
        )

    # Historical versions stay immutable in the tree; answerability lint applies to the
    # current (latest) version of each pack.
    for versions in loaded.values():
        path, pack = max(versions, key=lambda item: item[1].spec.version)
        errors.extend(f"{path}: {error}" for error in lint_pack(pack))

    print(f"{'pack':<20} {'version':<8} {'items':>5}  {'provenance':<12} categories")
    for row in rows:
        print(f"{row[0]:<20} {row[1]:<8} {row[2]:>5}  {row[3]:<12} {row[4]}")

    if errors:
        print("\nFAILED:")
        for error in errors:
            print(f"  - {error}")
        return 1
    print(f"\n{len(rows)} pack(s) validated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
