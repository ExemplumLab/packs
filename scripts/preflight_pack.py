#!/usr/bin/env python3
"""Preflight a single evaluation or training pack before opening a PR.

The same validators run in CI; this script gives contributors fast, focused, machine-readable
feedback without requiring them to run the whole repository validation suite.

Run with:
    just preflight-pack tuning/evals/my-pack/2027-02
    python scripts/preflight_pack.py tuning/training-packs/my-pack/2027-02 --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from community_llm_ml.evaluation.envs import ENVIRONMENTS
from community_llm_ml.evaluation.lint import lint_pack
from community_llm_ml.evaluation.packs import PackError, load_pack, verify_version_lock
from community_llm_ml.optimization.contamination import (
    check_contamination,
    eval_prompt_keys_for_tasks,
    task_pack_ids,
)
from community_llm_ml.recipes import RecipeError
from community_llm_ml.training_packs import (
    load_training_pack,
    resolve_training_pack_asset,
    validate_training_pack_assets,
    verify_training_pack_lock,
)

ROOT = Path(__file__).resolve().parents[1]


def _sealed_artifact_files(path: Path) -> list[str]:
    suspicious: list[str] = []
    for item in sorted(path.rglob("*")):
        if not item.is_file():
            continue
        name = item.name.lower()
        if "sealed" in name or name in {"sealed.jsonl", "sealed_cases.jsonl"}:
            suspicious.append(item.relative_to(path).as_posix())
    return suspicious


def _eval_preflight(path: Path, root: Path = ROOT) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    try:
        pack = load_pack(path, root=root)
    except PackError as exc:
        return {
            "ok": False,
            "kind": "eval",
            "id": None,
            "version": None,
            "path": str(path),
            "summary": {},
            "errors": [str(exc)],
            "warnings": [],
        }
    errors.extend(verify_version_lock(pack))
    if pack.spec.split == "sealed":
        errors.append("sealed packs must not be contributed; keep sealed cases private")
    if pack.spec.environment.name not in ENVIRONMENTS:
        errors.append(
            f"unknown environment {pack.spec.environment.name!r} (known: {sorted(ENVIRONMENTS)})"
        )
    else:
        try:
            errors.extend(lint_pack(pack))
        except Exception as exc:  # noqa: BLE001 - preflight should report any environment failure
            errors.append(f"answerability lint failed: {exc}")
    kinds = {case.provenance.kind for case in pack.cases}
    policy = pack.spec.provenance_policy
    allowed = {
        "authored": {"authored"},
        "task-derived": {"task-derived"},
        "mixed": {"authored", "task-derived", "funded"},
        "funded": {"funded"},
    }[policy]
    if kinds - allowed:
        errors.append(
            f"provenance policy {policy!r} does not allow kinds {sorted(kinds - allowed)}"
        )
    sealed_files = _sealed_artifact_files(path)
    if sealed_files:
        errors.append(
            "sealed-looking files must not be committed in a public pack: "
            + ", ".join(sealed_files)
        )
    return {
        "ok": not errors,
        "kind": "eval",
        "id": pack.spec.id,
        "version": pack.spec.version,
        "path": str(path),
        "summary": {
            "cases": len(pack.cases),
            "categories": list(pack.spec.categories),
            "environment": pack.spec.environment.name,
            "split": pack.spec.split,
            "provenance_policy": policy,
        },
        "errors": errors,
        "warnings": warnings,
    }


def _training_preflight(path: Path, root: Path, sealed_dir: Path | None) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    try:
        pack = load_training_pack(path, root=root)
    except RecipeError as exc:
        return {
            "ok": False,
            "kind": "training",
            "id": None,
            "version": None,
            "path": str(path),
            "summary": {},
            "errors": [str(exc)],
            "warnings": [],
        }
    errors.extend(verify_training_pack_lock(path, root=root))
    errors.extend(validate_training_pack_assets(pack, root))
    for task_id in pack.task_ids:
        try:
            task_pack_ids(root, task_id)
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
            continue
    try:
        eval_keys = eval_prompt_keys_for_tasks(root, pack.task_ids)
        sealed_dirs = [sealed_dir] if sealed_dir and sealed_dir.exists() else None
        for label, uri in (
            ("train", pack.data.train_uri),
            ("validation", pack.data.validation_uri),
        ):
            if not uri or "://" in uri:
                continue
            data_path, resolve_error = resolve_training_pack_asset(uri, root)
            if resolve_error is not None or data_path is None:
                continue
            try:
                check_contamination(data_path, eval_keys, sealed_dirs=sealed_dirs)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{label}: {exc}")
    except Exception as exc:  # noqa: BLE001 - avoid crashing preflight on a bad catalog
        errors.append(f"contamination check failed: {exc}")
    return {
        "ok": not errors,
        "kind": "training",
        "id": pack.id,
        "version": pack.version,
        "path": str(path),
        "summary": {
            "task_ids": list(pack.task_ids),
            "publisher": pack.publisher,
            "tier": pack.tier,
            "license": pack.license,
            "provenance": pack.provenance,
            "train_uri": pack.data.train_uri,
            "train_sha256": pack.data.train_sha256,
            "validation_uri": pack.data.validation_uri,
        },
        "errors": errors,
        "warnings": warnings,
    }


def preflight_pack(
    path: Path,
    *,
    root: Path = ROOT,
    kind: str = "auto",
    sealed_dir: Path | None = None,
) -> dict[str, Any]:
    path = Path(path).resolve()
    if not path.is_dir():
        return {
            "ok": False,
            "kind": kind,
            "id": None,
            "version": None,
            "path": str(path),
            "summary": {},
            "errors": [f"pack directory does not exist: {path}"],
            "warnings": [],
        }
    if not (path / "pack.yaml").exists():
        return {
            "ok": False,
            "kind": kind,
            "id": None,
            "version": None,
            "path": str(path),
            "summary": {},
            "errors": [f"missing pack.yaml in {path}"],
            "warnings": [],
        }
    if kind == "eval":
        return _eval_preflight(path, root)
    if kind == "training":
        return _training_preflight(path, root, sealed_dir)
    eval_result = _eval_preflight(path, root)
    if eval_result.get("id") is not None:
        return eval_result
    training_result = _training_preflight(path, root, sealed_dir)
    if training_result.get("id") is not None:
        return training_result
    return {
        "ok": False,
        "kind": "unknown",
        "id": None,
        "version": None,
        "path": str(path),
        "summary": {},
        "errors": ["could not parse pack.yaml as an eval pack or a training pack"]
        + list(eval_result.get("errors", []))[:1],
        "warnings": [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Pack directory containing pack.yaml")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--kind", choices=("auto", "eval", "training"), default="auto")
    parser.add_argument("--sealed-dir", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args()
    result = preflight_pack(args.path, root=args.root, kind=args.kind, sealed_dir=args.sealed_dir)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        label = f"{result['kind']} pack {result.get('id') or '?'}@{result.get('version') or '?'}"
        print(f"{'PASS' if result['ok'] else 'FAIL'} {label} ({result['path']})")
        for warning in result["warnings"]:
            print(f"  warning: {warning}")
        for error in result["errors"]:
            print(f"  error: {error}", file=sys.stderr)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
