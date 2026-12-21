#!/usr/bin/env python3
"""Validate Model Lab training packs and their training/eval separation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from community_llm_ml.optimization.contamination import (
    check_contamination,
    eval_prompt_keys_for_tasks,
    task_pack_ids,
)
from community_llm_ml.recipes import RecipeError
from community_llm_ml.training_packs import (
    load_training_pack,
    resolve_training_pack_asset,
    training_pack_schema_json,
    validate_training_pack_assets,
    validate_training_pack_schema,
    verify_training_pack_lock,
)

ROOT = Path(__file__).resolve().parents[1]


def validate(root: Path = ROOT, sealed_dir: Path | None = None) -> list[str]:
    errors: list[str] = []
    pack_paths = sorted((root / "tuning" / "training-packs").glob("*/*/pack.yaml"))
    seen: set[tuple[str, str]] = set()
    for pack_yaml in pack_paths:
        pack_path = pack_yaml.parent
        try:
            pack = load_training_pack(pack_path, root=root)
        except RecipeError as exc:
            errors.append(str(exc))
            continue
        key = (pack.id, pack.version)
        if key in seen:
            errors.append(f"{pack_path}: duplicate training pack {key!r}")
        seen.add(key)
        errors.extend(
            f"{pack_path}: {error}" for error in verify_training_pack_lock(pack_path, root=root)
        )
        errors.extend(
            f"{pack_path}: {error}" for error in validate_training_pack_assets(pack, root)
        )
        try:
            for task_id in pack.task_ids:
                task_pack_ids(root, task_id)
        except (OSError, ValueError) as exc:
            errors.append(f"{pack_path}: {exc}")
            continue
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
                errors.append(f"{pack_path} [{label}]: {exc}")

    errors.extend(validate_training_pack_schema(root))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--sealed-dir", type=Path, default=None)
    parser.add_argument("--write-schema", action="store_true")
    args = parser.parse_args()

    if args.write_schema:
        path = args.root / "tuning" / "schema" / "training-pack.schema.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(training_pack_schema_json())
        print(f"wrote {path}")
        return 0

    errors = validate(args.root, args.sealed_dir)
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 1
    count = len(list((args.root / "tuning" / "training-packs").glob("*/*/pack.yaml")))
    print(f"training pack validation passed ({count} pack(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
