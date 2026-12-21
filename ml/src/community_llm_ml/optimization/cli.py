#!/usr/bin/env python3
"""Model Lab optimization CLI: validate/prepare an optimization recipe, then start SFT."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from community_llm_ml.optimization.builder import (
    BuilderError,
    load_catalog,
    load_snapshot_models,
    preview_recipe,
    write_recipe_yaml,
)
from community_llm_ml.optimization.contamination import (
    bundle_task_ids,
    check_contamination,
    eval_prompt_keys_for_tasks,
    task_pack_ids,
)
from community_llm_ml.optimization.recipe import (
    OptimizationRecipe,
    load_optimization_recipe,
    recipe_sha256,
    validate_local_optimization_assets,
)
from community_llm_ml.recipes import (
    BaseModelSpec,
    DatasetSpec,
    EvalSpec,
    LoraSpec,
    OutputSpec,
    Recipe,
    TrainingSpec,
)

ROOT = Path(__file__).resolve().parents[4]


def _latest_task_packs(root: Path, task_id: str) -> list[dict[str, Any]]:
    from community_llm_ml.evaluation.packs import load_pack, load_version_lock

    packs: list[dict[str, Any]] = []
    for pack_id in task_pack_ids(root, task_id):
        versions = sorted((root / "tuning" / "evals" / pack_id).glob("*/pack.yaml"))
        if not versions:
            raise ValueError(f"no committed pack for {pack_id!r}")
        pack_path = versions[-1].parent
        pack = load_pack(pack_path)
        lock = load_version_lock(pack_path)
        packs.append(
            {
                "id": pack.id,
                "version": pack.version,
                "cases_sha256": pack.cases_sha256,
                "case_count": len(pack.cases),
                "sealed_count": lock.sealed_count,
                "path": str(pack_path),
            }
        )
    return packs


def _latest_packs_for_tasks(root: Path, task_ids: list[str]) -> list[dict[str, Any]]:
    packs: dict[str, dict[str, Any]] = {}
    for task_id in task_ids:
        for pack in _latest_task_packs(root, task_id):
            packs.setdefault(pack["id"], pack)
    return [packs[key] for key in sorted(packs)]


def _dataset_entries(recipe: OptimizationRecipe) -> list[tuple[str, Any]]:
    task_ids = list(recipe.task_ids or [])
    if recipe.dataset is not None:
        return [(task_ids[0], recipe.dataset)]
    return [(mixture.task_id, mixture) for mixture in recipe.mixtures or []]


def build_plan(recipe: OptimizationRecipe, root: Path = ROOT) -> dict[str, Any]:
    task_ids = list(recipe.task_ids or [])
    packs = _latest_packs_for_tasks(root, task_ids)
    return {
        "recipe_id": recipe.id,
        "recipe_sha256": None,
        "task_ids": task_ids,
        "bundle_id": recipe.bundle_id,
        "method": recipe.method,
        "base_model": recipe.base_model.model_dump(),
        "teacher": recipe.teacher.model_dump() if recipe.teacher else None,
        "student": recipe.student.model_dump() if recipe.student else None,
        "datasets": [
            {"task_id": task_id, **dataset.model_dump()}
            for task_id, dataset in _dataset_entries(recipe)
        ],
        "constraints": recipe.constraints.model_dump(),
        "compression": recipe.compression.model_dump(),
        "evaluation": {
            "sealed_gate": recipe.evaluation.sealed_gate,
            "packs": [
                {key: value for key, value in pack.items() if key != "path"} for pack in packs
            ],
        },
    }


def validate_recipe(recipe: OptimizationRecipe, root: Path, sealed_dir: Path | None) -> None:
    errors = validate_local_optimization_assets(recipe, root)
    task_ids = list(recipe.task_ids or [])
    for task_id in task_ids:
        task_pack_ids(root, task_id)
    if recipe.bundle_id and set(bundle_task_ids(root, recipe.bundle_id)) != set(task_ids):
        errors.append(f"bundle {recipe.bundle_id!r} tasks do not match task_ids")
    eval_keys = eval_prompt_keys_for_tasks(root, task_ids)
    for task_id, dataset in _dataset_entries(recipe):
        train_uri = dataset.train_uri
        if "://" in train_uri:
            continue
        train_path = Path(train_uri)
        if not train_path.is_absolute():
            train_path = root / train_path
        if train_path.exists():
            try:
                check_contamination(
                    train_path,
                    eval_keys,
                    sealed_dirs=[sealed_dir] if sealed_dir and sealed_dir.exists() else None,
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{task_id}: {exc}")
    if errors:
        raise ValueError("; ".join(errors))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_mixture(
    recipe: OptimizationRecipe,
    root: Path,
    output_dir: Path,
) -> tuple[Path, Path | None]:
    """Deterministically interleave per-task training rows using recipe weights."""
    rng = random.Random(recipe.training.seed)

    def load_rows(uri: str) -> list[dict[str, Any]]:
        path = Path(uri)
        if not path.is_absolute():
            path = root / path
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    entries = _dataset_entries(recipe)
    train_groups = [load_rows(dataset.train_uri) for _task_id, dataset in entries]
    max_size = max((len(rows) for rows in train_groups), default=0)
    mixed: list[dict[str, Any]] = []
    for (_task_id, dataset), rows in zip(entries, train_groups, strict=True):
        count = max(1, round(max_size * float(getattr(dataset, "weight", 1.0))))
        for index in range(count):
            mixed.append(rows[index % len(rows)])
    rng.shuffle(mixed)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "train.jsonl"
    path.write_text("\n".join(json.dumps(row, sort_keys=True) for row in mixed) + "\n")

    validation_path: Path | None = None
    if all(dataset.validation_uri for _task_id, dataset in entries):
        val_groups = [load_rows(str(dataset.validation_uri)) for _task_id, dataset in entries]
        max_val_size = max((len(rows) for rows in val_groups), default=0)
        mixed_val: list[dict[str, Any]] = []
        for (_task_id, dataset), rows in zip(entries, val_groups, strict=True):
            if not rows:
                continue
            count = max(1, round(max_val_size * float(getattr(dataset, "weight", 1.0))))
            for index in range(count):
                mixed_val.append(rows[index % len(rows)])
        rng.shuffle(mixed_val)
        validation_path = output_dir / "validation.jsonl"
        validation_path.write_text(
            "\n".join(json.dumps(row, sort_keys=True) for row in mixed_val) + "\n"
        )
    return path, validation_path


def _to_training_recipe(
    recipe: OptimizationRecipe,
    root: Path,
    *,
    dataset_path: Path | None = None,
    validation_path: Path | None = None,
) -> Recipe:
    task_ids = list(recipe.task_ids or [])
    packs = _latest_packs_for_tasks(root, task_ids)
    if not packs:
        raise ValueError("task has no evaluation pack")
    from community_llm_ml.evaluation.packs import load_pack

    pack_path = Path(packs[0]["path"])
    pack = load_pack(pack_path)
    lora = recipe.lora or LoraSpec(r=16, alpha=32, dropout=0.05)
    if dataset_path is not None:
        train_uri = str(dataset_path)
        train_sha = _sha256(dataset_path)
        train_license = recipe.dataset.license if recipe.dataset else "mixed"
        validation_uri = str(validation_path) if validation_path is not None else None
        validation_sha256 = _sha256(validation_path) if validation_path is not None else None
    else:
        assert recipe.dataset is not None
        train_uri = recipe.dataset.train_uri
        train_sha = recipe.dataset.train_sha256
        train_license = recipe.dataset.license
        validation_uri = recipe.dataset.validation_uri
        validation_sha256 = recipe.dataset.validation_sha256
    return Recipe(
        schema_version=1,
        name=recipe.id,
        base_model=BaseModelSpec(id=recipe.base_model.id, revision=recipe.base_model.revision),
        dataset=DatasetSpec(
            train_uri=train_uri,
            train_sha256=train_sha,
            validation_uri=validation_uri,
            validation_sha256=validation_sha256,
            license=train_license,
        ),
        eval=EvalSpec(
            id=pack.id,
            version=pack.version,
            cases_uri=str(Path("tuning") / "evals" / pack.id / pack.version / "cases.jsonl"),
            cases_sha256=pack.cases_sha256,
            rubric_uri=str(Path("tuning") / "evals" / pack.id / pack.version / "rubric.md"),
            rubric_sha256=pack.rubric_sha256,
        ),
        training=TrainingSpec(
            method="qlora",
            max_seq_length=recipe.training.max_seq_length,
            max_steps=recipe.training.max_steps,
            learning_rate=recipe.training.learning_rate,
            batch_size=recipe.training.batch_size,
            gradient_accumulation_steps=recipe.training.gradient_accumulation_steps,
            seed=recipe.training.seed,
            validation_fraction=recipe.training.validation_fraction,
        ),
        lora=lora,
        output=OutputSpec(
            adapter_name=recipe.output.adapter_name,
            save_steps=recipe.output.save_steps,
        ),
        visibility=recipe.visibility,
        license=recipe.license,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    sub = parser.add_subparsers(dest="command", required=True)

    validate_cmd = sub.add_parser("validate")
    validate_cmd.add_argument("recipe", type=Path)
    validate_cmd.add_argument("--sealed-dir", type=Path, default=None)

    prepare_cmd = sub.add_parser("prepare")
    prepare_cmd.add_argument("recipe", type=Path)
    prepare_cmd.add_argument("--output-dir", type=Path, required=True)
    prepare_cmd.add_argument("--sealed-dir", type=Path, default=None)

    sft_cmd = sub.add_parser("sft")
    sft_cmd.add_argument("recipe", type=Path)
    sft_cmd.add_argument("--output-dir", type=Path, required=True)
    sft_cmd.add_argument("--sealed-dir", type=Path, default=None)
    sft_cmd.add_argument("--smoke", action="store_true")
    sft_cmd.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    sft_cmd.add_argument("--max-steps", type=int, default=None)
    sft_cmd.add_argument("--max-seq-length", type=int, default=None)
    sft_cmd.add_argument("--learning-rate", type=float, default=None)
    sft_cmd.add_argument("--target-modules", default=None)

    build_cmd = sub.add_parser("build")
    build_cmd.add_argument("--bundle", default=None)
    build_cmd.add_argument("--task", action="append", dest="tasks", default=None)
    build_cmd.add_argument("--pack", action="append", dest="packs", default=None)
    build_cmd.add_argument(
        "--method",
        choices=["sft_lora", "distill", "quantize", "prune", "pipeline"],
        default="sft_lora",
    )
    build_cmd.add_argument("--base-model", default=None)
    build_cmd.add_argument("--teacher", default=None)
    build_cmd.add_argument("--student", default=None)
    build_cmd.add_argument("--max-vram-gb", type=float, default=None)
    build_cmd.add_argument("--max-p50-ms", type=int, default=None)
    build_cmd.add_argument("--target-task-rate", type=float, default=None)
    build_cmd.add_argument("--quantization", default=None)
    build_cmd.add_argument("--pruning", default=None)
    build_cmd.add_argument("--recipe-id", default=None)
    build_cmd.add_argument("--name", default=None)
    build_cmd.add_argument("--output", type=Path, default=Path("recipe.yaml"))
    build_cmd.add_argument("--json", action="store_true", dest="as_json")

    args = parser.parse_args()
    if args.command == "build":
        pack_refs = None
        if args.packs:
            pack_refs = []
            for raw in args.packs:
                pack_id, _, version = raw.partition("@")
                pack_refs.append({"id": pack_id, "version": version or None, "weight": 1.0})
        constraints = None
        if any(
            value is not None
            for value in (args.max_vram_gb, args.max_p50_ms, args.target_task_rate)
        ):
            constraints = {
                "max_vram_gb": args.max_vram_gb,
                "max_p50_ms": args.max_p50_ms,
                "target_task_rate": args.target_task_rate,
            }
        request = {
            "task_ids": args.tasks,
            "bundle_id": args.bundle,
            "training_packs": pack_refs,
            "method": args.method,
            "base_model_slug": args.base_model,
            "teacher_model_slug": args.teacher,
            "student_model_slug": args.student,
            "constraints": constraints,
            "quantization": args.quantization,
            "pruning": args.pruning,
            "recipe_id": args.recipe_id,
            "name": args.name,
        }
        try:
            preview = preview_recipe(
                load_catalog(args.root), load_snapshot_models(args.root), request
            )
        except BuilderError as exc:
            print(f"error: {exc}")
            return 1
        if args.as_json:
            print(json.dumps(preview, indent=2, sort_keys=True))
            return 0
        write_recipe_yaml(preview, args.output)
        selected = preview["selected_model"]
        print(f"wrote {args.output} · {preview['recipe']['id']} · {selected['model_slug']}")
        for warning in preview["warnings"]:
            print(f"warning: {warning}")
        return 0

    try:
        recipe = load_optimization_recipe(args.recipe)
        validate_recipe(recipe, args.root, args.sealed_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}")
        return 1

    if args.command == "validate":
        print(f"ok: {recipe.id} ({recipe.method})")
        return 0

    plan = build_plan(recipe, args.root)
    plan["recipe_sha256"] = recipe_sha256(args.recipe)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    if args.command == "prepare":
        print(f"wrote {args.output_dir / 'plan.json'}")
        return 0

    if recipe.method not in {"sft_lora", "pipeline", "distill"}:
        print(
            f"error: sft command only supports sft_lora, distill, or pipeline, got {recipe.method}"
        )
        return 1
    from community_llm_ml.training.train_lora import run_training

    dataset_path = None
    validation_path = None
    if recipe.mixtures:
        dataset_path, validation_path = _write_mixture(
            recipe, args.root, args.output_dir / "prepared"
        )
    target_modules = (
        [item.strip() for item in args.target_modules.split(",") if item.strip()]
        if args.target_modules
        else None
    )
    return run_training(
        recipe=_to_training_recipe(
            recipe,
            args.root,
            dataset_path=dataset_path,
            validation_path=validation_path,
        ),
        recipe_path=args.recipe,
        output_dir=args.output_dir / "sft",
        model_override=None,
        max_steps_override=args.max_steps,
        max_seq_length_override=args.max_seq_length,
        no_quantize=False,
        device=args.device,
        target_modules=target_modules,
        smoke=args.smoke,
        learning_rate_override=args.learning_rate,
    )


if __name__ == "__main__":
    raise SystemExit(main())
