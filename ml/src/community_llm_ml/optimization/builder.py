"""Shared Recipe Builder for the Model Lab.

The builder composes validated OptimizationRecipe v2 documents from committed Training Packs,
the Model Index catalog, and measured model results. It is used by the API preview endpoint and
by the `community-llm-optimize build` CLI command.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from community_llm_protocol import FRAMEWORK_VERSION
from pydantic import ValidationError

from community_llm_ml.optimization.recipe import (
    CompressionSpec,
    OptimizationConstraints,
    OptimizationRecipe,
)

ROOT = Path(__file__).resolve().parents[4]
CATALOG_PATH = ROOT / "apps" / "api" / "src" / "community_llm_api" / "data" / "index_catalog.json"
SNAPSHOT_PATH = ROOT / "apps" / "web" / "public" / "index.json"

METHODS = ("sft_lora", "distill", "quantize", "prune", "pipeline")
TRAINING_METHODS = {"sft_lora", "pipeline", "distill"}
METHOD_LABELS = {
    "sft_lora": "LoRA SFT",
    "distill": "Distillation",
    "quantize": "Quantization",
    "prune": "Pruning",
    "pipeline": "Pipeline",
}


class BuilderError(ValueError):
    """Raised when a recipe cannot be resolved or validated."""


def load_catalog(root: Path = ROOT) -> dict[str, Any]:
    path = root / "apps" / "api" / "src" / "community_llm_api" / "data" / "index_catalog.json"
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise BuilderError(f"could not read catalog {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise BuilderError(f"{path}: expected a JSON object")
    return data


def load_snapshot_models(root: Path = ROOT) -> list[dict[str, Any]]:
    path = root / "apps" / "web" / "public" / "index.json"
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise BuilderError(f"could not read index snapshot {path}: {exc}") from exc
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        raise BuilderError(f"{path}: missing models list")
    return [model for model in models if isinstance(model, dict)]


def _warn(warnings: list[str], message: str) -> None:
    if message not in warnings:
        warnings.append(message)


def _profile_vram(profile: Mapping[str, Any]) -> float | None:
    value = profile.get("vram_recommended_gb")
    if value is None:
        value = profile.get("vram_gb")
    return float(value) if value is not None else None


def _constraint_violations(
    stat: Mapping[str, Any],
    constraints: Mapping[str, Any],
) -> list[str]:
    violations: list[str] = []
    max_vram = constraints.get("max_vram_gb")
    if max_vram is not None:
        vram = stat.get("vram")
        if vram is None:
            violations.append(f"VRAM is unknown; cannot verify max_vram_gb={max_vram:g}")
        elif float(vram) > float(max_vram):
            violations.append(f"estimated VRAM {vram:g} GB exceeds max_vram_gb={max_vram:g}")
    max_p50 = constraints.get("max_p50_ms")
    if max_p50 is not None:
        p50 = stat.get("p50_ms")
        if p50 is None:
            violations.append(f"p50 latency is unknown; cannot verify max_p50_ms={max_p50}")
        elif int(p50) > int(max_p50):
            violations.append(f"p50 latency {p50} ms exceeds max_p50_ms={max_p50}")
    return violations


def _stat_sort_key(stat: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        -float(stat.get("rate", 0.0)),
        stat["p50_ms"] if stat.get("p50_ms") is not None else 10**12,
        stat["vram"] if stat.get("vram") is not None else 10**12,
        str(stat.get("profile_id", "")),
        str(stat.get("model_name", "")),
    )


def _model_profile_stats(
    catalog: Mapping[str, Any],
    models: Sequence[Mapping[str, Any]],
    target_packs: list[str],
) -> list[dict[str, Any]]:
    profiles_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for profile in catalog.get("profiles", []):
        if isinstance(profile, Mapping):
            profiles_by_key[(str(profile["model_slug"]), str(profile["profile_id"]))] = profile
    model_refs = catalog.get("model_refs", {})
    assert isinstance(model_refs, Mapping)
    pack_set = set(target_packs)
    stats: list[dict[str, Any]] = []

    for row in models:
        if not isinstance(row, Mapping):
            continue
        if row.get("kind", "local") != "local":
            continue
        if row.get("variant_of_model_id"):
            continue
        slug = str(row.get("slug") or "")
        if not slug or slug not in model_refs:
            continue
        ref = model_refs[slug]
        if not isinstance(ref, Mapping):
            continue
        results_by_profile: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for result in row.get("results") or []:
            if not isinstance(result, Mapping):
                continue
            if result.get("pack") not in pack_set:
                continue
            profile_id = str(result.get("profile_id") or "bf16-vllm")
            results_by_profile[profile_id].append(result)
        for profile_id, results in results_by_profile.items():
            profile = profiles_by_key.get((slug, profile_id))
            if profile is None:
                continue
            passed = sum(int(result.get("passed", 0)) for result in results)
            total = sum(int(result.get("total", 0)) for result in results)
            if total <= 0:
                continue
            rate = passed / total
            latencies = [
                float(result["p50_ms"]) for result in results if result.get("p50_ms") is not None
            ]
            p50 = int(round(sum(latencies) / len(latencies))) if latencies else None
            evidence = sorted(
                (
                    {
                        "pack": str(result.get("pack")),
                        "pack_version": str(result.get("pack_version") or ""),
                        "passed": int(result.get("passed", 0)),
                        "total": int(result.get("total", 0)),
                        "p50_ms": (
                            int(result["p50_ms"]) if result.get("p50_ms") is not None else None
                        ),
                    }
                    for result in results
                ),
                key=lambda entry: (entry["pack"], entry["pack_version"]),
            )
            observed_packs = {entry["pack"] for entry in evidence}
            missing_packs = sorted(pack_set - observed_packs)
            caveats: list[str] = []
            if profile.get("vram_source") == "estimated":
                caveats.append("VRAM is estimated; measured serving profile pending")
            if missing_packs:
                caveats.append(f"No published runs for pack(s): {', '.join(missing_packs)}")
            vram = _profile_vram(profile)
            stats.append(
                {
                    "model_slug": slug,
                    "model_name": str(row.get("name") or ref.get("id") or slug),
                    "profile_id": profile_id,
                    "quantization": str(profile.get("quantization") or ""),
                    "runtime": str(profile.get("runtime") or ""),
                    "runtime_version": str(profile.get("runtime_version") or ""),
                    "params_b": row.get("params_b")
                    if row.get("params_b") is not None
                    else ref.get("params_b"),
                    "license": (
                        row.get("license") if row.get("license") is not None else ref.get("license")
                    ),
                    "vram": vram,
                    "vram_gb": profile.get("vram_gb"),
                    "vram_recommended_gb": profile.get("vram_recommended_gb"),
                    "vram_source": str(profile.get("vram_source") or "estimated"),
                    "passed": passed,
                    "total": total,
                    "rate": rate,
                    "p50_ms": p50,
                    "evidence": evidence,
                    "caveats": caveats,
                }
            )
    return stats


def _best_by_model(stats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for stat in sorted(stats, key=_stat_sort_key):
        best.setdefault(str(stat["model_slug"]), stat)
    return sorted(best.values(), key=_stat_sort_key)


def _recommendation_payload(
    stat: Mapping[str, Any],
    rank: int,
    scope_label: str,
) -> dict[str, Any]:
    evidence = list(stat.get("evidence") or [])
    rationale = (
        f"Rank #{rank} measured base for {scope_label}: "
        f"{stat['passed']}/{stat['total']} ({float(stat['rate']):.1%}) "
        f"across {len(evidence)} eval pack(s)."
    )
    if len(evidence) > 1:
        weakest = min(
            evidence,
            key=lambda entry: (
                entry["passed"] / entry["total"] if entry["total"] else 0.0,
                entry["pack"],
            ),
        )
        rationale += f" Weakest pack: {weakest['pack']} ({weakest['passed']}/{weakest['total']})."
    return {
        "rank": rank,
        "model_slug": stat["model_slug"],
        "model_name": stat["model_name"],
        "profile_id": stat["profile_id"],
        "quantization": stat["quantization"],
        "runtime": stat["runtime"],
        "runtime_version": stat["runtime_version"],
        "params_b": stat.get("params_b"),
        "license": stat.get("license"),
        "vram_gb": stat.get("vram_gb"),
        "vram_recommended_gb": stat.get("vram_recommended_gb"),
        "vram_source": stat["vram_source"],
        "passed": stat["passed"],
        "total": stat["total"],
        "rate": stat["rate"],
        "p50_ms": stat.get("p50_ms"),
        "rationale": rationale,
        "evidence": evidence,
        "caveats": list(stat.get("caveats") or []),
    }


def _choice_from_stat(
    stat: Mapping[str, Any] | None,
    slug: str,
    model_refs: Mapping[str, Any],
    model_names: Mapping[str, str],
    *,
    overridden: bool,
    caveats: list[str] | None = None,
) -> dict[str, Any]:
    ref = model_refs.get(slug)
    fallback_name = str(ref.get("id") or slug) if isinstance(ref, Mapping) else slug
    if stat is None:
        return {
            "model_slug": slug,
            "model_name": model_names.get(slug, fallback_name),
            "profile_id": None,
            "quantization": None,
            "runtime": None,
            "runtime_version": None,
            "vram_gb": None,
            "vram_recommended_gb": None,
            "vram_source": None,
            "passed": None,
            "total": None,
            "rate": None,
            "p50_ms": None,
            "overridden": overridden,
            "caveats": list(caveats or []),
        }
    return {
        "model_slug": slug,
        "model_name": stat["model_name"],
        "profile_id": stat["profile_id"],
        "quantization": stat["quantization"],
        "runtime": stat["runtime"],
        "runtime_version": stat["runtime_version"],
        "vram_gb": stat.get("vram_gb"),
        "vram_recommended_gb": stat.get("vram_recommended_gb"),
        "vram_source": stat["vram_source"],
        "passed": stat["passed"],
        "total": stat["total"],
        "rate": stat["rate"],
        "p50_ms": stat.get("p50_ms"),
        "overridden": overridden,
        "caveats": list(caveats if caveats is not None else stat.get("caveats") or []),
    }


def _select_model(
    slug: str,
    catalog: Mapping[str, Any],
    all_stats: list[dict[str, Any]],
    constraints: Mapping[str, Any],
    model_names: Mapping[str, str],
    *,
    overridden: bool,
    check_constraints: bool,
) -> tuple[dict[str, Any], list[str]]:
    model_refs = catalog.get("model_refs", {})
    assert isinstance(model_refs, Mapping)
    ref = model_refs.get(slug)
    if not isinstance(ref, Mapping) or not ref.get("id") or not ref.get("revision"):
        raise BuilderError(
            f"model {slug!r} is not registered in the index lineup with a pinned revision"
        )
    slug_stats = [stat for stat in all_stats if stat["model_slug"] == slug]
    fitting = [stat for stat in slug_stats if not _constraint_violations(stat, constraints)]
    if fitting:
        best = sorted(fitting, key=_stat_sort_key)[0]
        violations: list[str] = []
    elif slug_stats:
        best = sorted(slug_stats, key=_stat_sort_key)[0]
        violations = _constraint_violations(best, constraints)
    else:
        choice = _choice_from_stat(
            None,
            slug,
            model_refs,
            model_names,
            overridden=overridden,
            caveats=["No published runs for the selected eval packs; this choice is unmeasured"],
        )
        return choice, []
    caveats = list(best.get("caveats") or [])
    if check_constraints:
        caveats.extend(violations)
    choice = _choice_from_stat(
        best,
        slug,
        model_refs,
        model_names,
        overridden=overridden,
        caveats=caveats,
    )
    return choice, violations if check_constraints else []


def _resolve_repo_refs(
    catalog: Mapping[str, Any],
    raw_refs: list[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    training_packs = catalog.get("training_packs", {})
    assert isinstance(training_packs, Mapping)
    resolved: list[dict[str, Any]] = []
    for ref in raw_refs:
        pack_id = str(ref.get("id") or "")
        if not pack_id:
            raise BuilderError("training pack reference is missing an id")
        pack = training_packs.get(pack_id)
        if not isinstance(pack, Mapping):
            raise BuilderError(f"unknown training pack {pack_id!r}")
        versions = pack.get("versions") or {}
        if not isinstance(versions, Mapping) or not versions:
            raise BuilderError(f"training pack {pack_id!r} has no versions")
        version = ref.get("version")
        if version is None:
            version = str(pack.get("latest_version") or max(versions))
        version = str(version)
        entry = versions.get(version)
        if not isinstance(entry, Mapping):
            raise BuilderError(f"unknown training pack version {pack_id}@{version}")
        try:
            weight = float(ref.get("weight", 1.0))
        except (TypeError, ValueError) as exc:
            raise BuilderError(f"invalid weight for training pack {pack_id!r}") from exc
        if weight <= 0:
            raise BuilderError(f"weight for training pack {pack_id!r} must be positive")
        resolved.append(
            {
                "id": pack_id,
                "version": version,
                "weight": weight,
                "entry": entry,
                "pack": pack,
            }
        )
    return resolved


def _latest_pack_for_task(
    catalog: Mapping[str, Any],
    task_id: str,
) -> dict[str, Any] | None:
    training_packs = catalog.get("training_packs", {})
    assert isinstance(training_packs, Mapping)
    candidates: list[tuple[str, str, Mapping[str, Any], Mapping[str, Any]]] = []
    for pack_id, pack in training_packs.items():
        if not isinstance(pack, Mapping):
            continue
        versions = pack.get("versions") or {}
        if not isinstance(versions, Mapping) or not versions:
            continue
        latest = str(max(versions))
        entry = versions[latest]
        if isinstance(entry, Mapping) and task_id in (entry.get("task_ids") or []):
            candidates.append((latest, str(pack_id), entry, pack))
    if not candidates:
        return None
    latest, pack_id, entry, pack = sorted(candidates, key=lambda item: (item[0], item[1]))[-1]
    return {
        "id": pack_id,
        "version": latest,
        "weight": 1.0,
        "entry": entry,
        "pack": pack,
    }


def _default_recipe_id(bundle_id: str | None, task_ids: list[str], method: str) -> str:
    if bundle_id:
        base = bundle_id
    elif len(task_ids) == 1:
        base = task_ids[0]
    else:
        base = f"{task_ids[0]}-mix-{len(task_ids)}"
    raw = f"{base}-{method.replace('_', '-')}-v1"
    slug = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    if len(slug) > 64:
        slug = slug[:64].rstrip("-")
    if len(slug) < 3:
        slug = "lab-recipe"
    return slug


def _default_recipe_name(
    bundle: Mapping[str, Any] | None,
    task_ids: list[str],
    tasks_by_id: Mapping[str, Mapping[str, Any]],
    method: str,
) -> str:
    label = METHOD_LABELS.get(method, method)
    if bundle is not None:
        return f"{bundle.get('title') or bundle.get('id')} {label}"
    if len(task_ids) == 1:
        return f"{tasks_by_id[task_ids[0]]['title']} {label}"
    return f"{len(task_ids)}-task mix {label}"


def _pack_lookup(
    catalog: Mapping[str, Any] | None,
    pack_id: str | None,
    version: str | None,
) -> Mapping[str, Any] | None:
    if not catalog or not pack_id:
        return None
    training_packs = catalog.get("training_packs", {})
    if not isinstance(training_packs, Mapping):
        return None
    pack = training_packs.get(pack_id)
    if not isinstance(pack, Mapping):
        return None
    versions = pack.get("versions", {})
    if not isinstance(versions, Mapping):
        return None
    selected = version or (max(versions) if versions else None)
    entry = versions.get(selected)
    return entry if isinstance(entry, Mapping) else None


def _enrich_dataset_entries(
    catalog: Mapping[str, Any] | None,
    entries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for raw in entries:
        item = dict(raw)
        entry = _pack_lookup(
            catalog,
            str(item["pack_id"]) if item.get("pack_id") is not None else None,
            str(item["pack_version"]) if item.get("pack_version") is not None else None,
        )
        if entry is not None and item.get("pack_sha256") is None:
            item["pack_sha256"] = entry.get("pack_sha256")
        enriched.append(item)
    return enriched


def build_recipe_manifest(
    recipe: Mapping[str, Any],
    yaml_text: str,
    *,
    catalog: Mapping[str, Any] | None = None,
    datasets: Sequence[Mapping[str, Any]] | None = None,
    training_packs: Sequence[Mapping[str, Any]] | None = None,
    eval_packs: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return a deterministic manifest for a schema-v2 optimization recipe.

    The manifest is the portable record of what a recipe references: recipe hash, pinned model
    revisions, training pack/dataset hashes, and the eval packs needed for the release gate.
    It deliberately has no timestamps so identical recipe bytes produce identical manifests.
    """
    recipe_sha256 = hashlib.sha256(yaml_text.encode("utf-8")).hexdigest()
    task_ids = [str(item) for item in (recipe.get("task_ids") or [])]
    if datasets is None:
        derived: list[dict[str, Any]] = []
        single = recipe.get("dataset")
        if isinstance(single, Mapping):
            derived.append({"task_id": task_ids[0] if task_ids else None, **dict(single)})
        for mixture in recipe.get("mixtures") or []:
            if isinstance(mixture, Mapping):
                derived.append(dict(mixture))
        dataset_entries: list[dict[str, Any]] = []
        for raw in derived:
            item = dict(raw)
            task_id = item.get("task_id")
            train_uri = item.get("train_uri")
            pack_id = item.get("pack_id")
            pack_version = item.get("pack_version")
            if catalog and train_uri:
                training = catalog.get("training_packs", {})
                if isinstance(training, Mapping):
                    for candidate_id, candidate in training.items():
                        if not isinstance(candidate, Mapping):
                            continue
                        versions = candidate.get("versions", {})
                        if not isinstance(versions, Mapping):
                            continue
                        for version, entry in versions.items():
                            if not isinstance(entry, Mapping):
                                continue
                            if entry.get("train_uri") == train_uri and (
                                task_id is None or task_id in (entry.get("task_ids") or [])
                            ):
                                pack_id = str(candidate_id)
                                pack_version = str(version)
                                item["pack_sha256"] = entry.get("pack_sha256")
                                break
                        if pack_id:
                            break
            if pack_id:
                item["pack_id"] = str(pack_id)
            if pack_version:
                item["pack_version"] = str(pack_version)
            dataset_entries.append(item)
    else:
        dataset_entries = _enrich_dataset_entries(catalog, datasets)

    pack_entries: list[dict[str, Any]] = []
    if training_packs is not None:
        for pack_payload in training_packs:
            item = dict(pack_payload)
            entry = _pack_lookup(
                catalog,
                str(item["id"]) if item.get("id") is not None else None,
                str(item["version"]) if item.get("version") is not None else None,
            )
            if entry is not None and item.get("pack_sha256") is None:
                item["pack_sha256"] = entry.get("pack_sha256")
            pack_entries.append(item)
    else:
        seen_packs: set[tuple[str, str]] = set()
        for item in dataset_entries:
            pack_id = item.get("pack_id")
            version = item.get("pack_version")
            if not pack_id or not version:
                continue
            key = (str(pack_id), str(version))
            if key in seen_packs:
                continue
            seen_packs.add(key)
            entry = _pack_lookup(catalog, key[0], key[1])
            pack_entries.append(
                {
                    "id": key[0],
                    "version": key[1],
                    "pack_sha256": entry.get("pack_sha256") if entry else item.get("pack_sha256"),
                    "weight": item.get("weight", 1.0),
                }
            )

    eval_entries: list[dict[str, Any]] = []
    if eval_packs is not None:
        eval_entries = [dict(item) for item in eval_packs]
    elif catalog:
        tasks = {
            str(task["id"]): task
            for task in (catalog.get("tasks") or [])
            if isinstance(task, Mapping) and task.get("id")
        }
        pack_ids: list[str] = []
        for task_id in task_ids:
            task = tasks.get(task_id)
            if not task:
                continue
            for pack_id in task.get("packs") or []:
                if pack_id not in pack_ids:
                    pack_ids.append(str(pack_id))
        packs_catalog = catalog.get("packs", {})
        if isinstance(packs_catalog, Mapping):
            for pack_id in pack_ids:
                info = packs_catalog.get(pack_id)
                if not isinstance(info, Mapping):
                    eval_entries.append(
                        {"id": pack_id, "version": None, "cases": None, "categories": []}
                    )
                    continue
                versions = info.get("versions", {})
                latest = max(versions) if isinstance(versions, Mapping) and versions else None
                version_info = (
                    versions.get(latest, {}) if latest and isinstance(versions, Mapping) else {}
                )
                eval_entries.append(
                    {
                        "id": pack_id,
                        "version": latest,
                        "cases": version_info.get("case_count")
                        if isinstance(version_info, Mapping)
                        else None,
                        "categories": list(info.get("categories") or []),
                    }
                )

    return {
        "schema_version": 1,
        "framework_version": FRAMEWORK_VERSION,
        "recipe_schema_version": int(recipe.get("schema_version") or 2),
        "recipe_id": str(recipe.get("id") or ""),
        "recipe_name": str(recipe.get("name") or ""),
        "recipe_sha256": recipe_sha256,
        "method": str(recipe.get("method") or ""),
        "task_ids": task_ids,
        "bundle_id": recipe.get("bundle_id"),
        "base_model": recipe.get("base_model"),
        "teacher": recipe.get("teacher"),
        "student": recipe.get("student"),
        "datasets": dataset_entries,
        "training_packs": pack_entries,
        "evaluation": {
            "sealed_gate": bool(
                isinstance(recipe.get("evaluation"), Mapping)
                and recipe["evaluation"].get("sealed_gate", True)
            ),
            "packs": eval_entries,
        },
        "license": recipe.get("license"),
        "visibility": recipe.get("visibility") or "public",
    }


def preview_recipe(
    catalog: Mapping[str, Any],
    models: Sequence[Mapping[str, Any]],
    request: Mapping[str, Any],
) -> dict[str, Any]:
    raw_tasks = request.get("task_ids")
    task_ids: list[str] | None = None
    if raw_tasks is not None:
        if not isinstance(raw_tasks, list) or not all(isinstance(item, str) for item in raw_tasks):
            raise BuilderError("task_ids must be a list of strings")
        if len(set(raw_tasks)) != len(raw_tasks):
            raise BuilderError("task_ids must be unique")
        task_ids = list(raw_tasks)
    bundle_id = request.get("bundle_id")
    if bundle_id is not None and not isinstance(bundle_id, str):
        raise BuilderError("bundle_id must be a string")
    method = str(request.get("method") or "sft_lora")
    if method not in METHODS:
        raise BuilderError(f"unknown method {method!r}")

    tasks_list = catalog.get("tasks") or []
    tasks_by_id = {
        str(task["id"]): task for task in tasks_list if isinstance(task, Mapping) and task.get("id")
    }
    bundles_by_id = {
        str(bundle["id"]): bundle
        for bundle in (catalog.get("bundles") or [])
        if isinstance(bundle, Mapping) and bundle.get("id")
    }
    bundle: Mapping[str, Any] | None = None
    if bundle_id:
        bundle = bundles_by_id.get(bundle_id)
        if bundle is None:
            raise BuilderError(f"unknown bundle {bundle_id!r}")
        bundle_tasks = list(bundle.get("tasks") or [])
        if task_ids is not None:
            if not task_ids:
                raise BuilderError("task_ids cannot be empty")
            if set(task_ids) != set(bundle_tasks):
                raise BuilderError("task_ids do not match the selected bundle")
        tasks = bundle_tasks
    elif task_ids is not None:
        if not task_ids:
            raise BuilderError("task_ids cannot be empty")
        tasks = task_ids
    else:
        tasks = []

    unknown_tasks = [task for task in tasks if task not in tasks_by_id]
    if unknown_tasks:
        raise BuilderError(f"unknown task(s): {', '.join(unknown_tasks)}")
    if bundle is None and task_ids is None and not request.get("training_packs"):
        raise BuilderError("provide task_ids, bundle_id, or training_packs")

    raw_pack_refs = request.get("training_packs")
    warnings: list[str] = []
    resolved: list[dict[str, Any]] = []
    if raw_pack_refs is not None:
        if not isinstance(raw_pack_refs, list):
            raise BuilderError("training_packs must be a list")
        if not raw_pack_refs:
            raise BuilderError("select at least one training pack")
        resolved = _resolve_repo_refs(catalog, raw_pack_refs)
    else:
        if not tasks:
            raise BuilderError("provide task_ids, bundle_id, or training_packs")
        missing: list[str] = []
        seen: set[tuple[str, str]] = set()
        for task in tasks:
            found = _latest_pack_for_task(catalog, task)
            if found is None:
                missing.append(task)
                continue
            key = (found["id"], found["version"])
            if key not in seen:
                seen.add(key)
                resolved.append(found)
        if missing:
            raise BuilderError(
                "no training pack available for task(s): "
                f"{', '.join(missing)}; select a different task or add a Training Pack"
            )

    if not tasks:
        union: list[str] = []
        for pack_ref in resolved:
            for task in pack_ref["entry"].get("task_ids") or []:
                if task not in union:
                    union.append(task)
        tasks = union
    unknown_tasks = [task for task in tasks if task not in tasks_by_id]
    if unknown_tasks:
        raise BuilderError(f"unknown task(s): {', '.join(unknown_tasks)}")

    pack_for_task: dict[str, dict[str, Any]] = {}
    explicit_selection = bundle is not None or task_ids is not None
    for task in tasks:
        matches = [
            pack_ref for pack_ref in resolved if task in (pack_ref["entry"].get("task_ids") or [])
        ]
        if not matches:
            raise BuilderError(f"no training pack selected for task {task!r}")
        if len(matches) > 1:
            labels = ", ".join(f"{item['id']}@{item['version']}" for item in matches)
            raise BuilderError(
                f"multiple training packs selected for task {task!r}: {labels}; select one per task"
            )
        pack_for_task[task] = matches[0]
    selected_tasks = set(tasks)
    for pack_ref in resolved:
        covered = set(pack_ref["entry"].get("task_ids") or [])
        if not (covered & selected_tasks):
            raise BuilderError(
                f"training pack {pack_ref['id']}@{pack_ref['version']} does not cover a selected task"
            )
        if explicit_selection:
            extra = sorted(covered - selected_tasks)
            if extra:
                raise BuilderError(
                    f"training pack {pack_ref['id']}@{pack_ref['version']} covers tasks not selected: "
                    f"{', '.join(extra)}"
                )

    unique_packs: list[dict[str, Any]] = []
    seen_pack_keys: set[tuple[str, str]] = set()
    for task in tasks:
        pack_ref = pack_for_task[task]
        key = (pack_ref["id"], pack_ref["version"])
        if key not in seen_pack_keys:
            seen_pack_keys.add(key)
            unique_packs.append(pack_ref)

    first_defaults = unique_packs[0]["entry"].get("defaults") or {}
    if not isinstance(first_defaults, Mapping):
        first_defaults = {}
    for pack_ref in unique_packs[1:]:
        defaults = pack_ref["entry"].get("defaults") or {}
        if defaults != first_defaults:
            _warn(
                warnings,
                "Selected training packs define different defaults; using defaults from "
                f"{unique_packs[0]['id']}@{unique_packs[0]['version']}. Review lora/training settings.",
            )
            break

    raw_constraints = request.get("constraints")
    if raw_constraints is None:
        raw_constraints = first_defaults.get("constraints") or {}
    try:
        constraints_model = OptimizationConstraints.model_validate(raw_constraints)
    except ValidationError as exc:
        raise BuilderError(f"invalid constraints: {exc}") from exc
    constraints = constraints_model.model_dump(mode="json", exclude_none=True)

    compression_raw = first_defaults.get("compression") or {}
    if not isinstance(compression_raw, Mapping):
        compression_raw = {}
    compression: dict[str, Any] = {
        key: value
        for key, value in compression_raw.items()
        if value is not None
        and key
        not in (
            "calibration_uri",
            "calibration_sha256",
        )
    }
    if request.get("quantization") is not None:
        compression["quantization"] = str(request["quantization"])
    if request.get("pruning") is not None:
        compression["pruning"] = str(request["pruning"])
    if request.get("iterative") is not None:
        compression["iterative"] = bool(request["iterative"])
    if method == "quantize" and compression.get("quantization", "none") == "none":
        compression["quantization"] = "gguf_q4_k_m"
        _warn(
            warnings, "Quantize method requires a quantization setting; defaulted to gguf_q4_k_m."
        )
    if method == "prune" and compression.get("pruning", "none") == "none":
        compression["pruning"] = "structured_heads"
        _warn(warnings, "Prune method requires a pruning setting; defaulted to structured_heads.")
    try:
        compression_model = CompressionSpec.model_validate(compression)
    except ValidationError as exc:
        raise BuilderError(f"invalid compression settings: {exc}") from exc
    compression = compression_model.model_dump(mode="json", exclude_none=True)

    training = copy.deepcopy(first_defaults.get("training"))
    if not isinstance(training, Mapping):
        raise BuilderError("training pack defaults are missing training settings")
    lora = first_defaults.get("lora")
    if method in {"sft_lora", "pipeline"} and not isinstance(lora, Mapping):
        raise BuilderError(f"method {method} requires lora settings in training pack defaults")
    lora = copy.deepcopy(dict(lora)) if isinstance(lora, Mapping) else None
    if method in {"quantize", "prune"}:
        lora = None
    max_steps = int(training.get("max_steps", 1))
    output = {
        "adapter_name": _default_recipe_id(bundle_id, tasks, method),
        "save_steps": max(1, min(50, max_steps // 2 if max_steps >= 2 else 1)),
    }
    output["adapter_name"] = (
        str(request.get("recipe_id"))
        if request.get("recipe_id") is not None
        else output["adapter_name"]
    )

    eval_packs: list[str] = []
    for task in tasks:
        for pack_id in tasks_by_id[task].get("packs") or []:
            if pack_id not in eval_packs:
                eval_packs.append(str(pack_id))
    all_stats = _model_profile_stats(catalog, models, eval_packs)
    filtered_stats = [stat for stat in all_stats if not _constraint_violations(stat, constraints)]
    recommendations = [
        _recommendation_payload(stat, rank, _scope_label(bundle, tasks, tasks_by_id))
        for rank, stat in enumerate(_best_by_model(filtered_stats)[:3], start=1)
    ]
    model_refs = catalog.get("model_refs", {})
    assert isinstance(model_refs, Mapping)
    model_names: dict[str, str] = {}
    for row in models:
        if isinstance(row, Mapping) and row.get("slug"):
            model_names[str(row["slug"])] = str(row.get("name") or row["slug"])
    for slug, ref in model_refs.items():
        if isinstance(ref, Mapping):
            model_names.setdefault(str(slug), str(ref.get("id") or slug))

    base_override = request.get("base_model_slug")
    teacher_override = request.get("teacher_model_slug")
    student_override = request.get("student_model_slug")
    teacher_choice: dict[str, Any] | None = None
    student_choice: dict[str, Any] | None = None
    selected_choice: dict[str, Any]
    base_slug: str

    if method == "distill":
        teacher_slug = teacher_override or (
            recommendations[0]["model_slug"] if recommendations else None
        )
        if teacher_slug is None:
            raise BuilderError(
                "distillation needs a teacher model; relax constraints or set teacher_model_slug"
            )
        if not isinstance(teacher_slug, str):
            raise BuilderError("teacher_model_slug must be a string")
        teacher_choice, _ = _select_model(
            teacher_slug,
            catalog,
            all_stats,
            constraints,
            model_names,
            overridden=bool(teacher_override),
            check_constraints=False,
        )
        if (
            teacher_override
            and recommendations
            and teacher_slug != recommendations[0]["model_slug"]
        ):
            _warn(
                warnings,
                f"Teacher {teacher_slug} overrides recommended {recommendations[0]['model_slug']}.",
            )
        student_slug_raw = student_override or base_override
        if student_slug_raw is None:
            fitting_by_model = _best_by_model(filtered_stats)
            candidates = [stat for stat in fitting_by_model if stat["model_slug"] != teacher_slug]
            if not candidates:
                raise BuilderError(
                    "distillation requires two distinct registered models under the constraints; "
                    "set student_model_slug or relax max_vram_gb"
                )
            candidates.sort(
                key=lambda stat: (
                    stat.get("params_b") if stat.get("params_b") is not None else 10**9,
                    stat["vram"] if stat.get("vram") is not None else 10**9,
                    -stat["rate"],
                    stat["model_name"],
                )
            )
            student_slug = str(candidates[0]["model_slug"])
            student_overridden = False
        else:
            if not isinstance(student_slug_raw, str):
                raise BuilderError("student_model_slug must be a string")
            student_slug = student_slug_raw
            student_overridden = True
        if student_slug == teacher_slug:
            raise BuilderError("distillation requires distinct teacher and student models")
        student_choice, violations = _select_model(
            student_slug,
            catalog,
            all_stats,
            constraints,
            model_names,
            overridden=student_overridden,
            check_constraints=True,
        )
        for violation in violations:
            _warn(warnings, f"{student_slug}: {violation}")
        selected_choice = student_choice
        base_slug = student_slug
    else:
        if teacher_override or student_override:
            _warn(
                warnings, "teacher_model_slug/student_model_slug are only used with method distill."
            )
        if base_override is not None:
            if not isinstance(base_override, str):
                raise BuilderError("base_model_slug must be a string")
            base_slug = base_override
            selected_choice, violations = _select_model(
                base_slug,
                catalog,
                all_stats,
                constraints,
                model_names,
                overridden=True,
                check_constraints=True,
            )
            for violation in violations:
                _warn(warnings, f"{base_slug}: {violation}")
            if recommendations and base_slug != recommendations[0]["model_slug"]:
                _warn(
                    warnings,
                    f"Base model {base_slug} overrides recommended "
                    f"{recommendations[0]['model_slug']}.",
                )
        else:
            if not recommendations:
                raise BuilderError(
                    "no model recommendations satisfy the constraints; "
                    "relax constraints or set base_model_slug"
                )
            base_slug = str(recommendations[0]["model_slug"])
            selected_choice, _ = _select_model(
                base_slug,
                catalog,
                all_stats,
                constraints,
                model_names,
                overridden=False,
                check_constraints=True,
            )

    recipe_id = (
        str(request["recipe_id"])
        if request.get("recipe_id") is not None
        else _default_recipe_id(bundle_id, tasks, method)
    )

    def model_spec_for(slug: str) -> dict[str, str]:
        ref = model_refs.get(slug)
        if not isinstance(ref, Mapping) or not ref.get("id") or not ref.get("revision"):
            raise BuilderError(
                f"model {slug!r} is not registered in the index lineup with a pinned revision"
            )
        return {"id": str(ref["id"]), "revision": str(ref["revision"])}

    base_spec = model_spec_for(base_slug)
    teacher_spec = model_spec_for(str(teacher_choice["model_slug"])) if teacher_choice else None
    student_spec = model_spec_for(str(student_choice["model_slug"])) if student_choice else None
    recipe_name = (
        str(request["name"])
        if request.get("name") is not None
        else _default_recipe_name(bundle, tasks, tasks_by_id, method)
    )

    dataset_entries: list[dict[str, Any]] = []
    for task in tasks:
        pack_ref = pack_for_task[task]
        entry = pack_ref["entry"]
        pack_meta = pack_ref["pack"]
        item: dict[str, Any] = {
            "task_id": task,
            "pack_id": pack_ref["id"],
            "pack_version": pack_ref["version"],
            "train_uri": entry["train_uri"],
            "train_sha256": entry["train_sha256"],
            "license": entry.get("license") or pack_meta.get("license") or "unknown",
            "provenance": entry.get("provenance") or pack_meta.get("provenance") or "authored",
            "weight": pack_ref["weight"],
            "train_count": entry.get("train_count"),
            "validation_count": entry.get("validation_count"),
        }
        if entry.get("validation_uri") and entry.get("validation_sha256"):
            item["validation_uri"] = entry["validation_uri"]
            item["validation_sha256"] = entry["validation_sha256"]
        dataset_entries.append(item)

    licenses = sorted({str(item["license"]) for item in dataset_entries})
    top_license = licenses[0] if len(licenses) == 1 else "mixed"
    recipe_raw: dict[str, Any] = {
        "schema_version": 2,
        "id": recipe_id,
        "name": recipe_name,
        "task_ids": tasks,
    }
    if bundle_id:
        recipe_raw["bundle_id"] = bundle_id
    recipe_raw["base_model"] = base_spec
    recipe_raw["method"] = method
    if teacher_spec:
        recipe_raw["teacher"] = teacher_spec
    if student_spec:
        recipe_raw["student"] = student_spec
    if len(tasks) == 1:
        only = dataset_entries[0]
        dataset = {
            key: only[key]
            for key in (
                "train_uri",
                "train_sha256",
                "validation_uri",
                "validation_sha256",
                "license",
                "provenance",
            )
            if key in only
        }
        recipe_raw["dataset"] = dataset
    else:
        recipe_raw["mixtures"] = [
            {
                key: item[key]
                for key in (
                    "task_id",
                    "train_uri",
                    "train_sha256",
                    "validation_uri",
                    "validation_sha256",
                    "license",
                    "provenance",
                    "weight",
                )
                if key in item
            }
            for item in dataset_entries
        ]
    recipe_raw["training"] = dict(training)
    if lora is not None:
        recipe_raw["lora"] = lora
    recipe_raw["output"] = output
    recipe_raw["compression"] = compression
    if constraints:
        recipe_raw["constraints"] = constraints
    recipe_raw["evaluation"] = {"sealed_gate": True}
    recipe_raw["license"] = top_license
    visibility = request.get("visibility") or "public"
    if visibility not in {"public", "private"}:
        raise BuilderError("visibility must be public or private")
    recipe_raw["visibility"] = visibility

    try:
        recipe = OptimizationRecipe.model_validate(recipe_raw)
    except ValidationError as exc:
        raise BuilderError(f"generated recipe is invalid: {exc}") from exc
    recipe_dict = recipe.model_dump(mode="json", exclude_none=True)
    recipe_yaml = yaml.safe_dump(recipe_dict, sort_keys=False)

    packs_catalog = catalog.get("packs", {})
    assert isinstance(packs_catalog, Mapping)
    plan_eval_packs: list[dict[str, Any]] = []
    for pack_id in eval_packs:
        info = packs_catalog.get(pack_id)
        if not isinstance(info, Mapping):
            plan_eval_packs.append(
                {"id": pack_id, "version": None, "cases": None, "categories": []}
            )
            continue
        versions = info.get("versions") or {}
        latest = str(max(versions)) if isinstance(versions, Mapping) and versions else None
        version_info = versions.get(latest, {}) if latest and isinstance(versions, Mapping) else {}
        plan_eval_packs.append(
            {
                "id": pack_id,
                "version": latest,
                "cases": version_info.get("case_count")
                if isinstance(version_info, Mapping)
                else None,
                "categories": list(info.get("categories") or []),
            }
        )

    recipe_sha256 = hashlib.sha256(recipe_yaml.encode("utf-8")).hexdigest()
    plan = {
        "recipe_id": recipe.id,
        "recipe_sha256": recipe_sha256,
        "task_ids": tasks,
        "bundle_id": bundle_id,
        "method": method,
        "base_model": recipe.base_model.model_dump(),
        "teacher": recipe.teacher.model_dump() if recipe.teacher else None,
        "student": recipe.student.model_dump() if recipe.student else None,
        "datasets": dataset_entries,
        "training_packs": [
            {
                "id": pack_ref["id"],
                "version": pack_ref["version"],
                "task_ids": list(pack_ref["entry"].get("task_ids") or []),
                "weight": pack_ref["weight"],
                "train_count": pack_ref["entry"].get("train_count"),
                "validation_count": pack_ref["entry"].get("validation_count"),
            }
            for pack_ref in unique_packs
        ],
        "constraints": constraints,
        "compression": recipe.compression.model_dump(mode="json", exclude_none=True),
        "training": recipe.training.model_dump(mode="json"),
        "evaluation": {
            "sealed_gate": recipe.evaluation.sealed_gate,
            "packs": plan_eval_packs,
        },
    }
    commands = [
        "community-llm-optimize validate recipe.yaml",
        f"community-llm-optimize prepare recipe.yaml --output-dir runs/{recipe.id}",
    ]
    if method in {"sft_lora", "pipeline"}:
        commands.append(f"community-llm-optimize sft recipe.yaml --output-dir runs/{recipe.id}")
    manifest = build_recipe_manifest(
        recipe_dict,
        recipe_yaml,
        catalog=catalog,
        datasets=dataset_entries,
        training_packs=[
            {
                "id": pack_ref["id"],
                "version": pack_ref["version"],
                "weight": pack_ref["weight"],
                "task_ids": list(pack_ref["entry"].get("task_ids") or []),
                "train_count": pack_ref["entry"].get("train_count"),
                "validation_count": pack_ref["entry"].get("validation_count"),
                "pack_sha256": pack_ref["entry"].get("pack_sha256"),
            }
            for pack_ref in unique_packs
        ],
        eval_packs=plan_eval_packs,
    )
    return {
        "recipe": recipe_dict,
        "yaml": recipe_yaml,
        "plan": plan,
        "recipe_sha256": recipe_sha256,
        "manifest": manifest,
        "recommendations": recommendations,
        "selected_model": selected_choice,
        "teacher_model": teacher_choice,
        "student_model": student_choice,
        "warnings": warnings,
        "validation": {"valid": True, "errors": []},
        "commands": commands,
    }


def _scope_label(
    bundle: Mapping[str, Any] | None,
    tasks: list[str],
    tasks_by_id: Mapping[str, Mapping[str, Any]],
) -> str:
    if bundle is not None:
        return str(bundle.get("title") or bundle.get("id"))
    if len(tasks) == 1:
        return str(tasks_by_id[tasks[0]]["title"])
    return f"{len(tasks)}-task mix"


def write_recipe_yaml(preview: Mapping[str, Any], output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(str(preview["yaml"]))
    return output


def builder_root(root: Path = ROOT) -> Path:
    """Compatibility helper for callers that want to locate the repo root."""
    return root
