from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from community_llm_ml.data.prepare_dataset import ContaminationError, load_jsonl
from community_llm_ml.evaluation.packs import LoadedPack, load_pack

WHITESPACE_RE = re.compile(r"\s+")


def normalize_prompt_text(text: str) -> str:
    lowered = text.lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def prompt_keys_from_example(example: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    messages = example.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                keys.append(normalize_prompt_text(content))
    prompt = example.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        keys.append(normalize_prompt_text(prompt))
    return [key for key in keys if key]


def load_task_catalog(root: Path) -> dict[str, Any]:
    catalog_path = root / "tuning" / "catalog" / "tasks.yaml"
    doc = yaml.safe_load(catalog_path.read_text())
    if not isinstance(doc, dict):
        raise ValueError(f"{catalog_path}: expected a mapping")
    return doc


def task_pack_ids(root: Path, task_id: str) -> list[str]:
    doc = load_task_catalog(root)
    for task in doc.get("tasks", []):
        if task.get("id") == task_id:
            return list(task.get("packs", []))
    raise ValueError(f"unknown task_id {task_id!r}")


def bundle_task_ids(root: Path, bundle_id: str) -> list[str]:
    doc = load_task_catalog(root)
    for bundle in doc.get("bundles", []):
        if bundle.get("id") == bundle_id:
            return list(bundle.get("tasks", []))
    raise ValueError(f"unknown bundle_id {bundle_id!r}")


def eval_prompt_keys_for_task(root: Path, task_id: str) -> set[str]:
    keys: set[str] = set()
    for pack_id in task_pack_ids(root, task_id):
        for path in sorted((root / "tuning" / "evals" / pack_id).glob("*/pack.yaml")):
            pack = load_pack(path.parent)
            for case in pack.cases:
                key = normalize_prompt_text(case.prompt)
                if key:
                    keys.add(key)
    return keys


def eval_prompt_keys_for_tasks(root: Path, task_ids: Iterable[str]) -> set[str]:
    keys: set[str] = set()
    for task_id in task_ids:
        keys.update(eval_prompt_keys_for_task(root, task_id))
    return keys


def _sealed_packs(paths: Iterable[Path]) -> list[LoadedPack]:
    packs: list[LoadedPack] = []
    for path in paths:
        if (path / "pack.yaml").exists():
            packs.append(load_pack(path))
        elif path.is_dir():
            for child in sorted(path.iterdir()):
                if (child / "pack.yaml").exists():
                    packs.append(load_pack(child))
    return packs


def check_contamination(
    train_path: Path,
    eval_keys: set[str],
    *,
    sealed_dirs: Iterable[Path] | None = None,
) -> int:
    examples = load_jsonl(train_path)
    candidates = set(eval_keys)
    if sealed_dirs:
        for pack in _sealed_packs(sealed_dirs):
            for case in pack.cases:
                key = normalize_prompt_text(case.prompt)
                if key:
                    candidates.add(key)

    matches: list[str] = []
    for index, example in enumerate(examples):
        for train_key in prompt_keys_from_example(example):
            for eval_key in candidates:
                if len(eval_key) < 12 or len(train_key) < 12:
                    continue
                if train_key == eval_key or eval_key in train_key or train_key in eval_key:
                    matches.append(f"example {index}: {train_key[:120]!r}")
                    break
    if matches:
        raise ContaminationError(
            f"{train_path}: {len(matches)} training prompt(s) overlap eval prompts: "
            + "; ".join(matches[:5])
        )
    return len(matches)


def load_training_examples(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
