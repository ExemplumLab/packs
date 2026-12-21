"""Private sealed-corpus loading and overlap helpers for content validation.

Errors returned from this module never include sealed prompts or sealed case ids so validation
output and CI logs cannot leak private content.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from community_llm_ml.evaluation.packs import load_pack, verify_version_lock
from community_llm_ml.optimization.contamination import normalize_prompt_text

MIN_OVERLAP_KEY_LENGTH = 12


@dataclass(frozen=True)
class SealedCorpus:
    case_ids: frozenset[str]
    prompt_keys: frozenset[str]


def _sealed_pack_dirs(sealed_dir: Path) -> list[Path]:
    if (sealed_dir / "pack.yaml").exists():
        return [sealed_dir]
    return [
        child
        for child in sorted(sealed_dir.iterdir(), key=lambda item: item.name)
        if child.is_dir() and (child / "pack.yaml").exists()
    ]


def load_sealed_corpus(sealed_dir: Path | None) -> tuple[SealedCorpus | None, list[str]]:
    """Load private sealed packs from ``sealed_dir`` and collect public-safe error messages."""
    if sealed_dir is None:
        return None, []
    sealed_dir = Path(sealed_dir)
    if not sealed_dir.exists() or not sealed_dir.is_dir():
        return None, [f"sealed_dir does not exist or is not a directory: {sealed_dir}"]
    try:
        pack_dirs = _sealed_pack_dirs(sealed_dir)
    except OSError as exc:
        return None, [f"sealed_dir cannot be listed: {sealed_dir}: {exc}"]
    if not pack_dirs:
        return None, [f"sealed_dir contains no sealed packs: {sealed_dir}"]
    case_ids: set[str] = set()
    prompt_keys: set[str] = set()
    errors: list[str] = []
    for path in pack_dirs:
        try:
            pack = load_pack(path)
        except Exception as exc:  # noqa: BLE001 - never expose sealed content in errors
            errors.append(
                f"sealed_dir pack {path.name} is invalid or unreadable ({type(exc).__name__})"
            )
            continue
        if pack.spec.split != "sealed":
            errors.append(f"sealed_dir pack {path.name} must declare split: sealed")
            continue
        lock_errors = verify_version_lock(pack)
        if lock_errors:
            errors.append(f"sealed_dir pack {path.name} failed its version lock check")
            continue
        for case in pack.cases:
            case_ids.add(case.id)
            key = normalize_prompt_text(case.prompt)
            if key:
                prompt_keys.add(key)
    if errors:
        return None, errors
    return SealedCorpus(frozenset(case_ids), frozenset(prompt_keys)), []


def prompt_overlaps(public_key: str, sealed_keys: frozenset[str]) -> bool:
    """Return whether a normalized public prompt overlaps any normalized sealed prompt."""
    if len(public_key) < MIN_OVERLAP_KEY_LENGTH:
        return False
    for sealed_key in sealed_keys:
        if len(sealed_key) < MIN_OVERLAP_KEY_LENGTH:
            continue
        if public_key == sealed_key or sealed_key in public_key or public_key in sealed_key:
            return True
    return False
