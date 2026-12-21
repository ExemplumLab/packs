"""Validation for public run reports."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import yaml
from community_llm_ml.evaluation.packs import LoadedPack, PackError, load_pack
from community_llm_ml.optimization.contamination import normalize_prompt_text
from community_llm_protocol.models import RunFile
from pydantic import ValidationError

from .models_content import ModelMetadata
from .sealed import SealedCorpus, load_sealed_corpus, prompt_overlaps

MAX_RUN_BYTES = 2 * 1024 * 1024
RUN_RELATIVE_PATTERN = re.compile(
    r"^tuning/runs/"
    r"(?P<pack>[a-z0-9][a-z0-9-]{1,40})/"
    r"(?P<version>[0-9]{4}-[0-9]{2})/"
    r"(?P<model>[a-z0-9][a-z0-9.-]{1,40})/"
    r"(?P<sha256>[0-9a-f]{64})\.json\Z"
)


def canonical_run_sha256(run: RunFile) -> str:
    """Return the canonical SHA-256 digest for a validated run report."""
    canonical = json.dumps(
        run.model_dump(mode="json", by_alias=True),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _contained_path(root_resolved: Path, path: Path) -> Path | None:
    try:
        resolved = path.resolve(strict=False)
    except (OSError, RuntimeError):
        return None
    if not resolved.is_relative_to(root_resolved):
        return None
    return resolved


def _validate_model_reference(root: Path, root_resolved: Path, slug: str) -> list[str]:
    model_path = root / "models" / f"{slug}.yaml"
    resolved = _contained_path(root_resolved, model_path)
    if resolved is None:
        return [f"{model_path}: path escapes repository root"]
    if not resolved.is_file():
        return [f"unknown model {slug!r}: missing models/{slug}.yaml"]
    try:
        raw = yaml.safe_load(resolved.read_text())
    except yaml.YAMLError as exc:
        return [f"{model_path}: invalid model YAML: {exc}"]
    except OSError as exc:
        return [f"{model_path}: cannot read model YAML: {exc}"]
    if not isinstance(raw, dict):
        return [f"{model_path}: model YAML must be a mapping"]
    try:
        model = ModelMetadata.model_validate(raw)
    except ValidationError as exc:
        return [f"{model_path}: invalid model metadata: {exc}"]
    if model.slug != slug:
        return [f"{model_path}: model slug {model.slug!r} does not match run model {slug!r}"]
    return []


def _validate_pack_reference(
    root: Path, root_resolved: Path, run: RunFile
) -> tuple[list[str], LoadedPack | None]:
    pack_dir = root / "tuning" / "evals" / run.pack.id / run.pack.version
    resolved = _contained_path(root_resolved, pack_dir)
    if resolved is None:
        return [f"{pack_dir}: path escapes repository root"], None
    if not resolved.is_dir():
        return [f"unknown eval pack version {run.pack.id}@{run.pack.version}"], None
    try:
        pack = load_pack(resolved)
    except PackError as exc:
        return [f"invalid eval pack version {run.pack.id}@{run.pack.version}: {exc}"], None
    except Exception as exc:  # noqa: BLE001 - malformed content must not crash validation
        return [f"invalid eval pack version {run.pack.id}@{run.pack.version}: {exc}"], None
    errors: list[str] = []
    if pack.spec.id != run.pack.id or pack.spec.version != run.pack.version:
        errors.append(
            f"pack directory {run.pack.id}@{run.pack.version} contains "
            f"{pack.spec.id}@{pack.spec.version}"
        )
    if pack.spec.split != "dev":
        errors.append(f"referenced pack version {run.pack.id}@{run.pack.version} is not dev split")
    if pack.cases_sha256 != run.pack.cases_sha256:
        errors.append(
            f"pack.cases_sha256 does not match referenced pack version "
            f"{run.pack.id}@{run.pack.version}"
        )
    return errors, pack


def _validate_run_file(
    root: Path,
    path: Path,
    *,
    sealed_corpus: SealedCorpus | None = None,
) -> tuple[list[str], str | None]:
    root = Path(root)
    path = Path(path)
    root_resolved = root.resolve(strict=False)
    root_lexical = Path(os.path.abspath(root))
    candidate = path if path.is_absolute() else root / path
    candidate_lexical = Path(os.path.abspath(candidate))
    try:
        lexical_relative = candidate_lexical.relative_to(root_lexical).as_posix()
    except ValueError:
        return [f"{path}: path escapes repository root"], None
    try:
        resolved = candidate.resolve(strict=False)
    except (OSError, RuntimeError):
        return [f"{path}: path cannot be resolved"], None
    if not resolved.is_relative_to(root_resolved):
        return [f"{path}: path escapes repository root"], None
    resolved_relative = resolved.relative_to(root_resolved).as_posix()

    if not resolved.is_file():
        return [f"{path}: expected a regular file"], None
    try:
        size = resolved.stat().st_size
    except OSError as exc:
        return [f"{path}: cannot stat run report: {exc}"], None
    if size > MAX_RUN_BYTES:
        return [f"{path}: run report size {size} exceeds maximum {MAX_RUN_BYTES} bytes"], None

    errors: list[str] = []
    if "sealed" in lexical_relative.lower() or "sealed" in resolved_relative.lower():
        errors.append(f"{path}: sealed marker in path is not allowed")
    try:
        raw_bytes = resolved.read_bytes()
    except OSError as exc:
        return [*errors, f"{path}: cannot read run report: {exc}"], None
    if len(raw_bytes) > MAX_RUN_BYTES:
        return [
            *errors,
            f"{path}: run report size {len(raw_bytes)} exceeds maximum {MAX_RUN_BYTES} bytes",
        ], None
    try:
        raw = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return [*errors, f"{path}: run report is not valid UTF-8: {exc}"], None
    if "sealed" in raw.lower():
        errors.append(f"{path}: sealed marker in content is not allowed")

    match = RUN_RELATIVE_PATTERN.fullmatch(lexical_relative)
    if match is None:
        errors.append(
            f"{path}: path must match tuning/runs/<pack>/<version>/<model>/<run_sha256>.json"
        )
    try:
        run = RunFile.model_validate_json(raw)
    except ValidationError as exc:
        errors.append(f"{path}: invalid run report: {exc}")
        return errors, None

    digest = canonical_run_sha256(run)
    if match is None:
        if candidate_lexical.name != f"{digest}.json":
            errors.append(f"{path}: filename hash does not match canonical run_sha256 {digest}")
    else:
        if match.group("pack") != run.pack.id:
            errors.append(
                f"{path}: path pack {match.group('pack')!r} does not match "
                f"run.pack.id {run.pack.id!r}"
            )
        if match.group("version") != run.pack.version:
            errors.append(
                f"{path}: path version {match.group('version')!r} does not match "
                f"run.pack.version {run.pack.version!r}"
            )
        if match.group("model") != run.model.slug:
            errors.append(
                f"{path}: path model {match.group('model')!r} does not match "
                f"run.model.slug {run.model.slug!r}"
            )
        if match.group("sha256") != digest:
            errors.append(
                f"{path}: filename hash {match.group('sha256')} does not match "
                f"canonical run_sha256 {digest}"
            )

    if run.partial:
        errors.append(f"{path}: partial runs are not allowed")
    if run.pack.split != "dev":
        errors.append(f"{path}: only dev-split runs are allowed (got {run.pack.split!r})")
    errors.extend(f"{path}: {error}" for error in run.validate_summary())
    errors.extend(
        f"{path}: {error}"
        for error in _validate_model_reference(root, root_resolved, run.model.slug)
    )
    pack_errors, dev_pack = _validate_pack_reference(root, root_resolved, run)
    errors.extend(f"{path}: {error}" for error in pack_errors)
    if dev_pack is not None:
        dev_case_ids = {case.id for case in dev_pack.cases}
        unknown_ids = sorted({item.id for item in run.items} - dev_case_ids)
        if unknown_ids:
            errors.append(
                f"{path}: run item ids do not exist in referenced dev pack: "
                + ", ".join(unknown_ids[:5])
            )
    if sealed_corpus is not None:
        overlaps = False
        for item in run.items:
            if item.id in sealed_corpus.case_ids:
                overlaps = True
                break
            for value in (item.error, item.failure_mode, item.detail):
                if value and prompt_overlaps(
                    normalize_prompt_text(value), sealed_corpus.prompt_keys
                ):
                    overlaps = True
                    break
            if overlaps:
                break
        if overlaps:
            errors.append(f"{path}: run report overlaps the private sealed corpus")
    return errors, digest


def validate_run_file(root: Path, path: Path) -> list[str]:
    """Validate one run report file and return all errors."""
    errors, _digest = _validate_run_file(root, path)
    return errors


def validate_runs(root: Path, *, sealed_dir: Path | None = None) -> list[str]:
    """Validate every run report under ``tuning/runs`` and reject duplicates."""
    root = Path(root)
    root_resolved = root.resolve(strict=False)
    sealed_corpus, sealed_errors = load_sealed_corpus(sealed_dir)
    if sealed_errors:
        return sealed_errors
    runs_root = root / "tuning" / "runs"
    if not runs_root.exists() and not runs_root.is_symlink():
        return []
    resolved_runs = _contained_path(root_resolved, runs_root)
    if resolved_runs is None:
        return [f"{runs_root}: path escapes repository root"]
    if not resolved_runs.is_dir():
        return [f"{runs_root}: expected a directory"]

    paths: list[Path] = []
    walk_root = Path(os.path.abspath(runs_root))
    for dirpath, dirnames, filenames in os.walk(walk_root, followlinks=False):
        base = Path(dirpath)
        for name in sorted(dirnames):
            child = base / name
            if child.is_symlink():
                paths.append(child)
        dirnames[:] = sorted(name for name in dirnames if not (base / name).is_symlink())
        for name in sorted(filenames):
            paths.append(base / name)
    paths.sort()

    errors: list[str] = []
    seen: dict[str, Path] = {}
    for path in paths:
        run_errors, digest = _validate_run_file(root, path, sealed_corpus=sealed_corpus)
        errors.extend(run_errors)
        if digest is None:
            continue
        first = seen.get(digest)
        if first is not None:
            errors.append(f"{path}: duplicate run_sha256 {digest} (already present at {first})")
        else:
            seen[digest] = path
    return errors
