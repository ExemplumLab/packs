"""PR lane, immutable version, and protected machinery scope checks."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

MAINTAINER_SCHEMA_LABEL = "maintainer-schema-change"

_LANE_PREFIXES: tuple[tuple[str, str], ...] = (
    ("tuning/evals/", "eval"),
    ("tuning/pilots/", "eval"),
    ("tuning/training-packs/", "training"),
    ("tuning/recipes/", "training"),
    ("models/", "model"),
    ("tuning/runs/", "run"),
    ("tuning/withdrawals/", "withdrawal"),
)
_IMMUTABLE_ROOTS: tuple[str, ...] = (
    "tuning/evals/",
    "tuning/pilots/",
    "tuning/training-packs/",
    "tuning/recipes/",
    "tuning/withdrawals/",
)
_CATALOG_PREFIX = "tuning/catalog/"
_PROTECTED_PREFIXES: tuple[str, ...] = (
    ".github/",
    "docs/",
    "ml/",
    "packages/",
    "scripts/",
    "tuning/schema/",
)
_PROTECTED_EXACT = frozenset(
    {
        ".gitignore",
        "CODE_OF_CONDUCT.md",
        "CONTRIBUTING.md",
        "LICENSE",
        "README.md",
        "SECURITY.md",
        "pyproject.toml",
        "tuning/README.md",
        "uv.lock",
    }
)


@dataclass(frozen=True)
class _Change:
    status: str
    path: str


def _run_git(repo: Path, args: list[str]) -> tuple[bool, str, str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            encoding="utf-8",
            errors="surrogateescape",
            check=False,
        )
    except FileNotFoundError:
        return False, "", "git executable not found"
    except OSError as exc:
        return False, "", str(exc)
    return proc.returncode == 0, proc.stdout, proc.stderr


def _resolve_commit(repo: Path, ref: str) -> str | None:
    if not ref or ref.startswith("-"):
        return None
    ok, stdout, _stderr = _run_git(
        repo,
        ["rev-parse", "--verify", "--quiet", "--end-of-options", f"{ref}^{{commit}}"],
    )
    if not ok:
        return None
    sha = stdout.strip()
    return sha or None


def _is_safe_path(path: str) -> bool:
    if not path or path.startswith("/"):
        return False
    parts = path.split("/")
    return all(part not in {"", ".", ".."} for part in parts)


def _is_protected(path: str) -> bool:
    return path in _PROTECTED_EXACT or path.startswith(_PROTECTED_PREFIXES)


def _is_immutable_root(path: str) -> bool:
    return path.startswith(_IMMUTABLE_ROOTS)


def _version_dir(path: str) -> str | None:
    parts = path.split("/")
    if (
        len(parts) >= 5
        and parts[0] == "tuning"
        and parts[1] in {"evals", "pilots", "training-packs"}
    ):
        return "/".join(parts[:4])
    if len(parts) >= 6 and parts[0] == "tuning" and parts[1] == "recipes":
        return "/".join(parts[:5])
    return None


def _lane_for(path: str) -> str | None:
    for prefix, lane in _LANE_PREFIXES:
        if path.startswith(prefix):
            return lane
    return None


def _parse_diff(output: str, errors: list[str]) -> list[_Change]:
    tokens = output.split("\0")
    if tokens and tokens[-1] == "":
        tokens.pop()
    changes: list[_Change] = []
    index = 0
    while index < len(tokens):
        raw_status = tokens[index]
        index += 1
        status = raw_status[:1]
        if not status:
            errors.append("malformed git diff output: empty status")
            break
        if status in {"R", "C"}:
            if index + 1 >= len(tokens):
                errors.append("malformed git diff output: truncated rename entry")
                break
            old_path = tokens[index]
            new_path = tokens[index + 1]
            index += 2
            changes.append(_Change("D", old_path))
            changes.append(_Change("A", new_path))
            continue
        if index >= len(tokens):
            errors.append(f"malformed git diff output: missing path for status {raw_status!r}")
            break
        path = tokens[index]
        index += 1
        changes.append(_Change(status, path))
    return changes


def check_pr_scope(
    repo: Path,
    base: str,
    head: str = "HEAD",
    *,
    labels: set[str] | None = None,
) -> list[str]:
    """Check PR lane separation, version immutability, and protected paths.

    Parameters
    ----------
    repo:
        Path to the git repository checkout.
    base:
        Git ref for the PR base commit. Missing refs fail closed.
    head:
        Git ref for the PR head commit.
    labels:
        Pull request labels; ``maintainer-schema-change`` exempts protected paths.

    Returns
    -------
    list[str]
        Validation errors. An empty list means the PR passes scope checks.
    """
    repo = Path(repo)
    label_set = set(labels or ())
    if not repo.is_dir():
        return [f"{repo}: repository directory does not exist"]
    ok, out, err = _run_git(repo, ["rev-parse", "--is-inside-work-tree"])
    if not ok or out.strip() != "true":
        detail = err.strip() or out.strip() or "not a git work tree"
        return [f"{repo}: not a git repository ({detail})"]

    base_sha = _resolve_commit(repo, base)
    if base_sha is None:
        return [f"base ref {base!r} does not exist; failing closed"]
    head_sha = _resolve_commit(repo, head)
    if head_sha is None:
        return [f"head ref {head!r} does not exist; failing closed"]

    errors: list[str] = []

    ok, tree_output, err = _run_git(
        repo,
        ["ls-tree", "-r", "--name-only", "-z", base_sha],
    )
    if not ok:
        return [f"git ls-tree failed for base {base!r}: {err.strip() or 'unknown error'}"]
    base_paths = [path for path in tree_output.split("\0") if path]
    for path in base_paths:
        if not _is_safe_path(path):
            return [f"unsafe path in base tree: {path!r}"]

    ok, diff_output, err = _run_git(
        repo,
        [
            "diff",
            "--name-status",
            "-z",
            "--no-renames",
            "--no-ext-diff",
            f"{base_sha}...{head_sha}",
            "--",
        ],
    )
    if not ok:
        return [f"git diff failed for {base!r}...{head!r}: {err.strip() or 'unknown error'}"]

    changes = _parse_diff(diff_output, errors)
    safe_changes: list[_Change] = []
    for change in changes:
        if not _is_safe_path(change.path):
            errors.append(f"unsafe path in PR diff: {change.path!r}")
            continue
        safe_changes.append(change)

    base_version_dirs = {
        version_dir for path in base_paths if (version_dir := _version_dir(path)) is not None
    }
    lane_paths: dict[str, list[str]] = {}
    catalog_paths: list[str] = []
    unknown_paths: list[str] = []

    for change in safe_changes:
        path = change.path
        if _is_protected(path):
            if MAINTAINER_SCHEMA_LABEL not in label_set:
                errors.append(
                    f"{path}: protected path requires the {MAINTAINER_SCHEMA_LABEL} label"
                )
            continue

        if _is_immutable_root(path):
            if change.status != "A":
                if path.startswith("tuning/withdrawals/"):
                    errors.append(
                        f"{path}: withdrawal records are immutable and append-only; "
                        f"may not be modified, deleted, or renamed (status {change.status})"
                    )
                else:
                    errors.append(
                        f"{path}: immutable content may not be modified, deleted, or renamed "
                        f"(status {change.status}); add a new version instead"
                    )
            else:
                version_dir = _version_dir(path)
                if version_dir is not None and version_dir in base_version_dirs:
                    errors.append(
                        f"{path}: immutable version directory {version_dir} already exists "
                        "at the base commit; add a new version instead"
                    )

        if path.startswith("tuning/runs/") and change.status != "A":
            errors.append(f"{path}: run PRs may only add new run files (status {change.status})")

        if path.startswith(_CATALOG_PREFIX):
            catalog_paths.append(path)
            continue

        lane = _lane_for(path)
        if lane is None:
            unknown_paths.append(path)
        else:
            lane_paths.setdefault(lane, []).append(path)

    for path in unknown_paths:
        errors.append(f"{path}: out of scope for a content PR; not in a recognized content lane")

    active_lanes = set(lane_paths)
    if len(active_lanes) > 1:
        details = "; ".join(
            f"{lane}: {', '.join(sorted(lane_paths[lane]))}" for lane in sorted(lane_paths)
        )
        errors.append(f"PR mixes content lanes: {details}")

    if catalog_paths:
        if not active_lanes:
            errors.append("tuning/catalog changes must accompany an eval or training lane")
        elif len(active_lanes) == 1:
            only_lane = next(iter(active_lanes))
            if only_lane not in {"eval", "training"}:
                errors.append(
                    "tuning/catalog changes may accompany eval or training, "
                    f"not the {only_lane} lane"
                )

    if active_lanes == {"run"} and (catalog_paths or unknown_paths):
        errors.append("run PRs may contain only tuning/runs/** paths")
    if active_lanes == {"withdrawal"} and (catalog_paths or unknown_paths):
        errors.append("withdrawal PRs may contain only tuning/withdrawals/** paths")

    return errors
