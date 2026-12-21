#!/usr/bin/env python3
"""Check pull request content lanes, version immutability, and protected paths."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from community_llm_content.scope import check_pr_scope

ROOT = Path(__file__).resolve().parents[1]


def _default_repo() -> Path:
    cwd = Path.cwd()
    for candidate in (cwd, *cwd.parents):
        if (candidate / ".git").exists():
            return candidate
    return ROOT


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Repository root to check (defaults to the current git repository or this checkout)",
    )
    parser.add_argument("--base", required=True, help="PR base git ref")
    parser.add_argument("--head", default="HEAD", help="PR head git ref (default: HEAD)")
    parser.add_argument(
        "--labels",
        default="",
        help="Comma-separated PR labels (e.g. maintainer-schema-change)",
    )
    args = parser.parse_args(argv)

    labels = {label.strip() for label in args.labels.split(",") if label.strip()}
    repo = args.root if args.root is not None else _default_repo()
    errors = check_pr_scope(repo, args.base, args.head, labels=labels)
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        print(f"PR scope check failed ({len(errors)} error(s))")
        return 1
    print("PR scope check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
