#!/usr/bin/env python3
"""Validate every committed content artifact in the repository."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from community_llm_content.validators import VALIDATOR_KINDS, validate_repository

ROOT = Path(__file__).resolve().parents[1]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--sealed-dir", type=Path, default=None)
    parser.add_argument(
        "--kinds",
        nargs="+",
        choices=sorted(VALIDATOR_KINDS),
        default=None,
        help="Limit validation to selected content kinds",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    report = validate_repository(
        args.root,
        sealed_dir=args.sealed_dir,
        kinds=set(args.kinds) if args.kinds else None,
    )
    if args.json:
        payload = {
            "ok": report.ok,
            "errors": report.errors,
            "warnings": report.warnings,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for warning in report.warnings:
            print(f"warning: {warning}", file=sys.stderr)
        for error in report.errors:
            print(f"error: {error}", file=sys.stderr)
        if report.ok:
            print("content validation passed")
        else:
            print(f"content validation failed ({len(report.errors)} error(s))")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
