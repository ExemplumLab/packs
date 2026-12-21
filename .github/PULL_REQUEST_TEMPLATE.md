## Summary

<!-- What content change is this? Keep it to one content lane. -->

## Lane

<!-- Choose one: eval pack/pilot, training pack/recipe, model, run report, or withdrawal. -->

## Verification

```sh
uv sync --all-packages
uv run python scripts/validate_content.py
uv run python scripts/check_pr_scope.py --base origin/main
uv run pytest
```

## Checklist

- [ ] One content lane only: eval, training, model, run, or withdrawal.
- [ ] Focused change; no existing merged pack/training/recipe version was edited.
- [ ] Content validation, PR scope check, and tests pass locally.
- [ ] No sealed pack content, sealed run outputs, secrets, personal data, or unlicensed content.
- [ ] License, provenance, and data rights are documented.
- [ ] Public URLs are project URLs only (no personal GitHub links or contact details).
- [ ] `tuning/catalog` changes, if any, accompany an eval or training lane change; docs/tests/
      machinery changes are left to maintainers or made only in a `maintainer-schema-change`
      labeled PR.
- [ ] This PR does not claim verification for a community run report.
- [ ] I have reviewed AI-assisted changes and can explain them.

## Related issues

<!-- Closes #... -->
