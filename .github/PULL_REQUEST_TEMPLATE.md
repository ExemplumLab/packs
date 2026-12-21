## Summary

<!-- What pack or validation change is this? Keep it focused. -->

## Verification

```sh
uv run python scripts/validate_packs.py
uv run python scripts/validate_training_packs.py
uv run python scripts/preflight_pack.py <changed-pack-directory>
uv run pytest
```

## Checklist

- [ ] Focused change; no existing merged pack version was edited.
- [ ] Validation, preflight, and tests pass locally.
- [ ] No sealed pack content, sealed run outputs, secrets, personal data, or unlicensed content.
- [ ] License, provenance, and data rights are documented.
- [ ] Eval and training changes are not combined in this PR.
- [ ] I have reviewed AI-assisted changes and can explain them.

## Related issues

<!-- Closes #... -->
