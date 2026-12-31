## Summary
-

## Verification
- [ ] `ruff check --no-cache src tests`
- [ ] `mypy --no-incremental --cache-dir=NUL src tests`
- [ ] `pytest -m "not slow" -q`

## Checklist
- [ ] Non-breaking or explicitly documented
- [ ] No secrets or fabricated benchmark metrics
- [ ] Tests added/updated for behavioral changes
