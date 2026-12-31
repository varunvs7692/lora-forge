# Changelog

All notable changes to **LoRA Forge** are documented in this file based on tagged releases and git history.

## [Unreleased]

## [0.2.1] - 2027-01-01

### Changed
- Upgraded license from MIT to **Apache License, Version 2.0** (added `NOTICE`, `CITATION.cff`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, and issue/PR templates). Prior releases (`<= v0.2.0`) remain MIT-licensed.
- Synced `src/lora_forge/__init__.py` `__version__` (`0.1.0 -> 0.2.1`), aligned BibTeX year (`2026--2027`), and added package metadata (`authors`, `keywords`, `classifiers`, `[project.urls]`) to `pyproject.toml`.
- Added subtle upstream attribution link footer to `action.yml` summaries and README BibTeX / badge snippets.

### Fixed
- Resolved all 7 pre-existing `mypy --strict` errors in `scripts/train_gpu_qlora_hub.py`, `tests/test_v5_ops_and_hub.py`, and `tests/test_cow_openai_and_registry.py` (`torch.autocast`, typed loader cast, runtime `isinstance` narrowing).

### Security
- Added `.github/dependabot.yml` and `.github/workflows/codeql.yml` (Python; `0` open alerts).

## [0.2.0] - 2026-12-31

### Added
- Copy-on-Write prefix block sharing in `PagedKVCache`.
- Runtime `LoRAAdapterRegistry` with non-mutating attach/detach.
- OpenAI-compatible `/v1/models` and `/v1/chat/completions` (JSON + SSE) endpoints.
- `SECURITY.md` vulnerability reporting policy and gated OIDC PyPI workflow (`.github/workflows/release.yml`).
