# Changelog

All notable changes to **LoRA Forge** are documented in this file based on tagged releases and git history.

## [Unreleased]

### Changed
- Upgraded license from MIT to **Apache License, Version 2.0** (added `NOTICE`, `CITATION.cff`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, and issue/PR templates). Prior releases (`<= v0.2.0`) remain MIT-licensed.
- Added package metadata (`authors`, `keywords`, `classifiers`, `[project.urls]`) to `pyproject.toml`.
- Added subtle upstream attribution link footer to `action.yml` summaries and README BibTeX / badge snippets.

### Security
- Added `.github/dependabot.yml` and `.github/workflows/codeql.yml` (Python; `0` open alerts).

## [0.2.0] - 2026-12-31

### Added
- Copy-on-Write prefix block sharing in `PagedKVCache`.
- Runtime `LoRAAdapterRegistry` with non-mutating attach/detach.
- OpenAI-compatible `/v1/models` and `/v1/chat/completions` (JSON + SSE) endpoints.
- `SECURITY.md` vulnerability reporting policy and gated OIDC PyPI workflow (`.github/workflows/release.yml`).
