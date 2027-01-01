# Changelog

All notable changes to **LoRA Forge** are documented in this file based on tagged releases and git history.

## [Unreleased]

## [0.3.0] - 2027-01-02

### Added
- Optional Copy-on-Write prefix sharing (`enable_prefix_cow`) in `serving_engine.py` using `PagedKVCache.fork_sequence(...)`, exposing `cow_copies` and `peak_shared_blocks` telemetry with zero block leaks and exact greedy equivalence.
- Optional `adapter_registry: LoRAAdapterRegistry | None = None` routing in `create_app` and `openai_compat.py`: registered adapters appear in `GET /v1/models` and are activated under an async lock with `try/finally` restoration in `POST /v1/chat/completions` (both JSON and SSE streaming).

### Changed
- Split `src/lora_forge/flywheel_distill.py` (`792L`) into `flywheel_io.py`, `flywheel_dpo.py`, and `flywheel_distill.py` with full backwards-compatible `__all__` re-exports.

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
