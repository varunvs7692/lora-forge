# Contributing to LoRA Forge

Thank you for contributing to LoRA Forge!

## Local Setup

```bash
git clone https://github.com/varunvs7692/lora-forge.git
cd lora-forge
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Verification Checklist

```bash
ruff check --no-cache src tests
mypy --no-incremental --cache-dir=NUL src tests
pytest -m "not slow" -q
```

## Pull Request Guidelines

- Keep changes focused, strictly typed (`mypy --strict`), and backed by unit tests.
- Report real measured CPU/GPU metrics honestly — never fabricate throughput or accuracy numbers.
- For security vulnerabilities, **do not** open a public issue — follow [`SECURITY.md`](SECURITY.md).
- By submitting a pull request, you agree that your contribution will be licensed under the repository's [Apache License 2.0](LICENSE), with attribution preserved in git history.
