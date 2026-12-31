# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `0.2.x` | Yes |
| `< 0.2.0` | No (upgrade to `0.2.x`) |

## Reporting a Vulnerability

Please **do not** open public GitHub issues for security vulnerabilities.

1. **GitHub Security Advisories (preferred):**
   <https://github.com/varunvs7692/lora-forge/security/advisories/new>
2. **Email:** `varunvs7692@gmail.com`

Include affected version/commit, endpoint or CLI command, reproduction steps, and potential impact. Reports are acknowledged best-effort within **5 business days**.

## Security Model & Boundaries

- **API Auth & Rate Limiting:** Configure `LORA_API_KEY` and `LORA_RATE_LIMIT_RPM` when exposing `/api/*` or `/v1/*` beyond localhost (`LoraSecurityMiddleware`).
- **CORS Hardening:** `LORA_CORS_ORIGINS` strictly validates IP literals and RFC DNS hostnames; wildcard disables credential sharing.
- **Weight Loading:** `load_lora_adapters` uses `torch.load(..., weights_only=True)` and `LoRAAdapterRegistry` enforces finite A/B tensor checks.
