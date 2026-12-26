"""Tests for LoRA Forge Prometheus /metrics, Auth/RateLimit, and GPU QLoRA Model Card."""

from __future__ import annotations

from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from lora_forge.api import create_app


def test_lora_ops_middleware_and_gpu_model_card_dry_run(tmp_path: Path) -> None:
    from scripts.train_gpu_qlora_hub import run_gpu_peft_pipeline

    out = run_gpu_peft_pipeline(out_dir=tmp_path / "card_out", dry_run=True)
    assert out["status"] == "dry_run_ok"
    readme = (tmp_path / "card_out" / "README.md").read_text(encoding="utf-8")
    assert "base_model:" in readme
    assert "library_name: lora-forge" in readme

    app = create_app(api_key="lora-secret", rate_limit_rpm=2)
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 401
    assert client.get("/api/benchmark").status_code == 401

    h = {"Authorization": "Bearer lora-secret"}
    assert client.get("/api/benchmark", headers=h).status_code == 200
    assert client.get("/api/benchmark", headers=h).status_code == 200
    assert client.get("/api/benchmark", headers=h).status_code == 429
    assert client.get("/unmatched_lora_404").status_code == 404
    raw_non_ascii = httpx.Headers([(b"x-api-key", b"caf\xe9")])
    assert client.get("/api/benchmark", headers=raw_non_ascii).status_code == 401

    m = client.get("/metrics", headers=h)
    assert m.status_code == 200
    assert "http_requests_total" in m.text
    assert 'path="/unmatched"' in m.text
    assert "unmatched_lora_404" not in m.text
    assert "security_auth_rejections_total" in m.text
    assert 'security_auth_rejections_total{service="lora-forge"} 3' in m.text
    assert 'security_rate_limited_total{service="lora-forge"} 1' in m.text


def test_cors_disables_credentials_for_wildcard() -> None:
    app_wild = create_app(cors_origins=["*"])
    c_wild = TestClient(app_wild)
    r_wild = c_wild.get("/health", headers={"Origin": "https://example.com"})
    assert r_wild.status_code == 200
    assert r_wild.headers.get("access-control-allow-origin") == "*"
    assert "access-control-allow-credentials" not in r_wild.headers

    app_local = create_app()
    c_local = TestClient(app_local)
    r_ok = c_local.get("/health", headers={"Origin": "http://localhost:3000"})
    assert r_ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert r_ok.headers.get("access-control-allow-credentials") == "true"
    r_bad = c_local.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r_bad.headers
