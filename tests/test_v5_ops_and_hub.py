"""Tests for LoRA Forge Prometheus /metrics, Auth/RateLimit, and GPU QLoRA Model Card."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from lora_forge.api import create_app


async def _asgi_get_status(app: object, path: str, headers: list[tuple[bytes, bytes]]) -> int:
    status = 0

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, object]) -> None:
        nonlocal status
        if message["type"] == "http.response.start":
            status = int(message["status"])  # type: ignore[arg-type]

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    await app(scope, receive, send)  # type: ignore[operator]
    return status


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
    assert asyncio.run(_asgi_get_status(app, "/api/benchmark", [(b"x-api-key", b"caf\xe9")])) == 401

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
