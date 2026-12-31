"""Tests for LoRA Forge Prometheus /metrics, Auth/RateLimit, and GPU QLoRA Model Card."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lora_forge.api import _parse_cors_origins, create_app


async def _asgi_get_status(app: object, path: str, headers: list[tuple[bytes, bytes]]) -> int:
    status = 0

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, object]) -> None:
        nonlocal status
        if message["type"] == "http.response.start":
            raw_status = message["status"]
            assert isinstance(raw_status, int)
            status = raw_status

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


def test_cors_origins_env_json_and_csv_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    # Exhaustive unit checks for JSON-array, CSV, wildcard, blank, and IPv6 cases.
    assert _parse_cors_origins('["http://127.0.0.1:3000","http://localhost:3000"]') == [
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ]
    assert _parse_cors_origins(' ["http://a.example", "  ", "http://b.example"] ') == [
        "http://a.example",
        "http://b.example",
    ]
    assert _parse_cors_origins('["*"]') == ["*"]
    assert _parse_cors_origins("[]") == []
    assert _parse_cors_origins('[\n  "http://127.0.0.1:3000",\n  "http://localhost:3000"\n]') == [
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ]
    assert _parse_cors_origins("http://a.example, http://[::1]:3000 , ") == [
        "http://a.example",
        "http://[::1]:3000",
    ]
    assert _parse_cors_origins("   ") == [
        "http://127.0.0.1:3000",
        "http://localhost:3000",
        "http://127.0.0.1:8002",
        "http://localhost:8002",
    ]
    for bad_origin in (
        '{"origins": ["http://localhost:3000"]}',
        '"http://localhost:3000"',
        "http://a.example,http://b.example]",
        "http://a.example}",
        "http://a.example\r\nX-Evil: 1",
        '["http://a.example\\n"]',
        '["not-a-url"]',
        "http://a.example, not-a-url",
        "http://localhost:3000/",
        "http://localhost:3000/api",
        "javascript:alert(1)",
        "http://localhost:badport",
        "http://localhost:0",
        "http://user:pass@localhost:3000",
        "http://a.example?x=1",
        "http://a.example#frag",
        "http://a b.example",
    ):
        with pytest.raises(ValueError, match="LORA_CORS_ORIGINS"):
            _parse_cors_origins(bad_origin)

    # End-to-end middleware checks for Docker Compose JSON array and comma-separated formats.
    monkeypatch.setenv(
        "LORA_CORS_ORIGINS",
        '["http://127.0.0.1:3000","http://localhost:3000"]',
    )
    c_json = TestClient(create_app())
    r_3000 = c_json.get("/health", headers={"Origin": "http://127.0.0.1:3000"})
    assert r_3000.headers.get("access-control-allow-origin") == "http://127.0.0.1:3000"
    assert r_3000.headers.get("access-control-allow-credentials") == "true"
    r_localhost = c_json.get("/health", headers={"Origin": "http://localhost:3000"})
    assert r_localhost.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert (
        "access-control-allow-origin"
        not in c_json.get("/health", headers={"Origin": "https://evil.example"}).headers
    )

    monkeypatch.setenv("LORA_CORS_ORIGINS", "http://a.example, http://[::1]:3000 , ")
    c_csv = TestClient(create_app())
    assert (
        c_csv.get("/health", headers={"Origin": "http://a.example"}).headers.get(
            "access-control-allow-origin"
        )
        == "http://a.example"
    )
    assert (
        c_csv.get("/health", headers={"Origin": "http://[::1]:3000"}).headers.get(
            "access-control-allow-origin"
        )
        == "http://[::1]:3000"
    )
    assert (
        "access-control-allow-origin"
        not in c_csv.get("/health", headers={"Origin": "http://localhost:3000"}).headers
    )


@pytest.mark.parametrize(
    "bad_value",
    [
        '["http://127.0.0.1:3000"',
        "[not-json]",
        '["http://127.0.0.1:3000", 123]',
        '[{"origin": "http://127.0.0.1:3000"}]',
    ],
)
def test_cors_origins_rejects_malformed_json_arrays(
    monkeypatch: pytest.MonkeyPatch,
    bad_value: str,
) -> None:
    monkeypatch.setenv("LORA_CORS_ORIGINS", bad_value)
    with pytest.raises(ValueError, match="LORA_CORS_ORIGINS"):
        create_app()
