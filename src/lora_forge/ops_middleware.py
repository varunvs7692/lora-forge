"""Prometheus /metrics, Bearer API-key Auth, and sliding-window rate limiter for LoRA Forge."""

from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque

from fastapi import Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint


class LoraMetricsRegistry:
    """Thread-safe Prometheus telemetry counters for inference throughput and latency."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: dict[tuple[str, str, int], int] = defaultdict(int)
        self.duration_sum = 0.0
        self.duration_count = 0
        self.generated_tokens_total = 0
        self.auth_rejections = 0
        self.rate_limited = 0

    def inc_generated_tokens(self, count: int) -> None:
        with self._lock:
            self.generated_tokens_total += count

    def inc_auth_rejection(self) -> None:
        with self._lock:
            self.auth_rejections += 1

    def inc_rate_limited(self) -> None:
        with self._lock:
            self.rate_limited += 1

    def observe(self, method: str, path: str, status: int, sec: float) -> None:
        with self._lock:
            self.requests[(method, path, status)] += 1
            self.duration_sum += sec
            self.duration_count += 1

    def render(self) -> str:
        lines = [
            "# HELP http_requests_total Total HTTP requests handled by lora-forge",
            "# TYPE http_requests_total counter",
        ]
        with self._lock:
            for (method, path, status), cnt in sorted(self.requests.items()):
                lines.append(
                    f'http_requests_total{{service="lora-forge",method="{method}",'
                    f'path="{path}",status="{status}"}} {cnt}'
                )
            lines.extend(
                [
                    'http_request_duration_seconds_sum{service="lora-forge"} '
                    f"{self.duration_sum:.6f}",
                    'http_request_duration_seconds_count{service="lora-forge"} '
                    f"{self.duration_count}",
                    'inference_tokens_generated_total{service="lora-forge"} '
                    f"{self.generated_tokens_total}",
                    'security_auth_rejections_total{service="lora-forge"} '
                    f"{self.auth_rejections}",
                    f'security_rate_limited_total{{service="lora-forge"}} {self.rate_limited}',
                ]
            )
        return "\n".join(lines) + "\n"


class LoraSecurityMiddleware(BaseHTTPMiddleware):
    """Enforces optional Bearer Auth, rate limits, and exports /metrics."""

    def __init__(
        self,
        app: object,
        registry: LoraMetricsRegistry,
        api_key: str | None = None,
        rate_limit_rpm: int = 240,
    ) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.registry = registry
        self.api_key = api_key
        self.rate_limit_rpm = rate_limit_rpm
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _authorized(self, request: Request) -> bool:
        if not self.api_key:
            return True
        auth = request.headers.get("authorization", "")
        tok = (
            auth[7:].strip()
            if auth.lower().startswith("bearer ")
            else request.headers.get("x-api-key", "").strip()
        )
        return hmac.compare_digest(tok.encode("utf-8"), self.api_key.encode("utf-8"))

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        raw_path = request.url.path
        if raw_path == "/metrics":
            if not self._authorized(request):
                self.registry.inc_auth_rejection()
                return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
            return PlainTextResponse(self.registry.render(), media_type="text/plain; version=0.0.4")

        remaining = self.rate_limit_rpm
        if request.method != "OPTIONS" and raw_path.startswith("/api/"):
            if not self._authorized(request):
                self.registry.inc_auth_rejection()
                return JSONResponse(status_code=401, content={"detail": "Unauthorized"})

            key = request.client.host if request.client else "local"
            now = time.monotonic()
            with self._lock:
                if len(self._hits) > 1024:
                    stale = [k for k, dq in self._hits.items() if not dq or now - dq[-1] >= 60.0]
                    for k in stale:
                        del self._hits[k]
                q = self._hits[key]
                while q and now - q[0] >= 60.0:
                    q.popleft()
                if len(q) >= self.rate_limit_rpm:
                    self.registry.inc_rate_limited()
                    return JSONResponse(
                        status_code=429,
                        headers={"Retry-After": "60", "X-RateLimit-Remaining": "0"},
                        content={"detail": "Rate limit exceeded"},
                    )
                q.append(now)
                remaining = max(0, self.rate_limit_rpm - len(q))

        t0 = time.perf_counter()
        resp = await call_next(request)
        matched_route = request.scope.get("route")
        metric_path = str(getattr(matched_route, "path", "/unmatched"))
        self.registry.observe(
            request.method, metric_path, resp.status_code, time.perf_counter() - t0
        )
        resp.headers["X-RateLimit-Remaining"] = str(remaining)
        return resp
