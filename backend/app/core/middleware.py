"""ASGI middleware: request context, security headers, and rate limiting."""

from __future__ import annotations

import json
import re
import time
import uuid
from collections import defaultdict, deque
from threading import Lock

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import Settings
from app.utils.logger import get_logger, request_id_ctx

logger = get_logger(__name__)
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,100}$")


class RequestContextMiddleware:
    """Attach a request id, security headers, and structured access logging."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers") or [])
        incoming = headers.get(b"x-request-id", b"").decode("latin-1", errors="ignore")
        request_id = incoming if REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        token = request_id_ctx.set(request_id)
        started = time.perf_counter()
        status_code = 500
        response_started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                response_started = True
                headers_list = list(message.get("headers") or [])
                headers_list.extend(
                    [
                        (b"x-request-id", request_id.encode("latin-1")),
                        (b"x-content-type-options", b"nosniff"),
                        (b"x-frame-options", b"DENY"),
                        (b"referrer-policy", b"no-referrer"),
                        (
                            b"x-process-time",
                            f"{(time.perf_counter() - started) * 1000:.2f}ms".encode("latin-1"),
                        ),
                    ]
                )
                message["headers"] = headers_list
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration_ms = (time.perf_counter() - started) * 1000
            method = scope.get("method", "?")
            path = scope.get("path", "?")
            logger.info(
                "HTTP request",
                extra={
                    "method": method,
                    "path": path,
                    "status_code": status_code,
                    "duration_ms": round(duration_ms, 2),
                    "response_started": response_started,
                },
            )
            request_id_ctx.reset(token)


class SlidingWindowRateLimiter:
    """In-process sliding-window limiter.

    Suitable for a single-process deployment. For horizontal scaling, replace
    this with a shared Redis-backed limiter.
    """

    def __init__(self, limit: int, window_seconds: int) -> None:
        self.limit = max(1, limit)
        self.window = max(1, window_seconds)
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check(self, key: str) -> tuple[bool, int, float]:
        now = time.monotonic()
        cutoff = now - self.window
        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.limit:
                retry_after = max(0.0, self.window - (now - bucket[0]))
                return False, 0, retry_after
            bucket.append(now)
            return True, self.limit - len(bucket), 0.0


class RateLimitMiddleware:
    """Apply a per-client-IP limit to API write/chat endpoints."""

    PROTECTED_PREFIXES = ("/documents", "/chat")

    def __init__(self, app: ASGIApp, settings: Settings) -> None:
        self.app = app
        self.settings = settings
        self.limiter = SlidingWindowRateLimiter(
            settings.rate_limit_requests, settings.rate_limit_window_seconds
        )

    def _client_key(self, scope: Scope) -> str:
        headers = dict(scope.get("headers") or [])
        if self.settings.trust_proxy_headers:
            forwarded = headers.get(b"x-forwarded-for", b"").decode("latin-1")
            if forwarded:
                return forwarded.split(",")[0].strip()
        client = scope.get("client")
        return client[0] if client else "unknown"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not self.settings.rate_limit_enabled:
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        method = scope.get("method", "GET")
        if method == "OPTIONS" or not path.startswith(self.PROTECTED_PREFIXES):
            await self.app(scope, receive, send)
            return

        allowed, remaining, retry_after = self.limiter.check(self._client_key(scope))
        if not allowed:
            logger.warning(
                "Rate limit exceeded",
                extra={"path": path, "client": self._client_key(scope)},
            )
            body = json.dumps(
                {
                    "detail": "Too many requests. Please slow down and try again.",
                    "code": "rate_limit_exceeded",
                    "request_id": scope.get("state", {}).get("request_id", "-"),
                }
            ).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 429,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"retry-after", str(max(1, int(retry_after + 0.5))).encode()),
                        (b"x-ratelimit-limit", str(self.limiter.limit).encode()),
                        (b"x-ratelimit-remaining", b"0"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers") or [])
                headers.extend(
                    [
                        (b"x-ratelimit-limit", str(self.limiter.limit).encode()),
                        (b"x-ratelimit-remaining", str(remaining).encode()),
                    ]
                )
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_wrapper)
