"""Retry helper for transient AI-provider failures."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import TypeVar

from app.utils.logger import get_logger

logger = get_logger(__name__)
T = TypeVar("T")


def retry_call(
    operation: str,
    func: Callable[[], T],
    *,
    max_attempts: int,
    base_delay_seconds: float = 0.75,
    retryable: Callable[[Exception], bool],
) -> T:
    """Execute *func*, retrying transient failures with exponential backoff.

    Non-retryable exceptions are re-raised immediately. A small random jitter
    avoids synchronised retries when multiple workers hit a rate limit.
    """
    attempts = max(1, max_attempts)
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except Exception as exc:  # noqa: BLE001 - predicate decides retryability
            if attempt >= attempts or not retryable(exc):
                raise
            delay = min(base_delay_seconds * (2 ** (attempt - 1)), 8.0)
            delay += random.uniform(0, delay * 0.2)
            logger.warning(
                "Transient provider failure; retrying",
                extra={
                    "operation": operation,
                    "attempt": attempt,
                    "max_attempts": attempts,
                    "delay_seconds": round(delay, 2),
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:300],
                },
            )
            time.sleep(delay)
    raise RuntimeError("unreachable")  # pragma: no cover
