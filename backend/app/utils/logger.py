"""Structured logging helpers.

A JSON formatter is available for production log aggregation. Every log line
can carry the request id stored in a :class:`contextvars.ContextVar`, which is
set by the request middleware.
"""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")

_RESERVED_LOG_ATTRS = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "taskName",
}


class SafeLogger(logging.Logger):
    """Logger that renames ``extra`` keys colliding with LogRecord internals.

    Python raises ``KeyError`` when an ``extra`` field such as ``filename`` or
    ``name`` overwrites a built-in LogRecord attribute. Silently prefixing those
    fields keeps diagnostic logging from breaking a request.
    """

    def makeRecord(  # type: ignore[override]
        self,
        name,
        level,
        fn,
        lno,
        msg,
        args,
        exc_info,
        func=None,
        extra=None,
        sinfo=None,
    ):
        if extra:
            extra = {
                (f"extra_{key}" if key in _RESERVED_LOG_ATTRS else key): value
                for key, value in extra.items()
            }
        return super().makeRecord(
            name, level, fn, lno, msg, args, exc_info, func, extra, sinfo
        )


logging.setLoggerClass(SafeLogger)


class JsonFormatter(logging.Formatter):
    """Render log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_ctx.get(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED_LOG_ATTRS and not key.startswith("_"):
                try:
                    json.dumps(value)
                    payload[key] = value
                except TypeError:
                    payload[key] = repr(value)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


class TextFormatter(logging.Formatter):
    """Human-friendly formatter including the request id."""

    def __init__(self) -> None:
        super().__init__(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | [%(request_id)s] | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    _FORMATTER_KEYS = {"request_id", "asctime", "message"}

    def format(self, record: logging.LogRecord) -> str:
        record.request_id = request_id_ctx.get()
        extras = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _RESERVED_LOG_ATTRS
            and key not in self._FORMATTER_KEYS
            and not key.startswith("_")
        }
        base = super().format(record)
        if extras:
            rendered = " ".join(f"{key}={value}" for key, value in extras.items())
            return f"{base} | {rendered}"
        return base


def configure_logging(level: str = "INFO", json_logs: bool = False) -> None:
    """Configure root logging exactly once for the application process."""
    root = logging.getLogger()
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root.setLevel(numeric_level)

    # Avoid duplicate handlers when reloading (uvicorn --reload).
    for handler in list(root.handlers):
        root.removeHandler(handler)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter() if json_logs else TextFormatter())
    root.addHandler(handler)

    # Third-party loggers are noisy; keep them at WARNING unless debugging.
    for noisy in (
        "httpx",
        "httpcore",
        "httpx2",
        "httpcore2",
        "chromadb",
        "urllib3",
        "openai",
        "langsmith",
    ):
        logging.getLogger(noisy).setLevel(max(numeric_level, logging.WARNING))


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced application logger."""
    return logging.getLogger(name)
