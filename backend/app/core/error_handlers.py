"""Centralized HTTP exception handlers."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.exceptions import AppError
from app.utils.logger import get_logger

logger = get_logger(__name__)


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "-")


def _payload(
    request: Request,
    *,
    message: str,
    code: str,
    details: Any = None,
    errors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "detail": message,
        "code": code,
        "request_id": _request_id(request),
    }
    if details is not None:
        payload["details"] = details
    if errors:
        payload["errors"] = errors
    return payload


def register_exception_handlers(app: FastAPI) -> None:
    """Attach handlers that never leak stack traces to clients."""

    @app.exception_handler(AppError)
    async def _app_error(request: Request, exc: AppError) -> JSONResponse:
        level = logging.WARNING if exc.status_code < 500 else logging.ERROR
        logger.log(
            level,
            "Application error",
            extra={"code": exc.code, "status_code": exc.status_code, "error": exc.message},
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=_payload(request, message=exc.message, code=exc.code, details=exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = [
            {
                "loc": [str(part) for part in error.get("loc", ())],
                "msg": error.get("msg", "Invalid value"),
                "type": error.get("type", "value_error"),
            }
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content=_payload(
                request,
                message="Request validation failed.",
                code="request_validation_error",
                errors=errors,
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        message = str(exc.detail) if exc.detail else "HTTP error"
        return JSONResponse(
            status_code=exc.status_code,
            content=_payload(request, message=message, code="http_error"),
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled application exception")
        return JSONResponse(
            status_code=500,
            content=_payload(
                request,
                message="An internal server error occurred. Please try again.",
                code="internal_server_error",
            ),
        )
