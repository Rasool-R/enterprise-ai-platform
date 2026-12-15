"""Centralized domain exceptions and structured HTTP error handlers."""

from typing import Any

import structlog
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import get_request_id

logger = structlog.get_logger("app.exceptions")


class ErrorResponse(BaseModel):
    """Uniform error payload returned by all API exception handlers."""

    error_code: str
    message: str
    request_id: str | None = None
    details: dict[str, Any] | None = None


class AppError(Exception):
    """Base application exception mapped to a deterministic HTTP error response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str = "internal_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details


class NotFoundError(AppError):
    """Raised when a requested resource does not exist within the caller's scope."""

    def __init__(self, message: str = "Resource not found.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="not_found",
        )


class UnauthorizedError(AppError):
    """Raised when authentication credentials are missing or invalid."""

    def __init__(self, message: str = "Authentication required.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code="unauthorized",
        )


class ForbiddenError(AppError):
    """Raised when an authenticated principal lacks permission for an action."""

    def __init__(self, message: str = "Insufficient permissions.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_403_FORBIDDEN,
            error_code="forbidden",
        )


class ConflictError(AppError):
    """Raised when an operation conflicts with existing state."""

    def __init__(self, message: str = "Resource conflict.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_409_CONFLICT,
            error_code="conflict",
        )


class ServiceUnavailableError(AppError):
    """Raised when a required backing dependency is unavailable."""

    def __init__(self, message: str = "Service temporarily unavailable.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="service_unavailable",
        )


def _error_json(
    *,
    status_code: int,
    error_code: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error_code=error_code,
        message=message,
        request_id=get_request_id(),
        details=details,
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump(exclude_none=True))


async def _handle_app_error(_request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, AppError):
        return await _handle_unhandled_error(_request, exc)

    log_method = logger.error if exc.status_code >= 500 else logger.warning
    log_method("application_error", error_code=exc.error_code, status_code=exc.status_code)
    return _error_json(
        status_code=exc.status_code,
        error_code=exc.error_code,
        message=exc.message,
        details=exc.details,
    )


async def _handle_http_error(_request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, StarletteHTTPException):
        return await _handle_unhandled_error(_request, exc)

    message = exc.detail if isinstance(exc.detail, str) else "HTTP error."
    return _error_json(
        status_code=exc.status_code,
        error_code=f"http_{exc.status_code}",
        message=message,
    )


async def _handle_validation_error(_request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, RequestValidationError):
        return await _handle_unhandled_error(_request, exc)

    sanitized_errors = [
        {
            "location": list(err.get("loc", ())),
            "message": str(err.get("msg", "Invalid value.")),
            "type": str(err.get("type", "value_error")),
        }
        for err in exc.errors()
    ]
    logger.warning("request_validation_failed", error_count=len(sanitized_errors))
    return _error_json(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        error_code="validation_error",
        message="Request validation failed.",
        details={"errors": sanitized_errors},
    )


async def _handle_unhandled_error(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled_exception", exc_info=exc)
    return _error_json(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code="internal_error",
        message="An unexpected internal error occurred.",
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach centralized exception handlers to a FastAPI application."""
    app.add_exception_handler(AppError, _handle_app_error)
    app.add_exception_handler(StarletteHTTPException, _handle_http_error)
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
    app.add_exception_handler(Exception, _handle_unhandled_error)
