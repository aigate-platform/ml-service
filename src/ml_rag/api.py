import os
import secrets

import psycopg
from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .lifecycle import ConflictingOperation, LifecycleRequest, apply_lifecycle
from .vector_search import get_connection


def create_app() -> FastAPI:
    token = os.environ["ML_LIFECYCLE_TOKEN"]
    dsn = os.environ["DATABASE_URL"]
    if not token.strip():
        raise ValueError("ML_LIFECYCLE_TOKEN must not be empty")
    app = FastAPI(title="ML index lifecycle")

    def error(trace: str, status: int, code: str, message: str):
        return JSONResponse(
            {"trace_id": trace or "unknown", "code": code, "message": message},
            status_code=status,
        )

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        return error(
            request.headers.get("X-Trace-Id", ""), 422, "INVALID_REQUEST", "Invalid M04 payload"
        )

    @app.post("/internal/v1/index/lifecycle")
    def lifecycle(
        body: LifecycleRequest,
        authorization: str = Header(default=""),
        x_trace_id: str = Header(default=""),
    ):
        if not secrets.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            return error(x_trace_id, 401, "UNAUTHORIZED", "Invalid token")
        if not x_trace_id.strip():
            return error("", 400, "INVALID_REQUEST", "X-Trace-Id required")
        try:
            with get_connection(dsn) as conn:
                return apply_lifecycle(conn, body)
        except ConflictingOperation:
            return error(x_trace_id, 409, "LIFECYCLE_CONFLICT", "Operation or scope conflict")
        except psycopg.Error:
            return error(x_trace_id, 503, "INDEX_UNAVAILABLE", "Index unavailable")

    return app
