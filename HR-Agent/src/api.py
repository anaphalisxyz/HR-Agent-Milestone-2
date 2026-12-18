from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.exceptions import HTTPException
from starlette.concurrency import run_in_threadpool

from .config import Settings, get_settings

from .contracts import (
    AuthContext,
    ChatRequest,
    ChatResponse,
    ConfirmActionRequest,
    ActionResult,
    LeaveRequestView,
    ProblemDetail,
)

from .repository import (
    ConflictError,
    PostgresRepository,
)

from .cache import ResilientCache
from .providers import DeterministicProvider, OpenAIProvider
from .retrieval import RetrievalService
from .tools import ToolExecutor
from .agent import AgentService


# ==========================================
# 1. RUNTIME WIRING
# ==========================================

def build_runtime(settings: Settings):

    repository = PostgresRepository(
        database_url=settings.database_url,
        embedding_dimensions=settings.embedding_dimensions,
    )

    try:
        repository.pool.wait(timeout=30)

        cache = ResilientCache(settings.redis_url)

        if settings.model_mode == "fake":

            provider = DeterministicProvider()

        else:

            if not settings.live_model_ready:

                raise RuntimeError(
                    "Live model configuration is incomplete."
                )

            provider = OpenAIProvider(
                api_key=settings.openai_api_key,
                agent_model=settings.agent_model,
                embedding_model=settings.embedding_model,
                embedding_dimensions=settings.embedding_dimensions,
                base_url=settings.openai_base_url,
                timeout=settings.model_timeout_seconds,
            )

        retrieval = RetrievalService(
            repository,
            provider,
            cache,
            settings.retrieval_cache_ttl_seconds,
        )

        tools = ToolExecutor(
            repository,
            retrieval,
            settings,
        )

        agent = AgentService(
            repository,
            provider,
            tools,
            settings,
        )

        return repository, cache, agent

    except Exception:

        repository.close()
        raise


# ==========================================
# 2. APPLICATION FACTORY
# ==========================================

def create_app(
    *,
    settings: Settings | None = None,
    repository=None,
    cache=None,
    agent=None,
) -> FastAPI:

    settings = settings or get_settings()

    owns_runtime = all(
        item is None
        for item in (repository, cache, agent)
    )

    if not owns_runtime and any(
        item is None
        for item in (repository, cache, agent)
    ):

        raise ValueError(
            "Repository, cache, and agent must "
            "be supplied together."
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):

        if owns_runtime:

            runtime = await run_in_threadpool(
                build_runtime,
                settings,
            )

            (
                app.state.repository,
                app.state.cache,
                app.state.agent,
            ) = runtime

        try:

            yield

        finally:

            if owns_runtime:

                await run_in_threadpool(
                    app.state.repository.close
                )

    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        lifespan=lifespan,
    )

    app.state.settings = settings
    app.state.repository = repository
    app.state.cache = cache
    app.state.agent = agent

    bearer_scheme = HTTPBearer(
        auto_error=False
    )

    # ======================================
    # 3. PROBLEM DETAIL RESPONSE
    # ======================================

    def problem_response(
        status: int,
        title: str,
        detail: str,
        headers: dict | None = None,
    ) -> JSONResponse:

        problem = ProblemDetail(
            title=title,
            status=status,
            detail=detail,
        )

        return JSONResponse(
            status_code=status,
            content=problem.model_dump(
                mode="json",
                exclude_none=True,
            ),
            media_type="application/problem+json",
            headers=headers,
        )

    @app.exception_handler(HTTPException)
    async def handle_http_exception(
        request: Request,
        exc: HTTPException,
    ):

        titles = {
            400: "Bad Request",
            401: "Unauthorized",
            403: "Forbidden",
            404: "Not Found",
            405: "Method Not Allowed",
            409: "Conflict",
            422: "Validation Error",
            503: "Service Unavailable",
        }

        detail = (
            exc.detail
            if isinstance(exc.detail, str)
            else "Request could not be processed."
        )

        return problem_response(
            status=exc.status_code,
            title=titles.get(
                exc.status_code,
                "Request Error",
            ),
            detail=detail,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ):

        return problem_response(
            status=422,
            title="Validation Error",
            detail=(
                "Request does not satisfy "
                "the required input contract."
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        request: Request,
        exc: Exception,
    ):

        # Never expose raw exceptions or credentials.

        return problem_response(
            status=503,
            title="Service Unavailable",
            detail=(
                "The HR service is temporarily "
                "unavailable."
            ),
        )

    # ======================================
    # 4. AUTHENTICATION
    # ======================================

    def require_auth(
        credentials: HTTPAuthorizationCredentials | None = Depends(
            bearer_scheme
        ),
    ) -> AuthContext:

        if credentials is None:

            raise HTTPException(
                status_code=401,
                detail="Bearer token is required.",
                headers={
                    "WWW-Authenticate": "Bearer"
                },
            )

        try:

            auth = app.state.repository.authenticate(
                credentials.credentials
            )

        except Exception:

            raise HTTPException(
                status_code=503,
                detail="Authentication service unavailable.",
            )

        if auth is None:

            raise HTTPException(
                status_code=401,
                detail="Invalid bearer token.",
                headers={
                    "WWW-Authenticate": "Bearer"
                },
            )

        return auth

    # ======================================
    # 5. AUTHORIZATION
    # ======================================

    def require_employee(
        auth: AuthContext = Depends(require_auth),
    ) -> AuthContext:

        if auth.role != "employee":

            raise HTTPException(
                status_code=403,
                detail="Employee access is required.",
            )

        return auth

    def require_admin(
        auth: AuthContext = Depends(require_auth),
    ) -> AuthContext:

        if auth.role != "monitoring_admin":

            raise HTTPException(
                status_code=403,
                detail="Monitoring administrator access is required.",
            )

        return auth

    # ======================================
    # ENDPOINT 1: HEALTH CHECK
    # ======================================

    @app.get("/healthz")
    def healthz():

        return {
            "status": "ok"
        }

    # ======================================
    # ENDPOINT 2: READINESS CHECK
    # ======================================

    @app.get("/readyz")
    def readyz():

        database_ready = False
        policy_index_ready = False
        cache_ready = False

        try:

            database_ready = bool(
                app.state.repository.health()
            )

        except Exception:

            database_ready = False

        if database_ready:

            try:

                chunks = app.state.repository.lexical_search(
                    query="cuti",
                    limit=1,
                )

                policy_index_ready = bool(chunks)

            except Exception:

                policy_index_ready = False

        try:

            cache_ready = bool(
                app.state.cache.health()
            )

        except Exception:

            cache_ready = False

        model_ready = (
            settings.model_mode == "fake"
            or settings.live_model_ready
        )

        ready = all(
            (
                database_ready,
                policy_index_ready,
                model_ready,
            )
        )

        checks = {
            "database": database_ready,
            "policy_index": policy_index_ready,
            "cache": cache_ready,
            "model_config": model_ready,
        }

        return JSONResponse(
            status_code=200 if ready else 503,
            content={
                "status": (
                    "ready"
                    if ready
                    else "not_ready"
                ),
                "checks": checks,
                "cache_degraded": not cache_ready,
            },
        )

    # ======================================
    # ENDPOINT 3: CHAT
    # ======================================

    @app.post(
        "/api/v1/chat",
        response_model=ChatResponse,
    )
    def chat(
        request: ChatRequest,
        auth: AuthContext = Depends(require_employee),
    ):

        return app.state.agent.run(
            request,
            auth,
        )

    # ======================================
    # ENDPOINT 4: CONFIRM ACTION
    # ======================================

    @app.post(
        "/api/v1/action-proposals/{proposal_id}/confirm",
        response_model=ActionResult,
    )
    def confirm_action(
        proposal_id: str,
        request: ConfirmActionRequest,
        auth: AuthContext = Depends(require_employee),
    ):

        try:

            return app.state.repository.confirm_proposal(
                employee_id=auth.employee_id,
                proposal_id=proposal_id,
                idempotency_key=request.idempotency_key,
            )

        except KeyError:

            raise HTTPException(
                status_code=404,
                detail="Action proposal not found.",
            )

        except ConflictError:

            raise HTTPException(
                status_code=409,
                detail=(
                    "The proposal is expired, already "
                    "confirmed, or conflicts with "
                    "existing leave data."
                ),
            )

        except ValueError:

            raise HTTPException(
                status_code=409,
                detail=(
                    "The proposal no longer "
                    "satisfies leave requirements."
                ),
            )

    # ======================================
    # ENDPOINT 5: OWN LEAVE REQUESTS
    # ======================================

    @app.get(
        "/api/v1/leave-requests/me",
        response_model=list[LeaveRequestView],
    )
    def my_leave_requests(
        auth: AuthContext = Depends(require_employee),
    ):

        return app.state.repository.list_leave_requests(
            employee_id=auth.employee_id
        )

    # ======================================
    # ENDPOINT 6: TRACE ACCESS
    # ======================================

    @app.get("/api/v1/traces/{trace_id}")
    def get_trace(
        trace_id: str,
        auth: AuthContext = Depends(require_auth),
    ):

        trace = app.state.repository.get_trace(
            trace_id
        )

        if trace is None:

            raise HTTPException(
                status_code=404,
                detail="Trace not found.",
            )

        is_owner = (
            trace.get("employee_id")
            == auth.employee_id
        )

        is_admin = (
            auth.role == "monitoring_admin"
        )

        if not is_owner and not is_admin:

            raise HTTPException(
                status_code=403,
                detail="Trace access is forbidden.",
            )

        allowed_fields = {
            "trace_id",
            "employee_id",
            "created_at",
            "outcome",
            "usage",
            "tool_calls",
            "retrieved_document_ids",
            "retrieval_top3",
            "diagnostics",
            "error_code",
            "error",
            "error_summary",
        }

        return {
            key: value
            for key, value in trace.items()
            if key in allowed_fields
        }

    # ======================================
    # ENDPOINT 7: MONITORING SUMMARY
    # ======================================

    @app.get("/api/v1/monitoring/summary")
    def monitoring_summary(
        auth: AuthContext = Depends(require_admin),
    ):

        return app.state.repository.monitoring_summary()

    # ======================================
    # ENDPOINT 8: MONITORING ALERTS
    # ======================================

    @app.get("/api/v1/monitoring/alerts")
    def monitoring_alerts(
        auth: AuthContext = Depends(require_admin),
    ):

        summary = (
            app.state.repository.monitoring_summary()
        )

        return {
            "alerts": summary.get("alerts", [])
        }

    return app