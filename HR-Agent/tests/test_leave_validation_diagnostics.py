from datetime import date
from types import SimpleNamespace

from src.agent import AgentService
from src.cache import NullCache
from src.contracts import (
    AuthContext,
    ChatRequest,
    ModelToolCall,
    ModelTurn,
)
from src.diagnostics import (
    diagnostics_snapshot,
    observe_request,
    observe_verification,
    sanitize_diagnostics,
)
from src.retrieval import RetrievalService
from src.tools import ToolExecutor


class InvalidLeaveProvider:

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        raise AssertionError("Retrieval is not required")

    def respond(self, **kwargs):

        self.calls += 1

        assert self.calls == 1

        return ModelTurn(
            response_id="test-leave",
            tool_calls=[
                ModelToolCall(
                    call_id="prepare",
                    name="prepare_leave_request",
                    arguments={
                        "start_date": "2026-09-24",
                        "end_date": "2026-09-25",
                        "leave_type": "annual",
                        "reason": None,
                    },
                ),
            ],
        )


def test_leave_notice_feedback(repository, settings):

    provider = InvalidLeaveProvider()

    retrieval = RetrievalService(
        repository,
        provider,
        NullCache(),
        0,
    )

    tools = ToolExecutor(
        repository,
        retrieval,
        settings,
        today_factory=lambda: date(2026, 9, 23),
    )

    agent = AgentService(
        repository,
        provider,
        tools,
        settings,
    )

    before = repository.list_leave_requests("EMP-001")

    response = agent.run(
        ChatRequest(message="Siapkan cuti tahunan 2026-09-24 sampai 2026-09-25"),
        AuthContext(
            employee_id="EMP-001",
            display_name="Alya",
        ),
    )

    assert response.outcome == "abstained"
    assert "3 hari kerja" in response.answer
    assert response.action_proposal is None
    assert response.tool_calls[0].status == "blocked"
    assert provider.calls == 1

    assert repository.list_leave_requests("EMP-001") == before

    trace = repository.get_trace(response.trace_id)

    assert trace["error_code"] is None

    assert trace["diagnostics"]["blocked_reason_codes"] == [
        "annual_notice_too_short"
    ]


def test_reason_code_allowlist():

    result = sanitize_diagnostics({
        "blocked_reason_codes": [
            "annual_notice_too_short",
            "private-data-123456",
        ],
    })

    assert result["blocked_reason_codes"] == [
        "annual_notice_too_short"
    ]


def test_verification_tuple_status():

    class DummyVerifier:

        settings = SimpleNamespace(model_mode="live")

        @observe_verification
        def verify(self, decision):
            return decision, 10, 1

    @observe_request
    def inspect(decision):

        verifier = DummyVerifier()

        verifier.verify(decision)

        return diagnostics_snapshot()

    assert inspect(True)["verification_status"] == "passed"

    assert inspect(False)["verification_status"] == "failed"
