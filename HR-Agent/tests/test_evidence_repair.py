from datetime import date

import pytest

from src.agent import AgentService
from src.cache import NullCache
from src.contracts import (
    AuthContext,
    ChatRequest,
    ModelToolCall,
    ModelTurn,
)
from src.providers import DeterministicProvider
from src.retrieval import RetrievalService
from src.tools import ToolExecutor


class ScriptedProvider(DeterministicProvider):

    def __init__(self, final_decision):

        super().__init__()

        self.calls = 0
        self.final_decision = final_decision

    def respond(self, **kwargs):

        self.calls += 1

        if self.calls == 1:

            return ModelTurn(
                response_id="search",
                tool_calls=[
                    ModelToolCall(
                        call_id="search-1",
                        name="search_hr_policy",
                        arguments={
                            "query": "jatah cuti tahunan",
                            "top_k": 3,
                        },
                    ),
                ],
            )

        if self.calls == 2:

            return ModelTurn(
                response_id="draft",
                text="Cuti 20 hari. [HR-LEAVE-001]",
            )

        assert kwargs["tools"] == []

        if self.calls == 3:

            return ModelTurn(
                response_id="verify-first",
                text="FAIL",
            )

        if self.calls == 4:

            return ModelTurn(
                response_id="repair",
                text="Cuti tahunan 12 hari kerja. [HR-LEAVE-001]",
            )

        if self.calls == 5:

            return ModelTurn(
                response_id="verify-second",
                text=self.final_decision,
            )

        raise AssertionError("Repair budget exceeded")


@pytest.mark.parametrize(
    "decision,expected",
    [
        ("PASS", "answered"),
        ("FAIL", "abstained"),
    ],
)
def test_bounded_evidence_repair(
    repository,
    settings,
    decision,
    expected,
):

    live_settings = settings.model_copy(
        update={"model_mode": "live"}
    )

    provider = ScriptedProvider(decision)

    retrieval = RetrievalService(
        repository,
        provider,
        NullCache(),
        0,
    )

    tools = ToolExecutor(
        repository,
        retrieval,
        live_settings,
        today_factory=lambda: date(2026, 9, 23),
    )

    agent = AgentService(
        repository,
        provider,
        tools,
        live_settings,
    )

    response = agent.run(
        ChatRequest(
            message="Berapa jatah cuti tahunan?"
        ),
        AuthContext(
            employee_id="EMP-001",
            display_name="Alya",
        ),
    )

    assert response.outcome == expected
    assert provider.calls == 5
    assert response.action_proposal is None

    trace = repository.get_trace(
        response.trace_id
    )

    diagnostics = trace["diagnostics"]

    assert diagnostics["model_calls"] == 3
    assert diagnostics["repair_attempts"] == 1
    assert diagnostics["verification_attempts"] == 2

    if decision == "PASS":

        assert "12 hari" in response.answer
        assert response.citations
        assert diagnostics["verification_status"] == "passed"

    else:

        assert not response.citations
        assert diagnostics["verification_status"] == "failed"
