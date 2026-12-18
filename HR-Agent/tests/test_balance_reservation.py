
from datetime import date, datetime, timedelta, timezone
from uuid import uuid4

import pytest

from src.contracts import ActionProposal
from src.repository import (
    MemoryRepository,
    ConflictError,
)


def annual_balance(repo, employee_id):

    return next(
        balance.available_days
        for balance in repo.get_balances(employee_id)
        if balance.leave_type == "annual"
    )


def make_proposal(
    repo,
    employee_id,
    days=1,
    week_offset=0,
):

    start = date.today() + timedelta(days=14)

    start += timedelta(
        days=(7 - start.weekday()) % 7
    )

    start += timedelta(
        weeks=week_offset
    )

    end = start + timedelta(
        days=days - 1
    )

    proposal = ActionProposal(
        proposal_id=f"AP-{uuid4().hex}",
        action_type="leave_request",
        leave_type="annual",
        start_date=start,
        end_date=end,
        business_days=days,
        reason=None,
        validation_summary=["Regression test"],
        expires_at=(
            datetime.now(timezone.utc)
            + timedelta(minutes=15)
        ),
        requires_confirmation=True,
    )

    repo.save_proposal(
        employee_id=employee_id,
        proposal=proposal,
    )

    return proposal


def test_reserve_balance_only_after_confirmation():

    repo = MemoryRepository()

    before = annual_balance(repo, "EMP-002")
    other_before = annual_balance(repo, "EMP-001")

    proposal = make_proposal(
        repo,
        "EMP-002",
    )

    # Preparing a proposal must not change balance.

    assert annual_balance(repo, "EMP-002") == before

    result = repo.confirm_proposal(
        employee_id="EMP-002",
        proposal_id=proposal.proposal_id,
        idempotency_key="reservation-test-1",
    )

    assert result.status == "pending_manager_review"

    assert annual_balance(
        repo,
        "EMP-002",
    ) == before - 1

    assert annual_balance(
        repo,
        "EMP-001",
    ) == other_before


def test_idempotent_replay_never_reserves_twice():

    repo = MemoryRepository()

    before = annual_balance(
        repo,
        "EMP-002",
    )

    proposal = make_proposal(
        repo,
        "EMP-002",
    )

    first = repo.confirm_proposal(
        employee_id="EMP-002",
        proposal_id=proposal.proposal_id,
        idempotency_key="reservation-test-2",
    )

    replay = repo.confirm_proposal(
        employee_id="EMP-002",
        proposal_id=proposal.proposal_id,
        idempotency_key="reservation-test-2",
    )

    assert replay.idempotent_replay is True
    assert replay.request_id == first.request_id

    assert annual_balance(
        repo,
        "EMP-002",
    ) == before - 1

    with pytest.raises(ConflictError):

        repo.confirm_proposal(
            employee_id="EMP-002",
            proposal_id=proposal.proposal_id,
            idempotency_key="different-key",
        )

    assert annual_balance(
        repo,
        "EMP-002",
    ) == before - 1


def test_pending_requests_cannot_overbook_balance():

    repo = MemoryRepository()

    before = annual_balance(
        repo,
        "EMP-002",
    )

    assert before == 3

    first = make_proposal(
        repo,
        "EMP-002",
        days=2,
        week_offset=0,
    )

    second = make_proposal(
        repo,
        "EMP-002",
        days=2,
        week_offset=1,
    )

    repo.confirm_proposal(
        employee_id="EMP-002",
        proposal_id=first.proposal_id,
        idempotency_key="reservation-first",
    )

    assert annual_balance(
        repo,
        "EMP-002",
    ) == 1

    with pytest.raises(ConflictError):

        repo.confirm_proposal(
            employee_id="EMP-002",
            proposal_id=second.proposal_id,
            idempotency_key="reservation-second",
        )

    assert annual_balance(
        repo,
        "EMP-002",
    ) == 1


def test_unauthorized_confirmation_cannot_reserve_balance():

    repo = MemoryRepository()

    before_alya = annual_balance(
        repo,
        "EMP-001",
    )

    before_bima = annual_balance(
        repo,
        "EMP-002",
    )

    proposal = make_proposal(
        repo,
        "EMP-001",
    )

    with pytest.raises(KeyError):

        repo.confirm_proposal(
            employee_id="EMP-002",
            proposal_id=proposal.proposal_id,
            idempotency_key="unauthorized-reservation",
        )

    assert annual_balance(
        repo,
        "EMP-001",
    ) == before_alya

    assert annual_balance(
        repo,
        "EMP-002",
    ) == before_bima
