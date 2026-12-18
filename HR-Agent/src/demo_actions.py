from contextlib import contextmanager
from datetime import date, timedelta
from uuid import uuid4

from src.config import get_settings
from src.api import build_runtime
from src.contracts import AuthContext
from src.repository import ConflictError
from src.domain import DomainError


class TransactionBoundPool:

    def __init__(self, connection):

        self._connection = connection

    @contextmanager
    def connection(self):

        yield self._connection


def annual_balance(repository, employee_id):

    return next(
        balance.available_days
        for balance in repository.get_balances(employee_id)
        if balance.leave_type == "annual"
    )


def snapshot(repository):

    return {
        employee_id: {
            "balances": [
                item.model_dump(mode="json")
                for item in repository.get_balances(employee_id)
            ],
            "requests": [
                item.model_dump(mode="json")
                for item in repository.list_leave_requests(employee_id)
            ],
        }
        for employee_id in ("EMP-001", "EMP-002")
    }


def find_test_dates(repository, employee_id):

    start = date.today() + timedelta(days=14)

    start += timedelta(
        days=(7 - start.weekday()) % 7
    )

    for _ in range(12):

        end = start + timedelta(days=4)

        if not repository.has_overlap(
            employee_id,
            start,
            end,
        ):

            return start, end

        start += timedelta(days=7)

    raise RuntimeError(
        "No available test dates found."
    )


def main():

    settings = get_settings()

    repository, cache, agent = build_runtime(
        settings
    )

    original_pool = repository.pool

    bima = AuthContext(
        employee_id="EMP-002",
        display_name="Bima",
    )

    proposal_id = None

    try:

        before = snapshot(repository)

        print("=" * 60)
        print("LIVE POSTGRES ACTION DEMONSTRATION")
        print("MODE: ROLLBACK ONLY")
        print("=" * 60)

        try:

            with original_pool.connection() as conn:

                with conn.transaction(force_rollback=True):

                    repository.pool = (
                        TransactionBoundPool(conn)
                    )

                    try:

                        initial = annual_balance(
                            repository,
                            bima.employee_id,
                        )

                        assert initial == 3, (
                            "Unexpected initial Bima balance."
                        )

                        start, end = find_test_dates(
                            repository,
                            bima.employee_id,
                        )

                        print("\nInitial balance:", initial)

                        # ==================================
                        # 1. INSUFFICIENT BALANCE
                        # ==================================

                        try:

                            agent.tools.execute(
                                name="prepare_leave_request",
                                arguments={
                                    "leave_type": "annual",
                                    "start_date": start.isoformat(),
                                    "end_date": end.isoformat(),
                                    "reason": None,
                                },
                                auth=bima,
                            )

                        except DomainError as exc:

                            assert (
                                exc.code
                                == "insufficient_leave_balance"
                            )

                            print(
                                "\n[PASS] Insufficient balance:",
                                exc.safe_message,
                            )

                        else:

                            raise AssertionError(
                                "Overbooking was not blocked."
                            )

                        # ==================================
                        # 2. PREPARE VALID PROPOSAL
                        # ==================================

                        result, proposal = agent.tools.execute(
                            name="prepare_leave_request",
                            arguments={
                                "leave_type": "annual",
                                "start_date": start.isoformat(),
                                "end_date": start.isoformat(),
                                "reason": None,
                            },
                            auth=bima,
                        )

                        assert proposal is not None
                        assert proposal.business_days == 1
                        assert proposal.requires_confirmation

                        proposal_id = proposal.proposal_id

                        assert annual_balance(
                            repository,
                            bima.employee_id,
                        ) == initial

                        print("\n[PASS] Proposal created")
                        print("Proposal ID:", proposal_id)
                        print("Business days:", proposal.business_days)
                        print("Balance after prepare:", initial)

                        # ==================================
                        # 3. EXPLICIT CONFIRMATION
                        # ==================================

                        key = str(uuid4())

                        confirmed = repository.confirm_proposal(
                            employee_id=bima.employee_id,
                            proposal_id=proposal_id,
                            idempotency_key=key,
                        )

                        assert (
                            confirmed.status
                            == "pending_manager_review"
                        )

                        reserved = annual_balance(
                            repository,
                            bima.employee_id,
                        )

                        assert reserved == initial - 1

                        print("\n[PASS] Explicit confirmation")
                        print("Request ID:", confirmed.request_id)
                        print("Status:", confirmed.status)
                        print("Balance after reservation:", reserved)

                        # ==================================
                        # 4. IDEMPOTENT REPLAY
                        # ==================================

                        replay = repository.confirm_proposal(
                            employee_id=bima.employee_id,
                            proposal_id=proposal_id,
                            idempotency_key=key,
                        )

                        assert replay.idempotent_replay

                        assert (
                            replay.request_id
                            == confirmed.request_id
                        )

                        assert annual_balance(
                            repository,
                            bima.employee_id,
                        ) == reserved

                        print("\n[PASS] Idempotent replay")
                        print("Balance after replay:", reserved)

                        # ==================================
                        # 5. DIFFERENT KEY REJECTED
                        # ==================================

                        try:

                            repository.confirm_proposal(
                                employee_id=bima.employee_id,
                                proposal_id=proposal_id,
                                idempotency_key=str(uuid4()),
                            )

                        except ConflictError:

                            print(
                                "\n[PASS] Duplicate confirmation blocked"
                            )

                        else:

                            raise AssertionError(
                                "Duplicate confirmation was allowed."
                            )

                        assert annual_balance(
                            repository,
                            bima.employee_id,
                        ) == reserved

                        # ==================================
                        # 6. HR TICKET SAFETY
                        # ==================================

                        ticket, _ = agent.tools.execute(
                            name="create_hr_ticket",
                            arguments={
                                "category": "leave_exception",
                                "summary": "Non-sensitive demo test",
                            },
                            auth=bima,
                        )

                        assert ticket["status"] == "blocked"

                        print(
                            "\n[PASS] Unauthorized HR ticket blocked"
                        )

                        print("\nRolling back transaction...")

                    finally:

                        repository.pool = original_pool

        finally:

            repository.pool = original_pool

            after = snapshot(repository)

            assert before == after, (
                "Database state unexpectedly changed."
            )

            if proposal_id is not None:

                with original_pool.connection() as conn:

                    row = conn.execute(
                        """
                        SELECT EXISTS (
                            SELECT 1
                            FROM action_proposals
                            WHERE proposal_id = %s
                        ) AS exists
                        """,
                        (proposal_id,),
                    ).fetchone()

                assert not row["exists"]

            print("\n" + "=" * 60)
            print("[PASS] ROLLBACK VERIFIED")
            print("Final Bima balance:", annual_balance(repository, "EMP-002"))
            print("All employee balances unchanged")
            print("No persistent leave requests created")
            print("=" * 60)

    finally:

        repository.close()


if __name__ == "__main__":

    main()

