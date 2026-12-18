"""Repository interfaces and implementations for HR Agent."""

from __future__ import annotations

from .diagnostics import sanitize_diagnostics

import json
import math
import re

from copy import deepcopy
from datetime import date, datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Protocol
from uuid import uuid4

from .contracts import (
    ActionProposal,
    ActionResult,
    AuthContext,
    LeaveBalance,
    LeaveRequestView,
    PolicyChunk,
)

from .security import token_hash, redact


ROOT = Path(__file__).resolve().parents[1]


class ConflictError(RuntimeError):
    """Raised when an operation conflicts with existing state."""


class Repository(Protocol):

    def health(self) -> bool: ...

    def authenticate(
        self,
        token: str,
    ) -> AuthContext | None: ...

    def lexical_search(
        self,
        query: str,
        limit: int,
    ) -> list[PolicyChunk]: ...

    def vector_search(
        self,
        embedding: list[float],
        limit: int,
    ) -> list[PolicyChunk]: ...

    def get_balances(
        self,
        employee_id: str,
    ) -> list[LeaveBalance]: ...

    def has_overlap(
        self,
        employee_id: str,
        start: date,
        end: date,
    ) -> bool: ...

    def save_proposal(
        self,
        employee_id: str,
        proposal: ActionProposal,
    ) -> None: ...

    def get_proposal(
        self,
        proposal_id: str,
    ) -> tuple[str, ActionProposal] | None: ...

    def confirm_proposal(
        self,
        employee_id: str,
        proposal_id: str,
        idempotency_key: str,
    ) -> ActionResult: ...

    def list_leave_requests(
        self,
        employee_id: str,
    ) -> list[LeaveRequestView]: ...

    def create_ticket(
        self,
        employee_id: str,
        category: str,
        summary: str,
    ) -> str: ...

    def save_trace(
        self,
        trace: dict[str, Any],
    ) -> None: ...

    def get_trace(
        self,
        trace_id: str,
    ) -> dict[str, Any] | None: ...

    def monitoring_summary(
        self,
    ) -> dict[str, Any]: ...


class MemoryRepository:
    """In-memory repository for deterministic testing."""

    def __init__(self, seed_historical: bool = False) -> None:

        self.chunks: list[PolicyChunk] = []

        self.embeddings: dict[str, list[float]] = {}

        self.identities: dict[str, AuthContext] = {}

        self.balances: dict[
            str, list[LeaveBalance]
        ] = {}

        self.proposals: dict[
            str, tuple[str, ActionProposal]
        ] = {}

        self.requests: dict[
            str, list[LeaveRequestView]
        ] = {}

        self.tickets: dict[
            str, dict[str, Any]
        ] = {}

        self.traces: dict[
            str, dict[str, Any]
        ] = {}

        self.idempotency_records: dict[
            tuple[str, str],
            tuple[str, ActionResult],
        ] = {}

        self.confirmed_proposals: dict[
            str, str
        ] = {}

        self._lock = RLock()

        self._seed_data(seed_historical)

    # ==========================================
    # DATA INITIALIZATION
    # ==========================================

    def _seed_data(self, seed_historical: bool = False) -> None:

        employees_path = (
            ROOT / "data" / "employees.json"
        )

        historical_path = (
            ROOT / "data" / "historical_requests.json"
        )

        with employees_path.open(
            encoding="utf-8"
        ) as file:

            employees = json.load(file)

        for employee in employees:

            employee_id = employee["employee_id"]

            identity = AuthContext(
                employee_id=employee_id,
                display_name=employee["display_name"],
                role=employee["role"],
            )

            hashed_token = token_hash(
                employee["token"]
            )

            self.identities[hashed_token] = identity

            self.balances[employee_id] = [
                LeaveBalance(
                    leave_type=leave_type,
                    available_days=available_days,
                    as_of_date=date.today(),
                )
                for leave_type, available_days
                in employee["balances"].items()
            ]

            self.requests[employee_id] = []

        if not seed_historical:
            return

        with historical_path.open(
            encoding="utf-8"
        ) as file:

            historical_requests = json.load(file)

        for item in historical_requests:

            employee_id = item["employee_id"]

            request = LeaveRequestView(
                request_id=item["request_id"],
                leave_type=item["leave_type"],
                start_date=date.fromisoformat(
                    item["start_date"]
                ),
                end_date=date.fromisoformat(
                    item["end_date"]
                ),
                business_days=item["business_days"],
                status=item["status"],
                created_at=datetime.fromisoformat(
                    item["created_at"]
                ),
            )

            self.requests.setdefault(
                employee_id, []
            ).append(request)

    # ==========================================
    # 1. HEALTH CHECK
    # ==========================================

    def health(self) -> bool:

        return True

    # ==========================================
    # 2. AUTHENTICATION
    # ==========================================

    def authenticate(
        self,
        token: str,
    ) -> AuthContext | None:

        hashed_token = token_hash(token)

        identity = self.identities.get(
            hashed_token
        )

        if identity is None:
            return None

        return identity.model_copy(deep=True)

    # ==========================================
    # 3. LEXICAL SEARCH
    # ==========================================

    def lexical_search(
        self,
        query: str,
        limit: int,
    ) -> list[PolicyChunk]:

        query_terms = set(
            re.findall(
                r"\w+",
                query.lower(),
            )
        )

        if not query_terms:
            return []

        results = []

        for chunk in self.chunks:

            searchable_text = (
                f"{chunk.title} "
                f"{chunk.section} "
                f"{chunk.content}"
            )

            chunk_terms = set(
                re.findall(
                    r"\w+",
                    searchable_text.lower(),
                )
            )

            matching_terms = (
                query_terms & chunk_terms
            )

            score = (
                len(matching_terms)
                / len(query_terms)
            )

            if score > 0:

                results.append(
                    chunk.model_copy(
                        update={"score": score},
                        deep=True,
                    )
                )

        results.sort(
            key=lambda chunk: (
                -chunk.score,
                chunk.chunk_id,
            )
        )

        return results[:limit]

    # ==========================================
    # 4. VECTOR SEARCH
    # ==========================================

    @staticmethod
    def _cosine_similarity(
        first: list[float],
        second: list[float],
    ) -> float:

        if not first or not second:
            return 0.0

        if len(first) != len(second):
            return 0.0

        dot_product = sum(
            a * b
            for a, b in zip(first, second)
        )

        first_norm = math.sqrt(
            sum(value ** 2 for value in first)
        )

        second_norm = math.sqrt(
            sum(value ** 2 for value in second)
        )

        if first_norm == 0 or second_norm == 0:
            return 0.0

        return dot_product / (
            first_norm * second_norm
        )

    def vector_search(
        self,
        embedding: list[float],
        limit: int,
    ) -> list[PolicyChunk]:

        results = []

        for chunk in self.chunks:

            chunk_embedding = self.embeddings.get(
                chunk.chunk_id
            )

            if chunk_embedding is None:
                continue

            if len(chunk_embedding) != len(embedding):
                continue

            score = self._cosine_similarity(
                embedding,
                chunk_embedding,
            )

            results.append(
                chunk.model_copy(
                    update={"score": score},
                    deep=True,
                )
            )

        results.sort(
            key=lambda chunk: (
                -chunk.score,
                chunk.chunk_id,
            )
        )

        return results[:limit]

    # ==========================================
    # 5. LEAVE BALANCE
    # ==========================================

    def get_balances(
        self,
        employee_id: str,
    ) -> list[LeaveBalance]:

        balances = self.balances.get(
            employee_id, []
        )

        return [
            balance.model_copy(deep=True)
            for balance in balances
        ]

    # ==========================================
    # 6. OVERLAP VALIDATION
    # ==========================================

    def has_overlap(
        self,
        employee_id: str,
        start: date,
        end: date,
    ) -> bool:

        active_statuses = {
            "approved",
            "pending_manager_review",
        }

        requests = self.requests.get(
            employee_id, []
        )

        for request in requests:

            if request.status not in active_statuses:
                continue

            overlaps = (
                start <= request.end_date
                and end >= request.start_date
            )

            if overlaps:
                return True

        return False

    # ==========================================
    # 7. SAVE ACTION PROPOSAL
    # ==========================================

    def save_proposal(
        self,
        employee_id: str,
        proposal: ActionProposal,
    ) -> None:

        with self._lock:

            if employee_id not in self.balances:
                raise KeyError(
                    "Employee not found."
                )

            if proposal.proposal_id in self.proposals:
                raise ConflictError(
                    "Proposal already exists."
                )

            self.proposals[proposal.proposal_id] = (
                employee_id,
                proposal.model_copy(deep=True),
            )

    # ==========================================
    # 8. GET ACTION PROPOSAL
    # ==========================================

    def get_proposal(
        self,
        proposal_id: str,
    ) -> tuple[str, ActionProposal] | None:

        stored = self.proposals.get(
            proposal_id
        )

        if stored is None:
            return None

        employee_id, proposal = stored

        return (
            employee_id,
            proposal.model_copy(deep=True),
        )

    # ==========================================
    # 9. CONFIRM ACTION PROPOSAL
    # ==========================================

    def confirm_proposal(
        self,
        employee_id: str,
        proposal_id: str,
        idempotency_key: str,
    ) -> ActionResult:

        with self._lock:

            stored = self.proposals.get(
                proposal_id
            )

            if stored is None:
                raise KeyError(
                    "Proposal not found."
                )

            owner_id, proposal = stored

            if owner_id != employee_id:
                raise KeyError(
                    "Proposal not found."
                )

            record_key = (
                employee_id,
                idempotency_key,
            )

            previous = self.idempotency_records.get(
                record_key
            )

            if previous is not None:

                previous_proposal_id, result = previous

                if previous_proposal_id != proposal_id:
                    raise ConflictError(
                        "Idempotency key already used."
                    )

                return result.model_copy(
                    update={
                        "idempotent_replay": True
                    },
                    deep=True,
                )

            if proposal_id in self.confirmed_proposals:
                raise ConflictError(
                    "Proposal already confirmed."
                )

            now = datetime.now(timezone.utc)

            if now >= proposal.expires_at:
                raise ConflictError(
                    "Proposal expired."
                )

            if self.has_overlap(
                employee_id,
                proposal.start_date,
                proposal.end_date,
            ):
                raise ConflictError(
                    "Leave request overlaps "
                    "with an active request."
                )

            balances = self.get_balances(
                employee_id
            )

            selected_balance = next(
                (
                    balance
                    for balance in balances
                    if balance.leave_type
                    == proposal.leave_type
                ),
                None,
            )

            if (
                selected_balance is None
                or selected_balance.available_days
                < proposal.business_days
            ):
                raise ConflictError(
                    "Insufficient leave balance."
                )

            request_id = f"LR-{uuid4().hex}"

            audit_reference = f"AUD-{uuid4().hex}"

            request = LeaveRequestView(
                request_id=request_id,
                leave_type=proposal.leave_type,
                start_date=proposal.start_date,
                end_date=proposal.end_date,
                business_days=proposal.business_days,
                status="pending_manager_review",
                created_at=now,
            )

            result = ActionResult(
                request_id=request_id,
                status="pending_manager_review",
                idempotent_replay=False,
                audit_reference=audit_reference,
            )

            # Reserve leave balance only after confirmation.
            # This operation is protected by the repository lock.

            updated_balances = [
                balance.model_copy(
                    update={
                        "available_days": (
                            balance.available_days
                            - proposal.business_days
                        ),
                        "as_of_date": date.today(),
                    },
                    deep=True,
                )
                if balance.leave_type == proposal.leave_type
                else balance
                for balance in balances
            ]

            self.balances[employee_id] = updated_balances

            self.requests.setdefault(
                employee_id, []
            ).insert(0, request)

            self.idempotency_records[record_key] = (
                proposal_id,
                result.model_copy(deep=True),
            )

            self.confirmed_proposals[proposal_id] = (
                request_id
            )

            return result

    # ==========================================
    # 10. LIST LEAVE REQUESTS
    # ==========================================

    def list_leave_requests(
        self,
        employee_id: str,
    ) -> list[LeaveRequestView]:

        requests = self.requests.get(
            employee_id, []
        )

        ordered = sorted(
            requests,
            key=lambda request: request.created_at,
            reverse=True,
        )

        return [
            request.model_copy(deep=True)
            for request in ordered
        ]

    # ==========================================
    # 11. CREATE HR TICKET
    # ==========================================

    def create_ticket(
        self,
        employee_id: str,
        category: str,
        summary: str,
    ) -> str:

        with self._lock:

            if employee_id not in self.balances:
                raise KeyError(
                    "Employee not found."
                )

            ticket_id = f"HT-{uuid4().hex}"

            self.tickets[ticket_id] = {
                "ticket_id": ticket_id,
                "employee_id": employee_id,
                "category": category,
                "summary": redact(summary),
                "status": "open",
                "created_at": datetime.now(
                    timezone.utc
                ).isoformat(),
            }

            return ticket_id

    # ==========================================
    # 12. SAVE REDACTED TRACE
    # ==========================================

    def save_trace(
        self,
        trace: dict[str, Any],
    ) -> None:

        allowed_fields = {
            "trace_id",
            "employee_id",
            "created_at",
            "outcome",
            "usage",
            "tool_calls",
            "retrieved_document_ids",
            "retrieval_top3",
            "error_code",
            "error",
            "error_summary",
        }

        safe_trace = {}

        for key, value in trace.items():

            if key not in allowed_fields:
                continue

            if key in ("retrieved_document_ids", "retrieval_top3"):

                if isinstance(value, list):

                    safe_trace[key] = [
                        item
                        for item in value
                        if isinstance(item, str)
                        and re.fullmatch(r"HR-[A-Z0-9-]+", item)
                    ]

                continue

            if key == "usage":

                allowed_usage_fields = {
                    "input_tokens",
                    "output_tokens",
                    "latency_ms",
                    "estimated_cost",
                }

                if isinstance(value, dict):

                    safe_trace[key] = {
                        usage_key: usage_value
                        for usage_key, usage_value
                        in value.items()
                        if (
                            usage_key
                            in allowed_usage_fields
                            and (
                                usage_value is None
                                or isinstance(
                                    usage_value,
                                    (int, float),
                                )
                            )
                        )
                    }

                continue

            if key == "tool_calls":

                safe_calls = []

                if isinstance(value, list):

                    for call in value:

                        if not isinstance(call, dict):
                            continue

                        safe_call = {}

                        for call_key in (
                            "name",
                            "status",
                            "duration_ms",
                        ):

                            call_value = call.get(
                                call_key
                            )

                            if isinstance(
                                call_value, str
                            ):

                                safe_call[call_key] = (
                                    redact(call_value)
                                )

                            elif isinstance(
                                call_value,
                                (int, float),
                            ):

                                safe_call[call_key] = (
                                    call_value
                                )

                        safe_calls.append(safe_call)

                safe_trace[key] = safe_calls

                continue

            if isinstance(value, str):

                safe_trace[key] = redact(value)

            elif (
                value is None
                or isinstance(value, (int, float))
            ):

                safe_trace[key] = value

        if "diagnostics" in trace:
            safe_trace["diagnostics"] = sanitize_diagnostics(
                trace["diagnostics"]
            )

        trace_id = safe_trace.get("trace_id")

        if not trace_id:
            raise ValueError(
                "Trace ID is required."
            )

        with self._lock:

            self.traces[trace_id] = deepcopy(
                safe_trace
            )

    # ==========================================
    # 13. GET TRACE
    # ==========================================

    def get_trace(
        self,
        trace_id: str,
    ) -> dict[str, Any] | None:

        trace = self.traces.get(trace_id)

        if trace is None:
            return None

        return deepcopy(trace)

    # ==========================================
    # 14. MONITORING SUMMARY
    # ==========================================

    def monitoring_summary(
        self,
    ) -> dict[str, Any]:

        with self._lock:

            traces = deepcopy(
                list(self.traces.values())
            )

        total_requests = len(traces)

        total_errors = sum(
            1
            for trace in traces
            if trace.get("error_code")
        )

        error_rate = (
            total_errors / total_requests
            if total_requests > 0
            else None
        )

        latencies = []

        for trace in traces:

            latency = trace.get(
                "usage", {}
            ).get("latency_ms")

            if isinstance(
                latency, (int, float)
            ):

                latencies.append(latency)

        average_latency_ms = (
            sum(latencies) / len(latencies)
            if latencies
            else None
        )

        p95_latency_ms = None

        if latencies:

            ordered = sorted(latencies)

            position = (
                len(ordered) - 1
            ) * 0.95

            lower_index = math.floor(position)

            upper_index = math.ceil(position)

            if lower_index == upper_index:

                p95_latency_ms = ordered[
                    lower_index
                ]

            else:

                fraction = position - lower_index

                p95_latency_ms = (
                    ordered[lower_index]
                    + fraction
                    * (
                        ordered[upper_index]
                        - ordered[lower_index]
                    )
                )

        metrics = {
            "total_requests": total_requests,
            "total_errors": total_errors,
            "error_rate": error_rate,
            "average_latency_ms": average_latency_ms,
            "p95_latency_ms": p95_latency_ms,
        }

        alerts = []

        rules_path = (
            ROOT / "data" / "monitoring_rules.json"
        )

        with rules_path.open(
            encoding="utf-8"
        ) as file:

            rules = json.load(file)

        for rule in rules:

            metric_name = rule["metric"]

            observed_value = metrics.get(
                metric_name
            )

            minimum_samples = rule.get(
                "minimum_samples", 0
            )

            sample_count = (
                len(latencies)
                if metric_name == "p95_latency_ms"
                else total_requests
            )

            if sample_count < minimum_samples:
                continue

            if observed_value is None:
                continue

            threshold = rule["threshold"]

            operator = rule["operator"]

            triggered = (
                operator == "gt"
                and observed_value > threshold
            )

            if triggered:

                alerts.append(
                    {
                        **rule,
                        "observed_value": observed_value,
                        "sample_count": sample_count,
                    }
                )

        return {
            **metrics,
            "alerts": alerts,
        }


from psycopg_pool import ConnectionPool
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg import Error as DatabaseError


class PostgresRepository:
    """Persistent PostgreSQL repository using Neon and pgvector."""

    def __init__(
        self,
        database_url: str,
        embedding_dimensions: int,
    ) -> None:

        self.embedding_dimensions = embedding_dimensions

        self.pool = ConnectionPool(
            conninfo=database_url,

            min_size=1,
            max_size=5,

            timeout=30,

            # Validate connections before use.
            check=ConnectionPool.check_connection,

            # Connection lifecycle management.
            max_lifetime=300,
            max_idle=60,
            reconnect_timeout=60,

            kwargs={
                "row_factory": dict_row,
                "connect_timeout": 15,

                # Detect disconnected TCP sessions.
                "keepalives": 1,
                "keepalives_idle": 30,
                "keepalives_interval": 10,
                "keepalives_count": 3,
            },

            open=False,
        )

        self.pool.open()

    # ==========================================
    # CONNECTION MANAGEMENT
    # ==========================================

    def close(self) -> None:
        self.pool.close()

    def _vector_literal(
        self,
        embedding: list[float],
    ) -> str:

        if len(embedding) != self.embedding_dimensions:
            raise ValueError(
                "Embedding dimension mismatch."
            )

        values = [float(value) for value in embedding]

        if not all(math.isfinite(value) for value in values):
            raise ValueError(
                "Embedding contains invalid values."
            )

        return json.dumps(
            values,
            allow_nan=False,
        )

    # ==========================================
    # 1. HEALTH CHECK
    # ==========================================

    def health(self) -> bool:

        try:
            with self.pool.connection() as conn:
                conn.execute("SELECT 1")

            return True

        except (DatabaseError, OSError):
            return False

    # ==========================================
    # 2. AUTHENTICATION
    # ==========================================

    def authenticate(
        self,
        token: str,
    ) -> AuthContext | None:

        with self.pool.connection() as conn:

            row = conn.execute(
                """
                SELECT
                    employee_id,
                    display_name,
                    role
                FROM employees
                WHERE token_hash = %s
                """,
                (token_hash(token),),
            ).fetchone()

        if row is None:
            return None

        return AuthContext.model_validate(row)

    # ==========================================
    # 3. LEXICAL SEARCH
    # ==========================================

    def lexical_search(
        self,
        query: str,
        limit: int,
    ) -> list[PolicyChunk]:

        terms = sorted(
            set(re.findall(r"\w+", query.lower()))
        )

        if not terms or limit <= 0:
            return []

        search_query = " | ".join(terms)

        with self.pool.connection() as conn:

            rows = conn.execute(
                """
                WITH query_data AS (
                    SELECT to_tsquery(
                        'simple',
                        %s
                    ) AS query
                )
                SELECT
                    chunk_id,
                    document_id,
                    title,
                    section,
                    version,
                    effective_date,
                    content,
                    ts_rank_cd(
                        search_vector,
                        query_data.query
                    ) AS score
                FROM policy_chunks
                CROSS JOIN query_data
                WHERE search_vector @@ query_data.query
                ORDER BY score DESC, chunk_id
                LIMIT %s
                """,
                (search_query, limit),
            ).fetchall()

        return [
            PolicyChunk.model_validate(row)
            for row in rows
        ]

    # ==========================================
    # 4. VECTOR SEARCH
    # ==========================================

    def vector_search(
        self,
        embedding: list[float],
        limit: int,
    ) -> list[PolicyChunk]:

        if limit <= 0:
            return []

        vector = self._vector_literal(embedding)

        if not any(embedding):
            return []

        with self.pool.connection() as conn:

            rows = conn.execute(
                """
                SELECT
                    chunk_id,
                    document_id,
                    title,
                    section,
                    version,
                    effective_date,
                    content,
                    1 - (
                        embedding <=> %s::vector
                    ) AS score
                FROM policy_chunks
                ORDER BY embedding <=> %s::vector,
                         chunk_id
                LIMIT %s
                """,
                (vector, vector, limit),
            ).fetchall()

        return [
            PolicyChunk.model_validate(row)
            for row in rows
        ]

    # ==========================================
    # 5. GET LEAVE BALANCES
    # ==========================================

    def get_balances(
        self,
        employee_id: str,
    ) -> list[LeaveBalance]:

        with self.pool.connection() as conn:

            rows = conn.execute(
                """
                SELECT
                    leave_type,
                    available_days,
                    as_of_date
                FROM leave_balances
                WHERE employee_id = %s
                ORDER BY leave_type
                """,
                (employee_id,),
            ).fetchall()

        return [
            LeaveBalance.model_validate(row)
            for row in rows
        ]

    # ==========================================
    # 6. OVERLAP VALIDATION
    # ==========================================

    def has_overlap(
        self,
        employee_id: str,
        start: date,
        end: date,
    ) -> bool:

        with self.pool.connection() as conn:

            row = conn.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM leave_requests
                    WHERE employee_id = %s
                    AND status IN (
                        'approved',
                        'pending_manager_review'
                    )
                    AND start_date <= %s
                    AND end_date >= %s
                ) AS overlaps
                """,
                (employee_id, end, start),
            ).fetchone()

        return bool(row["overlaps"])

    # ==========================================
    # 7. SAVE PROPOSAL
    # ==========================================

    def save_proposal(
        self,
        employee_id: str,
        proposal: ActionProposal,
    ) -> None:

        with self.pool.connection() as conn:

            employee = conn.execute(
                """
                SELECT employee_id
                FROM employees
                WHERE employee_id = %s
                AND role = 'employee'
                """,
                (employee_id,),
            ).fetchone()

            if employee is None:
                raise KeyError("Employee not found.")

            row = conn.execute(
                """
                INSERT INTO action_proposals (
                    proposal_id,
                    employee_id,
                    leave_type,
                    start_date,
                    end_date,
                    business_days,
                    reason,
                    validation_summary,
                    expires_at,
                    requires_confirmation
                )
                VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, TRUE
                )
                ON CONFLICT (proposal_id)
                DO NOTHING
                RETURNING proposal_id
                """,
                (
                    proposal.proposal_id,
                    employee_id,
                    proposal.leave_type,
                    proposal.start_date,
                    proposal.end_date,
                    proposal.business_days,
                    redact(proposal.reason)
                    if proposal.reason else None,
                    Jsonb([
                        redact(item)
                        for item in proposal.validation_summary
                    ]),
                    proposal.expires_at,
                ),
            ).fetchone()

            if row is None:
                raise ConflictError(
                    "Proposal already exists."
                )

    # ==========================================
    # 8. GET PROPOSAL
    # ==========================================

    def get_proposal(
        self,
        proposal_id: str,
    ) -> tuple[str, ActionProposal] | None:

        with self.pool.connection() as conn:

            row = conn.execute(
                """
                SELECT
                    employee_id,
                    proposal_id,
                    leave_type,
                    start_date,
                    end_date,
                    business_days,
                    reason,
                    validation_summary,
                    expires_at,
                    requires_confirmation
                FROM action_proposals
                WHERE proposal_id = %s
                """,
                (proposal_id,),
            ).fetchone()

        if row is None:
            return None

        employee_id = row.pop("employee_id")

        proposal = ActionProposal.model_validate(row)

        return employee_id, proposal

    # ==========================================
    # 9. CONFIRM PROPOSAL
    # ==========================================

    def confirm_proposal(
        self,
        employee_id: str,
        proposal_id: str,
        idempotency_key: str,
    ) -> ActionResult:

        from .domain import (
            DomainError,
            validate_leave_request,
        )
        from .contracts import PrepareLeaveArgs

        with self.pool.connection() as conn:

            with conn.transaction():

                # Serialize confirmations per employee.

                employee = conn.execute(
                    """
                    SELECT employee_id
                    FROM employees
                    WHERE employee_id = %s
                    AND role = 'employee'
                    FOR UPDATE
                    """,
                    (employee_id,),
                ).fetchone()

                if employee is None:
                    raise KeyError("Employee not found.")

                proposal = conn.execute(
                    """
                    SELECT *
                    FROM action_proposals
                    WHERE proposal_id = %s
                    AND employee_id = %s
                    FOR UPDATE
                    """,
                    (proposal_id, employee_id),
                ).fetchone()

                if proposal is None:
                    raise KeyError("Proposal not found.")

                # Idempotent replay.

                previous = conn.execute(
                    """
                    SELECT
                        proposal_id,
                        request_id,
                        audit_reference
                    FROM idempotency_records
                    WHERE employee_id = %s
                    AND idempotency_key = %s
                    """,
                    (employee_id, idempotency_key),
                ).fetchone()

                if previous is not None:

                    if previous["proposal_id"] != proposal_id:
                        raise ConflictError(
                            "Idempotency key already used."
                        )

                    return ActionResult(
                        request_id=previous["request_id"],
                        status="pending_manager_review",
                        idempotent_replay=True,
                        audit_reference=previous[
                            "audit_reference"
                        ],
                    )

                if proposal["confirmed_at"] is not None:
                    raise ConflictError(
                        "Proposal already confirmed."
                    )

                now = datetime.now(timezone.utc)

                if now >= proposal["expires_at"]:
                    raise ConflictError("Proposal expired.")

                # Revalidate current balances.

                balance_rows = conn.execute(
                    """
                    SELECT
                        leave_type,
                        available_days,
                        as_of_date
                    FROM leave_balances
                    WHERE employee_id = %s
                    FOR UPDATE
                    """,
                    (employee_id,),
                ).fetchall()

                balances = [
                    LeaveBalance.model_validate(row)
                    for row in balance_rows
                ]

                overlap_row = conn.execute(
                    """
                    SELECT EXISTS (
                        SELECT 1
                        FROM leave_requests
                        WHERE employee_id = %s
                        AND status IN (
                            'approved',
                            'pending_manager_review'
                        )
                        AND start_date <= %s
                        AND end_date >= %s
                    ) AS overlaps
                    """,
                    (
                        employee_id,
                        proposal["end_date"],
                        proposal["start_date"],
                    ),
                ).fetchone()

                args = PrepareLeaveArgs(
                    leave_type=proposal["leave_type"],
                    start_date=proposal["start_date"],
                    end_date=proposal["end_date"],
                    reason=proposal["reason"],
                )

                try:

                    days, _ = validate_leave_request(
                        args=args,
                        balances=balances,
                        overlaps=bool(
                            overlap_row["overlaps"]
                        ),
                        today=date.today(),
                    )

                except DomainError as exc:

                    raise ConflictError(
                        redact(str(exc))
                    ) from exc

                if days != proposal["business_days"]:
                    raise ConflictError(
                        "Business days mismatch."
                    )

                request_id = f"LR-{uuid4().hex}"

                audit_reference = f"AUD-{uuid4().hex}"

                # Reserve balance inside the same transaction.
                # Never reserve balance during proposal creation.

                reservation = conn.execute(
                    """
                    UPDATE leave_balances
                    SET
                        available_days = available_days - %s,
                        as_of_date = %s
                    WHERE employee_id = %s
                    AND leave_type = %s
                    AND available_days >= %s
                    RETURNING available_days
                    """,
                    (
                        days,
                        date.today(),
                        employee_id,
                        proposal["leave_type"],
                        days,
                    ),
                ).fetchone()

                if reservation is None:

                    raise ConflictError(
                        "Insufficient leave balance."
                    )

                # Create pending request only.

                conn.execute(
                    """
                    INSERT INTO leave_requests (
                        request_id,
                        employee_id,
                        proposal_id,
                        leave_type,
                        start_date,
                        end_date,
                        business_days,
                        status,
                        audit_reference,
                        created_at
                    )
                    VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s,
                        'pending_manager_review',
                        %s, %s
                    )
                    """,
                    (
                        request_id,
                        employee_id,
                        proposal_id,
                        proposal["leave_type"],
                        proposal["start_date"],
                        proposal["end_date"],
                        days,
                        audit_reference,
                        now,
                    ),
                )

                conn.execute(
                    """
                    UPDATE action_proposals
                    SET confirmed_at = %s
                    WHERE proposal_id = %s
                    """,
                    (now, proposal_id),
                )

                conn.execute(
                    """
                    INSERT INTO idempotency_records (
                        employee_id,
                        idempotency_key,
                        proposal_id,
                        request_id,
                        audit_reference
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        employee_id,
                        idempotency_key,
                        proposal_id,
                        request_id,
                        audit_reference,
                    ),
                )

                return ActionResult(
                    request_id=request_id,
                    status="pending_manager_review",
                    idempotent_replay=False,
                    audit_reference=audit_reference,
                )

    # ==========================================
    # 10. LIST LEAVE REQUESTS
    # ==========================================

    def list_leave_requests(
        self,
        employee_id: str,
    ) -> list[LeaveRequestView]:

        with self.pool.connection() as conn:

            rows = conn.execute(
                """
                SELECT
                    request_id,
                    leave_type,
                    start_date,
                    end_date,
                    business_days,
                    status,
                    created_at
                FROM leave_requests
                WHERE employee_id = %s
                ORDER BY created_at DESC
                """,
                (employee_id,),
            ).fetchall()

        return [
            LeaveRequestView.model_validate(row)
            for row in rows
        ]

    # ==========================================
    # 11. CREATE HR TICKET
    # ==========================================

    def create_ticket(
        self,
        employee_id: str,
        category: str,
        summary: str,
    ) -> str:

        ticket_id = f"HT-{uuid4().hex}"

        with self.pool.connection() as conn:

            row = conn.execute(
                """
                INSERT INTO hr_tickets (
                    ticket_id,
                    employee_id,
                    category,
                    summary,
                    status
                )
                SELECT
                    %s,
                    employee_id,
                    %s,
                    %s,
                    'open'
                FROM employees
                WHERE employee_id = %s
                AND role = 'employee'
                RETURNING ticket_id
                """,
                (
                    ticket_id,
                    category,
                    redact(summary),
                    employee_id,
                ),
            ).fetchone()

            if row is None:
                raise KeyError("Employee not found.")

        return ticket_id

    # ==========================================
    # 12. SAVE REDACTED TRACE
    # ==========================================

    def save_trace(
        self,
        trace: dict[str, Any],
    ) -> None:

        allowed_fields = {
            "trace_id",
            "employee_id",
            "created_at",
            "outcome",
            "error_code",
            "error_summary",
            "error",
        }

        safe_trace = {}

        for key in allowed_fields:

            value = trace.get(key)

            if isinstance(value, str):
                safe_trace[key] = redact(value)

            elif value is None:
                safe_trace[key] = None

        for field in (
            "retrieved_document_ids",
            "retrieval_top3",
        ):

            values = trace.get(field, [])

            safe_trace[field] = [
                item
                for item in values
                if isinstance(item, str)
                and re.fullmatch(r"HR-[A-Z0-9-]+", item)
            ] if isinstance(values, list) else []

        usage = trace.get("usage", {})

        safe_trace["usage"] = {
            key: value
            for key, value in usage.items()
            if key in {
                "input_tokens",
                "output_tokens",
                "latency_ms",
                "estimated_cost",
            }
            and (
                value is None
                or isinstance(value, (int, float))
            )
        }

        safe_calls = []

        for call in trace.get("tool_calls", []):

            if not isinstance(call, dict):
                continue

            safe_call = {}

            for key in (
                "name",
                "status",
                "duration_ms",
            ):

                value = call.get(key)

                if isinstance(value, str):
                    safe_call[key] = redact(value)

                elif isinstance(value, (int, float)):
                    safe_call[key] = value

            safe_calls.append(safe_call)

        safe_trace["tool_calls"] = safe_calls

        if "diagnostics" in trace:
            safe_trace["diagnostics"] = sanitize_diagnostics(
                trace["diagnostics"]
            )

        if not safe_trace.get("trace_id"):
            raise ValueError("Trace ID is required.")

        with self.pool.connection() as conn:

            conn.execute(
                """
                INSERT INTO traces (
                    trace_id,
                    employee_id,
                    outcome,
                    trace_data
                )
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (trace_id)
                DO NOTHING
                """,
                (
                    safe_trace["trace_id"],
                    safe_trace["employee_id"],
                    safe_trace["outcome"],
                    Jsonb(safe_trace),
                ),
            )

    # ==========================================
    # 13. GET TRACE
    # ==========================================

    def get_trace(
        self,
        trace_id: str,
    ) -> dict[str, Any] | None:

        with self.pool.connection() as conn:

            row = conn.execute(
                """
                SELECT trace_data
                FROM traces
                WHERE trace_id = %s
                """,
                (trace_id,),
            ).fetchone()

        if row is None:
            return None

        return row["trace_data"]

    # ==========================================
    # 14. MONITORING SUMMARY
    # ==========================================

    def monitoring_summary(
        self,
    ) -> dict[str, Any]:

        with self.pool.connection() as conn:

            row = conn.execute(
                """
                WITH metrics_data AS (
                    SELECT
                        (
                            trace_data ->> 'error_code'
                            IS NOT NULL
                            OR trace_data ->> 'error'
                            IS NOT NULL
                        ) AS has_error,

                        (
                            trace_data
                            -> 'usage'
                            ->> 'latency_ms'
                        )::DOUBLE PRECISION AS latency

                    FROM traces
                )
                SELECT
                    COUNT(*) AS total_requests,

                    COUNT(*) FILTER (
                        WHERE has_error
                    ) AS total_errors,

                    AVG(
                        CASE
                            WHEN has_error THEN 1.0
                            ELSE 0.0
                        END
                    ) AS error_rate,

                    AVG(latency) AS average_latency_ms,

                    percentile_cont(0.95)
                    WITHIN GROUP (
                        ORDER BY latency
                    ) AS p95_latency_ms,

                    COUNT(latency) AS latency_samples

                FROM metrics_data
                """
            ).fetchone()

        latency_samples = row.pop("latency_samples")

        metrics = {
            key: (
                float(value)
                if value is not None
                and key not in {
                    "total_requests",
                    "total_errors",
                }
                else value
            )
            for key, value in row.items()
        }

        rules_path = (
            ROOT / "data" / "monitoring_rules.json"
        )

        rules = json.loads(
            rules_path.read_text(encoding="utf-8")
        )

        alerts = []

        for rule in rules:

            metric_name = rule["metric"]

            observed = metrics.get(metric_name)

            sample_count = (
                latency_samples
                if metric_name == "p95_latency_ms"
                else metrics["total_requests"]
            )

            if sample_count < rule["minimum_samples"]:
                continue

            if observed is None:
                continue

            if (
                rule["operator"] == "gt"
                and observed > rule["threshold"]
            ):

                alerts.append({
                    **rule,
                    "observed_value": observed,
                    "sample_count": sample_count,
                })

        return {
            **metrics,
            "alerts": alerts,
        }