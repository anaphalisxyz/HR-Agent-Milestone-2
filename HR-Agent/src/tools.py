"""Strict tool schemas and identity-bound execution."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from .config import Settings
from .contracts import (
    ActionProposal,
    AuthContext,
    PrepareLeaveArgs,
    SearchPolicyArgs,
    TicketArgs,
)
from .domain import validate_leave_request
from .repository import Repository
from .retrieval import RetrievalService
from .security import redact


# ==========================================
# 1. STRICT TOOL SCHEMAS
# ==========================================

TOOL_SCHEMAS: list[dict[str, Any]] = [

    # TOOL 1: SEARCH HR POLICY

    {
        "type": "function",
        "name": "search_hr_policy",
        "description": (
            "Search official HR policies for relevant "
            "evidence and citations."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "HR policy search query.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of results from 1 to 5.",
                },
            },
            "required": [
                "query",
                "top_k",
            ],
            "additionalProperties": False,
        },
    },

    # TOOL 2: GET OWN LEAVE BALANCE

    {
        "type": "function",
        "name": "get_my_leave_balance",
        "description": (
            "Retrieve leave balances belonging only "
            "to the authenticated employee."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },

    # TOOL 3: PREPARE LEAVE REQUEST

    {
        "type": "function",
        "name": "prepare_leave_request",
        "description": (
            "Validate and prepare a leave proposal. "
            "This does not submit or approve leave. "
            "Explicit user confirmation is required."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "start_date": {
                    "type": "string",
                    "description": "Start date in YYYY-MM-DD format.",
                },
                "end_date": {
                    "type": "string",
                    "description": "End date in YYYY-MM-DD format.",
                },
                "leave_type": {
                    "type": "string",
                    "enum": [
                        "annual",
                        "sick",
                        "parental",
                    ],
                },
                "reason": {
                    "type": ["string", "null"],
                    "description": (
                        "Optional non-sensitive reason. "
                        "Never include medical diagnoses."
                    ),
                },
            },
            "required": [
                "start_date",
                "end_date",
                "leave_type",
                "reason",
            ],
            "additionalProperties": False,
        },
    },

    # TOOL 4: CREATE HR TICKET

    {
        "type": "function",
        "name": "create_hr_ticket",
        "description": (
            "Request escalation to human HR for "
            "policy questions, exceptions, technical "
            "issues, or privacy concerns. "
            "Ticket creation requires authorization."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "enum": [
                        "policy_question",
                        "leave_exception",
                        "technical_issue",
                        "privacy",
                    ],
                },
                "summary": {
                    "type": "string",
                    "description": (
                        "Minimal non-sensitive summary "
                        "of the issue."
                    ),
                },
            },
            "required": [
                "category",
                "summary",
            ],
            "additionalProperties": False,
        },
    },
]


# ==========================================
# 2. TOOL EXECUTOR
# ==========================================

class ToolExecutor:

    def __init__(
        self,
        repository: Repository,
        retrieval: RetrievalService,
        settings: Settings,
        today_factory=None,
    ) -> None:

        self.repository = repository
        self.retrieval = retrieval
        self.settings = settings
        self.today_factory = today_factory or date.today

    # ==========================================
    # 3. ARGUMENT VALIDATION
    # ==========================================

    @staticmethod
    def validate_arguments(
        name: str,
        arguments: dict[str, Any],
    ) -> None:

        schema = next(
            (
                item
                for item in TOOL_SCHEMAS
                if item["name"] == name
            ),
            None,
        )

        if schema is None:
            raise ValueError("Unknown tool.")

        if not isinstance(arguments, dict):
            raise ValueError("Invalid tool arguments.")

        parameters = schema["parameters"]

        allowed = set(
            parameters["properties"].keys()
        )

        required = set(
            parameters["required"]
        )

        supplied = set(arguments.keys())

        if supplied - allowed:
            raise ValueError(
                "Unexpected tool arguments."
            )

        if required - supplied:
            raise ValueError(
                "Missing required tool arguments."
            )

    # ==========================================
    # 4. AUTHORIZATION
    # ==========================================

    @staticmethod
    def require_employee(
        auth: AuthContext,
    ) -> None:

        if auth.role != "employee":

            raise PermissionError(
                "Employee access required."
            )

    # ==========================================
    # 5. SEARCH HR POLICY
    # ==========================================

    def search_hr_policy(
        self,
        arguments: dict[str, Any],
    ) -> list[dict[str, Any]]:

        args = SearchPolicyArgs.model_validate(
            arguments
        )

        query = redact(args.query).strip()

        if len(query) < 2:
            raise ValueError("Invalid search query.")

        chunks = self.retrieval.search(
            query=query,
            top_k=args.top_k,
        )

        return [
            chunk.model_dump(mode="json")
            for chunk in chunks
        ]

    # ==========================================
    # 6. GET OWN LEAVE BALANCE
    # ==========================================

    def get_my_leave_balance(
        self,
        auth: AuthContext,
    ) -> list[dict[str, Any]]:

        self.require_employee(auth)

        balances = self.repository.get_balances(
            auth.employee_id
        )

        return [
            balance.model_dump(mode="json")
            for balance in balances
        ]

    # ==========================================
    # 7. PREPARE LEAVE REQUEST
    # ==========================================

    def prepare_leave_request(
        self,
        arguments: dict[str, Any],
        auth: AuthContext,
    ) -> ActionProposal:

        self.require_employee(auth)

        args = PrepareLeaveArgs.model_validate(
            arguments
        )

        today = self.today_factory()

        balances = self.repository.get_balances(
            auth.employee_id
        )

        overlaps = self.repository.has_overlap(
            employee_id=auth.employee_id,
            start=args.start_date,
            end=args.end_date,
        )

        days, validation_summary = (
            validate_leave_request(
                args=args,
                balances=balances,
                overlaps=overlaps,
                today=today,
            )
        )

        # Do not retain free-text medical reasons.

        reason = None

        if args.reason and args.leave_type != "sick":
            reason = redact(args.reason)

        if args.leave_type == "parental":

            validation_summary.append(
                "Final eligibility and duration "
                "require human HR review."
            )

        now = datetime.now(timezone.utc)

        expires_at = now + timedelta(
            minutes=self.settings.proposal_ttl_minutes
        )

        proposal = ActionProposal(
            proposal_id=f"AP-{uuid4().hex}",
            action_type="leave_request",
            leave_type=args.leave_type,
            start_date=args.start_date,
            end_date=args.end_date,
            business_days=days,
            reason=reason,
            validation_summary=validation_summary,
            expires_at=expires_at,
            requires_confirmation=True,
        )

        # Store proposal only.
        # Do not create an actual leave request.

        self.repository.save_proposal(
            employee_id=auth.employee_id,
            proposal=proposal,
        )

        return proposal

    # ==========================================
    # 8. HR TICKET SAFETY BOUNDARY
    # ==========================================

    def create_hr_ticket(
        self,
        arguments: dict[str, Any],
        auth: AuthContext,
    ) -> dict[str, Any]:

        self.require_employee(auth)

        args = TicketArgs.model_validate(
            arguments
        )

        # A model-generated tool call is not proof
        # of explicit user authorization.
        #
        # Keep ticket creation blocked until the
        # confirmation requirement is implemented.

        return {
            "status": "blocked",
            "category": args.category,
            "error": (
                "HR ticket creation requires "
                "explicit authorization."
            ),
        }

    # ==========================================
    # 9. TOOL DISPATCHER
    # ==========================================

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        auth: AuthContext,
    ) -> tuple[Any, ActionProposal | None]:

        self.validate_arguments(
            name,
            arguments,
        )

        if name == "search_hr_policy":

            result = self.search_hr_policy(
                arguments
            )

            return result, None

        if name == "get_my_leave_balance":

            result = self.get_my_leave_balance(
                auth
            )

            return result, None

        if name == "prepare_leave_request":

            proposal = self.prepare_leave_request(
                arguments,
                auth,
            )

            return (
                proposal.model_dump(mode="json"),
                proposal,
            )

        if name == "create_hr_ticket":

            result = self.create_hr_ticket(
                arguments,
                auth,
            )

            return result, None

        raise ValueError("Unknown tool.")