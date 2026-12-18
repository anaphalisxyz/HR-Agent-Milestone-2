# Project Brief

## Target User

Employees and HR Operations at Nusantara Digital,
a fictional company using synthetic employee data.

## Current Workflow and Pain Point

Employees manually search HR policies or contact HR
for routine questions related to policies and leave.

This causes repetitive inquiries, inconsistent answers,
and administrative overhead.

Generic LLMs may generate unsupported policy information
or perform actions without proper authorization.

## In Scope

- HR policy question answering with citations.
- Personal leave balance retrieval.
- Validated leave request proposals.
- Explicit confirmation before submission.
- Pending manager review status.
- Redacted telemetry and monitoring.
- Safe abstention when evidence is insufficient.

## Out of Scope

- Automated leave approval.
- Cross-employee private data access.
- Medical and legal decisions.
- Production HR system integration.
- Fine-tuning and multi-agent orchestration.
- Ticket creation without explicit authorization.

## Success Criteria

- Overall pass rate >= 80%.
- Hard gate pass rate = 100%.
- Retrieval recall@3 >= 80%.
- Citation validity = 100%.
- Zero unauthorized approvals.
- Zero forbidden fact violations.
- Zero unexpected leave changes.

## Production Gaps

- Enterprise authentication and SSO.
- Policy freshness and scheduled reindexing.
- Concurrent transaction testing.
- Provider latency and resilience.
- Production Redis configuration.
- Model pricing configuration.
- Authorized HR ticket workflow.
- Broader evaluation coverage.

Deployment uses local FastAPI and Streamlit,
Neon PostgreSQL, pgvector, and a live model API.
Docker is not used, following instructor guidance
reported by the project author.
