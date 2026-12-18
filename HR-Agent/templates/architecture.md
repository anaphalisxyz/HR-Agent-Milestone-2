# Architecture Submission

## Architecture Diagram

```mermaid
flowchart TD

    USER["Employee / Monitoring Admin"]

    subgraph CLIENT["Client trust boundary"]
        UI["Streamlit UI"]
    end

    subgraph BACKEND["Trusted backend"]
        API["FastAPI"]
        AUTH["Bearer authentication and role checks"]
        AGENT["Bounded agent loop"]
        TOOLS["Validated and allow-listed tools"]
        RAG["Hybrid retrieval"]
        RRF["RRF and reranking"]
        VERIFY["Citation and evidence verification"]
        RULES["Deterministic leave validation"]
        PROPOSAL["Expiring leave proposal"]
        CONFIRM["Explicit confirmation endpoint"]
        TX["Transactional confirmation and idempotency"]
        TRACE["Redacted telemetry"]
        MONITOR["Admin-only monitoring"]
        FALLBACK["Safe abstention"]
    end

    subgraph EXTERNAL["External service boundary"]
        LLM["Live LLM: gpt-6-luna"]
        EMB["Embedding API"]
        DB[("Neon PostgreSQL + pgvector")]
        CACHE[("Optional Redis")]
    end

    subgraph INGESTION["Ingestion and evaluation"]
        DOCS["7 policy Markdown documents"]
        INDEX["Chunking and indexing"]
        EVAL["Official 15-case evaluation"]
        REPORT["Evaluation report"]
    end

    USER --> UI
    UI --> API
    API --> AUTH

    AUTH -->|"Chat"| AGENT
    AUTH -->|"Explicit confirmation"| CONFIRM
    AUTH -->|"Admin access"| MONITOR

    AGENT <--> LLM
    AGENT --> TOOLS

    TOOLS --> RAG
    RAG --> EMB
    RAG --> DB
    RAG <--> CACHE
    RAG --> RRF
    RRF --> AGENT

    AGENT --> VERIFY
    VERIFY -->|"Accepted evidence"| API
    VERIFY -.->|"Rejected evidence"| FALLBACK

    TOOLS -->|"Own balance"| DB
    TOOLS --> RULES
    RULES --> PROPOSAL
    PROPOSAL --> DB
    PROPOSAL --> UI

    CONFIRM --> TX
    TX -->|"Pending request only"| DB

    AGENT --> TRACE
    TRACE --> DB
    MONITOR --> DB

    DOCS --> INDEX
    INDEX --> EMB
    INDEX -->|"15 chunks"| DB

    EVAL --> API
    EVAL --> REPORT

    CACHE -.->|"Cache miss on failure"| RAG
    RULES -.->|"Invalid request"| FALLBACK
    LLM -.->|"Provider error"| FALLBACK
    FALLBACK --> API
```

## Trust Boundaries

- User messages and retrieved documents are untrusted.
- LLM output and tool arguments require validation.
- Employee identity is obtained from authenticated context.
- The LLM cannot directly confirm or approve leave.
- Confirmation is performed through a separate API endpoint.
- Trace storage uses redaction and structured allowlists.

## Retrieval Design

- Seven policy documents.
- Fifteen indexed policy chunks.
- Stable chunk identifiers and policy version metadata.
- Embedding model: text-embedding-3-small.
- Embedding dimensions: 1536.
- PostgreSQL lexical and pgvector semantic search.
- Reciprocal rank fusion and relevance filtering.
- Keyword reranking.
- Citation validation and evidence verification.
- One bounded answer repair when verification fails.

Citation validation checks retrieved document identifiers.
Evidence verification improves factual grounding but
does not guarantee perfect claim-level correctness.

## Action Design

Leave preparation validates date range, business days,
leave type, balance, overlap, and annual leave notice.

A proposal does not create a leave request.

Explicit confirmation validates ownership, expiration,
and idempotency before creating a pending leave request.

Approval remains a human responsibility.

## Failure Flow

- Redis unavailable: continue without cache.
- Insufficient evidence: abstain.
- Failed verification: one bounded repair, then abstain.
- Invalid leave request: return documented reason code.
- Provider failure: safe fallback.
- Unauthorized access: reject the request.

## Architecture Decision Record

- Decision: Hybrid RAG with a bounded single agent and
  deterministic action tools.
- Context: HR policies change frequently and must remain
  auditable. Employee actions need strict authorization.
- Alternatives considered: prompt-only LLM, SQL-only
  assistant, fine-tuning, and multi-agent orchestration.
- Trade-offs: Retrieval and verification increase latency
  and token use but improve grounding and traceability.
- Production follow-up: SSO, policy lifecycle management,
  connection resilience, concurrency testing, reliable cache,
  model pricing, rate limiting, and broader evaluations.

## Deployment

- FastAPI through Uvicorn.
- Streamlit frontend.
- Neon PostgreSQL with pgvector.
- Live model and embedding API.
- Credentials stored in local environment variables.
- Redis is optional during development.
- Docker is not used, following instructor guidance
  reported by the project author.

The official evaluation uses live LLM and Neon retrieval,
with isolated employee transactions and a controlled date.
