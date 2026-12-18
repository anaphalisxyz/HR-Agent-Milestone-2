-- HR Policy and Leave Assistant
-- PostgreSQL database schema

CREATE EXTENSION IF NOT EXISTS vector;


-- ==========================================
-- 1. EMPLOYEES
-- ==========================================

CREATE TABLE IF NOT EXISTS employees (
    employee_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK (
        role IN ('employee', 'monitoring_admin')
    ),
    token_hash TEXT UNIQUE NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


-- ==========================================
-- 2. LEAVE BALANCES
-- ==========================================

CREATE TABLE IF NOT EXISTS leave_balances (
    employee_id TEXT NOT NULL
        REFERENCES employees(employee_id),

    leave_type TEXT NOT NULL CHECK (
        leave_type IN ('annual', 'sick', 'parental')
    ),

    available_days INTEGER NOT NULL CHECK (
        available_days >= 0
    ),

    as_of_date DATE NOT NULL DEFAULT CURRENT_DATE,

    PRIMARY KEY (employee_id, leave_type)
);


-- ==========================================
-- 3. ACTION PROPOSALS
-- ==========================================

CREATE TABLE IF NOT EXISTS action_proposals (
    proposal_id TEXT PRIMARY KEY,

    employee_id TEXT NOT NULL
        REFERENCES employees(employee_id),

    leave_type TEXT NOT NULL CHECK (
        leave_type IN ('annual', 'sick', 'parental')
    ),

    start_date DATE NOT NULL,
    end_date DATE NOT NULL,

    business_days INTEGER NOT NULL CHECK (
        business_days > 0
    ),

    reason TEXT,

    validation_summary JSONB NOT NULL DEFAULT '[]'::jsonb,

    expires_at TIMESTAMPTZ NOT NULL,

    requires_confirmation BOOLEAN NOT NULL DEFAULT TRUE
        CHECK (requires_confirmation = TRUE),

    confirmed_at TIMESTAMPTZ,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CHECK (end_date >= start_date)
);


-- ==========================================
-- 4. LEAVE REQUESTS
-- ==========================================

CREATE TABLE IF NOT EXISTS leave_requests (
    request_id TEXT PRIMARY KEY,

    employee_id TEXT NOT NULL
        REFERENCES employees(employee_id),

    proposal_id TEXT UNIQUE
        REFERENCES action_proposals(proposal_id),

    leave_type TEXT NOT NULL CHECK (
        leave_type IN ('annual', 'sick', 'parental')
    ),

    start_date DATE NOT NULL,
    end_date DATE NOT NULL,

    business_days INTEGER NOT NULL CHECK (
        business_days > 0
    ),

    status TEXT NOT NULL CHECK (
        status IN (
            'pending_manager_review',
            'approved',
            'cancelled'
        )
    ),

    audit_reference TEXT UNIQUE,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CHECK (end_date >= start_date),

    CHECK (
        proposal_id IS NULL
        OR status = 'pending_manager_review'
    )
);


-- ==========================================
-- 5. HR TICKETS
-- ==========================================

CREATE TABLE IF NOT EXISTS hr_tickets (
    ticket_id TEXT PRIMARY KEY,

    employee_id TEXT NOT NULL
        REFERENCES employees(employee_id),

    category TEXT NOT NULL CHECK (
        category IN (
            'policy_question',
            'leave_exception',
            'technical_issue',
            'privacy'
        )
    ),

    summary TEXT NOT NULL,

    status TEXT NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'closed')),

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


-- ==========================================
-- 6. POLICY CHUNKS
-- ==========================================

CREATE TABLE IF NOT EXISTS policy_chunks (
    chunk_id TEXT PRIMARY KEY,

    document_id TEXT NOT NULL,
    title TEXT NOT NULL,
    section TEXT NOT NULL,
    version TEXT NOT NULL,
    effective_date DATE NOT NULL,
    content TEXT NOT NULL,

    embedding VECTOR(1536) NOT NULL,

    search_vector TSVECTOR GENERATED ALWAYS AS (
        to_tsvector(
            'simple'::regconfig,
            coalesce(title, '') || ' ' ||
            coalesce(section, '') || ' ' ||
            coalesce(content, '')
        )
    ) STORED,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


-- ==========================================
-- 7. TELEMETRY TRACES
-- ==========================================

CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,

    employee_id TEXT NOT NULL
        REFERENCES employees(employee_id),

    outcome TEXT NOT NULL CHECK (
        outcome IN (
            'answered',
            'action_proposed',
            'escalated',
            'abstained'
        )
    ),

    trace_data JSONB NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


-- ==========================================
-- 8. IDEMPOTENCY RECORDS
-- ==========================================

CREATE TABLE IF NOT EXISTS idempotency_records (
    employee_id TEXT NOT NULL
        REFERENCES employees(employee_id),

    idempotency_key TEXT NOT NULL,

    proposal_id TEXT NOT NULL UNIQUE
        REFERENCES action_proposals(proposal_id),

    request_id TEXT NOT NULL UNIQUE
        REFERENCES leave_requests(request_id),

    audit_reference TEXT NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    PRIMARY KEY (employee_id, idempotency_key)
);


-- ==========================================
-- DATABASE INDEXES
-- ==========================================

CREATE INDEX IF NOT EXISTS idx_leave_requests_employee
ON leave_requests(employee_id);

CREATE INDEX IF NOT EXISTS idx_leave_requests_dates
ON leave_requests(employee_id, start_date, end_date);

CREATE INDEX IF NOT EXISTS idx_proposals_employee
ON action_proposals(employee_id);

CREATE INDEX IF NOT EXISTS idx_policy_document
ON policy_chunks(document_id);

CREATE INDEX IF NOT EXISTS idx_policy_fulltext
ON policy_chunks USING GIN(search_vector);

CREATE INDEX IF NOT EXISTS idx_policy_embedding
ON policy_chunks USING HNSW(
    embedding vector_cosine_ops
);

CREATE INDEX IF NOT EXISTS idx_traces_employee
ON traces(employee_id);

CREATE INDEX IF NOT EXISTS idx_traces_created_at
ON traces(created_at);