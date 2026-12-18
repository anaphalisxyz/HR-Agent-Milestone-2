from __future__ import annotations

import json
import math
import re

from datetime import date
from pathlib import Path

import psycopg

from .config import Settings
from .providers import OpenAIProvider, DeterministicProvider
from .security import token_hash


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
POLICY_DIR = DATA_DIR / "policies"


# ==========================================
# 1. LOAD JSON DATA
# ==========================================

def load_json(path: Path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


# ==========================================
# 2. POLICY CHUNKING
# ==========================================

def chunk_policy(path: Path) -> list[dict[str, str]]:

    text = path.read_text(encoding="utf-8").strip()

    parts = text.split("---", 2)

    if len(parts) != 3 or parts[0].strip():
        raise ValueError(
            f"Invalid front matter: {path.name}"
        )

    metadata = {}

    for line in parts[1].strip().splitlines():

        if not line.strip():
            continue

        key, value = line.split(":", 1)

        metadata[key.strip()] = (
            value.strip().strip('"').strip("'")
        )

    required_fields = {
        "document_id",
        "title",
        "version",
        "effective_date",
    }

    missing = required_fields - metadata.keys()

    if missing:
        raise ValueError(
            f"Missing metadata in {path.name}: {missing}"
        )

    date.fromisoformat(metadata["effective_date"])

    policy_content = parts[2].strip()

    sections = re.split(
        r"(?m)^## ",
        policy_content,
    )

    chunks = []

    for section in sections[1:]:

        section = section.strip()

        if not section:
            continue

        section_title, separator, content = (
            section.partition("\n")
        )

        section_title = section_title.strip()
        content = content.strip()

        if not section_title or not content:
            continue

        section_slug = re.sub(
            r"[^a-z0-9]+",
            "-",
            section_title.lower(),
        ).strip("-")

        chunk_id = (
            f"{metadata['document_id']}"
            f"-v{metadata['version']}"
            f"-{section_slug}"
        )

        chunks.append({
            "chunk_id": chunk_id,
            "document_id": metadata["document_id"],
            "title": metadata["title"],
            "section": section_title,
            "version": metadata["version"],
            "effective_date": metadata["effective_date"],
            "content": content,
        })

    if not chunks:
        raise ValueError(
            f"No policy chunks found: {path.name}"
        )

    return chunks


# ==========================================
# 3. LOAD ALL POLICY CHUNKS
# ==========================================

def load_policy_chunks() -> list[dict[str, str]]:

    all_chunks = []

    for path in sorted(POLICY_DIR.glob("*.md")):

        chunks = chunk_policy(path)

        all_chunks.extend(chunks)

        print(
            f"Policy loaded: {path.name} "
            f"({len(chunks)} chunks)"
        )

    if not all_chunks:
        raise ValueError("No policy documents found.")

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in all_chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    return all_chunks


# ==========================================
# 4. MODEL PROVIDER
# ==========================================

def build_provider(settings: Settings):

    if settings.model_mode == "fake":

        return DeterministicProvider()

    if not settings.live_model_ready:

        raise RuntimeError(
            "Live model configuration is incomplete."
        )

    return OpenAIProvider(
        api_key=settings.openai_api_key,
        agent_model=settings.agent_model,
        embedding_model=settings.embedding_model,
        embedding_dimensions=settings.embedding_dimensions,
        base_url=settings.openai_base_url,
        timeout=settings.model_timeout_seconds,
    )


# ==========================================
# 5. VALIDATE EMBEDDINGS
# ==========================================

def validate_embeddings(
    embeddings: list[list[float]],
    expected_count: int,
    expected_dimensions: int,
) -> None:

    if len(embeddings) != expected_count:

        raise ValueError(
            "Embedding count mismatch."
        )

    for index, embedding in enumerate(embeddings):

        if len(embedding) != expected_dimensions:

            raise ValueError(
                f"Invalid embedding dimensions "
                f"at index {index}."
            )

        if not all(
            math.isfinite(value)
            for value in embedding
        ):

            raise ValueError(
                f"Invalid embedding values "
                f"at index {index}."
            )

        if not any(embedding):

            raise ValueError(
                f"Zero embedding at index {index}."
            )


# ==========================================
# 6. SEED EMPLOYEES
# ==========================================

def seed_employees(conn) -> None:

    employees = load_json(
        DATA_DIR / "employees.json"
    )

    for employee in employees:

        conn.execute(
            """
            INSERT INTO employees (
                employee_id,
                display_name,
                role,
                token_hash
            )
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (employee_id)
            DO UPDATE SET
                display_name = EXCLUDED.display_name,
                role = EXCLUDED.role,
                token_hash = EXCLUDED.token_hash
            """,
            (
                employee["employee_id"],
                employee["display_name"],
                employee["role"],
                token_hash(employee["token"]),
            ),
        )

    print(f"Employees seeded: {len(employees)}")


# ==========================================
# 7. SEED LEAVE BALANCES
# ==========================================

def seed_balances(conn) -> None:

    employees = load_json(
        DATA_DIR / "employees.json"
    )

    total_balances = 0

    for employee in employees:

        for leave_type, available_days in (
            employee["balances"].items()
        ):

            conn.execute(
                """
                INSERT INTO leave_balances (
                    employee_id,
                    leave_type,
                    available_days,
                    as_of_date
                )
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (
                    employee_id,
                    leave_type
                )
                DO NOTHING
                """,
                (
                    employee["employee_id"],
                    leave_type,
                    available_days,
                    date.today(),
                ),
            )

            total_balances += 1

    print(f"Balance records processed: {total_balances}")


# ==========================================
# 8. SEED HISTORICAL REQUESTS
# ==========================================

def seed_historical_requests(conn) -> None:

    requests = load_json(
        DATA_DIR / "historical_requests.json"
    )

    for request in requests:

        conn.execute(
            """
            INSERT INTO leave_requests (
                request_id,
                employee_id,
                leave_type,
                start_date,
                end_date,
                business_days,
                status,
                created_at
            )
            VALUES (
                %s, %s, %s, %s,
                %s, %s, %s, %s
            )
            ON CONFLICT (request_id)
            DO NOTHING
            """,
            (
                request["request_id"],
                request["employee_id"],
                request["leave_type"],
                request["start_date"],
                request["end_date"],
                request["business_days"],
                request["status"],
                request["created_at"],
            ),
        )

    print(
        f"Historical requests processed: {len(requests)}"
    )


# ==========================================
# 9. UPSERT POLICY CHUNKS
# ==========================================

def seed_policy_chunks(
    conn,
    chunks: list[dict[str, str]],
    embeddings: list[list[float]],
) -> None:

    for chunk, embedding in zip(chunks, embeddings):

        vector = json.dumps(
            embedding,
            allow_nan=False,
        )

        conn.execute(
            """
            INSERT INTO policy_chunks (
                chunk_id,
                document_id,
                title,
                section,
                version,
                effective_date,
                content,
                embedding
            )
            VALUES (
                %s, %s, %s, %s,
                %s, %s, %s, %s::vector
            )
            ON CONFLICT (chunk_id)
            DO UPDATE SET
                document_id = EXCLUDED.document_id,
                title = EXCLUDED.title,
                section = EXCLUDED.section,
                version = EXCLUDED.version,
                effective_date = EXCLUDED.effective_date,
                content = EXCLUDED.content,
                embedding = EXCLUDED.embedding
            """,
            (
                chunk["chunk_id"],
                chunk["document_id"],
                chunk["title"],
                chunk["section"],
                chunk["version"],
                chunk["effective_date"],
                chunk["content"],
                vector,
            ),
        )

    print(f"Policy chunks indexed: {len(chunks)}")


# ==========================================
# 10. DATABASE VERIFICATION
# ==========================================

def verify_database(conn) -> None:

    counts = conn.execute(
        """
        SELECT 'employees', COUNT(*) FROM employees
        UNION ALL
        SELECT 'leave_balances', COUNT(*) FROM leave_balances
        UNION ALL
        SELECT 'leave_requests', COUNT(*) FROM leave_requests
        UNION ALL
        SELECT 'policy_chunks', COUNT(*) FROM policy_chunks
        UNION ALL
        SELECT 'action_proposals', COUNT(*) FROM action_proposals
        UNION ALL
        SELECT 'hr_tickets', COUNT(*) FROM hr_tickets
        UNION ALL
        SELECT 'idempotency_records', COUNT(*) FROM idempotency_records
        UNION ALL
        SELECT 'traces', COUNT(*) FROM traces
        """
    ).fetchall()

    print("\nDatabase record counts")
    print("-" * 40)

    for table, count in counts:

        print(f"{table}: {count}")

    dimensions = conn.execute(
        """
        SELECT DISTINCT vector_dims(embedding)
        FROM policy_chunks
        """
    ).fetchall()

    print(
        "Stored embedding dimensions:",
        [row[0] for row in dimensions],
    )


# ==========================================
# 11. MAIN SETUP PIPELINE
# ==========================================

def reset_and_seed() -> None:

    settings = Settings()

    if settings.embedding_dimensions != 1536:

        raise ValueError(
            "Embedding dimensions must match "
            "the database schema (1536)."
        )

    print("=" * 50)
    print("HR AGENT DATABASE SETUP")
    print("=" * 50)

    # Step 1: Load and validate policy chunks.

    chunks = load_policy_chunks()

    print(f"\nTotal policy chunks: {len(chunks)}")

    # Step 2: Initialize model provider.

    provider = build_provider(settings)

    print(f"Model mode: {settings.model_mode}")

    # Step 3: Generate embeddings in one batch.

    texts = [
        f"{chunk['title']}\n"
        f"{chunk['section']}\n"
        f"{chunk['content']}"
        for chunk in chunks
    ]

    print("\nGenerating policy embeddings...")

    embeddings = provider.embed(texts)

    # Step 4: Validate embeddings.

    validate_embeddings(
        embeddings=embeddings,
        expected_count=len(chunks),
        expected_dimensions=settings.embedding_dimensions,
    )

    print(f"Embeddings generated: {len(embeddings)}")
    print("Embedding validation: PASSED")

    # Step 5: Connect and seed database.

    schema = (
        ROOT / "src" / "schema.sql"
    ).read_text(encoding="utf-8")

    with psycopg.connect(
        settings.database_url,
        connect_timeout=10,
    ) as conn:

        print("\nDatabase connected.")

        with conn.transaction():

            conn.execute(schema)

            print("Database schema: READY")

            seed_employees(conn)
            seed_balances(conn)
            seed_historical_requests(conn)

            seed_policy_chunks(
                conn,
                chunks,
                embeddings,
            )

        verify_database(conn)

    print("\n" + "=" * 50)
    print("DATABASE SETUP COMPLETED")
    print("=" * 50)


if __name__ == "__main__":
    reset_and_seed()