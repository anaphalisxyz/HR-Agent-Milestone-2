import json

from src.config import get_settings
from src.api import build_runtime
from src.contracts import AuthContext


def show(title, data):

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    print(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )


def main():

    settings = get_settings().model_copy(
        update={
            "retrieval_cache_ttl_seconds": 0
        }
    )

    if settings.model_mode != "live":
        raise RuntimeError(
            "Live model mode is required."
        )

    repository, cache, agent = build_runtime(
        settings
    )

    try:

        print("MODEL MODE:", settings.model_mode)
        print("AGENT MODEL:", settings.agent_model)
        print("EMBEDDING MODEL:", settings.embedding_model)

        alya = AuthContext(
            employee_id="EMP-001",
            display_name="Alya",
        )

        bima = AuthContext(
            employee_id="EMP-002",
            display_name="Bima",
        )

        query = "Berapa jatah cuti tahunan pegawai tetap?"

        # 1. Real embedding model

        embedding = agent.provider.embed([query])[0]

        show(
            "1. EMBEDDING",
            {
                "query": query,
                "dimensions": len(embedding),
                "sample_vector": embedding[:5],
            },
        )

        # 2. PostgreSQL lexical search

        lexical = repository.lexical_search(
            query, 3
        )

        show(
            "2. LEXICAL SEARCH",
            [
                {
                    "document_id": chunk.document_id,
                    "section": chunk.section,
                    "score": chunk.score,
                }
                for chunk in lexical
            ],
        )

        # 3. pgvector similarity search

        semantic = repository.vector_search(
            embedding, 3
        )

        show(
            "3. VECTOR SIMILARITY SEARCH",
            [
                {
                    "document_id": chunk.document_id,
                    "section": chunk.section,
                    "score": chunk.score,
                }
                for chunk in semantic
            ],
        )

        # 4. Hybrid retrieval through agent tool

        policies, _ = agent.tools.execute(
            name="search_hr_policy",
            arguments={
                "query": query,
                "top_k": 3,
            },
            auth=alya,
        )

        show(
            "4. SEARCH HR POLICY TOOL",
            policies,
        )

        # 5. Relational database through balance tool

        for employee in (alya, bima):

            balance, _ = agent.tools.execute(
                name="get_my_leave_balance",
                arguments={},
                auth=employee,
            )

            show(
                f"5. LEAVE BALANCE - {employee.display_name}",
                balance,
            )

        print("\n[OK] Direct tool demonstration completed")
        print("[OK] Live embedding and Neon PostgreSQL")
        print("[OK] No leave requests created")
        print("[OK] No balances changed")

    finally:

        repository.close()


if __name__ == "__main__":

    main()

