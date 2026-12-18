from contextlib import asynccontextmanager
from datetime import date

from fastapi import HTTPException

from .api import build_runtime, create_app
from .config import get_settings
from .repository import MemoryRepository


# ==========================================
# 1. EVALUATION CONFIGURATION
# ==========================================

EVALUATION_DATE = date(2026, 9, 23)


# ==========================================
# 2. ISOLATED EVALUATION REPOSITORY
# ==========================================

class EvaluationRepository(MemoryRepository):

    def __init__(self, policy_repository):

        super().__init__(seed_historical=True)

        self.policy_repository = policy_repository

    def lexical_search(self, query, limit):

        return self.policy_repository.lexical_search(
            query,
            limit,
        )

    def vector_search(self, embedding, limit):

        return self.policy_repository.vector_search(
            embedding,
            limit,
        )

    def health(self):

        return self.policy_repository.health()

    def confirm_proposal(
        self,
        employee_id,
        proposal_id,
        idempotency_key,
    ):

        raise HTTPException(
            status_code=403,
            detail="Confirmation disabled in evaluation server.",
        )


# ==========================================
# 3. EVALUATION APPLICATION FACTORY
# ==========================================

def create_evaluation_app():

    settings = get_settings()

    if settings.model_mode != "live":

        raise RuntimeError(
            "Evaluation requires a live LLM."
        )

    policy_repository, cache, agent = build_runtime(
        settings
    )

    try:

        repository = EvaluationRepository(
            policy_repository
        )

        agent.repository = repository

        agent.tools.repository = repository

        agent.tools.today_factory = (
            lambda: EVALUATION_DATE
        )

        app = create_app(
            settings=settings,
            repository=repository,
            cache=cache,
            agent=agent,
        )

        # Preserve the original application lifespan.

        original_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def evaluation_lifespan(application):

            try:

                async with original_lifespan(application):

                    yield

            finally:

                policy_repository.close()

        app.router.lifespan_context = evaluation_lifespan

        print("=" * 60)
        print("ISOLATED EVALUATION SERVER")
        print(f"Reference date: {EVALUATION_DATE}")
        print("Leave proposals: In-memory only")
        print("Leave confirmation: Disabled")
        print("Policy retrieval: Live PostgreSQL")
        print("AI model:", settings.model_mode)
        print("Agent model:", settings.agent_model)
        print("=" * 60)

        return app

    except Exception:

        policy_repository.close()

        raise