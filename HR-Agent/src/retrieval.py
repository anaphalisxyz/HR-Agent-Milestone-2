from __future__ import annotations

from .diagnostics import (
    observe_retrieval,
    timed_retrieval_call,
    note_accepted,
)

import hashlib
import logging
import math
import re

from collections import defaultdict

from .cache import ResilientCache
from .config import Settings
from .contracts import PolicyChunk
from .providers import ModelProvider
from .repository import Repository


logger = logging.getLogger(__name__)


class RetrievalService:

    # ==========================================
    # RETRIEVAL CONFIGURATION
    # ==========================================

    MIN_SEMANTIC_SCORE = 0.40
    RELATIVE_SCORE_MARGIN = 0.12

    MIN_KEYWORD_COVERAGE = 0.60
    MIN_MATCHED_TERMS = 2

    RETRIEVAL_REVISION = "v3"

    STOPWORDS = {
        "apa", "apakah", "berapa", "bagaimana",
        "kapan", "siapa", "mengapa", "kenapa",
        "yang", "dan", "atau", "di", "ke",
        "dari", "untuk", "dengan", "pada",
        "oleh", "saya", "aku", "kami", "kita",
        "ini", "itu", "bisa", "boleh", "cara",
        "tentang", "mengenai", "per", "adalah",
        "tersebut",
    }

    def __init__(
        self,
        repository: Repository,
        provider: ModelProvider,
        cache: ResilientCache,
        cache_ttl_seconds: int,
    ) -> None:

        self.repository = repository
        self.provider = provider
        self.cache = cache
        self.cache_ttl_seconds = cache_ttl_seconds

        self.policy_index_version = (
            Settings().policy_index_version
        )

        self.rrf_k = 60
        self.keyword_weight = 0.01
        self.semantic_weight = 0.10

    # ==========================================
    # 1. QUERY NORMALIZATION
    # ==========================================

    @staticmethod
    def normalize_query(query: str) -> str:

        return " ".join(query.lower().split())

    # ==========================================
    # 2. CONTENT TERM EXTRACTION
    # ==========================================

    @classmethod
    def extract_terms(cls, text: str) -> set[str]:

        terms = set(
            re.findall(r"\w+", text.lower())
        )

        return terms - cls.STOPWORDS

    # ==========================================
    # 3. VERSION-AWARE CACHE KEY
    # ==========================================

    def build_cache_key(
        self,
        query: str,
        top_k: int,
    ) -> str:

        normalized = self.normalize_query(query)

        query_hash = hashlib.sha256(
            normalized.encode("utf-8")
        ).hexdigest()

        return (
            f"retrieval:"
            f"{self.policy_index_version}:"
            f"{self.RETRIEVAL_REVISION}:"
            f"{top_k}:"
            f"{query_hash}"
        )

    # ==========================================
    # 4. READ CACHE
    # ==========================================

    def read_cache(
        self,
        cache_key: str,
    ) -> list[PolicyChunk] | None:

        if self.cache_ttl_seconds <= 0:
            return None

        try:

            cached = self.cache.get(cache_key)

            if cached is None:
                return None

            if not isinstance(cached, list):
                return None

            return [
                PolicyChunk.model_validate(item)
                for item in cached
            ]

        except Exception:

            logger.warning(
                "Retrieval cache unavailable or invalid."
            )

            return None

    # ==========================================
    # 5. WRITE CACHE
    # ==========================================

    def write_cache(
        self,
        cache_key: str,
        chunks: list[PolicyChunk],
    ) -> None:

        if self.cache_ttl_seconds <= 0:
            return

        try:

            payload = [
                chunk.model_dump(mode="json")
                for chunk in chunks
            ]

            self.cache.set(
                cache_key,
                payload,
                self.cache_ttl_seconds,
            )

        except Exception:

            logger.warning(
                "Retrieval cache write failed."
            )

    # ==========================================
    # 6. KEYWORD EVIDENCE
    # ==========================================

    @classmethod
    def keyword_evidence(
        cls,
        query: str,
        chunk: PolicyChunk,
    ) -> tuple[int, float]:

        query_terms = cls.extract_terms(query)

        if not query_terms:
            return 0, 0.0

        document_text = (
            f"{chunk.title} "
            f"{chunk.section} "
            f"{chunk.content}"
        )

        document_terms = cls.extract_terms(
            document_text
        )

        matched_terms = (
            query_terms & document_terms
        )

        matched_count = len(matched_terms)

        coverage = (
            matched_count / len(query_terms)
        )

        return matched_count, coverage

    @classmethod
    def keyword_score(
        cls,
        query: str,
        chunk: PolicyChunk,
    ) -> float:

        _, coverage = cls.keyword_evidence(
            query,
            chunk,
        )

        return coverage

    # ==========================================
    # 7. LEXICAL RELEVANCE FILTER
    # ==========================================

    def filter_lexical_candidates(
        self,
        query: str,
        lexical_results: list[PolicyChunk],
    ) -> list[PolicyChunk]:

        relevant = []

        for chunk in lexical_results:

            matched_count, coverage = (
                self.keyword_evidence(
                    query,
                    chunk,
                )
            )

            if (
                matched_count >= self.MIN_MATCHED_TERMS
                and coverage >= self.MIN_KEYWORD_COVERAGE
            ):

                relevant.append(chunk)

        return relevant

    # ==========================================
    # 8. SEMANTIC RELEVANCE FILTER
    # ==========================================

    def filter_relevant_candidates(
        self,
        vector_results: list[PolicyChunk],
    ) -> list[PolicyChunk]:

        valid_candidates = [
            chunk
            for chunk in vector_results
            if math.isfinite(chunk.score)
        ]

        if not valid_candidates:
            return []

        best_score = max(
            chunk.score
            for chunk in valid_candidates
        )

        if best_score < self.MIN_SEMANTIC_SCORE:
            return []

        effective_threshold = max(
            self.MIN_SEMANTIC_SCORE,
            best_score - self.RELATIVE_SCORE_MARGIN,
        )

        return [
            chunk
            for chunk in valid_candidates
            if chunk.score >= effective_threshold
        ]

    # ==========================================
    # 9. RECIPROCAL RANK FUSION
    # ==========================================

    def reciprocal_rank_fusion(
        self,
        rankings: list[list[PolicyChunk]],
    ) -> list[PolicyChunk]:

        scores = defaultdict(float)
        chunk_map = {}

        for ranking in rankings:

            seen = set()

            for rank, chunk in enumerate(
                ranking,
                start=1,
            ):

                if chunk.chunk_id in seen:
                    continue

                seen.add(chunk.chunk_id)

                scores[chunk.chunk_id] += (
                    1 / (self.rrf_k + rank)
                )

                chunk_map[chunk.chunk_id] = chunk

        fused = []

        for chunk_id, score in scores.items():

            chunk = chunk_map[chunk_id]

            fused.append(
                chunk.model_copy(
                    update={"score": score}
                )
            )

        return sorted(
            fused,
            key=lambda chunk: (
                -chunk.score,
                chunk.chunk_id,
            ),
        )

    # ==========================================
    # 10. HYBRID RERANKING
    # ==========================================

    def rerank(
        self,
        query: str,
        chunks: list[PolicyChunk],
        semantic_scores: dict[str, float] | None = None,
    ) -> list[PolicyChunk]:

        semantic_scores = semantic_scores or {}

        reranked = []

        for chunk in chunks:

            keyword = self.keyword_score(
                query,
                chunk,
            )

            semantic = semantic_scores.get(
                chunk.chunk_id,
                0.0,
            )

            final_score = (
                chunk.score
                + self.keyword_weight * keyword
                + self.semantic_weight * semantic
            )

            reranked.append(
                chunk.model_copy(
                    update={"score": final_score}
                )
            )

        return sorted(
            reranked,
            key=lambda chunk: (
                -chunk.score,
                chunk.chunk_id,
            ),
        )

    # ==========================================
    # 11. HYBRID RETRIEVAL PIPELINE
    # ==========================================

    @observe_retrieval
    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[PolicyChunk]:

        query = self.normalize_query(query)

        if not query:
            return []

        if not 1 <= top_k <= 5:

            raise ValueError(
                "top_k must be between 1 and 5."
            )

        # Step 1: Check cache.

        cache_key = self.build_cache_key(
            query,
            top_k,
        )

        cached = timed_retrieval_call("cache_read_ms", self.read_cache, cache_key)

        if cached is not None:
            return cached

        # Step 2: Determine candidate limit.

        candidate_limit = max(
            top_k * 3,
            10,
        )

        # Step 3: Generate query embedding.

        embeddings = timed_retrieval_call("embedding_ms", self.provider.embed, 
            [query]
        )

        if len(embeddings) != 1:

            raise ValueError(
                "Invalid query embedding response."
            )

        query_embedding = embeddings[0]

        # Step 4: Full-text search.

        lexical_results = (
            timed_retrieval_call("lexical_ms", self.repository.lexical_search, 
                query,
                candidate_limit,
            )
        )

        # Step 5: Semantic search.

        vector_results = (
            timed_retrieval_call("vector_ms", self.repository.vector_search, 
                query_embedding,
                candidate_limit,
            )
        )

        # Step 6: Evaluate semantic evidence.

        relevant_vectors = (
            self.filter_relevant_candidates(
                vector_results
            )
        )

        # Step 7: Evaluate lexical evidence.

        strong_lexical = (
            self.filter_lexical_candidates(
                query,
                lexical_results,
            )
        )

        # Step 8: Combine accepted candidate IDs.

        relevant_ids = {
            chunk.chunk_id
            for chunk in relevant_vectors
        }

        relevant_ids.update(
            chunk.chunk_id
            for chunk in strong_lexical
        )

        # Step 9: Abstain from retrieval
        # when no relevant evidence exists.

        note_accepted(relevant_ids)

        if not relevant_ids:

            timed_retrieval_call("cache_write_ms", self.write_cache, 
                cache_key,
                [],
            )

            return []

        # Step 10: Preserve cosine scores.

        semantic_scores = {
            chunk.chunk_id: chunk.score
            for chunk in vector_results
            if (
                chunk.chunk_id in relevant_ids
                and math.isfinite(chunk.score)
            )
        }

        # Step 11: Keep accepted candidates
        # in their original search rankings.

        filtered_lexical = [
            chunk
            for chunk in lexical_results
            if chunk.chunk_id in relevant_ids
        ]

        filtered_vectors = [
            chunk
            for chunk in vector_results
            if (
                chunk.chunk_id in relevant_ids
                and math.isfinite(chunk.score)
            )
        ]

        # Step 12: Reciprocal Rank Fusion.

        fused = timed_retrieval_call("fusion_ms", self.reciprocal_rank_fusion, 
            [
                filtered_lexical,
                filtered_vectors,
            ]
        )

        # Step 13: Hybrid reranking.

        reranked = timed_retrieval_call("reranking_ms", self.rerank, 
            query,
            fused,
            semantic_scores,
        )

        # Step 14: Select top-k.

        results = reranked[:top_k]

        # Step 15: Save to cache.

        timed_retrieval_call("cache_write_ms", self.write_cache, 
            cache_key,
            results,
        )

        return results
