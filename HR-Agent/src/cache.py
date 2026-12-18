"""Resilient Redis cache with graceful degradation."""

from __future__ import annotations

from .diagnostics import note_retrieval

import json
import logging

from typing import Any

from redis import Redis
from redis.exceptions import RedisError


logger = logging.getLogger(__name__)


class ResilientCache:
    """JSON cache that tolerates Redis infrastructure failures."""

    def __init__(self, redis_url: str) -> None:

        self.client = Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=1.0,
            socket_timeout=1.0,
            retry_on_timeout=False,
        )

    # ==========================================
    # HEALTH CHECK
    # ==========================================

    def health(self) -> bool:

        if self.client is None:
            return False

        try:

            return bool(self.client.ping())

        except (RedisError, OSError):

            logger.warning(
                "Redis health check failed."
            )

            return False

    # ==========================================
    # GET CACHE
    # ==========================================

    def get(self, key: str) -> Any | None:

        if self.client is None:
            note_retrieval("cache_status", "disabled")
            return None

        try:

            cached_value = self.client.get(key)

            if cached_value is None:
                note_retrieval("cache_status", "miss")
                return None

            result = json.loads(cached_value)

            note_retrieval("cache_status", "hit")

            return result

        except (RedisError, OSError):

            note_retrieval("cache_status", "unavailable")

            logger.warning(
                "Redis read failed. Continuing without cache."
            )

            return None

        except (ValueError, TypeError):

            note_retrieval("cache_status", "invalid")
            return None

    # ==========================================
    # SET CACHE
    # ==========================================

    def set(self, key: str, value: Any, ttl_seconds: int) -> None:

        if self.client is None or ttl_seconds <= 0:

            note_retrieval("cache_write_status", "skipped")
            return

        try:

            serialized_value = json.dumps(
                value,
                ensure_ascii=False,
                allow_nan=False,
            )

        except (TypeError, ValueError):

            note_retrieval("cache_write_status", "invalid")
            return

        try:

            saved = self.client.set(
                name=key,
                value=serialized_value,
                ex=ttl_seconds,
            )

            note_retrieval(
                "cache_write_status",
                "stored" if saved else "not_stored",
            )

        except (RedisError, OSError):

            note_retrieval("cache_write_status", "unavailable")

            logger.warning(
                "Redis write failed. Continuing without cache."
            )


# ==========================================
# NULL CACHE FOR TESTING
# ==========================================

class NullCache(ResilientCache):
    """Disabled cache for network-free testing."""

    def __init__(self) -> None:

        self.client = None