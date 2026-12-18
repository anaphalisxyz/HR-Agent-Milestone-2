from __future__ import annotations

from .domain import LEAVE_VALIDATION_MESSAGES

import hashlib
import math
import re

from contextvars import ContextVar
from functools import wraps
from time import perf_counter


_request = ContextVar("hr_request_diagnostics", default=None)
_retrieval = ContextVar("hr_retrieval_diagnostics", default=None)


def elapsed(start):
    return round((perf_counter() - start) * 1000, 2)


def chunk_ref(chunk_id):
    return hashlib.sha256(
        chunk_id.encode("utf-8")
    ).hexdigest()[:16]


def ranked_chunks(chunks):
    return [
        {
            "rank": rank,
            "document_id": chunk.document_id,
            "chunk_ref": chunk_ref(chunk.chunk_id),
            "score": chunk.score,
        }
        for rank, chunk in enumerate(chunks, 1)
    ]


def observe_request(fn):

    @wraps(fn)
    def wrapper(*args, **kwargs):

        token = _request.set({
            "model_calls": 0,
            "model_latency_ms": 0,
            "verification_status": "not_run",
            "verification_ms": None,
            "verification_attempts": 0,
            "repair_attempts": 0,
            "blocked_reason_codes": [],
            "retrievals": [],
        })

        try:
            return fn(*args, **kwargs)

        finally:
            _request.reset(token)

    return wrapper


def timed_model_call(provider, *args, **kwargs):

    current = _request.get()
    start = perf_counter()

    try:
        return provider.respond(*args, **kwargs)

    finally:
        if current is not None:
            current["model_calls"] += 1
            current["model_latency_ms"] += elapsed(start)


def observe_verification(fn):

    @wraps(fn)
    def wrapper(self, *args, **kwargs):

        current = _request.get()
        start = perf_counter()

        status = "error"

        try:

            result = fn(self, *args, **kwargs)

            decision = (
                result[0]
                if isinstance(result, tuple) and len(result) == 3
                else result
            )

            if self.settings.model_mode == "fake":
                status = "skipped_fake"

            elif decision is True:
                status = "passed"

            elif decision is False:
                status = "failed"

            else:
                status = "completed"

            return result

        finally:
            if current is not None:
                current["verification_status"] = status
                current["verification_ms"] = (
                    (current["verification_ms"] or 0)
                    + elapsed(start)
                )
                current["verification_attempts"] += 1

    return wrapper


def observe_retrieval(fn):

    @wraps(fn)
    def wrapper(self, *args, **kwargs):

        disabled = (
            self.cache_ttl_seconds <= 0
            or getattr(self.cache, "client", True) is None
        )

        record = {
            "status": "error",
            "cache_status": "disabled" if disabled else "not_checked",
            "cache_write_status": "skipped",
            "lexical_candidates": [],
            "semantic_candidates": [],
            "selected": [],
            "accepted_chunk_refs": [],
        }

        token = _retrieval.set(record)
        start = perf_counter()

        try:

            results = fn(self, *args, **kwargs)

            record["selected"] = ranked_chunks(results)
            record["status"] = "ok"

            return results

        finally:

            record["total_ms"] = elapsed(start)

            request = _request.get()

            if request is not None:
                request["retrievals"].append(record)

            _retrieval.reset(token)

    return wrapper


def note_retrieval(key, value):

    current = _retrieval.get()

    if current is not None:
        current[key] = value



def note_evidence_repair():

    current = _request.get()

    if current is not None:

        current["repair_attempts"] += 1


def note_blocked_reason(code):

    current = _request.get()

    if (
        current is not None
        and code in LEAVE_VALIDATION_MESSAGES
    ):

        current["blocked_reason_codes"].append(code)


def note_accepted(ids):

    note_retrieval(
        "accepted_chunk_refs",
        sorted(chunk_ref(item) for item in ids),
    )


def timed_retrieval_call(stage, fn, *args, **kwargs):

    current = _retrieval.get()

    start = perf_counter()

    try:

        result = fn(*args, **kwargs)

        if current is not None:

            if stage == "lexical_ms":
                current["lexical_candidates"] = ranked_chunks(result)

            elif stage == "vector_ms":
                current["semantic_candidates"] = ranked_chunks(result)

            elif stage == "cache_read_ms":

                if result is not None:
                    current["cache_status"] = "hit"

                elif current["cache_status"] == "hit":
                    current["cache_status"] = "invalid"

        return result

    finally:

        if current is not None:
            current[stage] = elapsed(start)


# Only allow structured identifiers and numeric telemetry.
# Never store queries, prompts, document contents, or embeddings.

def safe_number(value):

    if type(value) not in (int, float):
        return None

    try:
        return value if math.isfinite(value) else None

    except (OverflowError, ValueError):
        return None


def safe_choice(value, choices):

    if isinstance(value, str) and value in choices:
        return value

    return None


def safe_ref(value):

    return (
        isinstance(value, str)
        and re.fullmatch(r"[a-f0-9]{16}", value)
    )


def clean_ranked(items):

    if not isinstance(items, list):
        return []

    cleaned = []

    for item in items[:30]:

        if not isinstance(item, dict):
            continue

        doc = item.get("document_id")
        ref = item.get("chunk_ref")

        if not isinstance(doc, str):
            continue

        if not re.fullmatch(r"HR-[A-Z0-9-]{1,60}", doc):
            continue

        if not safe_ref(ref):
            continue

        cleaned.append({
            "document_id": doc,
            "chunk_ref": ref,
            "rank": safe_number(item.get("rank")),
            "score": safe_number(item.get("score")),
        })

    return cleaned


def sanitize_diagnostics(raw):

    if not isinstance(raw, dict):
        return {}

    safe = {
        "model_calls": safe_number(raw.get("model_calls")),
        "model_latency_ms": safe_number(raw.get("model_latency_ms")),
        "verification_ms": safe_number(raw.get("verification_ms")),
        "verification_attempts": safe_number(raw.get("verification_attempts")),
        "repair_attempts": safe_number(raw.get("repair_attempts")),
        "verification_status": safe_choice(
            raw.get("verification_status"),
            {
                "not_run", "skipped_fake", "passed",
                "failed", "completed", "error",
            },
        ),
        "retrievals": [],
    }


    raw_codes = raw.get("blocked_reason_codes", [])

    safe["blocked_reason_codes"] = (
        list(dict.fromkeys(
            code for code in raw_codes[:10]
            if isinstance(code, str)
            and code in LEAVE_VALIDATION_MESSAGES
        ))
        if isinstance(raw_codes, list)
        else []
    )

    records = raw.get("retrievals", [])

    if not isinstance(records, list):
        return safe

    for record in records[:10]:

        if not isinstance(record, dict):
            continue

        item = {
            "status": safe_choice(
                record.get("status"),
                {"ok", "error"},
            ),
            "cache_status": safe_choice(
                record.get("cache_status"),
                {
                    "disabled", "not_checked", "hit",
                    "miss", "unavailable", "invalid",
                },
            ),
            "cache_write_status": safe_choice(
                record.get("cache_write_status"),
                {
                    "skipped", "stored", "unavailable",
                    "invalid", "not_stored",
                },
            ),
        }

        for key in (
            "total_ms",
            "embedding_ms",
            "lexical_ms",
            "vector_ms",
            "fusion_ms",
            "reranking_ms",
            "cache_read_ms",
            "cache_write_ms",
        ):
            item[key] = safe_number(record.get(key))

        for key in (
            "lexical_candidates",
            "semantic_candidates",
            "selected",
        ):
            item[key] = clean_ranked(record.get(key))

        refs = record.get("accepted_chunk_refs", [])

        item["accepted_chunk_refs"] = (
            [ref for ref in refs[:30] if safe_ref(ref)]
            if isinstance(refs, list) else []
        )

        safe["retrievals"].append(item)

    return safe


def diagnostics_snapshot():
    return sanitize_diagnostics(_request.get())
