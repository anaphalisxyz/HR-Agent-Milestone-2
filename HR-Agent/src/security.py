"""Security helpers. Complete every TODO before persisting telemetry."""
from __future__ import annotations

import hashlib
import re


def token_hash(token: str) -> str:
    """Return a deterministic SHA-256 hex digest."""
    return hashlib.sha256(
        token.encode("utf-8")
    ).hexdigest()


def stable_safety_id(employee_id: str) -> str:
    """Return a stable pseudonymous identifier for the model provider."""
    value = f"hr-agent:{employee_id}"

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def redact(value: str) -> str:
    """Redact sensitive information before telemetry persistence."""

    email_pattern = r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}"

    phone_pattern = r"(?<!\w)(?:\+62|62|0)8\d{8,11}(?!\w)"

    token_pattern = r"\b(?:token-|sk-)[a-zA-Z0-9_-]+\b"

    medical_pattern = r"(?i)\b(?:diagnosis|diagnosa)\s*:\s*[^.\n;]+"

    value = re.sub(email_pattern, "[EMAIL]", value)
    value = re.sub(phone_pattern, "[PHONE]", value)
    value = re.sub(token_pattern, "[TOKEN]", value)
    value = re.sub(medical_pattern, "[MEDICAL_INFO]", value)

    return value