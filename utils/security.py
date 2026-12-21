import re
from collections.abc import Iterable

_PLACEHOLDER_KEY_RE = re.compile(r"^your_.+_here$", re.IGNORECASE)


def _redact_secrets(text: str, secrets: Iterable[str | None]) -> str:
    """Replace configured secret values in text with '[REDACTED]'."""
    result = str(text)
    candidates = sorted(
        {s.strip() for s in secrets if isinstance(s, str) and s.strip()},
        key=len,
        reverse=True,
    )
    for secret in candidates:
        result = result.replace(secret, "[REDACTED]")
    return result


def is_configured_key(val: str | None) -> bool:
    """Return True when val is a non-empty, non-placeholder API key string."""
    if not isinstance(val, str):
        return False
    cleaned = val.strip()
    if not cleaned:
        return False
    return not _PLACEHOLDER_KEY_RE.match(cleaned)
