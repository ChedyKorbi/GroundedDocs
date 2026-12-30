"""API key authentication: a key says who is calling and what they may read.

- `GROUNDEDDOCS_ACCESS_KEYS` maps keys to groups; `*` is the admin role.
- `GROUNDEDDOCS_API_KEY`, the original single key, keeps working as an admin key.
- With neither set the service runs open, for local development only.

Comparison is constant-time. `/health` stays unauthenticated for liveness checks.
"""

from __future__ import annotations

import hmac

from fastapi import Header

from app.access import EVERYTHING, Principal
from app.api.errors import AppError
from app.config import Settings, get_settings


def resolve_principal(settings: Settings, supplied: str | None) -> Principal | None:
    """Return the caller behind a key, or None when the key is not valid."""
    if not settings.api_key and not settings.access_keys:
        return EVERYTHING
    if not supplied:
        return None
    given = supplied.encode()
    if settings.api_key and hmac.compare_digest(given, settings.api_key.encode()):
        return EVERYTHING
    for key, groups in settings.access_keys.items():
        if hmac.compare_digest(given, key.encode()):
            return Principal(groups=frozenset(g.strip().lower() for g in groups))
    return None


def verify_api_key(x_api_key: str | None = Header(default=None)) -> Principal:
    """FastAPI dependency: the caller, or 401 unless a valid API key is supplied."""
    principal = resolve_principal(get_settings(), x_api_key)
    if principal is None:
        raise AppError(401, "unauthorized", "a valid API key is required")
    return principal
