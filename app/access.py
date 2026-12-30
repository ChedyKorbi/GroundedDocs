"""Document access rights, enforced where passages are fetched.

A chat-level check is not enough: once a passage reaches the model, its content
can reach the answer. Every retrieval path (dense, sparse, document list)
therefore takes a `Principal` and only ever sees what that caller may read.

- A document with no `access` label is readable by every caller.
- A labelled document needs one of its groups, or the admin role.
- Quarantined documents are never retrieved, for anyone, until released.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict

ADMIN = "*"


class Principal(BaseModel):
    """Who is asking: a set of groups. `*` is the admin role."""

    model_config = ConfigDict(frozen=True)

    groups: frozenset[str] = frozenset()

    @property
    def is_admin(self) -> bool:
        return ADMIN in self.groups

    def can_read(self, payload: Mapping[str, Any]) -> bool:
        """Label check only; used for listings, where admins see quarantined items."""
        access = payload.get("access") or []
        return not access or self.is_admin or not self.groups.isdisjoint(access)

    def can_retrieve(self, payload: Mapping[str, Any]) -> bool:
        """Label check plus quarantine; used for everything that feeds the model."""
        return not payload.get("quarantined", False) and self.can_read(payload)


EVERYTHING = Principal(groups=frozenset({ADMIN}))


def parse_access(value: str) -> list[str]:
    """Parse `hr, legal` into group names. An empty label fails closed: admins only."""
    groups = sorted({part.strip().lower() for part in value.split(",") if part.strip()})
    return groups or [ADMIN]
