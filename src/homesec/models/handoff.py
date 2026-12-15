"""Ownership of a single processing attempt for a finalized recording."""

from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from homesec._compat import StrEnum

HandoffAction = Literal["renew", "settle", "release"]


class HandoffStatus(StrEnum):
    """Only UNAVAILABLE rules out submission of an ownership mutation."""

    CLAIMED = "claimed"
    BUSY = "busy"
    SETTLED = "settled"
    DELETED = "deleted"
    CONFLICT = "conflict"
    UNAVAILABLE = "unavailable"
    UNCERTAIN = "uncertain"
    LOST = "lost"
    RELEASED = "released"


@dataclass(slots=True)
class HandoffAttempt:
    """The runner promotes a degraded attempt after confirming its token."""

    clip_id: str
    completion_id: UUID
    token: UUID
    degraded: bool = False
