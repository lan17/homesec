"""Camera-local accounting for independently opened and URL-shared RTSP inputs."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import Literal

logger = logging.getLogger(__name__)

_Role = Literal["motion", "recording", "preview", "inspection"]


@dataclass(frozen=True)
class _Claim:
    role: _Role
    input_key: object
    fallback: bool


class CameraSessionAdmission:
    def __init__(self) -> None:
        self._lock = Lock()
        self._limit: int | None = None
        self._validated_sessions = 0
        self._owners: dict[object, _Claim] = {}
        self._retiring: dict[object, Callable[[], bool]] = {}
        self._pending: dict[object, _Claim] = {}
        self._motion_input: object = object()
        self._recording_input: object = object()
        self._stop_preview: Callable[[], None] | None = None

    def configure(
        self,
        *,
        limit: int | None,
        validated_sessions: int,
        motion_shared_url: str | None,
        recording_shared_url: str | None,
        stop_preview: Callable[[], None],
    ) -> None:
        with self._lock:
            self._limit = limit
            self._validated_sessions = validated_sessions
            self._motion_input = motion_shared_url or object()
            self._recording_input = recording_shared_url or object()
            self._stop_preview = stop_preview

    def acquire(
        self,
        owner: object,
        *,
        role: _Role,
        shared_url: str | None = None,
        fallback: bool = False,
    ) -> bool:
        """Reserve before opening. Only a confirmed detach or owner death releases it."""
        self._reap_retiring()
        claim = _Claim(role, shared_url or owner, fallback)
        with self._lock:
            if owner in self._owners:
                return self._owners[owner] == claim
            if owner in self._pending or owner in self._retiring:
                return False
            if self._fits(claim):
                self._owners[owner] = claim
                return True
            stop_preview = self._stop_preview
            if (
                role not in ("motion", "recording")
                or stop_preview is None
                or not self._fits(claim, without_preview=True)
            ):
                return False
            # Keep the pending capture visible to arriving viewers while stopping
            # the old publisher. Its own release needs the admission lock.
            self._pending[owner] = claim
        stopped = False
        admitted = False
        try:
            stop_preview()
            stopped = True
        except Exception:
            # Operational teardown failures leave the consumer owned for retry.
            pass
        finally:
            with self._lock:
                del self._pending[owner]
                if stopped and self._fits(claim):
                    self._owners[owner] = claim
                    admitted = True
                preview_still_owned = any(
                    entry.role == "preview" for entry in self._owners.values()
                )
        if not admitted and (not stopped or preview_still_owned):
            logger.warning(
                "Capture is waiting for preview teardown",
                extra={"capture_role": role, "reason": "preview_teardown_unconfirmed"},
            )
        return admitted

    def can_replace_motion(self, owner: object) -> bool:
        """Check a standalone retry before discarding a warming shared input."""
        self._reap_retiring()
        with self._lock:
            return self._fits(_Claim("motion", owner, True), replacing=owner)

    def _fits(
        self, claim: _Claim, *, without_preview: bool = False, replacing: object | None = None
    ) -> bool:
        existing = [
            entry
            for owner, entry in (*self._owners.items(), *self._pending.items())
            if owner is not replacing and not (without_preview and entry.role == "preview")
        ]
        active_keys = {entry.input_key for entry in existing}
        roles = {entry.role for entry in existing}
        # A closing physical input can no longer serve consumers at the same URL.
        keys = active_keys | self._retiring.keys() | {claim.input_key}
        if claim.role in ("preview", "inspection") and "motion" not in roles:
            keys.add(self._motion_input)
        if claim.role == "motion" and "recording" not in roles:
            # An independent motion retry must leave room for the next trigger.
            keys.add(self._recording_input)
        if self._limit is not None and len(keys) > self._limit:
            return False

        if claim.input_key in active_keys or len(keys) <= self._validated_sessions:
            return True
        if self._retiring:
            return False
        if claim.role in ("motion", "recording") and claim.fallback:
            # An independent retry after a capacity refusal needs a verified slot.
            # The exhausted helper can still own a closing reader at the same URL.
            return False
        if claim.role == "recording":
            # A standalone viewer may already be using the last available slot
            # when the trigger arrives. A viewer on a capture input costs none.
            capture_keys = {
                entry.input_key for entry in existing if entry.role in ("recording", "motion")
            }
            return active_keys <= capture_keys
        if claim.role in ("preview", "inspection") and self._pending:
            return False
        if "recording" in roles and (claim.fallback or claim.role == "inspection"):
            return False
        return True

    def retain_until_detached(self, owner: object, detached: Callable[[], bool]) -> None:
        """Transfer a published clip's claim to its still-closing physical input."""
        with self._lock:
            if self._owners.pop(owner, None) is not None:
                self._retiring[owner] = detached

    def _reap_retiring(self) -> None:
        with self._lock:
            retiring = tuple(self._retiring.items())
        # Each status query has a bounded deadline. Other consumers can release
        # their own inputs while a slow helper answers.
        for owner, detached in retiring:
            if detached():
                with self._lock:
                    self._retiring.pop(owner, None)

    def release(self, owner: object) -> None:
        with self._lock:
            self._owners.pop(owner, None)
