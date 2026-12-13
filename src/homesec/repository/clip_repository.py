"""ClipRepository for coordinating state + event persistence."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Literal, TypeVar
from uuid import UUID

from homesec.interfaces import HandoffStore
from homesec.models.clip import Clip, ClipListCursor, ClipListPage, ClipStateData
from homesec.models.config import RetryConfig
from homesec.models.enums import ClipStatus, RiskLevelField, VLMSkipReason
from homesec.models.events import (
    AlertDecisionMadeEvent,
    ClipDeletedEvent,
    ClipLifecycleEvent,
    ClipRecheckedEvent,
    ClipRecordedEvent,
    FilterCompletedEvent,
    FilterFailedEvent,
    FilterStartedEvent,
    NotificationFailedEvent,
    NotificationSentEvent,
    UploadCompletedEvent,
    UploadFailedEvent,
    UploadStartedEvent,
    VLMCompletedEvent,
    VLMFailedEvent,
    VLMSkippedEvent,
    VLMStartedEvent,
)
from homesec.models.handoff import HandoffAction, HandoffAttempt, HandoffStatus
from homesec.state.postgres import is_retryable_pg_error

if TYPE_CHECKING:
    from homesec.interfaces import EventStore, StateStore
    from homesec.models.alert import AlertDecision
    from homesec.models.filter import FilterResult
    from homesec.models.vlm import AnalysisResult

logger = logging.getLogger(__name__)
_HANDOFF_TIMEOUT_S = 3.0

TResult = TypeVar("TResult")
TransitionName = Literal[
    "upload_completed",
    "filter_failed",
    "vlm_completed",
    "notification_sent",
    "clip_deleted",
    "mark_done",
]


@dataclass(frozen=True)
class _StatusTransition:
    target: ClipStatus
    blocked_from: frozenset[ClipStatus] = frozenset()


_STATUS_TRANSITIONS: dict[TransitionName, _StatusTransition] = {
    "upload_completed": _StatusTransition(
        target=ClipStatus.UPLOADED,
        blocked_from=frozenset(
            (
                ClipStatus.ANALYZED,
                ClipStatus.DONE,
                ClipStatus.ERROR,
                ClipStatus.DELETED,
            )
        ),
    ),
    "filter_failed": _StatusTransition(
        target=ClipStatus.ERROR,
        blocked_from=frozenset((ClipStatus.DELETED,)),
    ),
    "vlm_completed": _StatusTransition(
        target=ClipStatus.ANALYZED,
        blocked_from=frozenset((ClipStatus.DELETED,)),
    ),
    "notification_sent": _StatusTransition(
        target=ClipStatus.DONE,
        blocked_from=frozenset((ClipStatus.DELETED,)),
    ),
    "clip_deleted": _StatusTransition(target=ClipStatus.DELETED),
    "mark_done": _StatusTransition(
        target=ClipStatus.DONE,
        blocked_from=frozenset((ClipStatus.DONE, ClipStatus.DELETED)),
    ),
}


class ClipRepository:
    """Coordinates state + event writes with best-effort retries.

    State is the authoritative product-facing record when Postgres is available.
    Events are best-effort history/telemetry and may be missing if append retries
    are exhausted after state has already advanced.
    """

    def __init__(
        self,
        state_store: StateStore,
        event_store: EventStore,
        retry: RetryConfig | None = None,
        should_retry: Callable[[Exception], bool] | None = None,
    ) -> None:
        self._state = state_store
        self._events = event_store
        self._handoffs = state_store if isinstance(state_store, HandoffStore) else None
        self._attempt: ContextVar[HandoffAttempt | None] = ContextVar(
            "handoff_attempt", default=None
        )
        self._retry = retry or RetryConfig()
        self._should_retry = should_retry or is_retryable_pg_error
        self._max_attempts = max(1, int(self._retry.max_attempts))
        self._backoff_s = max(0.0, float(self._retry.backoff_s))

    @contextmanager
    def handoff_attempt(
        self, clip: Clip, token: UUID, *, degraded: bool = False
    ) -> Iterator[HandoffAttempt]:
        """Propagate the same fence to every child stage of this attempt.

        A live run during an outage uses a fresh token. Its writes cannot land
        until that same token acquires the durable claim.
        """
        if clip.completion_id is None:
            raise ValueError("Native handoff requires a completion identity")
        attempt = HandoffAttempt(clip.clip_id, clip.completion_id, token, degraded)
        previous = self._attempt.set(attempt)
        try:
            yield attempt
        finally:
            self._attempt.reset(previous)

    async def claim_handoff(self, clip: Clip, token: UUID, *, lease_s: float = 60) -> HandoffStatus:
        if self._handoffs is None:
            return HandoffStatus.UNAVAILABLE
        return await self._handoffs.claim_handoff(clip, token, lease_s)

    async def renew_handoff(
        self, completion_id: UUID, token: UUID, *, lease_s: float = 60
    ) -> HandoffStatus:
        return await self._change_handoff(completion_id, token, "renew", lease_s)

    async def settle_handoff(self, completion_id: UUID, token: UUID) -> HandoffStatus:
        return await self._change_handoff(completion_id, token, "settle", 0)

    async def release_handoff(
        self, completion_id: UUID, token: UUID, *, retry_s: float = 10
    ) -> HandoffStatus:
        return await self._change_handoff(completion_id, token, "release", retry_s)

    async def _change_handoff(
        self, completion_id: UUID, token: UUID, action: HandoffAction, delay_s: float
    ) -> HandoffStatus:
        if self._handoffs is None:
            return HandoffStatus.UNAVAILABLE
        try:
            return await asyncio.wait_for(
                self._handoffs.change_handoff(completion_id, token, action, delay_s),
                timeout=_HANDOFF_TIMEOUT_S,
            )
        except Exception as exc:
            logger.warning("Native handoff %s failed (%s)", action, type(exc).__name__)
            return HandoffStatus.UNCERTAIN

    async def prune_if_settled(self, clip: Clip, unlink: Callable[[ClipStateData], bool]) -> bool:
        """Run a short local unlink under a current receipt and product-state guard."""
        if self._handoffs is None:
            return False
        # The database guard is read-only. Losing the commit reply cannot
        # undo a successful unlink or justify pruning another file in its place.
        deleted = False

        def guarded_unlink(state: ClipStateData) -> bool:
            nonlocal deleted
            deleted = unlink(state)
            return deleted

        try:
            await asyncio.wait_for(
                self._handoffs.prune_if_settled(clip, guarded_unlink),
                timeout=_HANDOFF_TIMEOUT_S,
            )
        except Exception as exc:
            logger.warning(
                "Native retention guard failed for %s (%s)", clip.clip_id, type(exc).__name__
            )
        return deleted

    async def initialize_clip(self, clip: Clip) -> ClipStateData:
        """Create initial state + record clip received event."""
        state = ClipStateData(
            completion_id=clip.completion_id,
            camera_name=clip.camera_name,
            status=ClipStatus.QUEUED_LOCAL,
            local_path=str(clip.local_path),
        )

        event = ClipRecordedEvent(
            clip_id=clip.clip_id,
            timestamp=self._now_utc(),
            camera_name=clip.camera_name,
            duration_s=clip.duration_s,
            source_backend=clip.source_backend,
        )

        if clip.completion_id is None:
            await self._safe_upsert(clip.clip_id, state)
        elif self._attempt.get() is None:
            raise ValueError("Native clip initialization requires a handoff attempt")
        else:
            # Admission already initialized the snapshot. Replaying must not
            # erase a prior upload or analysis, even when this read fails.
            state = await self._safe_get(clip.clip_id) or state
        await self._safe_append(event)
        return state

    async def record_upload_started(self, clip_id: str, dest_key: str, attempt: int) -> None:
        """Record upload start event."""
        await self._safe_append(
            UploadStartedEvent(
                clip_id=clip_id,
                timestamp=self._now_utc(),
                dest_key=dest_key,
                attempt=attempt,
            )
        )

    async def record_upload_completed(
        self,
        clip_id: str,
        storage_uri: str,
        view_url: str | None,
        duration_ms: int,
        attempt: int = 1,
    ) -> ClipStateData | None:
        """Record upload completion + update state."""
        state = await self._load_state(clip_id, action="upload")
        if state is None:
            return None

        state.storage_uri = storage_uri
        state.view_url = view_url
        self._apply_status_transition(state, "upload_completed")

        event = UploadCompletedEvent(
            clip_id=clip_id,
            timestamp=self._now_utc(),
            storage_uri=storage_uri,
            view_url=view_url,
            attempt=attempt,
            duration_ms=duration_ms,
        )

        await self._safe_upsert(clip_id, state)
        await self._safe_append(event)
        return state

    async def record_upload_failed(
        self,
        clip_id: str,
        error_message: str,
        error_type: str,
        *,
        attempt: int = 1,
        will_retry: bool = False,
    ) -> None:
        """Record upload failure event."""
        await self._safe_append(
            UploadFailedEvent(
                clip_id=clip_id,
                timestamp=self._now_utc(),
                attempt=attempt,
                error_message=error_message,
                error_type=error_type,
                will_retry=will_retry,
            )
        )

    async def record_filter_started(self, clip_id: str, attempt: int) -> None:
        """Record filter start event."""
        await self._safe_append(
            FilterStartedEvent(
                clip_id=clip_id,
                timestamp=self._now_utc(),
                attempt=attempt,
            )
        )

    async def record_filter_completed(
        self,
        clip_id: str,
        result: FilterResult,
        duration_ms: int,
        attempt: int = 1,
    ) -> ClipStateData | None:
        """Record filter completion + update state."""
        state = await self._load_state(clip_id, action="filter")
        if state is None:
            return None

        state.filter_result = result

        event = FilterCompletedEvent(
            clip_id=clip_id,
            timestamp=self._now_utc(),
            detected_classes=result.detected_classes,
            confidence=result.confidence,
            model=result.model,
            sampled_frames=result.sampled_frames,
            attempt=attempt,
            duration_ms=duration_ms,
        )

        await self._safe_upsert(clip_id, state)
        await self._safe_append(event)
        return state

    async def record_filter_failed(
        self,
        clip_id: str,
        error_message: str,
        error_type: str,
        *,
        attempt: int = 1,
        will_retry: bool = False,
    ) -> ClipStateData | None:
        """Record filter failure + mark state as error."""
        event = FilterFailedEvent(
            clip_id=clip_id,
            timestamp=self._now_utc(),
            attempt=attempt,
            error_message=error_message,
            error_type=error_type,
            will_retry=will_retry,
        )

        await self._safe_append(event)
        if will_retry:
            return None

        state = await self._load_state(clip_id, action="filter failure")
        if state is None:
            return None

        self._apply_status_transition(state, "filter_failed")
        await self._safe_upsert(clip_id, state)
        return state

    async def record_vlm_started(self, clip_id: str, attempt: int) -> None:
        """Record VLM start event."""
        await self._safe_append(
            VLMStartedEvent(
                clip_id=clip_id,
                timestamp=self._now_utc(),
                attempt=attempt,
            )
        )

    async def record_vlm_completed(
        self,
        clip_id: str,
        result: AnalysisResult,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        duration_ms: int,
        attempt: int = 1,
    ) -> ClipStateData | None:
        """Record VLM completion + update state."""
        state = await self._load_state(clip_id, action="VLM")
        if state is None:
            return None

        state.analysis_result = result
        self._apply_status_transition(state, "vlm_completed")

        event = VLMCompletedEvent(
            clip_id=clip_id,
            timestamp=self._now_utc(),
            risk_level=result.risk_level,
            activity_type=result.activity_type,
            summary=result.summary,
            analysis=result.analysis.model_dump(mode="json") if result.analysis else {},
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            attempt=attempt,
            duration_ms=duration_ms,
        )

        await self._safe_upsert(clip_id, state)
        await self._safe_append(event)
        return state

    async def record_vlm_failed(
        self,
        clip_id: str,
        error_message: str,
        error_type: str,
        *,
        attempt: int = 1,
        will_retry: bool = False,
    ) -> None:
        """Record VLM failure event."""
        await self._safe_append(
            VLMFailedEvent(
                clip_id=clip_id,
                timestamp=self._now_utc(),
                attempt=attempt,
                error_message=error_message,
                error_type=error_type,
                will_retry=will_retry,
            )
        )

    async def record_vlm_skipped(self, clip_id: str, reason: VLMSkipReason) -> None:
        """Record VLM skipped event."""
        await self._safe_append(
            VLMSkippedEvent(
                clip_id=clip_id,
                timestamp=self._now_utc(),
                reason=reason,
            )
        )

    async def record_alert_decision(
        self,
        clip_id: str,
        decision: AlertDecision,
        detected_classes: list[str] | None,
        vlm_risk: RiskLevelField | None,
    ) -> ClipStateData | None:
        """Record alert decision + update state."""
        state = await self._load_state(clip_id, action="alert decision")
        if state is None:
            return None

        state.alert_decision = decision

        event = AlertDecisionMadeEvent(
            clip_id=clip_id,
            timestamp=self._now_utc(),
            should_notify=decision.notify,
            reason=decision.notify_reason,
            detected_classes=detected_classes,
            vlm_risk=vlm_risk,
        )

        await self._safe_upsert(clip_id, state)
        await self._safe_append(event)
        return state

    async def record_notification_sent(
        self,
        clip_id: str,
        notifier_name: str,
        dedupe_key: str,
        attempt: int = 1,
    ) -> ClipStateData | None:
        """Record notification sent + mark state as done."""
        state = await self._load_state(clip_id, action="notification")
        if state is None:
            return None

        self._apply_status_transition(state, "notification_sent")

        event = NotificationSentEvent(
            clip_id=clip_id,
            timestamp=self._now_utc(),
            notifier_name=notifier_name,
            dedupe_key=dedupe_key,
            attempt=attempt,
        )

        await self._safe_upsert(clip_id, state)
        await self._safe_append(event)
        return state

    async def record_notification_failed(
        self,
        clip_id: str,
        notifier_name: str,
        error_message: str,
        error_type: str,
        *,
        attempt: int = 1,
        will_retry: bool = False,
    ) -> None:
        """Record notification failure event."""
        await self._safe_append(
            NotificationFailedEvent(
                clip_id=clip_id,
                timestamp=self._now_utc(),
                notifier_name=notifier_name,
                error_message=error_message,
                error_type=error_type,
                attempt=attempt,
                will_retry=will_retry,
            )
        )

    async def record_clip_deleted(
        self,
        clip_id: str,
        *,
        reason: str,
        run_id: str,
        deleted_local: bool,
        deleted_storage: bool,
    ) -> ClipStateData | None:
        """Mark clip as deleted and append a clip_deleted event."""
        state = await self._load_state(clip_id, action="clip delete")
        if state is None:
            return None

        if state.completion_id is not None:
            state = await self.delete_clip(clip_id)
        else:
            self._apply_status_transition(state, "clip_deleted")
            await self._safe_upsert(clip_id, state)

        event = ClipDeletedEvent(
            clip_id=clip_id,
            timestamp=self._now_utc(),
            camera_name=state.camera_name,
            reason=reason,
            run_id=run_id,
            local_path=state.local_path,
            storage_uri=state.storage_uri,
            deleted_local=deleted_local,
            deleted_storage=deleted_storage,
        )

        await self._safe_append(event)
        return state

    async def record_clip_rechecked(
        self,
        clip_id: str,
        *,
        result: FilterResult,
        prior_filter: FilterResult | None,
        reason: str,
        run_id: str,
    ) -> ClipStateData | None:
        """Record a recheck result and update the clip state."""
        state = await self._load_state(clip_id, action="clip recheck")
        if state is None:
            return None
        # Rechecks do not change clip status; deleted clips keep their terminal
        # status and ignore filter_result mutations.
        if state.status == ClipStatus.DELETED:
            return state

        state.filter_result = result

        event = ClipRecheckedEvent(
            clip_id=clip_id,
            timestamp=self._now_utc(),
            camera_name=state.camera_name,
            reason=reason,
            run_id=run_id,
            prior_filter=prior_filter,
            recheck_filter=result,
        )

        if state.completion_id is not None:
            if self._handoffs is None or not await self._handoffs.recheck_handoff(
                clip_id, state.completion_id, result
            ):
                return None
        else:
            await self._safe_upsert(clip_id, state)
        await self._safe_append(event)
        return state

    async def list_candidate_clips_for_cleanup(
        self,
        *,
        older_than_days: int | None,
        camera_name: str | None,
        batch_size: int,
        cursor: tuple[datetime, str] | None = None,
    ) -> list[tuple[str, ClipStateData, datetime]]:
        """List clip states eligible for cleanup."""
        try:
            return await self._run_with_retries(
                label="State store cleanup list",
                clip_id="cleanup",
                op=lambda: self._state.list_candidate_clips_for_cleanup(
                    older_than_days=older_than_days,
                    camera_name=camera_name,
                    batch_size=batch_size,
                    cursor=cursor,
                ),
            )
        except Exception as exc:
            logger.error(
                "State store cleanup list failed after retries: %s",
                exc,
                exc_info=exc,
            )
            return []

    async def mark_done(self, clip_id: str) -> ClipStateData | None:
        """Mark processing as done (no event)."""
        state = await self._load_state(clip_id, action="completion")
        if state is None:
            return None

        if not self._apply_status_transition(state, "mark_done"):
            return state

        await self._safe_upsert(clip_id, state)
        return state

    async def get_clip_states_with_created_at(
        self, clip_ids: list[str]
    ) -> dict[str, tuple[ClipStateData, datetime]]:
        """Read clip states and created_at timestamps for retention workflows."""
        if not clip_ids:
            return {}
        try:
            return await self._run_with_retries(
                label="State store get_many_with_created_at",
                clip_id="retention-batch",
                op=lambda: self._state.get_many_with_created_at(clip_ids),
            )
        except Exception as exc:
            logger.error(
                "State store get_many_with_created_at failed after retries: %s",
                exc,
                exc_info=exc,
            )
            return {}

    async def get_clip(self, clip_id: str) -> ClipStateData | None:
        """Get clip state by ID."""
        return await self._safe_get(clip_id)

    async def list_clips(
        self,
        *,
        camera: str | None = None,
        status: ClipStatus | None = None,
        alerted: bool | None = None,
        detected: bool | None = None,
        risk_level: str | None = None,
        activity_type: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        cursor: ClipListCursor | None = None,
        limit: int = 50,
    ) -> ClipListPage:
        """List clips with filtering and pagination."""
        try:
            return await self._run_with_retries(
                label="State store list clips",
                clip_id="list",
                op=lambda: self._state.list_clips(
                    camera=camera,
                    status=status,
                    alerted=alerted,
                    detected=detected,
                    risk_level=risk_level,
                    activity_type=activity_type,
                    since=since,
                    until=until,
                    cursor=cursor,
                    limit=limit,
                ),
            )
        except Exception as exc:
            logger.error("State store list clips failed: %s", exc, exc_info=exc)
            return ClipListPage(clips=[], next_cursor=None, has_more=False)

    async def delete_clip(self, clip_id: str) -> ClipStateData:
        """Mark clip as deleted in database and return state."""
        return await self._run_with_retries(
            label="State store mark deleted",
            clip_id=clip_id,
            op=lambda: self._state.mark_clip_deleted(clip_id),
        )

    async def count_clips_since(self, since: datetime) -> int:
        """Count clips created since the given timestamp."""
        try:
            return await self._run_with_retries(
                label="State store count clips",
                clip_id="count",
                op=lambda: self._state.count_clips_since(since),
            )
        except Exception as exc:
            logger.error("State store count clips failed: %s", exc, exc_info=exc)
            return 0

    async def count_alerts_since(self, since: datetime) -> int:
        """Count clip-level triggered alerts since the given timestamp."""
        try:
            return await self._run_with_retries(
                label="State store count alerts",
                clip_id="count",
                op=lambda: self._state.count_alerts_since(since),
            )
        except Exception as exc:
            logger.error("State store count alerts failed: %s", exc, exc_info=exc)
            return 0

    async def ping(self) -> bool:
        """Health check - verify database is reachable."""
        try:
            return await self._state.ping()
        except Exception as exc:
            logger.error("State store ping failed: %s", exc, exc_info=exc)
            return False

    async def _load_state(self, clip_id: str, *, action: str) -> ClipStateData | None:
        state = await self._safe_get(clip_id)
        attempt = self._attempt.get()
        if state is None and (attempt is None or not attempt.degraded):
            logger.error("Cannot update %s: clip %s not found", action, clip_id)
        return state

    async def _safe_get(self, clip_id: str) -> ClipStateData | None:
        attempt = self._attempt.get()
        if attempt is not None and attempt.degraded:
            return None
        try:
            if attempt is not None:
                state = await asyncio.wait_for(self._state.get(clip_id), timeout=_HANDOFF_TIMEOUT_S)
            else:
                state = await self._run_with_retries(
                    label="State store get",
                    clip_id=clip_id,
                    op=lambda: self._state.get(clip_id),
                )
            if state is not None and state.clip_id is None:
                state.clip_id = clip_id
            return state
        except Exception as exc:
            logger.error(
                "State store get failed for %s after retries: %s",
                clip_id,
                exc,
                exc_info=exc,
            )
            return None

    async def _safe_upsert(self, clip_id: str, state: ClipStateData) -> None:
        state.clip_id = clip_id
        attempt = self._attempt.get()
        if attempt is not None:
            await self._write_for_attempt(attempt, state)
            return
        try:
            await self._run_with_retries(
                label="State store upsert",
                clip_id=clip_id,
                op=lambda: self._state.upsert(clip_id, state),
            )
        except Exception as exc:
            logger.error(
                "State store upsert failed for %s after retries: %s",
                clip_id,
                exc,
                exc_info=exc,
            )

    async def _safe_append(self, event: ClipLifecycleEvent) -> None:
        clip_id = event.clip_id
        attempt = self._attempt.get()
        if attempt is not None:
            await self._write_for_attempt(attempt, event)
            return
        try:
            await self._run_with_retries(
                label="Event store append",
                clip_id=clip_id,
                op=lambda: self._events.append(event),
            )
        except Exception as exc:
            logger.error(
                "Event store append failed for %s after retries: %s",
                clip_id,
                exc,
                exc_info=exc,
            )

    async def _write_for_attempt(
        self, attempt: HandoffAttempt, payload: ClipStateData | ClipLifecycleEvent
    ) -> None:
        if attempt.degraded or self._handoffs is None:
            return
        try:
            owned = await asyncio.wait_for(
                self._handoffs.write_for_attempt(attempt, payload), timeout=_HANDOFF_TIMEOUT_S
            )
        except Exception as exc:
            logger.warning(
                "Native workflow write failed for %s (%s)", attempt.clip_id, type(exc).__name__
            )
            return
        if not owned:
            # The store positively confirmed loss. Do not start another provider
            # before the runner's next heartbeat notices deletion/reassignment.
            raise asyncio.CancelledError("Lost native clip ownership")

    async def _run_with_retries(
        self,
        *,
        label: str,
        clip_id: str,
        op: Callable[[], Awaitable[TResult]],
    ) -> TResult:
        attempt = 1

        while True:
            try:
                return await op()
            except Exception as exc:
                if not self._should_retry(exc) or attempt >= self._max_attempts:
                    raise
                logger.warning(
                    "%s failed for %s (attempt %d/%d): %s",
                    label,
                    clip_id,
                    attempt,
                    self._max_attempts,
                    exc,
                )
                delay = self._backoff_s * (2 ** (attempt - 1))
                if delay > 0:
                    await asyncio.sleep(delay)
                attempt += 1

    @staticmethod
    def _now_utc() -> datetime:
        return datetime.now(timezone.utc)

    @staticmethod
    def _apply_status_transition(state: ClipStateData, transition_name: TransitionName) -> bool:
        """Apply a declared status transition to mutable clip state in place.

        This helper is intentionally limited to status-to-status transitions.
        Status-sensitive guards for other state mutations, such as clip recheck
        behavior, remain local to the calling method.
        """
        transition = _STATUS_TRANSITIONS[transition_name]
        if state.status in transition.blocked_from:
            return False
        state.status = transition.target
        return True
