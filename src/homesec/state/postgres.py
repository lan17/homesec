"""Postgres implementation of StateStore and EventStore."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, cast
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Table,
    Text,
    and_,
    func,
    or_,
    select,
    text,
    update,
)
from sqlalchemy import cast as sa_cast
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

import homesec.postgres_support as postgres_support
from homesec.interfaces import EventStore, StateStore
from homesec.models.clip import Clip, ClipListCursor, ClipListPage, ClipStateData
from homesec.models.enums import ClipStatus, EventType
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
from homesec.models.events import (
    ClipEvent as ClipEventModel,
)
from homesec.models.filter import FilterResult
from homesec.models.handoff import HandoffAction, HandoffAttempt, HandoffStatus

logger = logging.getLogger(__name__)
_BATCH_STATE_LOOKUP_SIZE = 1000
_HANDOFF_TIMEOUT_S = 3.0

# Map EventType enum to event model classes
# Using enum values ensures consistency with event models
_EVENT_TYPE_MAP: dict[str, type[ClipEventModel]] = {
    EventType.CLIP_RECORDED: ClipRecordedEvent,
    EventType.CLIP_DELETED: ClipDeletedEvent,
    EventType.CLIP_RECHECKED: ClipRecheckedEvent,
    EventType.UPLOAD_STARTED: UploadStartedEvent,
    EventType.UPLOAD_COMPLETED: UploadCompletedEvent,
    EventType.UPLOAD_FAILED: UploadFailedEvent,
    EventType.FILTER_STARTED: FilterStartedEvent,
    EventType.FILTER_COMPLETED: FilterCompletedEvent,
    EventType.FILTER_FAILED: FilterFailedEvent,
    EventType.VLM_STARTED: VLMStartedEvent,
    EventType.VLM_COMPLETED: VLMCompletedEvent,
    EventType.VLM_FAILED: VLMFailedEvent,
    EventType.VLM_SKIPPED: VLMSkippedEvent,
    EventType.ALERT_DECISION_MADE: AlertDecisionMadeEvent,
    EventType.NOTIFICATION_SENT: NotificationSentEvent,
    EventType.NOTIFICATION_FAILED: NotificationFailedEvent,
}


class Base(DeclarativeBase):
    pass


class ClipState(Base):
    """Current state snapshot (lightweight, fast queries)."""

    __tablename__ = "clip_states"

    clip_id: Mapped[str] = mapped_column(Text, primary_key=True)
    data: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    __table_args__ = (
        Index("idx_clip_states_status", func.jsonb_extract_path_text(data, "status")),
        Index("idx_clip_states_camera", func.jsonb_extract_path_text(data, "camera_name")),
        Index("idx_clip_states_created_at_desc", text("created_at DESC")),
        Index(
            "idx_clip_states_alerted",
            func.jsonb_extract_path_text(data, "alert_decision", "notify"),
        ),
        Index(
            "idx_clip_states_risk_level",
            func.jsonb_extract_path_text(data, "analysis_result", "risk_level"),
        ),
        Index(
            "idx_clip_states_activity_type",
            func.jsonb_extract_path_text(data, "analysis_result", "activity_type"),
        ),
    )


class ClipHandoff(Base):
    """Receipts outlive individual attempts and product snapshot updates."""

    __tablename__ = "clip_handoffs"

    completion_id: Mapped[UUID] = mapped_column(primary_key=True)
    clip_id: Mapped[str] = mapped_column(Text, unique=True)
    envelope: Mapped[dict[str, Any]] = mapped_column(JSONB)
    local_path: Mapped[str] = mapped_column(Text)
    phase: Mapped[str] = mapped_column(Text)
    attempt_id: Mapped[UUID | None]
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    retry_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (
        CheckConstraint(
            "(phase = 'running' AND attempt_id IS NOT NULL AND lease_until IS NOT NULL) OR "
            "(phase IN ('pending', 'settled', 'deleted') AND attempt_id IS NULL AND lease_until IS NULL)",
            name="ck_clip_handoffs_owner",
        ),
        CheckConstraint("phase = 'pending' OR retry_at IS NULL", name="ck_clip_handoffs_retry"),
    )


class ClipEvent(Base):
    """Event history (append-only audit log)."""

    __tablename__ = "clip_events"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    clip_id: Mapped[str] = mapped_column(
        Text,
        ForeignKey("clip_states.clip_id", ondelete="CASCADE"),
        nullable=False,
    )
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
    event_type: Mapped[str] = mapped_column(Text, nullable=False)
    event_data: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)

    __table_args__ = (
        Index("idx_clip_events_clip_id", "clip_id"),
        Index("idx_clip_events_clip_id_id", "clip_id", "id"),
        Index("idx_clip_events_timestamp", "timestamp"),
        Index("idx_clip_events_type", "event_type"),
    )


class _IdentityConflict(Exception):
    """Abort both inserts when an existing product row belongs to another clip."""


async def _append_event(conn: AsyncConnection, event: ClipLifecycleEvent) -> None:
    await conn.execute(
        pg_insert(ClipEvent).values(
            clip_id=event.clip_id,
            timestamp=event.timestamp,
            event_type=event.event_type,
            event_data=event.model_dump(mode="json", exclude={"id", "event_type"}),
        )
    )


async def _suppress_handoff(conn: AsyncConnection, clip_id: str, completion_id: UUID) -> None:
    result = await conn.execute(
        update(ClipHandoff)
        .where(ClipHandoff.clip_id == clip_id, ClipHandoff.completion_id == completion_id)
        .values(phase="deleted", attempt_id=None, lease_until=None, retry_at=None)
        .returning(ClipHandoff.completion_id)
    )
    if result.scalar_one_or_none() is None:
        raise RuntimeError("Missing native handoff receipt during deletion")


async def _lock_owner(
    conn: AsyncConnection, completion_id: UUID, token: UUID, clip_id: str | None = None
) -> HandoffStatus:
    """Serialize attempts and deletion, testing the deadline *after* the lock wait."""
    locked = (
        select(
            ClipHandoff.phase, ClipHandoff.clip_id, ClipHandoff.attempt_id, ClipHandoff.lease_until
        )
        .where(ClipHandoff.completion_id == completion_id)
        .with_for_update()
        .cte("locked")
    )
    row = (await conn.execute(select(locked, func.clock_timestamp().label("now")))).one_or_none()
    if row is None or (clip_id is not None and row.clip_id != clip_id):
        return HandoffStatus.LOST
    if row.phase in ("settled", "deleted"):
        return HandoffStatus(row.phase)
    if row.attempt_id != token or row.lease_until is None or row.lease_until <= row.now:
        return HandoffStatus.LOST
    return HandoffStatus.CLAIMED


class PostgresStateStore(StateStore):
    """Postgres implementation of StateStore interface.

    Implements graceful degradation: operations return None/False
    instead of raising when DB is unavailable.
    """

    def __init__(self, dsn: str, *, schema: str | None = None) -> None:
        """Initialize state store.

        Args:
            dsn: Postgres connection string (e.g., "postgresql+asyncpg://user:pass@host/db")
        """
        self._dsn = dsn
        self._schema = schema
        self._engine: AsyncEngine | None = None

    async def initialize(self) -> bool:
        """Initialize connection pool.

        Note: Tables are created via alembic migrations, not here.

        Returns:
            True if initialization succeeded, False otherwise
        """
        try:
            self._engine = postgres_support.create_scoped_async_engine(
                self._dsn,
                schema=self._schema,
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=0,
            )
            # Verify connection works
            async with self._engine.connect() as conn:
                await conn.execute(select(1))
            logger.info("PostgresStateStore initialized successfully")
            return True
        except Exception as e:
            logger.error("Failed to initialize PostgresStateStore: %s", e, exc_info=True)
            # A configured pool can reconnect when Postgres returns. A permanently
            # disabled store would strand files captured during a startup outage.
            return False

    async def upsert(self, clip_id: str, data: ClipStateData) -> None:
        """Insert or update clip state.

        Raises on execution errors so callers can retry/log appropriately.
        """
        if self._engine is None:
            logger.warning("StateStore not initialized, skipping upsert for %s", clip_id)
            return

        json_data = data.model_dump(mode="json")
        table = cast(Table, ClipState.__table__)
        stmt = pg_insert(table).values(
            clip_id=clip_id,
            data=json_data,
            updated_at=func.now(),
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=[table.c.clip_id],
            set_={"data": stmt.excluded.data, "updated_at": func.now()},
            # Legacy callbacks must never replace a native-owned snapshot.
            where=ClipState.data["completion_id"].astext.is_(None),
        )
        async with self._engine.begin() as conn:
            await conn.execute(stmt)

    async def claim_handoff(self, clip: Clip, token: UUID, lease_s: float) -> HandoffStatus:
        """Admit and claim one observation, preserving the original path and results."""
        if self._engine is None:
            return HandoffStatus.UNAVAILABLE
        if clip.completion_id is None or lease_s <= 0:
            raise ValueError("A completion identity and a positive lease are required")
        envelope = clip.model_dump(mode="json", exclude={"local_path"})
        local_path = str(clip.local_path.absolute())
        receipt = (
            select(
                ClipHandoff.completion_id,
                ClipHandoff.clip_id,
                ClipHandoff.envelope,
                ClipHandoff.local_path,
                ClipHandoff.phase,
            )
            .where(
                or_(
                    ClipHandoff.completion_id == clip.completion_id,
                    ClipHandoff.clip_id == clip.clip_id,
                )
            )
            .with_for_update(nowait=True)
        )
        observed = False
        engine = self._engine

        async def admit() -> HandoffStatus:
            nonlocal observed
            async with engine.begin() as conn:
                # Probe the real table first. A connection or migration failure here
                # permits the fresh-live outage path. A lost write reply never does.
                row = (await conn.execute(receipt)).first()
                observed = True
                if row is None:
                    await conn.execute(
                        pg_insert(ClipHandoff)
                        .values(
                            completion_id=clip.completion_id,
                            clip_id=clip.clip_id,
                            envelope=envelope,
                            local_path=local_path,
                            phase="pending",
                        )
                        .on_conflict_do_nothing()
                    )
                    # A competing admission may have won either unique key.
                    row = (await conn.execute(receipt)).first()
                if (
                    row is None
                    or row.completion_id != clip.completion_id
                    or row.clip_id != clip.clip_id
                    or row.envelope != envelope
                ):
                    return HandoffStatus.CONFLICT
                if row.phase in ("settled", "deleted"):
                    return HandoffStatus(row.phase)
                if row.local_path != local_path:
                    return HandoffStatus.BUSY

                claimed = await conn.execute(
                    update(ClipHandoff)
                    .where(
                        ClipHandoff.completion_id == clip.completion_id,
                        or_(
                            ClipHandoff.attempt_id == token,
                            ClipHandoff.lease_until <= func.clock_timestamp(),
                            and_(
                                ClipHandoff.phase == "pending",
                                or_(
                                    ClipHandoff.retry_at.is_(None),
                                    ClipHandoff.retry_at <= func.clock_timestamp(),
                                ),
                            ),
                        ),
                    )
                    .values(
                        phase="running",
                        attempt_id=token,
                        lease_until=func.clock_timestamp() + timedelta(seconds=lease_s),
                        retry_at=None,
                    )
                    .returning(ClipHandoff.completion_id)
                )
                if claimed.scalar_one_or_none() is None:
                    return HandoffStatus.BUSY
                return await self._register_clip(conn, clip, local_path)

        try:
            return await asyncio.wait_for(admit(), timeout=_HANDOFF_TIMEOUT_S)
        except _IdentityConflict:
            return HandoffStatus.CONFLICT
        except Exception as exc:
            if _extract_sqlstate(exc) == "55P03":  # NOWAIT contender
                return HandoffStatus.BUSY
            logger.warning(
                "Native handoff admission failed for %s (%s), check database connectivity and migrations",
                clip.clip_id,
                type(exc).__name__,
            )
            return HandoffStatus.UNCERTAIN if observed else HandoffStatus.UNAVAILABLE

    async def _register_clip(
        self, conn: AsyncConnection, clip: Clip, local_path: str
    ) -> HandoffStatus:
        state = ClipStateData(
            clip_id=clip.clip_id,
            completion_id=clip.completion_id,
            camera_name=clip.camera_name,
            status=ClipStatus.QUEUED_LOCAL,
            local_path=local_path,
        )
        inserted = await conn.execute(
            pg_insert(ClipState)
            .values(clip_id=clip.clip_id, data=state.model_dump(mode="json"))
            .on_conflict_do_nothing()
            .returning(ClipState.clip_id)
        )
        if inserted.scalar_one_or_none() is None:
            result = await conn.execute(
                select(ClipState.data).where(ClipState.clip_id == clip.clip_id).with_for_update()
            )
            current = ClipStateData.model_validate(result.scalar_one())
            if (
                current.completion_id != clip.completion_id
                or current.camera_name != clip.camera_name
                or str(Path(current.local_path).absolute()) != local_path
            ):
                raise _IdentityConflict
            if current.status == ClipStatus.DELETED and current.completion_id is not None:
                await _suppress_handoff(conn, clip.clip_id, current.completion_id)
                return HandoffStatus.DELETED
        return HandoffStatus.CLAIMED

    async def change_handoff(
        self, completion_id: UUID, token: UUID, action: HandoffAction, delay_s: float
    ) -> HandoffStatus:
        """Only the current, unexpired owner can extend or finish an attempt."""
        if self._engine is None:
            return HandoffStatus.UNAVAILABLE
        deadline = func.clock_timestamp() + timedelta(seconds=delay_s)
        stmt = update(ClipHandoff).where(ClipHandoff.completion_id == completion_id)
        match action:
            case "renew":
                stmt = stmt.values(lease_until=deadline)
                outcome = HandoffStatus.CLAIMED
            case "release":
                stmt = stmt.values(
                    phase="pending", attempt_id=None, lease_until=None, retry_at=deadline
                )
                outcome = HandoffStatus.RELEASED
            case "settle":
                stmt = stmt.values(phase="settled", attempt_id=None, lease_until=None)
                outcome = HandoffStatus.SETTLED
        async with self._engine.begin() as conn:
            status = await _lock_owner(conn, completion_id, token)
            if status != HandoffStatus.CLAIMED:
                return status
            await conn.execute(stmt)
            return outcome

    async def write_for_attempt(
        self, attempt: HandoffAttempt, payload: ClipStateData | ClipLifecycleEvent
    ) -> bool:
        """Fence both snapshot writes and best-effort events against reassignment and deletion."""
        if self._engine is None:
            raise RuntimeError("StateStore not initialized")
        if payload.clip_id != attempt.clip_id:
            return False
        async with self._engine.begin() as conn:
            status = await _lock_owner(conn, attempt.completion_id, attempt.token, attempt.clip_id)
            if status != HandoffStatus.CLAIMED:
                return False
            if isinstance(payload, ClipStateData):
                if payload.completion_id != attempt.completion_id:
                    return False
                await conn.execute(
                    update(ClipState)
                    .where(ClipState.clip_id == attempt.clip_id)
                    .values(data=payload.model_dump(mode="json"))
                )
            else:
                await _append_event(conn, payload)
            return True

    async def recheck_handoff(
        self, clip_id: str, completion_id: UUID, result: FilterResult
    ) -> bool:
        """Cleanup may update the detection, never replace an owned or deleted snapshot."""
        if self._engine is None:
            return False
        async with self._engine.begin() as conn:
            updated = await conn.scalar(
                update(ClipState)
                .where(
                    ClipState.clip_id == clip_id,
                    ClipState.data["completion_id"].astext == str(completion_id),
                    ClipState.data["status"].astext != ClipStatus.DELETED.value,
                )
                .values(
                    data=ClipState.data.op("||")({"filter_result": result.model_dump(mode="json")})
                )
                .returning(ClipState.clip_id)
            )
            return updated is not None

    async def prune_if_settled(self, clip: Clip, unlink: Callable[[ClipStateData], bool]) -> bool:
        """Recheck the receipt and product snapshot while serializing with admission."""
        if self._engine is None or clip.completion_id is None:
            return False
        path = str(clip.local_path.absolute())
        async with self._engine.begin() as conn:
            receipt = await conn.scalar(
                select(ClipHandoff.completion_id)
                .where(
                    ClipHandoff.completion_id == clip.completion_id,
                    ClipHandoff.clip_id == clip.clip_id,
                    ClipHandoff.local_path == path,
                    ClipHandoff.envelope == clip.model_dump(mode="json", exclude={"local_path"}),
                    ClipHandoff.phase == "settled",
                )
                .with_for_update()
            )
            if receipt is None:
                return False
            data = await conn.scalar(
                select(ClipState.data).where(ClipState.clip_id == clip.clip_id).with_for_update()
            )
            if data is None:
                return False
            state = ClipStateData.model_validate(data)
            if (
                state.completion_id != clip.completion_id
                or state.camera_name != clip.camera_name
                or state.clip_id != clip.clip_id
                or state.status != ClipStatus.DONE
                or not state.storage_uri
                or str(Path(state.local_path).absolute()) != path
            ):
                return False
            return unlink(state)

    async def get(self, clip_id: str) -> ClipStateData | None:
        """Retrieve clip state.

        Graceful degradation: returns None if DB unavailable or error occurs.
        """
        return await self.get_clip(clip_id)

    async def get_clip(self, clip_id: str) -> ClipStateData | None:
        """Get clip state by ID."""
        if self._engine is None:
            logger.warning("StateStore not initialized, returning None for %s", clip_id)
            return None

        try:
            async with self._engine.connect() as conn:
                result = await conn.execute(
                    select(ClipState.data, ClipState.created_at).where(ClipState.clip_id == clip_id)
                )
                row = result.one_or_none()

            if row is None:
                return None

            raw, created_at = row
            return self._hydrate_clip_state(raw=raw, clip_id=clip_id, created_at=created_at)
        except Exception as e:
            logger.error(
                "Failed to get clip state for %s: %s",
                clip_id,
                e,
                exc_info=True,
            )
            return None

    async def get_many_with_created_at(
        self, clip_ids: list[str]
    ) -> dict[str, tuple[ClipStateData, datetime]]:
        """Retrieve state and created_at for a set of clip ids."""
        if self._engine is None:
            logger.warning("StateStore not initialized, returning empty state map")
            return {}
        if not clip_ids:
            return {}

        unique_ids = sorted(set(clip_ids))
        items: dict[str, tuple[ClipStateData, datetime]] = {}
        try:
            async with self._engine.connect() as conn:
                for offset in range(0, len(unique_ids), _BATCH_STATE_LOOKUP_SIZE):
                    batch_ids = unique_ids[offset : offset + _BATCH_STATE_LOOKUP_SIZE]
                    query = select(ClipState.clip_id, ClipState.data, ClipState.created_at).where(
                        ClipState.clip_id.in_(batch_ids)
                    )
                    result = await conn.execute(query)
                    rows = result.all()
                    for clip_id, raw, created_at in rows:
                        try:
                            state = self._hydrate_clip_state(
                                raw=raw, clip_id=clip_id, created_at=created_at
                            )
                        except Exception as exc:
                            logger.warning(
                                "Failed parsing clip state in batch load: %s error=%s",
                                clip_id,
                                exc,
                                exc_info=True,
                            )
                            continue
                        items[clip_id] = (state, created_at)
        except Exception as e:
            logger.error(
                "Failed to batch load clip states with created_at: %s",
                e,
                exc_info=True,
            )
            return {}

        return items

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
        """List clips with filtering and keyset pagination."""
        if self._engine is None:
            logger.warning("StateStore not initialized, returning empty clip list")
            return ClipListPage(clips=[], next_cursor=None, has_more=False)

        status_expr = func.jsonb_extract_path_text(ClipState.data, "status")
        camera_expr = func.jsonb_extract_path_text(ClipState.data, "camera_name")
        alerted_expr = func.jsonb_extract_path_text(ClipState.data, "alert_decision", "notify")
        detected_count_expr = func.coalesce(
            func.jsonb_array_length(
                func.jsonb_extract_path(ClipState.data, "filter_result", "detected_classes")
            ),
            0,
        )
        risk_expr = func.jsonb_extract_path_text(ClipState.data, "analysis_result", "risk_level")
        activity_expr = func.jsonb_extract_path_text(
            ClipState.data, "analysis_result", "activity_type"
        )

        conditions = []
        if camera is not None:
            conditions.append(camera_expr == camera)
        if status is None:
            conditions.append(or_(status_expr.is_(None), status_expr != ClipStatus.DELETED.value))
        else:
            conditions.append(status_expr == status.value)
        if alerted is True:
            conditions.append(alerted_expr == "true")
        elif alerted is False:
            conditions.append(or_(alerted_expr == "false", alerted_expr.is_(None)))
        if detected is True:
            conditions.append(detected_count_expr > 0)
        elif detected is False:
            conditions.append(detected_count_expr == 0)
        # Keep case-insensitive comparisons in SQL. If expression indexes are added for
        # these filters, index expressions must match the lower(...) form below.
        if risk_level is not None:
            conditions.append(func.lower(risk_expr) == risk_level.lower())
        if activity_type is not None:
            conditions.append(func.lower(activity_expr) == activity_type.lower())
        if since is not None:
            conditions.append(ClipState.created_at >= since)
        if until is not None:
            conditions.append(ClipState.created_at <= until)
        if cursor is not None:
            conditions.append(
                or_(
                    ClipState.created_at < cursor.created_at,
                    and_(
                        ClipState.created_at == cursor.created_at,
                        ClipState.clip_id < cursor.clip_id,
                    ),
                )
            )

        where_clause = and_(*conditions) if conditions else None

        fetch_limit = max(1, int(limit))
        query = select(ClipState.clip_id, ClipState.data, ClipState.created_at)
        if where_clause is not None:
            query = query.where(where_clause)
        query = query.order_by(ClipState.created_at.desc(), ClipState.clip_id.desc())
        query = query.limit(fetch_limit + 1)

        try:
            async with self._engine.connect() as conn:
                result = await conn.execute(query)
                rows = result.all()
        except Exception as e:
            logger.error("Failed to list clips: %s", e, exc_info=True)
            return ClipListPage(clips=[], next_cursor=None, has_more=False)

        has_more = len(rows) > fetch_limit
        visible_rows = rows[:fetch_limit]

        items: list[ClipStateData] = []
        for clip_id, raw, created_at in visible_rows:
            try:
                items.append(
                    self._hydrate_clip_state(raw=raw, clip_id=clip_id, created_at=created_at)
                )
            except Exception as exc:
                logger.warning("Failed parsing clip state %s: %s", clip_id, exc, exc_info=True)

        next_cursor: ClipListCursor | None = None
        if has_more and visible_rows:
            last_clip_id, _raw, last_created_at = visible_rows[-1]
            next_cursor = ClipListCursor(created_at=last_created_at, clip_id=last_clip_id)

        return ClipListPage(clips=items, next_cursor=next_cursor, has_more=has_more)

    async def mark_clip_deleted(self, clip_id: str) -> ClipStateData:
        """Mark a clip as deleted."""
        if self._engine is None:
            raise RuntimeError("StateStore not initialized")

        stmt = (
            update(ClipState)
            .where(ClipState.clip_id == clip_id)
            .values(
                data=func.jsonb_set(
                    ClipState.data,
                    text("'{status}'"),
                    func.to_jsonb(sa_cast(ClipStatus.DELETED.value, Text)),
                    True,
                ),
                updated_at=func.now(),
            )
            .returning(ClipState.data, ClipState.created_at)
        )
        async with self._engine.begin() as conn:
            # All native mutation paths acquire the handoff row before the
            # product row. A missing migration must roll back a native mark.
            identity = (
                await conn.execute(
                    select(ClipState.data["completion_id"].astext).where(
                        ClipState.clip_id == clip_id
                    )
                )
            ).one_or_none()
            if identity is None:
                raise ValueError(f"Clip not found: {clip_id}")
            if identity[0] is not None:
                await _suppress_handoff(conn, clip_id, UUID(identity[0]))
            row = (await conn.execute(stmt)).one_or_none()
            if row is None:
                raise ValueError(f"Clip not found: {clip_id}")
            raw_data, created_at = row
            state = self._hydrate_clip_state(raw=raw_data, clip_id=clip_id, created_at=created_at)
            if str(state.completion_id) != str(identity[0]):
                raise RuntimeError("Clip identity changed during deletion")
            return state

    async def count_clips_since(self, since: datetime) -> int:
        """Count clips created since the given timestamp."""
        if self._engine is None:
            return 0

        query = select(func.count()).select_from(ClipState).where(ClipState.created_at >= since)
        try:
            async with self._engine.connect() as conn:
                result = await conn.execute(query)
                return int(result.scalar() or 0)
        except Exception as e:
            logger.warning("Failed to count clips: %s", e, exc_info=True)
            return 0

    async def count_alerts_since(self, since: datetime) -> int:
        """Count clip-level triggered alerts since the given timestamp."""
        if self._engine is None:
            return 0

        query = (
            select(func.count(func.distinct(ClipEvent.clip_id)))
            .select_from(ClipEvent)
            .where(
                and_(
                    ClipEvent.event_type == EventType.ALERT_DECISION_MADE,
                    func.jsonb_extract_path_text(ClipEvent.event_data, "should_notify") == "true",
                    ClipEvent.timestamp >= since,
                )
            )
        )
        try:
            async with self._engine.connect() as conn:
                result = await conn.execute(query)
                return int(result.scalar() or 0)
        except Exception as e:
            logger.warning("Failed to count alerts: %s", e, exc_info=True)
            return 0

    async def list_candidate_clips_for_cleanup(
        self,
        *,
        older_than_days: int | None,
        camera_name: str | None,
        batch_size: int,
        cursor: tuple[datetime, str] | None = None,
    ) -> list[tuple[str, ClipStateData, datetime]]:
        """List clip states to scan for cleanup.

        Uses keyset pagination (cursor) instead of OFFSET so that the caller can
        safely update rows (e.g., mark clips deleted) without skipping entries.

        Cursor is `(created_at, clip_id)` from the last row of the previous page.
        """
        if self._engine is None:
            logger.warning("StateStore not initialized, returning empty cleanup candidate list")
            return []

        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if older_than_days is not None and older_than_days < 0:
            raise ValueError("older_than_days must be >= 0")

        status_expr = func.jsonb_extract_path_text(ClipState.data, "status")
        camera_expr = func.jsonb_extract_path_text(ClipState.data, "camera_name")

        conditions = [or_(status_expr.is_(None), status_expr != "deleted")]
        if camera_name is not None:
            conditions.append(camera_expr == camera_name)
        if older_than_days is not None:
            conditions.append(
                ClipState.created_at < func.now() - func.make_interval(days=int(older_than_days))
            )

        if cursor is not None:
            after_created_at, after_clip_id = cursor
            conditions.append(
                or_(
                    ClipState.created_at > after_created_at,
                    and_(
                        ClipState.created_at == after_created_at,
                        ClipState.clip_id > after_clip_id,
                    ),
                )
            )

        query = (
            select(ClipState.clip_id, ClipState.data, ClipState.created_at)
            .where(and_(*conditions))
            .order_by(ClipState.created_at.asc(), ClipState.clip_id.asc())
            .limit(int(batch_size))
        )

        async with self._engine.connect() as conn:
            result = await conn.execute(query)
            rows = result.all()

        items: list[tuple[str, ClipStateData, datetime]] = []
        for clip_id, raw, created_at in rows:
            try:
                state = self._hydrate_clip_state(raw=raw, clip_id=clip_id, created_at=created_at)
            except Exception as exc:
                logger.warning(
                    "Failed parsing clip state for cleanup: %s error=%s",
                    clip_id,
                    exc,
                    exc_info=True,
                )
                continue

            items.append((clip_id, state, created_at))

        return items

    async def ping(self) -> bool:
        """Health check.

        Returns True if database is reachable, False otherwise.
        """
        if self._engine is None:
            return False

        try:
            async with self._engine.connect() as conn:
                await conn.execute(select(1))
            return True
        except Exception as e:
            logger.warning("Database ping failed: %s", e, exc_info=True)
            return False

    async def shutdown(self, timeout: float | None = None) -> None:
        """Close connection pool."""
        _ = timeout
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None
            logger.info("PostgresStateStore closed")

    def _hydrate_clip_state(
        self, *, raw: object, clip_id: str, created_at: datetime
    ) -> ClipStateData:
        """Hydrate ClipStateData with persisted metadata from clip_states."""
        data_dict = self._parse_state_data(raw)
        data_dict["clip_id"] = clip_id
        data_dict["created_at"] = created_at
        return ClipStateData.model_validate(data_dict)

    @staticmethod
    def _parse_state_data(raw: object) -> dict[str, Any]:
        """Parse JSONB payload from SQLAlchemy into a dict."""
        return _parse_jsonb_payload(raw)


def _parse_jsonb_payload(raw: object) -> dict[str, Any]:
    """Parse JSONB payload from SQLAlchemy into a dict."""
    match raw:
        case dict():
            return cast(dict[str, Any], raw)
        case str():
            return cast(dict[str, Any], json.loads(raw))
        case bytes() | bytearray():
            return cast(dict[str, Any], json.loads(raw.decode("utf-8")))
        case _:
            raise TypeError(f"Unsupported JSONB payload type: {type(raw).__name__}")


_RETRYABLE_SQLSTATES = {
    "08000",  # connection_exception
    "08003",  # connection_does_not_exist
    "08006",  # connection_failure
    "08007",  # transaction_resolution_unknown
    "08001",  # sqlclient_unable_to_establish_sqlconnection
    "08004",  # sqlserver_rejected_establishment_of_sqlconnection
    "40P01",  # deadlock_detected
    "40001",  # serialization_failure
    "53300",  # too_many_connections
    "57P01",  # admin_shutdown
    "57P02",  # crash_shutdown
    "57P03",  # cannot_connect_now
}


def _extract_sqlstate(exc: BaseException) -> str | None:
    for candidate in (exc, getattr(exc, "orig", None)):
        if candidate is None:
            continue
        sqlstate = getattr(candidate, "sqlstate", None) or getattr(candidate, "pgcode", None)
        if sqlstate:
            return str(sqlstate)
    return None


def is_retryable_pg_error(exc: Exception) -> bool:
    """Return True if the exception is likely a transient Postgres error."""
    if isinstance(exc, OperationalError):
        return True
    if isinstance(exc, DBAPIError) and exc.connection_invalidated:
        return True
    sqlstate = _extract_sqlstate(exc)
    return sqlstate in _RETRYABLE_SQLSTATES


class PostgresEventStore(EventStore):
    """Postgres implementation of EventStore interface."""

    def __init__(self, engine: AsyncEngine) -> None:
        """Initialize with shared engine from StateStore."""
        self._engine = engine

    async def append(self, event: ClipLifecycleEvent) -> None:
        """Append a single event."""
        try:
            async with self._engine.begin() as conn:
                await _append_event(conn, event)
        except Exception as e:
            logger.error("Failed to append event: %s", e, exc_info=e)
            raise

    async def get_events(
        self,
        clip_id: str,
        after_id: int | None = None,
    ) -> list[ClipLifecycleEvent]:
        """Get all events for a clip, optionally after an event id."""
        try:
            query = select(ClipEvent.id, ClipEvent.event_type, ClipEvent.event_data).where(
                ClipEvent.clip_id == clip_id
            )
            if after_id is not None:
                query = query.where(ClipEvent.id > after_id)
            query = query.order_by(ClipEvent.id)

            async with self._engine.connect() as conn:
                result = await conn.execute(query)
                rows = result.all()

            events: list[ClipLifecycleEvent] = []
            for event_id, event_type, event_data in rows:
                event_dict = _parse_jsonb_payload(event_data)
                event_dict.setdefault("event_type", event_type)
                event_dict["id"] = event_id
                event_cls = _EVENT_TYPE_MAP.get(event_type)
                if event_cls is None:
                    logger.warning("Unknown event type: %s", event_type)
                    continue
                event = event_cls.model_validate(event_dict)
                events.append(cast(ClipLifecycleEvent, event))

            return events
        except Exception as e:
            logger.error("Failed to get events for %s: %s", clip_id, e, exc_info=e)
            return []

    async def shutdown(self, timeout: float | None = None) -> None:
        """Shutdown is handled by PostgresStateStore which owns the engine."""
        _ = timeout

    async def ping(self) -> bool:
        """Health check - verify database is reachable."""
        try:
            async with self._engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False


def create_event_store_for_postgres_state_store(state_store: PostgresStateStore) -> EventStore:
    """Create a Postgres event store sharing the state store engine.

    If the pool could not be created, events degrade to the no-op store.
    A configured pool can reconnect after a startup connection failure.
    The returned Postgres event store borrows the state store's engine; engine
    disposal remains the responsibility of PostgresStateStore.shutdown().
    """
    if state_store._engine is None:
        return NoopEventStore()
    return PostgresEventStore(state_store._engine)


class NoopEventStore(EventStore):
    """Event store that drops events (used when Postgres is unavailable)."""

    async def append(self, event: ClipLifecycleEvent) -> None:
        return

    async def get_events(
        self,
        clip_id: str,
        after_id: int | None = None,
    ) -> list[ClipLifecycleEvent]:
        return []

    async def shutdown(self, timeout: float | None = None) -> None:
        """No resources to clean up."""
        _ = timeout

    async def ping(self) -> bool:
        """Noop store is always 'unhealthy' - indicates no real backend."""
        return False


class NoopStateStore(StateStore):
    """State store that drops writes and returns no data."""

    async def upsert(self, clip_id: str, data: ClipStateData) -> None:
        return

    async def get(self, clip_id: str) -> ClipStateData | None:
        return None

    async def get_many_with_created_at(
        self, clip_ids: list[str]
    ) -> dict[str, tuple[ClipStateData, datetime]]:
        _ = clip_ids
        return {}

    async def get_clip(self, clip_id: str) -> ClipStateData | None:
        return None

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
        _ = camera
        _ = status
        _ = alerted
        _ = detected
        _ = risk_level
        _ = activity_type
        _ = since
        _ = until
        _ = cursor
        _ = limit
        return ClipListPage(clips=[], next_cursor=None, has_more=False)

    async def mark_clip_deleted(self, clip_id: str) -> ClipStateData:
        raise ValueError(f"Clip not found: {clip_id}")

    async def count_clips_since(self, since: datetime) -> int:
        _ = since
        return 0

    async def count_alerts_since(self, since: datetime) -> int:
        _ = since
        return 0

    async def list_candidate_clips_for_cleanup(
        self,
        *,
        older_than_days: int | None,
        camera_name: str | None,
        batch_size: int,
        cursor: tuple[datetime, str] | None = None,
    ) -> list[tuple[str, ClipStateData, datetime]]:
        _ = older_than_days
        _ = camera_name
        _ = batch_size
        _ = cursor
        return []

    async def shutdown(self, timeout: float | None = None) -> None:
        return

    async def ping(self) -> bool:
        return False
