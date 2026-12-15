"""Durable admission tests against the same scoped Postgres used by the runtime."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from asyncpg.transaction import Transaction
from sqlalchemy import event, text
from sqlalchemy.engine import Engine

from homesec import postgres_support
from homesec.api.errors import APIError, APIErrorCode
from homesec.api.routes.clips import delete_clip
from homesec.interfaces import EventStore
from homesec.models.clip import Clip, ClipStateData
from homesec.models.enums import ClipStatus
from homesec.models.filter import FilterResult
from homesec.models.handoff import HandoffStatus
from homesec.repository.clip_repository import ClipRepository
from homesec.state.postgres import (
    NoopEventStore,
    PostgresStateStore,
    create_event_store_for_postgres_state_store,
)
from tests.homesec.postgres_test_support import reset_store_tables


@pytest.fixture
def completion(tmp_path: Path) -> Clip:
    start = datetime.now(timezone.utc)
    return Clip(
        clip_id="test-native",
        camera_name="porch",
        local_path=tmp_path / "test-native.mp4",
        start_ts=start,
        end_ts=start + timedelta(seconds=10),
        duration_s=10,
        source_backend="rtsp",
        completion_id=uuid4(),
    )


@pytest.fixture
async def stores(postgres_dsn: str) -> AsyncIterator[tuple[PostgresStateStore, EventStore]]:
    store = PostgresStateStore(postgres_dsn)
    assert await store.initialize()
    try:
        await reset_store_tables(store)
        yield store, create_event_store_for_postgres_state_store(store)
    finally:
        await store.shutdown()


async def test_concurrent_observations_share_one_owner_and_one_canonical_path(
    stores: tuple[PostgresStateStore, EventStore], completion: Clip
) -> None:
    # Given: Live delivery and a recovery scan see the same recording.
    repo = ClipRepository(*stores)
    tokens = [uuid4() for _ in range(8)]

    # When: All observations and a matching copy try to become the owner.
    claims = await asyncio.gather(*(repo.claim_handoff(completion, token) for token in tokens))
    token = tokens[claims.index(HandoffStatus.CLAIMED)]
    copy = completion.model_copy(update={"local_path": Path("/other/test-native.mp4")})
    copy_result = await repo.claim_handoff(copy, uuid4())

    # Then: A retry after a lost reply with the same token returns the existing claim.
    assert claims.count(HandoffStatus.CLAIMED) == 1
    assert claims.count(HandoffStatus.BUSY) == 7
    assert copy_result == HandoffStatus.BUSY
    assert await repo.claim_handoff(completion, token) == HandoffStatus.CLAIMED
    state = await repo.get_clip(completion.clip_id)
    assert state is not None and state.completion_id == completion.completion_id
    assert state.local_path == str(completion.local_path)


async def test_replay_preserves_results_and_refuses_conflicting_metadata_and_identifiers(
    stores: tuple[PostgresStateStore, EventStore], completion: Clip
) -> None:
    # Given: A previously published clip has uploaded and the first process exits.
    repo = ClipRepository(*stores)
    assert completion.completion_id is not None
    first, second = uuid4(), uuid4()
    await repo.claim_handoff(completion, first)
    with repo.handoff_attempt(completion, first):
        await repo.record_upload_completed(completion.clip_id, "local://saved.mp4", None, 100)
    assert (
        await repo.release_handoff(completion.completion_id, first, retry_s=0)
        == HandoffStatus.RELEASED
    )

    # When: A conflicting identity is presented, then the actual completion is replayed.
    for change in ({"clip_id": "other"}, {"completion_id": uuid4()}, {"duration_s": 7}):
        assert (
            await repo.claim_handoff(completion.model_copy(update=change), uuid4())
            == HandoffStatus.CONFLICT
        )
    assert await repo.claim_handoff(completion, second) == HandoffStatus.CLAIMED
    with repo.handoff_attempt(completion, second):
        await repo.initialize_clip(completion)

    # Then: The original snapshot survives initialization, with no other visible clip.
    state = await repo.get_clip(completion.clip_id)
    assert state is not None and state.storage_uri == "local://saved.mp4"
    assert state.status == ClipStatus.UPLOADED
    assert await repo.get_clip("other") is None


async def test_rejected_admission_does_not_reserve_identity_or_replace_a_legacy_clip(
    stores: tuple[PostgresStateStore, EventStore], completion: Clip
) -> None:
    # Given: A legacy source already owns this public clip ID.
    repo = ClipRepository(*stores)
    await repo.initialize_clip(completion.model_copy(update={"completion_id": None}))

    # When: The native recorder attempts to claim that ID.
    assert await repo.claim_handoff(completion, uuid4()) == HandoffStatus.CONFLICT
    unique = completion.model_copy(update={"clip_id": "unique"})

    # Then: The transaction rolled back the handoff insert as well as the attempted association.
    legacy = await repo.get_clip(completion.clip_id)
    assert legacy is not None and legacy.completion_id is None
    assert await repo.claim_handoff(unique, uuid4()) == HandoffStatus.CLAIMED


async def test_expired_attempt_cannot_update_state_history_or_acknowledge(
    stores: tuple[PostgresStateStore, EventStore], completion: Clip
) -> None:
    # Given: The first process loses its lease before its delayed upload finishes.
    repo = ClipRepository(*stores)
    old, new = uuid4(), uuid4()
    assert completion.completion_id is not None
    await repo.claim_handoff(completion, old, lease_s=0.01)
    await asyncio.sleep(0.03)
    assert await repo.renew_handoff(completion.completion_id, old) == HandoffStatus.LOST
    assert await repo.claim_handoff(completion, new) == HandoffStatus.CLAIMED

    # When: A child task from the old attempt returns after reassignment.
    with repo.handoff_attempt(completion, old), pytest.raises(asyncio.CancelledError):
        await asyncio.create_task(
            repo.record_upload_completed(completion.clip_id, "local://stale.mp4", None, 10)
        )
    result = await repo.settle_handoff(completion.completion_id, old)

    # Then: No stale workflow writes reach either store and the new token still owns the row.
    assert result == HandoffStatus.LOST
    state = await repo.get_clip(completion.clip_id)
    assert state is not None and state.storage_uri is None
    assert await stores[1].get_events(completion.clip_id) == []
    assert await repo.renew_handoff(completion.completion_id, new) == HandoffStatus.CLAIMED


async def test_database_lock_wait_cannot_extend_an_expired_lease(
    stores: tuple[PostgresStateStore, EventStore],
    completion: Clip,
    postgres_dsn: str,
    isolated_postgres_schema: str,
) -> None:
    # Given: A competing database transaction holds the owner row across its deadline.
    repo = ClipRepository(*stores)
    assert completion.completion_id is not None
    token = uuid4()
    engine = postgres_support.create_scoped_async_engine(
        postgres_dsn, schema=isolated_postgres_schema
    )
    try:
        async with engine.begin() as conn:
            await repo.claim_handoff(completion, token, lease_s=0.25)
            await conn.execute(text("SELECT completion_id FROM clip_handoffs FOR UPDATE"))

            # When: Another observation arrives and the heartbeat waits behind the lock.
            assert await repo.claim_handoff(completion, uuid4()) == HandoffStatus.BUSY
            renewal = asyncio.create_task(repo.renew_handoff(completion.completion_id, token))
            await asyncio.sleep(0.3)
            assert not renewal.done()
    finally:
        await engine.dispose()

    # Then: Ownership is checked at the end of the wait and a new runner can take over.
    assert await renewal == HandoffStatus.LOST
    assert await repo.claim_handoff(completion, uuid4()) == HandoffStatus.CLAIMED


async def test_retry_backoff_and_settlement_are_separate_from_processing_status(
    stores: tuple[PostgresStateStore, EventStore], completion: Clip
) -> None:
    # Given: An interrupted attempt left a product snapshot marked done.
    repo = ClipRepository(*stores)
    assert completion.completion_id is not None
    old, new = uuid4(), uuid4()
    await repo.claim_handoff(completion, old)
    with repo.handoff_attempt(completion, old):
        await repo.mark_done(completion.clip_id)

    # When: Ownership is released with backoff, then a new attempt handles filter exhaustion.
    await repo.release_handoff(completion.completion_id, old, retry_s=0.2)
    assert await repo.claim_handoff(completion, new) == HandoffStatus.BUSY
    await asyncio.sleep(0.25)
    assert await repo.claim_handoff(completion, new) == HandoffStatus.CLAIMED
    with repo.handoff_attempt(completion, new):
        await repo.record_filter_failed(completion.clip_id, "exhausted", "TimeoutError")
    assert await repo.settle_handoff(completion.completion_id, new) == HandoffStatus.SETTLED

    # Then: An idempotent terminal receipt suppresses future automatic replay, even on ERROR.
    assert await repo.settle_handoff(completion.completion_id, new) == HandoffStatus.SETTLED
    assert await repo.claim_handoff(completion, uuid4()) == HandoffStatus.SETTLED
    state = await repo.get_clip(completion.clip_id)
    assert state is not None and state.status == ClipStatus.ERROR


@pytest.mark.parametrize("cleanup", [False, True])
async def test_deletion_fences_delayed_writes_and_suppresses_replay_of_a_copy(
    stores: tuple[PostgresStateStore, EventStore], completion: Clip, cleanup: bool
) -> None:
    # Given: A completion has a running owner when deletion is requested.
    repo = ClipRepository(*stores)
    assert completion.completion_id is not None
    token = uuid4()
    await repo.claim_handoff(completion, token)

    # When: The API mark or successful cleanup commits before a delayed upload returns.
    if cleanup:
        await repo.record_clip_deleted(
            completion.clip_id,
            reason="cleanup_cli",
            run_id="cleanup",
            deleted_local=True,
            deleted_storage=True,
        )
    else:
        await repo.delete_clip(completion.clip_id)
    with repo.handoff_attempt(completion, token), pytest.raises(asyncio.CancelledError):
        await repo.record_upload_completed(completion.clip_id, "local://late.mp4", None, 10)
    copy = completion.model_copy(update={"local_path": Path("/backup/test-native.mp4")})

    # Then: The stored deletion receipt, snapshot and current ownership all agree.
    assert await repo.claim_handoff(copy, uuid4()) == HandoffStatus.DELETED
    assert await repo.settle_handoff(completion.completion_id, token) == HandoffStatus.DELETED
    state = await repo.get_clip(completion.clip_id)
    assert state is not None and state.status == ClipStatus.DELETED and state.storage_uri is None


async def test_retention_requires_the_matching_settled_receipt_and_uploaded_done_snapshot(
    stores: tuple[PostgresStateStore, EventStore], completion: Clip
) -> None:
    # Given: The public snapshot says DONE but the current attempt has not acknowledged.
    repo = ClipRepository(*stores)
    assert completion.completion_id is not None
    token = uuid4()
    await repo.claim_handoff(completion, token)
    with repo.handoff_attempt(completion, token):
        await repo.record_upload_completed(completion.clip_id, "local://saved.mp4", None, 100)
        await repo.mark_done(completion.clip_id)
    calls: list[str] = []

    def unlink(state: ClipStateData) -> bool:
        calls.append(state.local_path)
        return True

    # When: Retention rechecks before settlement, after it, and after a deletion mark.
    assert not await repo.prune_if_settled(completion, unlink)
    await repo.settle_handoff(completion.completion_id, token)
    for change in (
        {"completion_id": uuid4()},
        {"local_path": Path("/copy/other.mp4")},
        {"camera_name": "driveway"},
        {"duration_s": 3.0},
    ):
        assert not await repo.prune_if_settled(completion.model_copy(update=change), unlink)
    assert await repo.prune_if_settled(completion, unlink)
    await repo.delete_clip(completion.clip_id)
    assert not await repo.prune_if_settled(completion, unlink)

    # Then: Only the settled matching receipt authorized an unlink.
    assert calls == [str(completion.local_path)]


async def test_cleanup_recheck_preserves_a_native_clip_and_its_terminal_receipt(
    stores: tuple[PostgresStateStore, EventStore], completion: Clip
) -> None:
    # Given: The cleanup utility identifies a false negative on an uploaded, settled recording.
    repo = ClipRepository(*stores)
    token = uuid4()
    assert completion.completion_id is not None
    await repo.claim_handoff(completion, token)
    with repo.handoff_attempt(completion, token):
        await repo.record_upload_completed(completion.clip_id, "local://saved.mp4", None, 100)
        await repo.mark_done(completion.clip_id)
    await repo.settle_handoff(completion.completion_id, token)
    result = FilterResult(
        detected_classes=["person"], confidence=0.95, model="yolo", sampled_frames=10
    )

    # When: A recheck runs outside the original processing attempt.
    await repo.record_clip_rechecked(
        completion.clip_id, result=result, prior_filter=None, reason="cleanup_cli", run_id="test"
    )

    # Then: Only the new detection was applied and the job remains settled.
    state = await repo.get_clip(completion.clip_id)
    assert state is not None and state.filter_result == result
    assert state.status == ClipStatus.DONE and state.storage_uri == "local://saved.mp4"
    assert await repo.claim_handoff(completion, uuid4()) == HandoffStatus.SETTLED


async def test_uninitialized_and_unknown_commit_are_distinct(
    stores: tuple[PostgresStateStore, EventStore],
    completion: Clip,
    postgres_dsn: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: A new owner has no engine, and a connected owner will lose one commit response.
    offline = ClipRepository(PostgresStateStore(postgres_dsn), NoopEventStore())
    repo = ClipRepository(*stores)
    token = uuid4()
    assert await offline.claim_handoff(completion, token) == HandoffStatus.UNAVAILABLE

    commit = Transaction.commit

    async def lose_reply(transaction: Transaction) -> None:
        await commit(transaction)
        raise ConnectionError("commit response lost")

    # When: Postgres commits but its driver loses the response.
    with monkeypatch.context() as patch:
        patch.setattr(Transaction, "commit", lose_reply)
        result = await repo.claim_handoff(completion, token)

    # Then: The caller must reconcile that same identity before starting processing.
    assert result == HandoffStatus.UNCERTAIN
    assert await repo.claim_handoff(completion, uuid4()) == HandoffStatus.BUSY
    assert await repo.claim_handoff(completion, token) == HandoffStatus.CLAIMED


async def test_ownership_holds_no_database_connection_during_provider_work(
    stores: tuple[PostgresStateStore, EventStore], completion: Clip
) -> None:
    # Given: A provider can run much longer than a database operation.
    repo = ClipRepository(*stores)
    token = uuid4()
    pool_events: list[str] = []

    def checkout(*args: object) -> None:
        pool_events.append("out")

    def checkin(*args: object) -> None:
        pool_events.append("in")

    event.listen(Engine, "checkout", checkout)
    event.listen(Engine, "checkin", checkin)
    try:
        # When: An owner is active between its upload start and completion.
        assert await repo.claim_handoff(completion, token) == HandoffStatus.CLAIMED
        with repo.handoff_attempt(completion, token):
            await repo.record_upload_started(completion.clip_id, "key", 1)
            await asyncio.sleep(0)

            # Then: The pool has received every connection used by admission and events.
            assert pool_events.count("out") == pool_events.count("in") > 0
    finally:
        event.remove(Engine, "checkout", checkout)
        event.remove(Engine, "checkin", checkin)


async def test_degraded_child_waits_for_confirmed_promotion_before_persisting(
    stores: tuple[PostgresStateStore, EventStore], completion: Clip
) -> None:
    # Given: A fresh publication runs before its owner can access Postgres.
    repo = ClipRepository(*stores)
    token = uuid4()
    promoted = asyncio.Event()

    async def upload() -> None:
        await promoted.wait()
        await repo.record_upload_completed(completion.clip_id, "local://saved.mp4", None, 10)

    with repo.handoff_attempt(completion, token, degraded=True) as attempt:
        await repo.initialize_clip(completion)
        child = asyncio.create_task(upload())

    # When: The runner attaches ownership to the already-active attempt.
    assert await repo.get_clip(completion.clip_id) is None
    assert await repo.claim_handoff(completion, token) == HandoffStatus.CLAIMED
    attempt.degraded = False
    promoted.set()
    await child

    # Then: The child inherited the shared context, and no unclaimed event landed.
    state = await repo.get_clip(completion.clip_id)
    assert state is not None and state.storage_uri == "local://saved.mp4"
    assert [evt.event_type for evt in await stores[1].get_events(completion.clip_id)] == [
        "upload_completed"
    ]


async def test_startup_connection_failure_recovers_without_replacing_repository(
    postgres_dsn: str, completion: Clip, clean_test_db: None
) -> None:
    # Given: Postgres cannot accept connections while the runtime starts.
    store = PostgresStateStore(postgres_dsn)
    token = uuid4()

    def unavailable(*args: object) -> None:
        raise ConnectionRefusedError("offline")

    event.listen(Engine, "do_connect", unavailable)
    try:
        assert not await store.initialize()
        events = create_event_store_for_postgres_state_store(store)
        repo = ClipRepository(store, events)
        assert await repo.claim_handoff(completion, token) == HandoffStatus.UNAVAILABLE
    finally:
        event.remove(Engine, "do_connect", unavailable)

    # When: The same repository can reach Postgres again.
    try:
        assert await repo.claim_handoff(completion, token) == HandoffStatus.CLAIMED
        with repo.handoff_attempt(completion, token):
            await repo.initialize_clip(completion)

        # Then: Admission and workflow event history work without restarting the process.
        assert await repo.get_clip(completion.clip_id) is not None
        assert len(await events.get_events(completion.clip_id)) == 1
    finally:
        await store.shutdown()


@pytest.mark.parametrize("missing_migration", [False, True])
async def test_api_deletion_commits_suppression_before_calling_storage(
    stores: tuple[PostgresStateStore, EventStore],
    completion: Clip,
    postgres_dsn: str,
    isolated_postgres_schema: str,
    missing_migration: bool,
) -> None:
    # Given: An uploaded recording and a storage backend that fails to delete.
    repo = ClipRepository(*stores)
    token = uuid4()
    await repo.claim_handoff(completion, token)
    with repo.handoff_attempt(completion, token):
        await repo.record_upload_completed(completion.clip_id, "local://saved.mp4", None, 10)
    if missing_migration:
        engine = postgres_support.create_scoped_async_engine(
            postgres_dsn, schema=isolated_postgres_schema
        )
        try:
            async with engine.begin() as conn:
                await conn.execute(text("DROP TABLE clip_handoffs"))
        finally:
            await engine.dispose()
    observed: list[HandoffStatus] = []

    async def remove(uri: str) -> None:
        observed.append(await repo.claim_handoff(completion, uuid4()))
        raise OSError("storage offline")

    # When: The actual API route marks the recording and then tries to delete storage.
    app = SimpleNamespace(repository=repo, storage=SimpleNamespace(delete=remove))
    with pytest.raises(APIError) as error:
        await delete_clip(completion.clip_id, app)

    # Then: A missing migration rolls the mark back. A storage failure retains suppression.
    state = await repo.get_clip(completion.clip_id)
    assert state is not None
    if missing_migration:
        assert error.value.error_code == APIErrorCode.CLIP_DELETE_MARK_FAILED
        assert state.status == ClipStatus.UPLOADED
        assert observed == []
        assert await repo.claim_handoff(completion, uuid4()) == HandoffStatus.UNAVAILABLE
    else:
        assert error.value.error_code == APIErrorCode.CLIP_STORAGE_DELETE_FAILED
        assert state.status == ClipStatus.DELETED
        assert observed == [HandoffStatus.DELETED]
        assert await repo.claim_handoff(completion, uuid4()) == HandoffStatus.DELETED
