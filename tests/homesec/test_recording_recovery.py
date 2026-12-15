"""Recording recovery at the filesystem, pipeline and Postgres boundaries."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from asyncpg.transaction import Transaction

from homesec.models.clip import Clip
from homesec.models.handoff import HandoffStatus
from homesec.pipeline import handoff
from homesec.pipeline.handoff import RecordingRecovery
from homesec.recordings import Recording, RecordingRoot, RecordingRoots
from homesec.repository.clip_repository import ClipRepository
from homesec.retention.pruner import LocalRetentionPruner
from homesec.state.postgres import NoopEventStore, PostgresStateStore
from tests.homesec.mocks import MockEventStore, MockStateStore
from tests.homesec.postgres_test_support import reset_store_tables


def publish(directory: Path, name: str, camera: str = "porch") -> Clip:
    path = directory / f"{name}.mp4"
    path.write_bytes(b"completed")
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return Clip(
        clip_id=name,
        local_path=path,
        camera_name=camera,
        source_backend="rtsp",
        completion_id=uuid4(),
        start_ts=start,
        end_ts=start + timedelta(seconds=5),
        duration_s=5,
    )


@pytest.fixture
async def repository(postgres_dsn: str) -> AsyncIterator[ClipRepository]:
    store = PostgresStateStore(postgres_dsn)
    assert await store.initialize()
    try:
        await reset_store_tables(store)
        yield ClipRepository(store, NoopEventStore())
    finally:
        await store.shutdown()


async def test_offline_recovery_makes_progress_across_batches_with_two_runtimes(
    tmp_path: Path, repository: ClipRepository
) -> None:
    # Given: Two offline cameras share a root with invalid, foreign and unfinished files.
    clips = {str(i): publish(tmp_path, str(i), "side" if i % 2 else "porch") for i in range(37)}
    (tmp_path / "store").mkdir()
    publish(tmp_path / "store", "copy")
    publish(tmp_path, "removed", "other")
    (tmp_path / "incomplete.mp4.partial").write_bytes(b"unfinished")
    (tmp_path / "empty.mp4").touch()
    (tmp_path / "link.mp4").symlink_to(clips["0"].local_path)
    (tmp_path / "legacy.mp4").write_bytes(b"legacy")
    (tmp_path / "invalid.mp4").write_bytes(b"bad")
    inspected: list[str] = []

    def inspect(path: Path) -> Clip | None:
        inspected.append(path.stem)
        if path.stem == "removed":
            return clips["0"].model_copy(
                update={"camera_name": "other", "local_path": path, "clip_id": "removed"}
            )
        if path.stem == "invalid":
            raise ValueError("Invalid envelope")
        return clips.get(path.stem)

    roots = RecordingRoots(
        [
            RecordingRoot(tmp_path / "missing", "missing", inspect),
            RecordingRoot(tmp_path, "side", inspect),
            RecordingRoot(tmp_path, "porch", inspect),
        ]
    )
    processed: list[Clip] = []
    running = 0
    peak = 0
    full = asyncio.Event()
    unblock = asyncio.Event()
    finished = asyncio.Event()

    async def process(file: Recording, _live: bool) -> None:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        if running == 4:
            full.set()
        await unblock.wait()
        processed.append(file.clip)
        running -= 1
        if len(processed) >= len(clips):
            finished.set()

    # When: Both runtimes scan and live callbacks compete for the same bounded slots.
    workers = [RecordingRecovery(roots, repository, 2, process) for _ in range(2)]
    for worker in workers:
        worker.start()
        worker.publish(clips["0"])
    try:
        await asyncio.wait_for(full.wait(), 10)
        for worker in workers:
            for clip in clips.values():
                worker.publish(clip)
        unblock.set()
        await asyncio.wait_for(finished.wait(), 15)
    finally:
        unblock.set()
        await asyncio.gather(*(worker.shutdown(2) for worker in workers))

    # Then: All original identities and times survive, with only one call per completion.
    assert peak == 4
    assert sorted(processed, key=lambda c: c.clip_id) == [clips[key] for key in sorted(clips)]
    assert set(inspected).isdisjoint({"copy", "link", "empty", "incomplete.mp4"})


def test_inspector_rejects_replaced_files_and_aliased_directories(tmp_path: Path) -> None:
    # Given: A reader observes the old envelope as the file is replaced.
    clip = publish(tmp_path, "capture")
    alias = tmp_path / "link"
    alias.symlink_to(tmp_path, target_is_directory=True)

    def replace(path: Path) -> Clip:
        other = publish(tmp_path, "replacement")
        other.local_path.replace(path)
        return clip

    # When: Both a changed file and a directory symlink are considered.
    roots = RecordingRoots([RecordingRoot(tmp_path, "porch", replace)])
    linked = RecordingRoots([RecordingRoot(alias, "porch", replace)])

    # Then: Neither can be admitted.
    with pytest.raises(ValueError, match="changed"):
        roots.inspect(clip.local_path)
    assert list(linked.batches()) == []


class FaultRepository(ClipRepository):
    """Inject lost replies and outage sequences at the persistence boundary."""

    def __init__(self, *statuses: HandoffStatus) -> None:
        super().__init__(MockStateStore(), MockEventStore())
        self.statuses = list(statuses)
        self.claims: list[tuple[str, UUID]] = []
        self.receipts: list[UUID] = []
        self.release = asyncio.Event()
        self.settled = asyncio.Event()
        self.claimed = asyncio.Event()
        self.renewed = asyncio.Event()
        self.online = True
        self.lose_lease = False
        self.lose_receipt = False

    async def claim_handoff(self, clip: Clip, token: UUID, *, lease_s: float = 60) -> HandoffStatus:
        self.claims.append((clip.clip_id, token))
        if self.statuses:
            return self.statuses.pop(0)
        if not self.online:
            return HandoffStatus.UNAVAILABLE
        if token in self.receipts and self.settled.is_set():
            return HandoffStatus.SETTLED
        self.claimed.set()
        return HandoffStatus.CLAIMED

    async def renew_handoff(
        self, completion_id: UUID, token: UUID, *, lease_s: float = 60
    ) -> HandoffStatus:
        self.renewed.set()
        return HandoffStatus.LOST if self.lose_lease else HandoffStatus.CLAIMED

    async def settle_handoff(self, completion_id: UUID, token: UUID) -> HandoffStatus:
        self.receipts.append(token)
        if self.lose_receipt and len(self.receipts) == 1:
            self.statuses.append(HandoffStatus.BUSY)
            return HandoffStatus.UNCERTAIN
        self.settled.set()
        return HandoffStatus.SETTLED

    async def release_handoff(
        self, completion_id: UUID, token: UUID, *, retry_s: float = 10
    ) -> HandoffStatus:
        self.release.set()
        return HandoffStatus.RELEASED


async def test_uncertain_claim_cannot_downgrade_and_receipt_retry_skips_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A live claim loses its reply, followed by an outage and a lost receipt.
    monkeypatch.setattr(handoff, "_RETRY_INTERVAL", 0.01)
    clip = publish(tmp_path, "capture")
    roots = RecordingRoots([RecordingRoot(tmp_path, "porch", lambda path: clip)])
    repo = FaultRepository(HandoffStatus.UNCERTAIN, HandoffStatus.UNAVAILABLE)
    repo.lose_receipt = True
    calls: list[int] = []

    async def process(file: Recording, _live: bool) -> None:
        calls.append(len(repo.claims))

    # When: Filesystem reconciliation retries both uncertain writes.
    worker = RecordingRecovery(roots, repo, 1, process)
    worker.publish(clip)
    worker.start()
    try:
        await asyncio.wait_for(repo.settled.wait(), 3)
    finally:
        await worker.shutdown(1)

    # Then: Only authoritative admission starts providers, under one stable token.
    assert calls == [3]
    assert len(repo.receipts) == 2
    assert {token for _, token in repo.claims} == set(repo.receipts) == {repo.receipts[0]}


async def test_outage_keeps_fresh_work_live_and_coalesces_on_reconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: The database is offline when a new completion joins a historical file.
    monkeypatch.setattr(handoff, "_RETRY_INTERVAL", 0.01)
    monkeypatch.setattr(handoff, "_SCAN_INTERVAL", 0.01)
    live, old = publish(tmp_path, "live"), publish(tmp_path, "old")
    roots = RecordingRoots(
        [RecordingRoot(tmp_path, "porch", lambda p: live if p.stem == "live" else old)]
    )
    repo = FaultRepository()
    repo.online = False
    calls: list[str] = []
    started, restored, replayed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def process(file: Recording, _live: bool) -> None:
        calls.append(file.clip.clip_id)
        if file.clip == live:
            started.set()
            await restored.wait()
        else:
            replayed.set()

    # When: The original operation spans the outage and a second callback.
    worker = RecordingRecovery(roots, repo, 2, process)
    worker.publish(live)
    worker.start()
    try:
        await asyncio.wait_for(started.wait(), 3)
        worker.publish(live)

        async def historical_checked() -> None:
            while not any(name == "old" for name, _ in repo.claims):
                await asyncio.sleep(0.01)

        await asyncio.wait_for(historical_checked(), 3)
        assert calls == ["live"] and not repo.receipts
        repo.online = True
        await asyncio.wait_for(replayed.wait(), 3)
    finally:
        restored.set()
        await worker.shutdown(1)

    # Then: No new recording was needed and the live attempt ran exactly once.
    assert calls == ["live", "old"]
    assert len(repo.receipts) == 2


@pytest.mark.parametrize("failure", ["exception", "lease_loss"])
async def test_interruption_releases_instead_of_acknowledging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    # Given: A failing provider or an owner that will lose renewal.
    monkeypatch.setattr(handoff, "_LEASE_SECONDS", 0.06)
    clip = publish(tmp_path, "capture")
    roots = RecordingRoots([RecordingRoot(tmp_path, "porch", lambda p: clip)])
    repo = FaultRepository()
    repo.lose_lease = failure == "lease_loss"
    next_stage: list[str] = []

    async def process(file: Recording, _live: bool) -> None:
        if failure == "exception":
            raise RuntimeError("interrupted")
        await asyncio.Event().wait()
        next_stage.append("notify")

    # When: Work is interrupted before a handled terminal result.
    worker = RecordingRecovery(roots, repo, 1, process)
    worker.publish(clip)
    try:
        await asyncio.wait_for(repo.release.wait(), 3)
    finally:
        await worker.shutdown(1)

    # Then: No subsequent stages start and a restart can resume the file.
    assert not next_stage and not repo.receipts
    assert clip.local_path.exists()


@pytest.mark.parametrize(
    "storage",
    ["same", "hardlink", "missing", "truncated", "separate", "replaced", "conflict", "denied"],
)
async def test_retention_requires_current_receipt_identity_and_separate_object(
    tmp_path: Path, repository: ClipRepository, storage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A native product snapshot says DONE before the processing owner has settled.
    clip = publish(tmp_path, "capture")
    assert clip.completion_id is not None
    token = uuid4()
    stored = tmp_path / "stored"
    if storage == "same":
        stored = clip.local_path
    elif storage == "hardlink":
        stored.hardlink_to(clip.local_path)
    elif storage == "truncated":
        stored.write_bytes(b"part")
    elif storage != "missing":
        stored.write_bytes(clip.local_path.read_bytes())
    assert await repository.claim_handoff(clip, token) == HandoffStatus.CLAIMED
    with repository.handoff_attempt(clip, token):
        await repository.record_upload_completed(clip.clip_id, f"local:{stored}", None, 10)
        await repository.mark_done(clip.clip_id)
    observed = clip
    roots = RecordingRoots([RecordingRoot(tmp_path, "porch", lambda p: observed)])
    pruner = LocalRetentionPruner(
        repository=repository, recordings=roots, local_clip_dirs=[tmp_path], max_local_size_bytes=0
    )

    # When: Retention runs against an active owner and then a confirmed terminal receipt.
    active = await pruner.prune_once(reason="active")
    assert active.blocked_over_limit and not active.reclaimed_bytes and clip.local_path.exists()
    assert await repository.settle_handoff(clip.completion_id, token) == HandoffStatus.SETTLED
    if storage == "replaced":
        observed = publish(tmp_path, "capture")
    elif storage == "conflict":
        observed = clip.model_copy(update={"duration_s": 8})
    elif storage == "denied":

        def deny_unlink(path: Path) -> None:
            raise PermissionError

        monkeypatch.setattr(Path, "unlink", deny_unlink)
    summary = await pruner.prune_once(reason="settled")

    # Then: Reclaim bytes only on confirmed removal of a separate capture copy.
    removed = storage == "separate"
    assert summary.deleted_files == int(removed)
    assert summary.delete_errors == int(storage == "denied")
    assert summary.blocked_over_limit is not removed
    assert summary.reclaimed_bytes == (len(b"completed") if removed else 0)
    assert clip.local_path.exists() is not removed


@pytest.mark.parametrize("lose_copy_reply", [False, True])
async def test_copy_seen_before_canonical_path_cannot_starve_recovery(
    tmp_path: Path,
    repository: ClipRepository,
    monkeypatch: pytest.MonkeyPatch,
    lose_copy_reply: bool,
) -> None:
    # Given: Postgres has a recoverable ownerless recording and its copy scans first.
    original = publish(tmp_path, "capture")
    assert original.completion_id is not None
    token = uuid4()
    assert await repository.claim_handoff(original, token) == HandoffStatus.CLAIMED
    await repository.release_handoff(original.completion_id, token, retry_s=0)
    copied = tmp_path / "copy"
    copied.mkdir()
    (copied / original.local_path.name).write_bytes(original.local_path.read_bytes())

    def read(path: Path) -> Clip:
        return original.model_copy(update={"local_path": path})

    roots = RecordingRoots([RecordingRoot(p, "porch", read) for p in (copied, tmp_path)])
    calls: list[Clip] = []
    found = asyncio.Event()

    async def process(file: Recording, _live: bool) -> None:
        calls.append(file.clip)
        found.set()

    commit = Transaction.commit

    async def lose_first_reply(transaction: Transaction) -> None:
        monkeypatch.setattr(Transaction, "commit", commit)
        await commit(transaction)
        raise ConnectionError("copy claim reply lost")

    # When: The copy's claim is refused, possibly losing its response.
    if lose_copy_reply:
        monkeypatch.setattr(Transaction, "commit", lose_first_reply)
    worker = RecordingRecovery(roots, repository, 2, process)
    worker.start()
    try:
        await asyncio.wait_for(found.wait(), 3)
    finally:
        await worker.shutdown(1)

    # Then: Only the canonical path was delivered on the first pass.
    assert calls == [original]


@pytest.mark.parametrize(
    "known", [HandoffStatus.DELETED, HandoffStatus.SETTLED, HandoffStatus.BUSY]
)
async def test_delayed_live_callback_does_not_override_known_receipt_during_outage(
    tmp_path: Path, known: HandoffStatus
) -> None:
    # Given: The file becomes visible before Python receives its completion hint.
    clip = publish(tmp_path, "capture")
    roots = RecordingRoots([RecordingRoot(tmp_path, "porch", lambda path: clip)])
    repo = FaultRepository(known)
    calls: list[str] = []

    async def process(file: Recording, _live: bool) -> None:
        calls.append(file.clip.clip_id)

    worker = RecordingRecovery(roots, repo, 1, process)
    worker.start()

    async def first_observation() -> None:
        while not repo.claims:
            await asyncio.sleep(0.01)

    # When: The database goes offline before the source reports the same UUID.
    try:
        await asyncio.wait_for(first_observation(), 3)
        repo.online = False
        worker.publish(clip)
    finally:
        await worker.shutdown(1)

    # Then: The same runtime does not start unclaimed work for a known receipt.
    assert len(repo.claims) == 2 and not calls


async def test_copy_cannot_replace_unconfirmed_receipt_after_outage(tmp_path: Path) -> None:
    # Given: A live run finished offline. Its copy comes first in the next scan.
    original = publish(tmp_path, "capture")
    copied = tmp_path / "backup"
    copied.mkdir()
    (copied / original.local_path.name).write_bytes(original.local_path.read_bytes())

    def read(path: Path) -> Clip:
        return original.model_copy(update={"local_path": path})

    roots = RecordingRoots([RecordingRoot(p, "porch", read) for p in (copied, tmp_path)])
    repo = FaultRepository(HandoffStatus.UNAVAILABLE, HandoffStatus.UNAVAILABLE)
    calls: list[Clip] = []

    async def process(file: Recording, _live: bool) -> None:
        calls.append(file.clip)

    worker = RecordingRecovery(roots, repo, 2, process)
    worker.publish(original)

    async def offline_attempt_finished() -> None:
        while len(repo.claims) < 2:
            await asyncio.sleep(0.01)

    # When: The database comes back and the copy is seen before the original.
    try:
        await asyncio.wait_for(offline_attempt_finished(), 3)
        worker.start()
        await asyncio.wait_for(repo.settled.wait(), 3)
    finally:
        await worker.shutdown(1)

    # Then: Reconcile the original token without repeating provider effects.
    assert calls == [original]
    assert repo.receipts == [repo.claims[0][1]]


async def test_copy_of_running_recording_does_not_block_other_roots(tmp_path: Path) -> None:
    # Given: A slow recording, its duplicate and unrelated work in scan order.
    primary, mirror, other = (tmp_path / name for name in ("primary", "mirror", "other"))
    for directory in (primary, mirror, other):
        directory.mkdir()
    slow = publish(primary, "slow")
    (mirror / slow.local_path.name).write_bytes(slow.local_path.read_bytes())
    ready = publish(other, "ready")

    def read(path: Path) -> Clip:
        return ready if path == ready.local_path else slow.model_copy(update={"local_path": path})

    roots = RecordingRoots([RecordingRoot(p, "porch", read) for p in (primary, mirror, other)])
    release, delivered = asyncio.Event(), asyncio.Event()
    calls: list[Clip] = []

    async def process(file: Recording, _live: bool) -> None:
        calls.append(file.clip)
        if file.clip == slow:
            await release.wait()
        else:
            delivered.set()

    # When: A second slot is available while the first attempt is blocked.
    worker = RecordingRecovery(roots, FaultRepository(), 2, process)
    worker.start()
    try:
        await asyncio.wait_for(delivered.wait(), 2)
    finally:
        release.set()
        await worker.shutdown(1)

    # Then: The second slot processed unrelated work without waiting for the first.
    assert calls == [slow, ready]


def test_loop_in_one_recording_root_does_not_abort_the_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A directory starts looping after configuration, as reported by Python <=3.12.
    broken = tmp_path / "broken"
    broken.mkdir()
    healthy = publish(tmp_path, "healthy")
    roots = RecordingRoots(
        [RecordingRoot(p, "porch", lambda _: healthy) for p in (broken, tmp_path)]
    )
    resolve = Path.resolve

    def resolve_path(path: Path, strict: bool = False) -> Path:
        if path == broken:
            raise RuntimeError("Symlink loop")
        return resolve(path, strict=strict)

    # When: Recovery enumerates both roots.
    monkeypatch.setattr(Path, "resolve", resolve_path)
    paths = [path for batch in roots.batches() for path in batch]

    # Then: The healthy root is still scanned in this pass.
    assert paths == [healthy.local_path]


@pytest.mark.parametrize("race", ["reply_lost", "already_removed"])
async def test_retention_counts_unlink_even_when_guard_cannot_confirm(
    tmp_path: Path, repository: ClipRepository, monkeypatch: pytest.MonkeyPatch, race: str
) -> None:
    # Given: Two settled recordings, with space for exactly one local copy.
    clips = {name: publish(tmp_path, name) for name in ("first", "second")}
    for clip in clips.values():
        token = uuid4()
        assert clip.completion_id is not None
        assert await repository.claim_handoff(clip, token) == HandoffStatus.CLAIMED
        with repository.handoff_attempt(clip, token):
            await repository.record_upload_completed(
                clip.clip_id, f"remote:{clip.clip_id}", None, 1
            )
            await repository.mark_done(clip.clip_id)
        assert await repository.settle_handoff(clip.completion_id, token) == HandoffStatus.SETTLED
    first, second = clips["first"].local_path, clips["second"].local_path

    def inspect(path: Path) -> Clip:
        if path == first and race == "already_removed":
            path.unlink()
        return clips[path.stem]

    roots = RecordingRoots([RecordingRoot(tmp_path, "porch", inspect)])
    size = first.stat().st_size
    pruner = LocalRetentionPruner(
        repository=repository,
        recordings=roots,
        local_clip_dirs=[tmp_path],
        max_local_size_bytes=size,
    )
    commit = Transaction.commit

    async def lose_reply(transaction: Transaction) -> None:
        await commit(transaction)
        if not first.exists():
            raise ConnectionError("lost database reply after unlink")

    # When: The first file is gone before the database guard finishes.
    with monkeypatch.context() as patch:
        if race == "reply_lost":
            patch.setattr(Transaction, "commit", lose_reply)
        summary = await pruner.prune_once(reason="test")

    # Then: The first deletion reached the cap, so the newer file must survive.
    assert not first.exists() and second.exists()
    assert summary.deleted_files == int(race == "reply_lost")
    assert summary.skipped_missing_race == int(race == "already_removed")
    assert summary.reclaimed_bytes == size
    assert not summary.blocked_over_limit


async def test_finished_attempt_can_confirm_receipt_while_inspector_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: The live attempt finished during an outage and its inspector is now offline.
    monkeypatch.setattr(handoff, "_RETRY_INTERVAL", 0.02)
    clip = publish(tmp_path, "capture")
    repo = FaultRepository(HandoffStatus.UNAVAILABLE, HandoffStatus.UNAVAILABLE)
    calls: list[Clip] = []

    def inspect(path: Path) -> Clip:
        if calls:
            raise TimeoutError("inspector unavailable")
        return clip

    async def process(file: Recording, _live: bool) -> None:
        calls.append(file.clip)

    # When: Postgres returns before media inspection does.
    worker = RecordingRecovery(
        RecordingRoots([RecordingRoot(tmp_path, "porch", inspect)]), repo, 1, process
    )
    worker.publish(clip)
    try:
        await asyncio.wait_for(repo.settled.wait(), 2)
    finally:
        await worker.shutdown(1)

    # Then: The timer confirms the original attempt without another provider call.
    assert calls == [clip]
    assert repo.receipts == [repo.claims[0][1]]
