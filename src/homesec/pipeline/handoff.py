"""Bounded admission and recovery of self-describing recording files."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from uuid import UUID, uuid4

from homesec.models.clip import Clip
from homesec.models.handoff import HandoffAttempt, HandoffStatus
from homesec.recordings import FileIdentity, Recording, RecordingRoots
from homesec.repository.clip_repository import ClipRepository

logger = logging.getLogger(__name__)
_SCAN_INTERVAL = 30.0
_LEASE_SECONDS = 60.0
_RETRY_INTERVAL = 5.0


@dataclass
class _Attempt:
    clip: Clip
    live: bool
    token: UUID
    unconfirmed: bool = False
    finished: bool = False
    processing: asyncio.Future[None] | None = None
    owner: HandoffAttempt | None = None
    identity: FileIdentity | None = None


class RecordingRecovery:
    """One active attempt per completion in this runtime, fenced across processes by Postgres."""

    def __init__(
        self,
        roots: RecordingRoots,
        repository: ClipRepository,
        capacity: int,
        process: Callable[[Recording, bool], Awaitable[None]],
    ) -> None:
        self._roots = roots
        self._repository = repository
        self._capacity = capacity
        self._process = process
        self._active: dict[UUID, _Attempt] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        # Cache ambiguous claims and completed runs only. Eviction or restart
        # falls back to the final MP4 and the database's durable receipt.
        self._pending: dict[UUID, _Attempt] = {}
        # A final file can be scanned before the source reports it. A delayed
        # callback must not downgrade a known result during a subsequent outage.
        self._observed: dict[UUID, None] = {}
        self._retry: asyncio.TimerHandle | None = None
        self._wake = asyncio.Event()
        self._space = asyncio.Event()
        self._stopping = False
        self._aborting = False
        self._scanner: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._scanner = asyncio.create_task(self._scan())

    def publish(self, clip: Clip) -> None:
        """Called on the processing loop. Capture never waits for capacity or Postgres."""
        path = self._roots.canonical_path(clip.local_path)
        clip = clip.model_copy(update={"local_path": path})
        self._submit(clip, live=True)
        active = self._active.get(clip.completion_id) if clip.completion_id else None
        if active is None or active.clip != clip:
            self._wake.set()

    def _submit(self, clip: Clip, *, live: bool, file: Recording | None = None) -> None:
        key = clip.completion_id
        if self._stopping or key is None:
            return
        active = self._active.get(key)
        if active is not None:
            if live and active.clip == clip:
                active.live = True
            return
        if len(self._active) >= self._capacity:
            return
        attempt = self._pending.get(key)
        if attempt is not None and attempt.clip == clip:
            self._pending.pop(key)
        elif attempt is not None and attempt.finished:
            # A copy must not displace a finished run awaiting its receipt.
            return
        else:
            # An uncertain claim on a copy may have been refused. Allow the
            # canonical path to claim, but never downgrade to unowned work.
            attempt = _Attempt(clip, live, uuid4(), unconfirmed=attempt is not None)
        self._active[key] = attempt
        task = asyncio.create_task(self._deliver(key, attempt, file))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _scan(self) -> None:
        while not self._stopping:
            self._wake.clear()
            try:
                batches = self._roots.batches()
                while not self._stopping:
                    paths = await asyncio.to_thread(next, batches, None)
                    if paths is None:
                        break
                    for path in paths:
                        while len(self._active) >= self._capacity and not self._stopping:
                            self._space.clear()
                            await self._space.wait()
                        if self._stopping:
                            return
                        try:
                            file = await asyncio.to_thread(self._roots.inspect, path)
                        except Exception as exc:
                            logger.warning(
                                "Cannot inspect recording %s: %s", path, type(exc).__name__
                            )
                            continue
                        if file is not None:
                            # A copy observed first may be refused because only the
                            # canonical path can be claimed. Never drop the latter.
                            key = file.clip.completion_id
                            while (
                                key
                                and (active := self._active.get(key))
                                and active.clip != file.clip
                                and active.processing is None
                                and not active.finished
                            ):
                                if self._stopping:
                                    return
                                self._space.clear()
                                await self._space.wait()
                            self._submit(file.clip, live=False, file=file)
            except Exception:
                logger.exception("Recording reconciliation failed")
            if self._stopping:
                return
            try:
                await asyncio.wait_for(self._wake.wait(), _SCAN_INTERVAL)
            except asyncio.TimeoutError:
                pass

    async def _deliver(self, key: UUID, attempt: _Attempt, file: Recording | None) -> None:
        clip = attempt.clip
        try:
            if attempt.finished:
                # This run already validated the recording and drained its providers.
                # A receipt retry needs only its original identity and token.
                await self._acknowledge(key, attempt, claim_required=True)
                return
            if file is None:
                file = await asyncio.to_thread(self._roots.inspect, clip.local_path)
            if file is None or file.clip != clip or not file.identity.matches(clip.local_path):
                logger.warning("Recording changed before admission: %s", clip.clip_id)
                return
            status = await self._claim(attempt)
            degraded = (
                status == HandoffStatus.UNAVAILABLE
                and attempt.live
                and not attempt.unconfirmed
                and key not in self._observed
            )
            if status != HandoffStatus.UNAVAILABLE or degraded:
                self._observed[key] = None
                if len(self._observed) > max(32, self._capacity):
                    self._observed.pop(next(iter(self._observed)))
            if status == HandoffStatus.UNCERTAIN or (
                status in (HandoffStatus.UNAVAILABLE, HandoffStatus.BUSY)
                and attempt.unconfirmed
                and key not in self._pending
            ):
                self._remember(key, attempt)
                return
            if status in (
                HandoffStatus.CLAIMED,
                HandoffStatus.SETTLED,
                HandoffStatus.DELETED,
            ):
                self._pending.pop(key, None)
            if not degraded and status != HandoffStatus.CLAIMED:
                if status in (HandoffStatus.CONFLICT, HandoffStatus.UNAVAILABLE):
                    logger.warning("Recording admission %s: %s", status, clip.clip_id)
                return
            if self._aborting:
                if status == HandoffStatus.CLAIMED:
                    await self._repository.release_handoff(key, attempt.token)
                return
            degraded = await self._run(key, attempt, file, degraded)
            attempt.finished = True
            await self._acknowledge(key, attempt, claim_required=degraded)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Recording delivery interrupted: %s", clip.clip_id)
        finally:
            self._active.pop(key, None)
            self._space.set()

    def _remember(self, key: UUID, attempt: _Attempt) -> None:
        attempt.unconfirmed = True
        self._pending[key] = attempt
        if len(self._pending) > self._capacity:
            self._pending.pop(next(iter(self._pending)))
        self._schedule_retry()
        logger.warning("Recording awaiting confirmation: %s", attempt.clip.clip_id)

    def _schedule_retry(self) -> None:
        if self._pending and self._retry is None and not self._stopping:
            self._retry = asyncio.get_running_loop().call_later(
                _RETRY_INTERVAL, self._retry_pending
            )

    def _retry_pending(self) -> None:
        # A long directory pass must not delay confirming a finished run.
        self._retry = None
        for attempt in list(self._pending.values()):
            self._submit(attempt.clip, live=False)
        self._schedule_retry()

    async def _claim(self, attempt: _Attempt) -> HandoffStatus:
        return await self._repository.claim_handoff(
            attempt.clip, attempt.token, lease_s=_LEASE_SECONDS
        )

    async def check_provider_start(self, clip: Clip) -> None:
        """Check after semaphore waits and backoff, immediately before each external call."""
        key = clip.completion_id
        if key is None:
            return
        attempt = self._active.get(key)
        if attempt is None or attempt.owner is None or self._aborting:
            raise asyncio.CancelledError
        if not attempt.owner.degraded:
            status = await self._repository.renew_handoff(
                key, attempt.token, lease_s=_LEASE_SECONDS
            )
            if status != HandoffStatus.CLAIMED:
                logger.warning(
                    "Recording ownership lost before stage: %s (%s)", clip.clip_id, status
                )
                attempt.owner = None
        if self._aborting or attempt.owner is None:
            raise asyncio.CancelledError
        if attempt.identity is None or not attempt.identity.matches(clip.local_path):
            logger.warning("Recording changed before stage: %s", clip.clip_id)
            attempt.owner = None
            raise asyncio.CancelledError

    async def _run(self, key: UUID, attempt: _Attempt, file: Recording, degraded: bool) -> bool:
        token = attempt.token
        clip = attempt.clip
        if not file.identity.matches(clip.local_path):
            await self._repository.release_handoff(key, token)
            raise ValueError("Recording changed while claiming ownership")
        with self._repository.handoff_attempt(clip, token, degraded=degraded) as owner:
            attempt.owner = owner
            attempt.identity = file.identity
            processing = asyncio.ensure_future(self._process(file, attempt.live))
        attempt.processing = processing
        # A duplicate path only needs to wait for admission, never for providers.
        self._space.set()
        try:
            while not processing.done():
                interval = _RETRY_INTERVAL if degraded else _LEASE_SECONDS / 3
                done, _ = await asyncio.wait([processing], timeout=interval)
                if done:
                    break
                if degraded:
                    status = await self._claim(attempt)
                    if status == HandoffStatus.UNAVAILABLE:
                        continue
                    degraded = False
                else:
                    status = await self._repository.renew_handoff(
                        key, token, lease_s=_LEASE_SECONDS
                    )
                if status != HandoffStatus.CLAIMED:
                    raise RuntimeError(f"Recording ownership lost: {status}")
                owner.degraded = False
            await processing
            return degraded
        except BaseException:
            attempt.owner = None
            if not self._aborting:
                processing.cancel()
            await asyncio.gather(processing, return_exceptions=True)
            await self._repository.release_handoff(key, token)
            raise
        finally:
            attempt.processing = None
            attempt.owner = None
            attempt.identity = None

    async def _acknowledge(self, key: UUID, attempt: _Attempt, *, claim_required: bool) -> None:
        if claim_required:
            status = await self._claim(attempt)
            if status != HandoffStatus.CLAIMED:
                if status in (
                    HandoffStatus.UNCERTAIN,
                    HandoffStatus.UNAVAILABLE,
                    HandoffStatus.BUSY,
                ):
                    self._remember(key, attempt)
                elif status == HandoffStatus.CONFLICT:
                    logger.warning("Recording receipt conflict: %s", attempt.clip.clip_id)
                return
        status = await self._repository.settle_handoff(key, attempt.token)
        if status in (HandoffStatus.UNAVAILABLE, HandoffStatus.UNCERTAIN):
            self._remember(key, attempt)
        elif status not in (HandoffStatus.SETTLED, HandoffStatus.DELETED):
            logger.warning("Recording settlement %s: %s", status, attempt.clip.clip_id)

    async def shutdown(self, timeout: float) -> None:
        self._stopping = True
        if self._retry is not None:
            self._retry.cancel()
        self._wake.set()
        self._space.set()
        try:
            if self._scanner is not None:
                await self._scanner
            if self._tasks:
                await asyncio.wait(self._tasks, timeout=timeout)
        finally:
            # Stop initiating stages. Leave the owner task renewing the lease
            # until already submitted provider work has actually drained.
            self._aborting = True
            for attempt in self._active.values():
                if attempt.processing is not None and not attempt.processing.done():
                    attempt.processing.cancel()
            if self._tasks:
                await asyncio.wait(self._tasks)
