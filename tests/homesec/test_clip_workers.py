"""Exercise clip preparation process ownership through real spawned workers."""

from __future__ import annotations

import asyncio
import multiprocessing
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Event
from typing import Any

import psutil
import pytest

from homesec.plugins import _clip_workers
from homesec.plugins._clip_workers import ClipJobCancelled, ClipWorkerPool, check_cancelled

WAIT_S = 10.0


def _wait_in_worker(started: Path, release: Path) -> None:
    started.write_text(str(os.getpid()))
    deadline = time.monotonic() + WAIT_S
    while not release.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("Test worker was not released")
        time.sleep(0.01)


def _hold_job(
    cancel: Connection, started: Path, release: Path, accepted: Path | None = None
) -> str:
    _wait_in_worker(started, release)
    check_cancelled(cancel)  # Reached after a stand-in for a native or model call.
    if accepted is not None:
        accepted.touch()
    return "prepared"


def _mark_job(cancel: Connection, started: Path) -> int:
    check_cancelled(cancel)
    started.touch()
    return os.getpid()


def _return_after_native_call(_cancel: Connection, started: Path, release: Path) -> str:
    _wait_in_worker(started, release)
    return "prepared"


def _pid_job(cancel: Connection) -> int:
    check_cancelled(cancel)
    assert multiprocessing.get_start_method() == "spawn"
    return os.getpid()


def _fail_job(cancel: Connection) -> None:
    check_cancelled(cancel)
    raise ValueError("unreadable clip")


def _crash_job(cancel: Connection, marker: Path) -> None:
    check_cancelled(cancel)
    marker.write_text(str(os.getpid()))
    os._exit(17)


async def _wait_for_file(path: Path) -> None:
    async def wait() -> None:
        while not path.exists() or not path.stat().st_size:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait(), WAIT_S)


def _track_submissions(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    submit = ProcessPoolExecutor.submit
    calls: list[str] = []

    def track(self: ProcessPoolExecutor, fn: Any, worker: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(worker.__name__)
        return submit(self, fn, worker, *args, **kwargs)

    monkeypatch.setattr(ProcessPoolExecutor, "submit", track)
    return calls


@pytest.mark.asyncio
async def test_waiting_and_cancelled_running_jobs_do_not_admit_replacement_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: One real worker blocked inside a model call while capacity is full.
    calls = _track_submissions(monkeypatch)
    started, release, accepted = (tmp_path / name for name in ("start", "release", "accept"))
    pool = ClipWorkerPool(1)
    running = asyncio.create_task(pool.run(_hold_job, started, release, accepted))
    waiting = asyncio.create_task(pool.run(_pid_job))
    replacement: asyncio.Task[int] | None = None
    try:
        await _wait_for_file(started)

        # When: A capacity waiter and the running caller cancel.
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        replacement = asyncio.create_task(pool.run(_pid_job))
        await asyncio.sleep(0)

        # Then: Neither waiter reached the executor while the model call remained live.
        assert calls == ["_hold_job"]
        release.touch()
        assert await asyncio.wait_for(replacement, WAIT_S) == int(started.read_text())
        assert calls == ["_hold_job", "_pid_job"]
        assert not accepted.exists()
    finally:
        release.touch()
        await pool.shutdown(WAIT_S)
        tasks = [running, waiting] if replacement is None else [running, waiting, replacement]
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_job_does_not_enter_work_after_worker_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A queued job and a real process held at its startup initializer.
    initializing, release, entered = (tmp_path / name for name in ("init", "release", "entered"))
    monkeypatch.setattr(
        _clip_workers,
        "ProcessPoolExecutor",
        partial(ProcessPoolExecutor, initializer=_wait_in_worker, initargs=(initializing, release)),
    )
    pool = ClipWorkerPool(1)
    job = asyncio.create_task(pool.run(_mark_job, entered))
    try:
        await _wait_for_file(initializing)

        # When: The caller cancels before the worker starts applying the job.
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
        release.touch()

        # Then: The worker can serve a later request, with no work done for the cancelled request.
        assert await asyncio.wait_for(pool.run(_pid_job), WAIT_S) == int(initializing.read_text())
        assert not entered.exists()
    finally:
        release.touch()
        await pool.shutdown(WAIT_S)
        await asyncio.gather(job, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelling_one_job_leaves_another_job_running(tmp_path: Path) -> None:
    # Given: Both workers entered separate jobs.
    paths = {name: tmp_path / name for name in ("first", "second", "finish1", "finish2", "accept1")}
    pool = ClipWorkerPool(2)
    first = asyncio.create_task(
        pool.run(_hold_job, paths["first"], paths["finish1"], paths["accept1"])
    )
    second = asyncio.create_task(pool.run(_hold_job, paths["second"], paths["finish2"]))
    try:
        await asyncio.gather(_wait_for_file(paths["first"]), _wait_for_file(paths["second"]))
        assert paths["first"].read_text() != paths["second"].read_text()

        # When: Only the first caller cancels.
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        paths["finish1"].touch()
        paths["finish2"].touch()

        # Then: The second result arrives and only the cancelled job discards its result.
        assert await asyncio.wait_for(second, WAIT_S) == "prepared"
        await pool.shutdown(WAIT_S)
        assert not paths["accept1"].exists()
    finally:
        paths["finish1"].touch()
        paths["finish2"].touch()
        await pool.shutdown(WAIT_S)
        await asyncio.gather(first, second, return_exceptions=True)


@pytest.mark.asyncio
async def test_regular_preparation_error_leaves_worker_available() -> None:
    # Given: A warm pool and the process identity of its only worker.
    pool = ClipWorkerPool(1)
    try:
        first = await asyncio.wait_for(pool.run(_pid_job), WAIT_S)

        # When: A preparation job raises an ordinary error.
        with pytest.raises(ValueError, match="unreadable clip"):
            await asyncio.wait_for(pool.run(_fail_job), WAIT_S)

        # Then: The failed attempt surfaces and the next job uses the same worker.
        assert await asyncio.wait_for(pool.run(_pid_job), WAIT_S) == first
    finally:
        await pool.shutdown(WAIT_S)


@pytest.mark.asyncio
async def test_broken_pool_retires_before_admitting_next_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A single worker and a barrier at the end of its public executor join.
    joined, release_join = Event(), Event()
    shutdown = ProcessPoolExecutor.shutdown
    calls = _track_submissions(monkeypatch)

    def pause_first_join(
        self: ProcessPoolExecutor, wait: bool = True, *, cancel_futures: bool = False
    ) -> None:
        shutdown(self, wait=wait, cancel_futures=cancel_futures)
        if not joined.is_set():
            joined.set()
            if not release_join.wait(WAIT_S):
                raise TimeoutError("Test join was not released")

    monkeypatch.setattr(ProcessPoolExecutor, "shutdown", pause_first_join)
    pool = ClipWorkerPool(1)
    marker = tmp_path / "crash"
    replacement: asyncio.Task[int] | None = None
    try:
        # When: A worker exits abruptly and the caller requests a later attempt.
        with pytest.raises(BrokenProcessPool):
            await asyncio.wait_for(pool.run(_crash_job, marker), WAIT_S)
        assert await asyncio.to_thread(joined.wait, WAIT_S)
        replacement = asyncio.create_task(pool.run(_pid_job))
        await asyncio.sleep(0)

        # Then: The failed job is never replayed and submission awaits completed retirement.
        assert calls == ["_crash_job"]
        release_join.set()
        pid = await asyncio.wait_for(replacement, WAIT_S)
        assert pid != int(marker.read_text())
        assert calls == ["_crash_job", "_pid_job"]
    finally:
        release_join.set()
        await pool.shutdown(WAIT_S)
        if replacement is not None:
            await asyncio.gather(replacement, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_cancelled", [False, True])
async def test_queued_shutdown_keeps_caller_cancellation_distinct(
    caller_cancelled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A queued job for which dispatch has not yet begun.
    submitted = asyncio.Event()
    pending: Future[int] = Future()

    class PendingExecutor:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def submit(self, *_args: Any) -> Future[int]:
            submitted.set()
            return pending

        def shutdown(self, **_kwargs: Any) -> None:
            pass

    monkeypatch.setattr(_clip_workers, "ProcessPoolExecutor", PendingExecutor)
    pool = ClipWorkerPool(1)
    job = asyncio.create_task(pool.run(_pid_job))
    await asyncio.wait_for(submitted.wait(), WAIT_S)
    if caller_cancelled:
        # Cancel the caller in the same loop turn that the executor is cancelled.
        pending.add_done_callback(lambda _done: job.cancel())

    # When: Shutdown can cancel the executor future before dispatching.
    await pool.shutdown(WAIT_S)

    # Then: Only an actual caller cancellation cancels the asyncio task.
    assert pending.cancelled()
    expected = asyncio.CancelledError if caller_cancelled else ClipJobCancelled
    with pytest.raises(expected):
        await asyncio.wait_for(job, WAIT_S)
    assert job.cancelled() is caller_cancelled


@pytest.mark.asyncio
async def test_broken_submission_keeps_pending_work_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: A pending job and an executor whose broken state is visible
    # before its manager thread has marked that previous job failed.
    submitted = asyncio.Event()
    pending: Future[int] = Future()
    shutdown_calls = []

    class BreakingExecutor:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def submit(self, *_args: Any) -> Future[int]:
            if submitted.is_set():
                raise BrokenProcessPool("Executor is broken")
            submitted.set()
            return pending

        def shutdown(self, *, wait: bool, cancel_futures: bool) -> None:
            shutdown_calls.append((wait, cancel_futures))

    monkeypatch.setattr(_clip_workers, "ProcessPoolExecutor", BreakingExecutor)
    pool = ClipWorkerPool(2)
    first = asyncio.create_task(pool.run(_pid_job))
    await asyncio.wait_for(submitted.wait(), WAIT_S)
    try:
        # When: A new submit detects a crash before the pending future settles.
        with pytest.raises(BrokenProcessPool, match="Executor is broken"):
            await pool.run(_pid_job)
        assert not pending.cancelled()
        pending.set_exception(BrokenProcessPool("Pending job lost its worker"))

        # Then: Both callers see failures and retirement lets the manager settle its own work.
        with pytest.raises(BrokenProcessPool, match="Pending job lost its worker"):
            await asyncio.wait_for(first, WAIT_S)
    finally:
        if not pending.done():
            pending.set_exception(BrokenProcessPool("Test cleanup"))
        await pool.shutdown(WAIT_S)
        await asyncio.gather(first, return_exceptions=True)
    assert shutdown_calls == [(True, False)]


@pytest.mark.asyncio
async def test_shutdown_times_out_without_losing_cleanup_ownership(tmp_path: Path) -> None:
    # Given: One live uninterruptible call and another caller waiting for capacity.
    started, release = tmp_path / "start", tmp_path / "release"
    pool = ClipWorkerPool(1)
    job = asyncio.create_task(pool.run(_return_after_native_call, started, release))
    waiting = asyncio.create_task(pool.run(_pid_job))
    try:
        await _wait_for_file(started)
        pid = int(started.read_text())

        # When: Plugin shutdown uses a wait budget shorter than the current native call.
        with pytest.raises(TimeoutError, match="unfinished work"):
            await asyncio.wait_for(pool.shutdown(0.05), 1.0)

        # Then: Admission is closed and the timed-out call remains owned until a real join.
        assert pool.closed
        with pytest.raises(RuntimeError, match="shut down"):
            await asyncio.wait_for(waiting, 1.0)
        assert psutil.pid_exists(pid)
        release.touch()
        with pytest.raises(ClipJobCancelled):
            await asyncio.wait_for(job, WAIT_S)
        await pool.shutdown(WAIT_S)
        assert not psutil.pid_exists(pid)
    finally:
        release.touch()
        await pool.shutdown(WAIT_S)
        await asyncio.gather(job, waiting, return_exceptions=True)


@pytest.mark.asyncio
async def test_repeated_jobs_release_parent_pipe_descriptors(tmp_path: Path) -> None:
    # Given: A warm spawned worker and the parent's steady descriptor count.
    pool = ClipWorkerPool(1)
    process = psutil.Process()
    try:
        worker = await asyncio.wait_for(pool.run(_mark_job, tmp_path / "warm"), WAIT_S)
        before = process.num_fds()

        # When: A series of calls transfer independent cancellation pipes.
        for index in range(24):
            assert (
                await asyncio.wait_for(pool.run(_mark_job, tmp_path / str(index)), WAIT_S) == worker
            )

        # Then: The same worker handled the calls, with no accumulating parent endpoints.
        assert process.num_fds() <= before + 1
    finally:
        await pool.shutdown(WAIT_S)


@pytest.mark.asyncio
async def test_process_group_stop_does_not_report_a_successful_job(tmp_path: Path) -> None:
    # Given: An independent Python runtime group running a spawned clip worker.
    started, release, accepted = (tmp_path / name for name in ("start", "release", "accept"))
    script = """
import asyncio
import sys
from pathlib import Path
from homesec.plugins._clip_workers import ClipWorkerPool
from tests.homesec.test_clip_workers import _hold_job

async def main():
    started, release, accepted = map(Path, sys.argv[1:])
    result = await ClipWorkerPool(1).run(_hold_job, started, release)
    accepted.write_text(result)

asyncio.run(main())
"""
    with subprocess.Popen(
        [sys.executable, "-c", script, str(started), str(release), str(accepted)],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as runtime:
        try:
            await _wait_for_file(started)

            # When: Runtime supervision sends SIGTERM to its owned process group.
            os.killpg(runtime.pid, signal.SIGTERM)

            # Then: The interrupted runtime exits without delivering a successful result.
            assert await asyncio.to_thread(runtime.wait, WAIT_S) == -signal.SIGTERM
            assert not accepted.exists()
        finally:
            if runtime.poll() is None:
                os.killpg(runtime.pid, signal.SIGKILL)
