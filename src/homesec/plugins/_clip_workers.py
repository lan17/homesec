"""Process ownership and cooperative cancellation for clip analysis plugins."""

from __future__ import annotations

import asyncio
import multiprocessing
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import Concatenate, ParamSpec, TypeVar, cast

_Params = ParamSpec("_Params")
_Result = TypeVar("_Result")


class ClipJobCancelled(RuntimeError):
    """A worker's result was abandoned by its owner."""


def check_cancelled(connection: Connection) -> None:
    """Check between native or model calls without consuming the cancellation signal."""
    if connection.poll():
        raise ClipJobCancelled("Clip work was cancelled")


def _run_job(
    worker: Callable[Concatenate[Connection, _Params], _Result],
    connection: Connection,
    /,
    *args: _Params.args,
    **kwargs: _Params.kwargs,
) -> _Result:
    with connection:
        check_cancelled(connection)
        result = worker(connection, *args, **kwargs)
        check_cancelled(connection)
        return result


@dataclass(eq=False)
class _Job:
    future: Future[object]
    reader: Connection
    writer: Connection
    cancelled: bool = False

    def cancel(self) -> None:
        if self.cancelled:
            return
        self.cancelled = True
        if not self.future.cancel() and not self.future.done():
            # One bounded message per job, with the read end still owned here.
            self.writer.send_bytes(b"")

    def close(self) -> None:
        self.writer.close()
        self.reader.close()


class ClipWorkerPool:
    """Own one lazy spawned generation on the plugin's event loop."""

    def __init__(self, max_workers: int) -> None:
        if max_workers < 1:
            raise ValueError("Clip worker capacity must be positive")
        self._max_workers = max_workers
        self._context = multiprocessing.get_context("spawn")
        self._changed = asyncio.Event()
        self._jobs: set[_Job] = set()
        self._executor: ProcessPoolExecutor | None = None
        self._retirement: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    async def run(
        self,
        worker: Callable[Concatenate[Connection, _Params], _Result],
        /,
        *args: _Params.args,
        **kwargs: _Params.kwargs,
    ) -> _Result:
        await self._wait_for_capacity()
        if self._executor is None:
            self._executor = ProcessPoolExecutor(
                max_workers=self._max_workers, mp_context=self._context
            )
        executor = self._executor
        reader, writer = self._context.Pipe(duplex=False)
        try:
            future = executor.submit(_run_job, worker, reader, *args, **kwargs)
        except BaseException as exc:
            writer.close()
            reader.close()
            if isinstance(exc, BrokenProcessPool):
                self._retire(executor, broken=True)
            raise

        job = _Job(cast("Future[object]", future), reader, writer)
        self._jobs.add(job)
        wrapped = asyncio.wrap_future(future)
        completion: asyncio.Future[_Result] = asyncio.get_running_loop().create_future()
        wrapped.add_done_callback(lambda done: self._settle(executor, job, done, completion))
        try:
            result = await asyncio.shield(completion)
        except asyncio.CancelledError:
            job.cancel()
            raise
        if job.cancelled:
            raise ClipJobCancelled("Clip work was cancelled")
        return result

    async def _wait_for_capacity(self) -> None:
        while not self._closed:
            if self._retirement is None:
                if len(self._jobs) < self._max_workers:
                    return
            elif self._retirement.done():
                self._retirement.result()
            # All changes run on this loop. There is no suspension between
            # checking admission and registering a job or waiting for a change.
            self._changed.clear()
            await self._changed.wait()
        raise RuntimeError("Clip worker pool has been shut down")

    def _settle(
        self,
        executor: ProcessPoolExecutor,
        job: _Job,
        done: asyncio.Future[_Result],
        completion: asyncio.Future[_Result],
    ) -> None:
        # The executor's cancellation is a job outcome. Only the caller's own
        # cancellation should cancel its task while awaiting this completion.
        error = (
            ClipJobCancelled("Clip work was cancelled") if done.cancelled() else done.exception()
        )
        job.close()
        self._jobs.remove(job)
        if isinstance(error, BrokenProcessPool):
            self._retire(executor, broken=True)
        self._changed.set()
        if error is None:
            completion.set_result(done.result())
        else:
            completion.set_exception(error)
            # A cancelled caller may no longer be awaiting this exception.
            completion.exception()

    def _retire(self, executor: ProcessPoolExecutor, *, broken: bool = False) -> None:
        if self._executor is not executor or self._retirement is not None:
            return
        # A broken executor reports the cause to each pending future. Let it
        # settle those futures instead of replacing the crash with cancellation.
        if not broken:
            for job in self._jobs:
                job.cancel()
        self._retirement = asyncio.create_task(
            asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=not broken)
        )
        self._retirement.add_done_callback(self._retired)

    def _retired(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled() and task.exception() is None:
            self._executor = None
            self._retirement = None
        self._changed.set()

    def close_admission(self) -> None:
        """Refuse new jobs before starting asynchronous cleanup."""
        self._closed = True
        self._changed.set()

    async def shutdown(self, timeout: float | None = None) -> None:
        """Stop admission and wait for retirement within the component's budget."""
        self.close_admission()
        if self._executor is None:
            return
        self._retire(self._executor)
        retirement = self._retirement
        if retirement is not None:
            try:
                await asyncio.wait_for(asyncio.shield(retirement), timeout)
            except asyncio.TimeoutError as exc:
                # The pool still owns its join task and live job endpoints.
                raise TimeoutError("Clip worker shutdown timed out with unfinished work") from exc
