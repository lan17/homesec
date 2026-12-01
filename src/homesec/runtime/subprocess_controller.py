"""Runtime controller that supervises runtime as a subprocess."""

from __future__ import annotations

import asyncio
import errno
import logging
import os
import shutil
import signal
import socket
import sys
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from homesec.models.config import WebRTCPreviewConfig
from homesec.models.preview import (
    PreviewAnswer,
    PreviewOffer,
    PreviewSessionAction,
    PreviewSessionRefusal,
)
from homesec.models.talk import CameraTalkStatus, TalkInputFormat, TalkRefusalReason, TalkState
from homesec.runtime.controller import RuntimeController
from homesec.runtime.errors import (
    PreviewCameraNotFoundError,
    PreviewRuntimeUnavailableError,
    TalkCameraNotFoundError,
    TalkRuntimeUnavailableError,
    TalkStreamOpenRefused,
    sanitize_runtime_error,
)
from homesec.runtime.models import (
    CameraPreviewStartRefusal,
    CameraPreviewStatus,
    CameraPreviewStopResult,
    CameraTalkSessionPrepared,
    CameraTalkStartRefusal,
    CameraTalkStopResult,
    ManagedRuntime,
    PreviewRefusalReason,
    PreviewState,
    RuntimeCameraStatus,
    RuntimeTalkStream,
    config_signature,
    preview_error_status,
)
from homesec.runtime.subprocess_protocol import (
    WorkerCommand,
    WorkerCommandErrorCode,
    WorkerCommandResult,
    WorkerCommandType,
    WorkerEvent,
    WorkerEventType,
    WorkerPreviewStatusPayload,
    WorkerTalkStatusPayload,
)

if TYPE_CHECKING:
    from homesec.models.config import Config

logger = logging.getLogger(__name__)


class _WorkerEventProtocol(asyncio.DatagramProtocol):
    """Parses worker datagrams into typed events."""

    def __init__(
        self,
        queue: asyncio.Queue[WorkerEvent],
        *,
        generation: int,
        correlation_id: str,
    ) -> None:
        self._queue = queue
        self._generation = generation
        self._correlation_id = correlation_id

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        _ = addr
        try:
            payload = data.decode("utf-8")
            event = WorkerEvent.model_validate_json(payload)
        except Exception as exc:
            logger.error("Dropped invalid runtime worker datagram: %s", exc, exc_info=True)
            return

        if event.generation != self._generation:
            logger.warning(
                "Dropped worker event with mismatched generation: expected=%d got=%d",
                self._generation,
                event.generation,
            )
            return
        if event.correlation_id != self._correlation_id:
            logger.warning(
                "Dropped worker event with mismatched correlation id: expected=%s got=%s",
                self._correlation_id,
                event.correlation_id,
            )
            return
        self._queue.put_nowait(event)


@dataclass(slots=True)
class SubprocessRuntimeHandle:
    """Controller-managed runtime handle for a subprocess generation."""

    generation: int
    config: Config
    config_signature: str
    correlation_id: str
    temp_dir: Path = field(repr=False)
    control_socket_path: Path = field(repr=False)
    command_socket_path: Path = field(repr=False)
    config_json_path: Path = field(repr=False)
    event_queue: asyncio.Queue[WorkerEvent] = field(default_factory=asyncio.Queue, repr=False)
    transport: asyncio.DatagramTransport | None = field(default=None, repr=False)
    process: asyncio.subprocess.Process | None = field(default=None, repr=False)
    event_task: asyncio.Task[None] | None = field(default=None, repr=False)
    wait_task: asyncio.Task[None] | None = field(default=None, repr=False)
    worker_pid: int | None = None
    worker_exit_code: int | None = None
    last_heartbeat_at: datetime | None = None
    last_error: str | None = None
    camera_statuses: dict[str, RuntimeCameraStatus] = field(default_factory=dict)
    camera_preview_statuses: dict[str, CameraPreviewStatus] = field(default_factory=dict)
    camera_talk_statuses: dict[str, CameraTalkStatus] = field(default_factory=dict)

    @property
    def is_running(self) -> bool:
        process = self.process
        return process is not None and process.returncode is None

    def heartbeat_is_fresh(self, *, max_age_s: float) -> bool:
        if not self.is_running:
            return False
        if self.last_heartbeat_at is None:
            return False
        age_s = (datetime.now(timezone.utc) - self.last_heartbeat_at).total_seconds()
        return age_s <= max_age_s


@dataclass(slots=True)
class SubprocessRuntimeController(RuntimeController):
    """Supervises runtime lifecycle through a worker subprocess."""

    startup_timeout_s: float = 60.0
    shutdown_timeout_s: float = 30.0
    kill_timeout_s: float = 5.0
    worker_heartbeat_interval_s: float = 2.0
    heartbeat_stale_s: float = 10.0
    command_timeout_s: float = 5.0
    preview_start_timeout_s: float = 20.0
    talk_command_timeout_s: float = 20.0
    worker_module: str = "homesec.runtime.worker"
    worker_extra_args: tuple[str, ...] = ()
    _active_runtime: SubprocessRuntimeHandle | None = field(default=None, init=False, repr=False)
    _tracked_handles: dict[int, SubprocessRuntimeHandle] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    async def build_candidate(self, config: Config, generation: int) -> ManagedRuntime:
        self._ensure_posix_support()
        temp_dir = Path(tempfile.gettempdir()) / f"hsrt-{uuid.uuid4().hex[:10]}"
        temp_dir.mkdir(mode=0o700, exist_ok=False)

        config_json_path = temp_dir / "runtime_config.json"
        control_socket_path = temp_dir / "events.sock"
        command_socket_path = temp_dir / "commands.sock"
        correlation_id = uuid.uuid4().hex
        queue: asyncio.Queue[WorkerEvent] = asyncio.Queue()
        transport: asyncio.DatagramTransport | None = None

        try:
            config_json_path.write_text(config.model_dump_json(), encoding="utf-8")
            config_json_path.chmod(0o600)

            loop = asyncio.get_running_loop()
            transport, _ = await loop.create_datagram_endpoint(
                lambda: _WorkerEventProtocol(
                    queue,
                    generation=generation,
                    correlation_id=correlation_id,
                ),
                local_addr=str(control_socket_path),
                family=socket.AF_UNIX,
            )
        except Exception:
            if transport is not None:
                transport.close()
            control_socket_path.unlink(missing_ok=True)
            config_json_path.unlink(missing_ok=True)
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise

        handle = SubprocessRuntimeHandle(
            generation=generation,
            config=config,
            config_signature=config_signature(config),
            correlation_id=correlation_id,
            temp_dir=temp_dir,
            control_socket_path=control_socket_path,
            command_socket_path=command_socket_path,
            config_json_path=config_json_path,
            event_queue=queue,
            transport=transport,
        )
        self._track_handle(handle)
        return handle

    async def start_runtime(self, runtime: ManagedRuntime) -> None:
        handle = self._require_handle(runtime)
        previous = self._active_runtime

        if previous is handle and handle.is_running:
            return

        if previous is not None and previous is not handle:
            await self._stop_handle(previous, finalize=False, context="replace-old-runtime")

        try:
            await self._spawn_and_wait_started(handle)
        except Exception as exc:
            if previous is not None and previous is not handle:
                logger.warning(
                    "Candidate runtime failed; attempting rollback to generation=%d",
                    previous.generation,
                )
                try:
                    await self._spawn_and_wait_started(previous)
                except Exception as rollback_exc:
                    previous.last_error = sanitize_runtime_error(rollback_exc)
                    await self._finalize_handle(previous)
                    self._active_runtime = None
                    raise RuntimeError(
                        "Runtime candidate start failed and rollback failed: "
                        f"{sanitize_runtime_error(rollback_exc)}"
                    ) from exc
                self._active_runtime = previous
            raise

        if previous is not None and previous is not handle:
            await self._finalize_handle(previous)

        self._active_runtime = handle

    async def shutdown_runtime(self, runtime: ManagedRuntime) -> None:
        handle = self._require_handle(runtime)
        await self._stop_handle(handle, finalize=True, context="shutdown-runtime")
        if self._active_runtime is handle:
            self._active_runtime = None

    async def shutdown_all(self) -> None:
        handles = list(self._tracked_handles.values())
        errors: list[str] = []

        for handle in handles:
            try:
                await self._stop_handle(
                    handle,
                    finalize=True,
                    context="shutdown-all",
                )
            except Exception as exc:
                errors.append(f"generation={handle.generation} error={sanitize_runtime_error(exc)}")

        self._active_runtime = None
        if errors:
            summary = "; ".join(errors)
            raise RuntimeError(f"Runtime shutdown_all completed with errors: {summary[:512]}")

    async def negotiate_preview(
        self,
        runtime: ManagedRuntime,
        camera_name: str,
        *,
        offer: PreviewOffer,
        lease_expires_at: float,
    ) -> PreviewAnswer | PreviewSessionRefusal:
        result = await self._preview_session_command(
            runtime,
            camera_name,
            WorkerCommandType.PREVIEW_NEGOTIATE,
            offer=offer,
            lease_expires_at=lease_expires_at,
        )
        if result.preview_session_refusal is not None:
            return result.preview_session_refusal
        if result.preview_answer is None:
            raise PreviewRuntimeUnavailableError("Runtime returned no preview answer")
        return result.preview_answer

    async def renew_preview_session(
        self, runtime: ManagedRuntime, camera_name: str, *, session_id: str, lease_expires_at: float
    ) -> PreviewSessionAction | PreviewSessionRefusal:
        result = await self._preview_session_command(
            runtime,
            camera_name,
            WorkerCommandType.PREVIEW_RENEW_SESSION,
            session_id=session_id,
            lease_expires_at=lease_expires_at,
        )
        return self._preview_session_action(result)

    async def close_preview_session(
        self, runtime: ManagedRuntime, camera_name: str, *, session_id: str
    ) -> PreviewSessionAction | PreviewSessionRefusal:
        result = await self._preview_session_command(
            runtime,
            camera_name,
            WorkerCommandType.PREVIEW_CLOSE_SESSION,
            session_id=session_id,
        )
        return self._preview_session_action(result)

    @staticmethod
    def _preview_session_action(
        result: WorkerCommandResult,
    ) -> PreviewSessionAction | PreviewSessionRefusal:
        if result.preview_session_refusal is not None:
            return result.preview_session_refusal
        if result.preview_session_action is None:
            raise PreviewRuntimeUnavailableError("Runtime returned no preview session result")
        return result.preview_session_action

    def _preview_response_timeout(
        self, handle: SubprocessRuntimeHandle, command: WorkerCommandType
    ) -> float:
        timeout = max(self.command_timeout_s, self.preview_start_timeout_s)
        config = handle.config.preview.config
        if isinstance(config, WebRTCPreviewConfig):
            # Allow 5s for helper readiness, two 11s media starts, detach and IPC.
            startup = 35.0
            if command == WorkerCommandType.PREVIEW_ENSURE_ACTIVE:
                return max(timeout, startup)
            if command == WorkerCommandType.PREVIEW_NEGOTIATE:
                # Negotiation can activate an idle publisher before submitting the offer.
                return max(timeout, startup + config.negotiation_timeout_s + 2.0)
        return timeout

    async def _preview_session_command(
        self,
        runtime: ManagedRuntime,
        camera_name: str,
        command_type: WorkerCommandType,
        *,
        offer: PreviewOffer | None = None,
        session_id: str | None = None,
        lease_expires_at: float | None = None,
    ) -> WorkerCommandResult:
        handle = self._require_handle(runtime)
        if not self._camera_exists(handle, camera_name):
            raise PreviewCameraNotFoundError(camera_name)
        if not handle.heartbeat_is_fresh(max_age_s=self.heartbeat_stale_s):
            raise PreviewRuntimeUnavailableError("Preview runtime is unavailable")
        try:
            return await self._send_command(
                handle,
                command_type,
                camera_name,
                preview_offer=offer,
                session_id=session_id,
                lease_expires_at=lease_expires_at,
                response_timeout_s=self._preview_response_timeout(handle, command_type),
            )
        except PreviewCameraNotFoundError:
            raise
        except Exception as exc:
            # Never publish SDP or helper/camera transport details through errors.
            raise PreviewRuntimeUnavailableError("Preview session command failed") from exc

    async def get_preview_status(
        self,
        runtime: ManagedRuntime,
        camera_name: str,
    ) -> CameraPreviewStatus:
        handle = self._require_handle(runtime)
        if not self._camera_exists(handle, camera_name):
            raise PreviewCameraNotFoundError(camera_name)

        if not handle.heartbeat_is_fresh(max_age_s=self.heartbeat_stale_s):
            return self._stale_preview_status(handle, camera_name)

        try:
            result = await self._send_command(
                handle,
                WorkerCommandType.PREVIEW_STATUS,
                camera_name,
            )
        except Exception as exc:
            message = sanitize_runtime_error(exc)
            enabled = self._preview_enabled(handle, camera_name)
            if not enabled:
                return CameraPreviewStatus(
                    camera_name=camera_name,
                    enabled=False,
                    state=PreviewState.IDLE,
                )
            return preview_error_status(
                camera_name,
                enabled=enabled,
                message=message,
            )

        if result.status is None:
            enabled = self._preview_enabled(handle, camera_name)
            if not enabled:
                return CameraPreviewStatus(
                    camera_name=camera_name,
                    enabled=False,
                    state=PreviewState.IDLE,
                )
            return preview_error_status(
                camera_name,
                enabled=enabled,
                message="Runtime worker returned no preview status",
            )
        status = self._runtime_preview_status(camera_name, result.status)
        handle.camera_preview_statuses[camera_name] = status
        return status

    async def ensure_preview_active(
        self,
        runtime: ManagedRuntime,
        camera_name: str,
    ) -> CameraPreviewStatus | CameraPreviewStartRefusal:
        handle = self._require_handle(runtime)
        if not self._camera_exists(handle, camera_name):
            raise PreviewCameraNotFoundError(camera_name)

        if not handle.heartbeat_is_fresh(max_age_s=self.heartbeat_stale_s):
            return CameraPreviewStartRefusal(
                camera_name=camera_name,
                reason=PreviewRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE,
                message=self._runtime_unavailable_message(handle),
            )

        try:
            result = await self._send_command(
                handle,
                WorkerCommandType.PREVIEW_ENSURE_ACTIVE,
                camera_name,
                response_timeout_s=self._preview_response_timeout(
                    handle, WorkerCommandType.PREVIEW_ENSURE_ACTIVE
                ),
            )
        except Exception as exc:
            message = sanitize_runtime_error(exc)
            return CameraPreviewStartRefusal(
                camera_name=camera_name,
                reason=PreviewRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE,
                message=message,
            )

        if result.refusal is not None:
            return CameraPreviewStartRefusal(
                camera_name=camera_name,
                reason=result.refusal.reason,
                message=result.refusal.message,
            )
        if result.status is None:
            return CameraPreviewStartRefusal(
                camera_name=camera_name,
                reason=PreviewRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE,
                message="Runtime worker returned no preview status",
            )

        status = self._runtime_preview_status(camera_name, result.status)
        handle.camera_preview_statuses[camera_name] = status
        return status

    async def force_stop_preview(
        self,
        runtime: ManagedRuntime,
        camera_name: str,
    ) -> CameraPreviewStopResult:
        handle = self._require_handle(runtime)
        if not self._camera_exists(handle, camera_name):
            raise PreviewCameraNotFoundError(camera_name)

        if not handle.heartbeat_is_fresh(max_age_s=self.heartbeat_stale_s):
            raise PreviewRuntimeUnavailableError(self._runtime_unavailable_message(handle))

        try:
            result = await self._send_command(
                handle,
                WorkerCommandType.PREVIEW_FORCE_STOP,
                camera_name,
            )
        except Exception as exc:
            message = sanitize_runtime_error(exc)
            raise PreviewRuntimeUnavailableError(message) from exc

        if result.stop_result is None:
            raise PreviewRuntimeUnavailableError("Runtime worker returned no preview stop result")

        preview_status = CameraPreviewStatus(
            camera_name=camera_name,
            enabled=self._preview_enabled(handle, camera_name),
            state=result.stop_result.state,
        )
        handle.camera_preview_statuses[camera_name] = preview_status
        return CameraPreviewStopResult(
            camera_name=camera_name,
            accepted=result.stop_result.accepted,
            state=result.stop_result.state,
        )

    async def note_preview_viewer_activity(
        self,
        runtime: ManagedRuntime,
        camera_name: str,
        *,
        viewer_id: str | None = None,
    ) -> None:
        handle = self._require_handle(runtime)
        if not self._camera_exists(handle, camera_name):
            raise PreviewCameraNotFoundError(camera_name)

        if not handle.heartbeat_is_fresh(max_age_s=self.heartbeat_stale_s):
            raise PreviewRuntimeUnavailableError(self._runtime_unavailable_message(handle))

        try:
            result = await self._send_command(
                handle,
                WorkerCommandType.PREVIEW_NOTE_VIEWER_ACTIVITY,
                camera_name,
                viewer_id=viewer_id,
            )
        except Exception as exc:
            message = sanitize_runtime_error(exc)
            raise PreviewRuntimeUnavailableError(message) from exc

        if result.status is not None:
            handle.camera_preview_statuses[camera_name] = self._runtime_preview_status(
                camera_name,
                result.status,
            )

    async def get_talk_status(
        self,
        runtime: ManagedRuntime,
        camera_name: str,
    ) -> CameraTalkStatus:
        handle = self._require_handle(runtime)
        if not self._camera_exists(handle, camera_name):
            raise TalkCameraNotFoundError(camera_name)

        if not handle.heartbeat_is_fresh(max_age_s=self.heartbeat_stale_s):
            return self._stale_talk_status(handle, camera_name)

        try:
            result = await self._send_command(
                handle,
                WorkerCommandType.TALK_STATUS,
                camera_name,
                response_timeout_s=self._talk_response_timeout_s(),
            )
        except Exception as exc:
            message = sanitize_runtime_error(exc)
            enabled = self._talk_enabled(handle, camera_name)
            policy_enabled = self._talk_policy_enabled(handle, camera_name)
            return self._talk_error_status(
                camera_name,
                enabled=enabled,
                policy_enabled=policy_enabled,
                message=message,
            )

        if result.talk_status is None:
            enabled = self._talk_enabled(handle, camera_name)
            policy_enabled = self._talk_policy_enabled(handle, camera_name)
            return self._talk_error_status(
                camera_name,
                enabled=enabled,
                policy_enabled=policy_enabled,
                message="Runtime worker returned no talk status",
            )
        status = self._runtime_talk_status(camera_name, result.talk_status)
        handle.camera_talk_statuses[camera_name] = status
        return status

    async def prepare_talk_session(
        self,
        runtime: ManagedRuntime,
        camera_name: str,
        *,
        session_id: str,
        input_format: TalkInputFormat,
    ) -> CameraTalkSessionPrepared | CameraTalkStartRefusal:
        handle = self._require_handle(runtime)
        if not self._camera_exists(handle, camera_name):
            raise TalkCameraNotFoundError(camera_name)

        if not handle.heartbeat_is_fresh(max_age_s=self.heartbeat_stale_s):
            return CameraTalkStartRefusal(
                camera_name=camera_name,
                reason=TalkRefusalReason.RUNTIME_UNAVAILABLE,
                message=self._runtime_unavailable_message(handle),
            )

        try:
            result = await self._send_command(
                handle,
                WorkerCommandType.TALK_PREPARE_SESSION,
                camera_name,
                session_id=session_id,
                talk_input=input_format,
                response_timeout_s=self._talk_response_timeout_s(),
            )
        except Exception as exc:
            message = sanitize_runtime_error(exc)
            return CameraTalkStartRefusal(
                camera_name=camera_name,
                reason=TalkRefusalReason.RUNTIME_UNAVAILABLE,
                message=message,
            )

        if result.talk_refusal is not None:
            return CameraTalkStartRefusal(
                camera_name=camera_name,
                reason=result.talk_refusal.reason,
                message=result.talk_refusal.message,
            )
        if result.talk_prepare is None:
            return CameraTalkStartRefusal(
                camera_name=camera_name,
                reason=TalkRefusalReason.RUNTIME_UNAVAILABLE,
                message="Runtime worker returned no talk prepare result",
            )
        return CameraTalkSessionPrepared(
            camera_name=camera_name,
            session_id=result.talk_prepare.session_id,
            input=result.talk_prepare.input,
        )

    async def open_talk_stream(
        self,
        runtime: ManagedRuntime,
        camera_name: str,
        *,
        session_id: str,
        input_format: TalkInputFormat,
    ) -> RuntimeTalkStream:
        handle = self._require_handle(runtime)
        if not self._camera_exists(handle, camera_name):
            raise TalkCameraNotFoundError(camera_name)

        if not handle.heartbeat_is_fresh(max_age_s=self.heartbeat_stale_s):
            raise TalkRuntimeUnavailableError(self._runtime_unavailable_message(handle))

        return await self._open_talk_stream_command(
            handle,
            camera_name,
            session_id=session_id,
            input_format=input_format,
        )

    async def stop_talk_session(
        self,
        runtime: ManagedRuntime,
        camera_name: str,
        *,
        session_id: str,
    ) -> CameraTalkStopResult:
        handle = self._require_handle(runtime)
        if not self._camera_exists(handle, camera_name):
            raise TalkCameraNotFoundError(camera_name)

        if not handle.heartbeat_is_fresh(max_age_s=self.heartbeat_stale_s):
            raise TalkRuntimeUnavailableError(self._runtime_unavailable_message(handle))

        try:
            result = await self._send_command(
                handle,
                WorkerCommandType.TALK_STOP_SESSION,
                camera_name,
                session_id=session_id,
                response_timeout_s=self._talk_response_timeout_s(),
            )
        except TalkCameraNotFoundError:
            raise
        except Exception as exc:
            message = sanitize_runtime_error(exc)
            raise TalkRuntimeUnavailableError(message) from exc

        if result.talk_stop_result is None:
            raise TalkRuntimeUnavailableError("Runtime worker returned no talk stop result")

        return CameraTalkStopResult(
            camera_name=camera_name,
            accepted=result.talk_stop_result.accepted,
            state=result.talk_stop_result.state,
        )

    @staticmethod
    def _ensure_posix_support() -> None:
        if os.name != "posix":
            raise RuntimeError(
                "Subprocess runtime supervision is supported only on POSIX platforms"
            )

    @staticmethod
    def _require_handle(runtime: ManagedRuntime) -> SubprocessRuntimeHandle:
        if not isinstance(runtime, SubprocessRuntimeHandle):
            raise TypeError(
                "SubprocessRuntimeController requires SubprocessRuntimeHandle, "
                f"got {type(runtime).__name__}"
            )
        return runtime

    async def _spawn_and_wait_started(self, handle: SubprocessRuntimeHandle) -> None:
        self._drain_queue(handle.event_queue)
        handle.last_error = None
        handle.camera_statuses = {}
        handle.camera_preview_statuses = {}
        handle.camera_talk_statuses = {}
        handle.last_heartbeat_at = None

        args = [
            sys.executable,
            "-m",
            self.worker_module,
            "--generation",
            str(handle.generation),
            "--config-json-path",
            str(handle.config_json_path),
            "--control-socket-path",
            str(handle.control_socket_path),
            "--command-socket-path",
            str(handle.command_socket_path),
            "--correlation-id",
            handle.correlation_id,
            "--heartbeat-interval-s",
            str(self.worker_heartbeat_interval_s),
            *self.worker_extra_args,
        ]
        process = await asyncio.create_subprocess_exec(*args, start_new_session=True)
        handle.process = process
        handle.worker_pid = process.pid
        handle.worker_exit_code = None

        event = await self._wait_for_start_event(handle, process)
        self._apply_event(handle, event)

        handle.event_task = asyncio.create_task(self._drain_worker_events(handle))
        handle.wait_task = asyncio.create_task(self._watch_worker_exit(handle))
        logger.info(
            "Runtime worker started: generation=%d pid=%d socket=%s",
            handle.generation,
            process.pid,
            handle.control_socket_path,
        )

    async def _wait_for_start_event(
        self,
        handle: SubprocessRuntimeHandle,
        process: asyncio.subprocess.Process,
    ) -> WorkerEvent:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.startup_timeout_s

        while True:
            if process.returncode is not None:
                raise RuntimeError(
                    "Runtime worker exited before startup completed "
                    f"(generation={handle.generation} rc={process.returncode})"
                )

            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError(
                    "Timed out waiting for runtime worker startup "
                    f"(generation={handle.generation} timeout_s={self.startup_timeout_s:.1f})"
                )

            try:
                event = await asyncio.wait_for(
                    handle.event_queue.get(),
                    timeout=min(remaining, 0.25),
                )
            except asyncio.TimeoutError:
                continue

            if event.event == WorkerEventType.STARTED:
                return event
            if event.event == WorkerEventType.ERROR:
                message = event.message or "runtime worker startup failed"
                raise RuntimeError(message)

    async def _drain_worker_events(self, handle: SubprocessRuntimeHandle) -> None:
        while True:
            event = await handle.event_queue.get()
            try:
                self._apply_event(handle, event)
            except Exception as exc:
                logger.error(
                    "Failed to apply runtime worker event: generation=%d event=%s error=%s",
                    handle.generation,
                    event.event,
                    exc,
                    exc_info=True,
                )

    async def _watch_worker_exit(self, handle: SubprocessRuntimeHandle) -> None:
        process = handle.process
        if process is None:
            return
        return_code = await process.wait()
        handle.worker_exit_code = return_code
        if return_code != 0 and handle.last_error is None:
            handle.last_error = f"runtime worker exited with code {return_code}"
        logger.info(
            "Runtime worker exited: generation=%d pid=%d rc=%d",
            handle.generation,
            process.pid,
            return_code,
        )

    def _apply_event(self, handle: SubprocessRuntimeHandle, event: WorkerEvent) -> None:
        handle.worker_pid = event.pid
        if event.event in {WorkerEventType.STARTED, WorkerEventType.HEARTBEAT}:
            handle.last_heartbeat_at = event.sent_at
        if event.cameras:
            handle.camera_statuses = {
                camera: RuntimeCameraStatus(
                    healthy=status.healthy,
                    last_heartbeat=status.last_heartbeat,
                )
                for camera, status in event.cameras.items()
            }
        if event.previews:
            handle.camera_preview_statuses = {
                camera: self._runtime_preview_status(camera, status)
                for camera, status in event.previews.items()
            }
        if event.event == WorkerEventType.ERROR:
            handle.last_error = event.message or "runtime worker reported an error"

    async def _open_talk_stream_command(
        self,
        handle: SubprocessRuntimeHandle,
        camera_name: str,
        *,
        session_id: str,
        input_format: TalkInputFormat,
    ) -> RuntimeTalkStream:
        command = WorkerCommand(
            command=WorkerCommandType.TALK_STREAM_OPEN,
            command_id=uuid.uuid4().hex,
            generation=handle.generation,
            correlation_id=handle.correlation_id,
            camera_name=camera_name,
            session_id=session_id,
            talk_input=input_format,
        )
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(str(handle.command_socket_path)),
                timeout=self.command_timeout_s,
            )
        except Exception as exc:
            raise TalkRuntimeUnavailableError(
                "Failed to connect to runtime worker talk command socket"
            ) from exc

        close_writer = True
        try:
            writer.write(command.model_dump_json().encode("utf-8") + b"\n")
            await asyncio.wait_for(writer.drain(), timeout=self.command_timeout_s)
            raw_response = await asyncio.wait_for(
                reader.readline(),
                timeout=self._talk_response_timeout_s(),
            )
            if not raw_response:
                raise TalkRuntimeUnavailableError(
                    "Runtime worker closed talk command stream without a response"
                )
            result = self._parse_command_result(raw_response, command)
            if result.talk_refusal is not None:
                raise TalkStreamOpenRefused(
                    result.talk_refusal.message,
                    reason=result.talk_refusal.reason,
                )
            if result.error_code == WorkerCommandErrorCode.CAMERA_NOT_FOUND:
                raise TalkCameraNotFoundError(camera_name)
            if result.error_code is not None:
                raise TalkRuntimeUnavailableError(
                    result.error_message or f"Runtime talk command failed: {result.error_code}"
                )
            selected_codec = (
                result.talk_status.selected_codec if result.talk_status is not None else None
            )
            backend = result.talk_status.backend if result.talk_status is not None else None
            backend_reason = (
                result.talk_status.backend_reason if result.talk_status is not None else None
            )
            close_writer = False
            return RuntimeTalkStream(
                camera_name=camera_name,
                session_id=session_id,
                input=input_format,
                reader=reader,
                writer=writer,
                selected_codec=selected_codec,
                backend=backend,
                backend_reason=backend_reason,
            )
        except TalkCameraNotFoundError:
            raise
        except TalkRuntimeUnavailableError:
            raise
        except Exception as exc:
            raise TalkRuntimeUnavailableError(sanitize_runtime_error(exc)) from exc
        finally:
            if close_writer:
                writer.close()
                await writer.wait_closed()

    async def _send_command(
        self,
        handle: SubprocessRuntimeHandle,
        command_type: WorkerCommandType,
        camera_name: str,
        *,
        viewer_id: str | None = None,
        session_id: str | None = None,
        talk_input: TalkInputFormat | None = None,
        preview_offer: PreviewOffer | None = None,
        lease_expires_at: float | None = None,
        response_timeout_s: float | None = None,
    ) -> WorkerCommandResult:
        command = WorkerCommand(
            command=command_type,
            command_id=uuid.uuid4().hex,
            generation=handle.generation,
            correlation_id=handle.correlation_id,
            camera_name=camera_name,
            viewer_id=viewer_id,
            session_id=session_id,
            talk_input=talk_input,
            preview_offer=preview_offer,
            lease_expires_at=lease_expires_at,
        )

        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(str(handle.command_socket_path)),
                timeout=self.command_timeout_s,
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to connect to runtime worker preview command socket"
            ) from exc

        try:
            writer.write(command.model_dump_json().encode("utf-8") + b"\n")
            await asyncio.wait_for(writer.drain(), timeout=self.command_timeout_s)
            raw_response = await asyncio.wait_for(
                reader.readline(),
                timeout=response_timeout_s or self.command_timeout_s,
            )
        finally:
            writer.close()
            await writer.wait_closed()

        if not raw_response:
            raise RuntimeError("Runtime worker closed preview command stream without a response")

        result = self._parse_command_result(raw_response, command)
        if result.error_code == WorkerCommandErrorCode.CAMERA_NOT_FOUND:
            if command.command.value.startswith("talk_"):
                raise TalkCameraNotFoundError(camera_name)
            raise PreviewCameraNotFoundError(camera_name)
        if result.error_code is not None:
            raise RuntimeError(
                result.error_message or f"Runtime command failed: {result.error_code}"
            )
        return result

    @staticmethod
    def _parse_command_result(
        raw_response: bytes,
        command: WorkerCommand,
    ) -> WorkerCommandResult:
        try:
            result = WorkerCommandResult.model_validate_json(raw_response.decode("utf-8"))
        except Exception as exc:
            raise RuntimeError("Runtime worker returned an invalid command response") from exc

        if result.generation != command.generation:
            raise RuntimeError("Runtime worker returned response for the wrong generation")
        if result.correlation_id != command.correlation_id:
            raise RuntimeError("Runtime worker returned response for the wrong correlation id")
        if result.command_id != command.command_id:
            raise RuntimeError("Runtime worker returned response for the wrong command")
        if result.command != command.command:
            raise RuntimeError("Runtime worker returned response for the wrong command type")
        if result.camera_name != command.camera_name:
            raise RuntimeError("Runtime worker returned response for the wrong camera")
        return result

    @staticmethod
    def _runtime_preview_status(
        camera_name: str,
        payload: WorkerPreviewStatusPayload,
    ) -> CameraPreviewStatus:
        return CameraPreviewStatus(
            camera_name=camera_name,
            enabled=payload.enabled,
            state=payload.state,
            viewer_count=payload.viewer_count,
            degraded_reason=payload.degraded_reason,
            last_error=payload.last_error,
            idle_shutdown_at=payload.idle_shutdown_at,
        )

    @staticmethod
    def _runtime_talk_status(
        camera_name: str,
        payload: WorkerTalkStatusPayload,
    ) -> CameraTalkStatus:
        return CameraTalkStatus(
            camera_name=camera_name,
            enabled=payload.enabled,
            policy_enabled=payload.policy_enabled,
            capability=payload.capability,
            state=payload.state,
            active_session_id=payload.active_session_id,
            supported_codecs=list(payload.supported_codecs),
            offered_codecs=list(payload.offered_codecs),
            selected_codec=payload.selected_codec,
            backend=payload.backend,
            backend_reason=payload.backend_reason,
            last_error=payload.last_error,
        )

    @staticmethod
    def _camera_exists(handle: SubprocessRuntimeHandle, camera_name: str) -> bool:
        return any(camera.name == camera_name for camera in handle.config.cameras)

    def _preview_enabled(self, handle: SubprocessRuntimeHandle, camera_name: str) -> bool:
        cached = handle.camera_preview_statuses.get(camera_name)
        if cached is not None:
            return cached.enabled

        camera = next((item for item in handle.config.cameras if item.name == camera_name), None)
        if camera is None:
            raise PreviewCameraNotFoundError(camera_name)
        return handle.config.preview.enabled and camera.enabled and camera.source.backend == "rtsp"

    def _talk_enabled(self, handle: SubprocessRuntimeHandle, camera_name: str) -> bool:
        cached = handle.camera_talk_statuses.get(camera_name)
        if cached is not None:
            return cached.enabled

        camera = next((item for item in handle.config.cameras if item.name == camera_name), None)
        if camera is None:
            raise TalkCameraNotFoundError(camera_name)
        return handle.config.talk.enabled and camera.enabled and camera.talk.policy_enabled

    def _talk_policy_enabled(self, handle: SubprocessRuntimeHandle, camera_name: str) -> bool:
        cached = handle.camera_talk_statuses.get(camera_name)
        if cached is not None:
            return cached.policy_enabled

        camera = next((item for item in handle.config.cameras if item.name == camera_name), None)
        if camera is None:
            raise TalkCameraNotFoundError(camera_name)
        return camera.talk.policy_enabled

    def _stale_talk_status(
        self,
        handle: SubprocessRuntimeHandle,
        camera_name: str,
    ) -> CameraTalkStatus:
        enabled = self._talk_enabled(handle, camera_name)
        policy_enabled = self._talk_policy_enabled(handle, camera_name)
        return self._talk_error_status(
            camera_name,
            enabled=enabled,
            policy_enabled=policy_enabled,
            message=self._runtime_unavailable_message(handle),
        )

    @staticmethod
    def _talk_error_status(
        camera_name: str,
        *,
        enabled: bool,
        policy_enabled: bool,
        message: str,
    ) -> CameraTalkStatus:
        if not enabled:
            return CameraTalkStatus(
                camera_name=camera_name,
                enabled=False,
                policy_enabled=policy_enabled,
                state=TalkState.DISABLED,
            )
        return CameraTalkStatus(
            camera_name=camera_name,
            enabled=True,
            policy_enabled=policy_enabled,
            state=TalkState.ERROR,
            last_error=message,
        )

    def _talk_response_timeout_s(self) -> float:
        return max(self.command_timeout_s, self.talk_command_timeout_s)

    def _stale_preview_status(
        self,
        handle: SubprocessRuntimeHandle,
        camera_name: str,
    ) -> CameraPreviewStatus:
        enabled = self._preview_enabled(handle, camera_name)
        if not enabled:
            return CameraPreviewStatus(
                camera_name=camera_name,
                enabled=False,
                state=PreviewState.IDLE,
            )
        return preview_error_status(
            camera_name,
            enabled=enabled,
            message=self._runtime_unavailable_message(handle),
        )

    @staticmethod
    def _runtime_unavailable_message(handle: SubprocessRuntimeHandle) -> str:
        if handle.last_error is not None:
            return handle.last_error
        if handle.worker_exit_code is not None:
            return f"runtime worker exited with code {handle.worker_exit_code}"
        return "runtime worker heartbeat timed out"

    async def _stop_handle(
        self,
        handle: SubprocessRuntimeHandle,
        *,
        finalize: bool,
        context: str,
    ) -> None:
        process = handle.process
        stop_error: Exception | None = None
        if process is not None and process.returncode is None:
            try:
                self._signal_process_group(process.pid, signal.SIGTERM)
                await asyncio.wait_for(process.wait(), timeout=self.shutdown_timeout_s)
            except asyncio.TimeoutError:
                logger.warning(
                    "Runtime worker did not exit after SIGTERM; forcing kill: generation=%d pid=%d",
                    handle.generation,
                    process.pid,
                )
                try:
                    self._signal_process_group(process.pid, signal.SIGKILL)
                    await asyncio.wait_for(process.wait(), timeout=self.kill_timeout_s)
                except Exception as exc:
                    stop_error = exc
            except Exception as exc:
                stop_error = exc

        if process is not None:
            handle.worker_exit_code = process.returncode
            if process.returncode is not None:
                handle.process = None
        else:
            handle.process = None

        await self._cancel_task(handle.event_task, context=f"{context}-event-task")
        handle.event_task = None
        await self._cancel_task(handle.wait_task, context=f"{context}-wait-task")
        handle.wait_task = None

        if finalize and handle.process is None:
            await self._finalize_handle(handle)
        elif finalize:
            stop_error = stop_error or RuntimeError(
                "Runtime worker process still running after shutdown attempts"
            )

        if stop_error is not None:
            raise RuntimeError(
                f"{context} failed for generation={handle.generation}"
            ) from stop_error

    async def _finalize_handle(self, handle: SubprocessRuntimeHandle) -> None:
        transport = handle.transport
        if transport is not None:
            transport.close()
            handle.transport = None

        if handle.control_socket_path.exists():
            handle.control_socket_path.unlink(missing_ok=True)
        if handle.command_socket_path.exists():
            handle.command_socket_path.unlink(missing_ok=True)
        if handle.config_json_path.exists():
            handle.config_json_path.unlink(missing_ok=True)
        shutil.rmtree(handle.temp_dir, ignore_errors=True)
        self._untrack_handle(handle)

    @staticmethod
    def _signal_process_group(pid: int, sig: signal.Signals) -> None:
        try:
            pgid = os.getpgid(pid)
        except ProcessLookupError:
            return
        except OSError as exc:
            logger.warning(
                "Failed to resolve process group: pid=%d signal=%s error=%s",
                pid,
                sig.name,
                exc,
                exc_info=True,
            )
            return
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        except OSError as exc:
            if exc.errno == errno.ESRCH:
                return
            logger.warning(
                "Failed to signal process group: pid=%d pgid=%d signal=%s error=%s",
                pid,
                pgid,
                sig.name,
                exc,
                exc_info=True,
            )
            return

    async def _cancel_task(self, task: asyncio.Task[None] | None, *, context: str) -> None:
        if task is None or task.done():
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.error("%s failed: %s", context, exc, exc_info=True)

    @staticmethod
    def _drain_queue(queue: asyncio.Queue[WorkerEvent]) -> None:
        while not queue.empty():
            queue.get_nowait()

    def _track_handle(self, handle: SubprocessRuntimeHandle) -> None:
        self._tracked_handles[id(handle)] = handle

    def _untrack_handle(self, handle: SubprocessRuntimeHandle) -> None:
        self._tracked_handles.pop(id(handle), None)
