"""Behavioral subprocess tests for runtime supervision."""

from __future__ import annotations

import asyncio
import signal
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import cast

import pytest

from homesec.models.config import (
    AlertPolicyConfig,
    CameraConfig,
    CameraSourceConfig,
    Config,
    NotifierConfig,
    PreviewConfig,
    StateStoreConfig,
    StorageConfig,
    WebRTCPreviewConfig,
)
from homesec.models.filter import FilterConfig
from homesec.models.preview import PreviewAnswer, PreviewOffer, PreviewSessionAction
from homesec.models.talk import TalkInputFormat, TalkRefusalReason, TalkState
from homesec.models.vlm import VLMConfig
from homesec.plugins.analyzers.openai import OpenAIConfig
from homesec.plugins.filters.yolo import YoloFilterConfig
from homesec.plugins.storage.dropbox import DropboxStorageConfig
from homesec.runtime.errors import (
    PreviewRuntimeUnavailableError,
    TalkCameraNotFoundError,
    TalkRuntimeUnavailableError,
    TalkStreamOpenRefused,
)
from homesec.runtime.manager import RuntimeManager
from homesec.runtime.models import (
    CameraPreviewStartRefusal,
    CameraPreviewStatus,
    CameraTalkSessionPrepared,
    CameraTalkStartRefusal,
    PreviewRefusalReason,
    PreviewState,
)
from homesec.runtime.subprocess_controller import (
    SubprocessRuntimeController,
    SubprocessRuntimeHandle,
    _WorkerEventProtocol,
)
from homesec.runtime.subprocess_protocol import (
    WorkerCommand,
    WorkerCommandErrorCode,
    WorkerCommandResult,
    WorkerCommandType,
    WorkerEvent,
    WorkerEventType,
    WorkerPreviewStatusPayload,
    WorkerTalkPreparePayload,
    WorkerTalkRefusalPayload,
    WorkerTalkStatusPayload,
    WorkerTalkStopPayload,
)
from homesec.sources.local_folder import LocalFolderSourceConfig


class _FakeProcess:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.returncode: int | None = None


def _make_config(
    *,
    watch_dir: str,
    source_backend: str = "local_folder",
    preview_enabled: bool = False,
    talk_enabled: bool = True,
) -> Config:
    return Config(
        cameras=[
            CameraConfig(
                name="front",
                source=CameraSourceConfig(
                    backend=source_backend,
                    config=(
                        LocalFolderSourceConfig(watch_dir=watch_dir, poll_interval=1.0)
                        if source_backend == "local_folder"
                        else {}
                    ),
                ),
            )
        ],
        storage=StorageConfig(
            backend="dropbox",
            config=DropboxStorageConfig(root="/homecam"),
        ),
        state_store=StateStoreConfig(dsn="postgresql://user:pass@localhost/db"),
        notifiers=[NotifierConfig(backend="mqtt", config={"host": "localhost"})],
        filter=FilterConfig(
            backend="yolo",
            config=YoloFilterConfig(model_path="yolov8n.pt"),
        ),
        vlm=VLMConfig(
            backend="openai",
            config=OpenAIConfig(api_key_env="OPENAI_API_KEY", model="gpt-4o"),
            trigger_classes=["person"],
        ),
        alert_policy=AlertPolicyConfig(backend="default", config={}),
        preview={"enabled": preview_enabled, "backend": "hls"},
        talk={"enabled": talk_enabled},
    )


@pytest.mark.asyncio
@pytest.mark.subprocess
async def test_subprocess_controller_starts_and_stops_test_worker() -> None:
    """Controller should start and stop the dedicated test harness worker."""
    # Given: A subprocess runtime controller and candidate runtime handle
    controller = SubprocessRuntimeController(
        startup_timeout_s=3.0,
        shutdown_timeout_s=1.0,
        kill_timeout_s=1.0,
        worker_heartbeat_interval_s=0.05,
        heartbeat_stale_s=1.0,
        worker_module="homesec.runtime.test_worker_harness",
    )
    runtime = cast(
        SubprocessRuntimeHandle,
        await controller.build_candidate(_make_config(watch_dir="/tmp/a"), 1),
    )

    # When: Starting and then shutting down the runtime worker
    await controller.start_runtime(runtime)
    await controller.shutdown_runtime(runtime)

    # Then: Worker lifecycle is clean and camera status was observed
    assert runtime.worker_pid is not None
    assert runtime.worker_exit_code == 0
    assert runtime.is_running is False
    assert "front" in runtime.camera_statuses
    assert runtime.camera_statuses["front"].healthy is True


@pytest.mark.asyncio
@pytest.mark.subprocess
async def test_subprocess_controller_preview_commands_round_trip_to_worker() -> None:
    """Preview control should round-trip through worker command plumbing."""
    # Given: A preview-enabled RTSP camera supervised by the harness worker
    controller = SubprocessRuntimeController(
        startup_timeout_s=3.0,
        shutdown_timeout_s=1.0,
        kill_timeout_s=1.0,
        worker_heartbeat_interval_s=0.05,
        heartbeat_stale_s=1.0,
        worker_module="homesec.runtime.test_worker_harness",
    )
    runtime = cast(
        SubprocessRuntimeHandle,
        await controller.build_candidate(
            _make_config(
                watch_dir="/tmp/preview",
                source_backend="rtsp",
                preview_enabled=True,
            ),
            1,
        ),
    )

    try:
        await controller.start_runtime(runtime)

        # When: Reading preview status, ensuring preview, and force-stopping preview
        status = await controller.get_preview_status(runtime, "front")
        ensured = await controller.ensure_preview_active(runtime, "front")
        stopped = await controller.force_stop_preview(runtime, "front")

        # Then: The runtime preview contract is returned from the worker
        assert status.enabled is True
        assert status.state == PreviewState.IDLE
        assert isinstance(ensured, CameraPreviewStatus)
        assert ensured.state == PreviewState.READY
        assert stopped.accepted is True
        assert stopped.state == PreviewState.STOPPING
        assert runtime.camera_preview_statuses["front"].state == PreviewState.STOPPING
    finally:
        await controller.shutdown_runtime(runtime)


@pytest.mark.asyncio
@pytest.mark.subprocess
async def test_subprocess_controller_preview_stop_rejects_stale_worker() -> None:
    """Force-stop should fail explicitly when the worker heartbeat is stale."""
    # Given: A running worker whose cached heartbeat has gone stale
    controller = SubprocessRuntimeController(
        startup_timeout_s=3.0,
        shutdown_timeout_s=1.0,
        kill_timeout_s=1.0,
        worker_heartbeat_interval_s=5.0,
        heartbeat_stale_s=0.01,
        worker_module="homesec.runtime.test_worker_harness",
    )
    runtime = cast(
        SubprocessRuntimeHandle,
        await controller.build_candidate(
            _make_config(
                watch_dir="/tmp/preview-stale",
                source_backend="rtsp",
                preview_enabled=True,
            ),
            1,
        ),
    )

    try:
        await controller.start_runtime(runtime)
        assert runtime.last_heartbeat_at is not None
        runtime.last_heartbeat_at = runtime.last_heartbeat_at - timedelta(seconds=60)

        # When: Force-stopping preview on the stale runtime.
        # Then: The controller rejects the command as runtime-unavailable.
        with pytest.raises(PreviewRuntimeUnavailableError, match="heartbeat timed out"):
            await controller.force_stop_preview(runtime, "front")
    finally:
        await controller.shutdown_runtime(runtime)


@pytest.mark.asyncio
async def test_preview_command_failures_do_not_override_runtime_last_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preview command failures should not overwrite runtime-wide worker error state."""
    # Given: A fresh runtime handle with an existing worker error and a failing preview command
    controller = SubprocessRuntimeController()
    runtime = cast(
        SubprocessRuntimeHandle,
        await controller.build_candidate(
            _make_config(
                watch_dir="/tmp/preview-command-error",
                source_backend="rtsp",
                preview_enabled=True,
            ),
            1,
        ),
    )
    runtime.process = cast(asyncio.subprocess.Process, _FakeProcess(pid=4242))
    runtime.last_heartbeat_at = datetime.now(timezone.utc)
    runtime.last_error = "runtime worker exited with code 137"

    async def _raise_send_command(
        handle: SubprocessRuntimeHandle,
        command_type: object,
        camera_name: str,
        *,
        viewer_id: str | None = None,
        response_timeout_s: float | None = None,
    ) -> object:
        _ = (handle, command_type, camera_name, viewer_id, response_timeout_s)
        raise RuntimeError("preview command failed")

    monkeypatch.setattr(controller, "_send_command", _raise_send_command)

    try:
        # When: Preview status, ensure, and stop all hit the command failure path
        status = await controller.get_preview_status(runtime, "front")
        ensured = await controller.ensure_preview_active(runtime, "front")
        with pytest.raises(PreviewRuntimeUnavailableError, match="preview command failed"):
            await controller.force_stop_preview(runtime, "front")

        # Then: Preview failures stay local and preserve the runtime-wide error context
        assert status.state == PreviewState.ERROR
        assert status.last_error == "preview command failed"
        assert isinstance(ensured, CameraPreviewStartRefusal)
        assert ensured.reason == PreviewRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE
        assert ensured.message == "preview command failed"
        assert runtime.last_error == "runtime worker exited with code 137"
    finally:
        runtime.process = None
        await controller._finalize_handle(runtime)


@pytest.mark.asyncio
@pytest.mark.parametrize("webrtc", [False, True], ids=["hls", "webrtc"])
async def test_subprocess_controller_uses_extended_timeout_for_preview_activation_command(
    monkeypatch: pytest.MonkeyPatch,
    webrtc: bool,
) -> None:
    # Given: A runtime with distinct command deadlines and a long WebRTC offer timeout.
    controller = SubprocessRuntimeController(command_timeout_s=1.0, preview_start_timeout_s=7.5)
    config = _make_config(
        watch_dir="/tmp/preview-timeout", source_backend="rtsp", preview_enabled=True
    )
    if webrtc:
        config.preview = PreviewConfig(
            enabled=True,
            backend="webrtc",
            config=WebRTCPreviewConfig(negotiation_timeout_s=40, advertised_ip="127.0.0.1"),
        )
    runtime = cast(SubprocessRuntimeHandle, await controller.build_candidate(config, 1))
    runtime.process = cast(asyncio.subprocess.Process, _FakeProcess(pid=4242))
    runtime.last_heartbeat_at = datetime.now(timezone.utc)
    observed_timeout_s: dict[WorkerCommandType, float] = {}

    async def _fake_send_command(
        handle: SubprocessRuntimeHandle,
        command_type: WorkerCommandType,
        camera_name: str,
        *,
        response_timeout_s: float,
        **fields: object,
    ) -> WorkerCommandResult:
        observed_timeout_s[command_type] = response_timeout_s
        return WorkerCommandResult(
            command=command_type,
            command_id="cmd-preview-timeout",
            generation=1,
            correlation_id=runtime.correlation_id,
            camera_name=camera_name,
            status=WorkerPreviewStatusPayload(
                enabled=True, state=PreviewState.READY, viewer_count=1
            ),
            preview_answer=PreviewAnswer(session_id="peer", sdp="v=0"),
            preview_session_action=PreviewSessionAction(accepted=True),
        )

    monkeypatch.setattr(controller, "_send_command", _fake_send_command)

    try:
        # When: Ensuring preview is active through the subprocess controller
        ensured = await controller.ensure_preview_active(runtime, "front")

        # Then: Preview activation uses the extended response timeout and still returns status
        if webrtc:
            # A worker may activate camera media again while negotiating the first offer.
            await controller.negotiate_preview(
                runtime, "front", offer=PreviewOffer(sdp="v=0"), lease_expires_at=100
            )
            await controller.renew_preview_session(
                runtime, "front", session_id="peer", lease_expires_at=100
            )
            await controller.close_preview_session(runtime, "front", session_id="peer")
            activation = observed_timeout_s[WorkerCommandType.PREVIEW_ENSURE_ACTIVE]
            assert activation >= 5 + 11 + 2 + 11
            assert observed_timeout_s[WorkerCommandType.PREVIEW_NEGOTIATE] >= activation + 40 + 2
            assert observed_timeout_s[WorkerCommandType.PREVIEW_RENEW_SESSION] == 7.5
            assert observed_timeout_s[WorkerCommandType.PREVIEW_CLOSE_SESSION] == 7.5
        else:
            assert observed_timeout_s[WorkerCommandType.PREVIEW_ENSURE_ACTIVE] == 7.5
        assert isinstance(ensured, CameraPreviewStatus)
        assert ensured.state == PreviewState.READY
    finally:
        runtime.process = None
        await controller._finalize_handle(runtime)


@pytest.mark.asyncio
async def test_subprocess_controller_uses_extended_timeout_for_talk_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Talk status should use the extended talk response timeout."""
    # Given: An RTSP runtime handle and controller with distinct command timeouts
    controller = SubprocessRuntimeController(
        command_timeout_s=1.0,
        talk_command_timeout_s=7.5,
    )
    runtime = cast(
        SubprocessRuntimeHandle,
        await controller.build_candidate(
            _make_config(
                watch_dir="/tmp/talk-status-timeout",
                source_backend="rtsp",
            ),
            1,
        ),
    )
    runtime.process = cast(asyncio.subprocess.Process, _FakeProcess(pid=4242))
    runtime.last_heartbeat_at = datetime.now(timezone.utc)
    observed_timeout_s: list[float | None] = []

    async def _fake_send_command(
        handle: SubprocessRuntimeHandle,
        command_type: object,
        camera_name: str,
        *,
        viewer_id: str | None = None,
        session_id: str | None = None,
        talk_input: TalkInputFormat | None = None,
        response_timeout_s: float | None = None,
    ) -> WorkerCommandResult:
        _ = (handle, command_type, camera_name, viewer_id, session_id, talk_input)
        observed_timeout_s.append(response_timeout_s)
        return WorkerCommandResult(
            command=WorkerCommandType.TALK_STATUS,
            command_id="cmd-talk-status-timeout",
            generation=1,
            correlation_id=runtime.correlation_id,
            camera_name="front",
            talk_status=WorkerTalkStatusPayload(
                enabled=True,
                policy_enabled=True,
                state=TalkState.IDLE,
                backend="onvif_rtsp_backchannel",
                backend_reason="Selected ONVIF RTSP backchannel by standards-first auto probing",
            ),
        )

    monkeypatch.setattr(controller, "_send_command", _fake_send_command)

    try:
        # When: Fetching talk status through the subprocess controller
        status = await controller.get_talk_status(runtime, "front")

        # Then: The command uses the extended talk timeout for camera probing
        assert observed_timeout_s == [7.5]
        assert status.state == TalkState.IDLE
        assert status.backend == "onvif_rtsp_backchannel"
        assert (
            status.backend_reason
            == "Selected ONVIF RTSP backchannel by standards-first auto probing"
        )
    finally:
        runtime.process = None
        await controller._finalize_handle(runtime)


@pytest.mark.asyncio
async def test_subprocess_controller_uses_extended_timeout_for_talk_prepare(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Talk prepare should allow enough time for camera capability probing."""
    # Given: An RTSP runtime handle and controller with a short generic command timeout
    controller = SubprocessRuntimeController(
        command_timeout_s=1.0,
        talk_command_timeout_s=7.5,
    )
    runtime = cast(
        SubprocessRuntimeHandle,
        await controller.build_candidate(
            _make_config(
                watch_dir="/tmp/talk-prepare-timeout",
                source_backend="rtsp",
            ),
            1,
        ),
    )
    runtime.process = cast(asyncio.subprocess.Process, _FakeProcess(pid=4242))
    runtime.last_heartbeat_at = datetime.now(timezone.utc)
    input_format = TalkInputFormat()
    observed_timeout_s: list[float | None] = []

    async def _fake_send_command(
        handle: SubprocessRuntimeHandle,
        command_type: object,
        camera_name: str,
        *,
        viewer_id: str | None = None,
        session_id: str | None = None,
        talk_input: TalkInputFormat | None = None,
        response_timeout_s: float | None = None,
    ) -> WorkerCommandResult:
        _ = (handle, command_type, camera_name, viewer_id, talk_input)
        observed_timeout_s.append(response_timeout_s)
        return WorkerCommandResult(
            command=WorkerCommandType.TALK_PREPARE_SESSION,
            command_id="cmd-talk-prepare-timeout",
            generation=1,
            correlation_id=runtime.correlation_id,
            camera_name="front",
            talk_prepare=WorkerTalkPreparePayload(
                session_id=session_id or "tk_timeout",
                input=input_format,
            ),
        )

    monkeypatch.setattr(controller, "_send_command", _fake_send_command)

    try:
        # When: Preparing a talk session through the subprocess controller
        prepared = await controller.prepare_talk_session(
            runtime,
            "front",
            session_id="tk_timeout",
            input_format=input_format,
        )

        # Then: The command uses the extended talk timeout and still returns a session
        assert observed_timeout_s == [7.5]
        assert isinstance(prepared, CameraTalkSessionPrepared)
        assert prepared.session_id == "tk_timeout"
    finally:
        runtime.process = None
        await controller._finalize_handle(runtime)


@pytest.mark.asyncio
async def test_subprocess_controller_talk_error_status_preserves_policy_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback talk statuses should not collapse policy into effective enablement."""
    # Given: Global talk is disabled but the camera policy still allows talkback
    controller = SubprocessRuntimeController(command_timeout_s=1.0)
    runtime = cast(
        SubprocessRuntimeHandle,
        await controller.build_candidate(
            _make_config(
                watch_dir="/tmp/talk-policy-fallback",
                source_backend="rtsp",
                talk_enabled=False,
            ),
            1,
        ),
    )
    runtime.process = cast(asyncio.subprocess.Process, _FakeProcess(pid=4242))
    runtime.last_heartbeat_at = datetime.now(timezone.utc)

    async def _raise_send_command(
        handle: SubprocessRuntimeHandle,
        command_type: object,
        camera_name: str,
        *,
        viewer_id: str | None = None,
        session_id: str | None = None,
        talk_input: TalkInputFormat | None = None,
        response_timeout_s: float | None = None,
    ) -> WorkerCommandResult:
        _ = (
            handle,
            command_type,
            camera_name,
            viewer_id,
            session_id,
            talk_input,
            response_timeout_s,
        )
        raise RuntimeError("talk command failed")

    monkeypatch.setattr(controller, "_send_command", _raise_send_command)

    try:
        # When: Talk status falls back after a worker command failure
        status = await controller.get_talk_status(runtime, "front")

        # Then: Effective enablement is disabled while per-camera policy is preserved
        assert status.enabled is False
        assert status.policy_enabled is True
        assert status.state == TalkState.DISABLED
    finally:
        runtime.process = None
        await controller._finalize_handle(runtime)


@pytest.mark.asyncio
async def test_subprocess_controller_preserves_talk_stream_refusal_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker talk_refusal payloads should not collapse to generic runtime errors."""
    # Given: A worker returns a typed talk stream refusal payload.
    controller = SubprocessRuntimeController(command_timeout_s=1.0)
    runtime = cast(
        SubprocessRuntimeHandle,
        await controller.build_candidate(
            _make_config(
                watch_dir="/tmp/talk-refusal",
                source_backend="rtsp",
            ),
            1,
        ),
    )
    runtime.process = cast(asyncio.subprocess.Process, _FakeProcess(pid=4242))
    runtime.last_heartbeat_at = datetime.now(timezone.utc)

    class _FakeReader:
        async def readline(self) -> bytes:
            return b"{}\n"

    class _FakeWriter:
        def write(self, data: bytes) -> None:
            _ = data

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            return None

        async def wait_closed(self) -> None:
            return None

    async def _fake_open_unix_connection(path: str) -> tuple[_FakeReader, _FakeWriter]:
        _ = path
        return _FakeReader(), _FakeWriter()

    def _fake_parse_command_result(raw_response: bytes, command: object) -> WorkerCommandResult:
        _ = (raw_response, command)
        return WorkerCommandResult(
            command=WorkerCommandType.TALK_STREAM_OPEN,
            command_id="cmd-talk-refusal",
            generation=1,
            correlation_id=runtime.correlation_id,
            camera_name="front",
            talk_refusal=WorkerTalkRefusalPayload(
                reason=TalkRefusalReason.INVALID_AUDIO_FRAME,
                message="Talk input format does not match the reserved session",
            ),
        )

    monkeypatch.setattr(asyncio, "open_unix_connection", _fake_open_unix_connection)
    monkeypatch.setattr(controller, "_parse_command_result", _fake_parse_command_result)

    try:
        # When: Opening the talk stream through the subprocess controller.
        with pytest.raises(TalkStreamOpenRefused) as error:
            await controller.open_talk_stream(
                runtime,
                "front",
                session_id="tk_1",
                input_format=TalkInputFormat(),
            )

        # Then: The refusal reason and message are preserved for API/UI mapping.
        assert error.value.reason == TalkRefusalReason.INVALID_AUDIO_FRAME
        assert str(error.value) == "Talk input format does not match the reserved session"
    finally:
        runtime.process = None
        await controller._finalize_handle(runtime)


@pytest.mark.asyncio
async def test_subprocess_controller_uses_extended_timeout_for_talk_stream_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TALK_STREAM_OPEN should allow enough time for RTSP DESCRIBE/SETUP/PLAY."""
    controller = SubprocessRuntimeController(
        command_timeout_s=0.01,
        talk_command_timeout_s=0.2,
    )
    runtime = cast(
        SubprocessRuntimeHandle,
        await controller.build_candidate(
            _make_config(
                watch_dir="/tmp/talk-open-timeout",
                source_backend="rtsp",
            ),
            1,
        ),
    )
    runtime.process = cast(asyncio.subprocess.Process, _FakeProcess(pid=4242))
    runtime.last_heartbeat_at = datetime.now(timezone.utc)

    class _SlowReader:
        async def readline(self) -> bytes:
            await asyncio.sleep(0.05)
            return b"{}\n"

    class _CapturingWriter:
        def __init__(self) -> None:
            self.closed = False

        def write(self, data: bytes) -> None:
            _ = data

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

        async def wait_closed(self) -> None:
            return None

    writer = _CapturingWriter()

    async def _fake_open_unix_connection(path: str) -> tuple[_SlowReader, _CapturingWriter]:
        _ = path
        return _SlowReader(), writer

    def _fake_parse_command_result(raw_response: bytes, command: object) -> WorkerCommandResult:
        _ = raw_response
        assert isinstance(command, WorkerCommand)
        return WorkerCommandResult(
            command=WorkerCommandType.TALK_STREAM_OPEN,
            command_id=command.command_id,
            generation=runtime.generation,
            correlation_id=runtime.correlation_id,
            camera_name="front",
            talk_status=WorkerTalkStatusPayload(
                enabled=True,
                policy_enabled=True,
                state=TalkState.ACTIVE,
                selected_codec="PCMU/8000",
                backend="onvif_rtsp_backchannel",
                backend_reason="Selected ONVIF RTSP backchannel by standards-first auto probing",
            ),
        )

    monkeypatch.setattr(asyncio, "open_unix_connection", _fake_open_unix_connection)
    monkeypatch.setattr(controller, "_parse_command_result", _fake_parse_command_result)

    try:
        # Given: A worker talk open response that is slower than the generic command timeout
        # When: Opening a talk stream through the subprocess controller
        stream = await controller.open_talk_stream(
            runtime,
            "front",
            session_id="tk_1",
            input_format=TalkInputFormat(),
        )

        # Then: The controller waits for the extended talk timeout and keeps the stream open
        assert stream.selected_codec == "PCMU/8000"
        assert stream.backend == "onvif_rtsp_backchannel"
        assert (
            stream.backend_reason
            == "Selected ONVIF RTSP backchannel by standards-first auto probing"
        )
        assert stream.writer is writer
        assert writer.closed is False
    finally:
        runtime.process = None
        await controller._finalize_handle(runtime)


@pytest.mark.asyncio
async def test_subprocess_controller_maps_talk_stream_open_camera_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TALK_STREAM_OPEN should preserve worker camera-not-found responses."""
    # Given: A worker that reports the requested talk stream camera disappeared.
    controller = SubprocessRuntimeController()
    runtime = cast(
        SubprocessRuntimeHandle,
        await controller.build_candidate(
            _make_config(
                watch_dir="/tmp/talk-open-missing-camera",
                source_backend="rtsp",
            ),
            1,
        ),
    )
    runtime.process = cast(asyncio.subprocess.Process, _FakeProcess(pid=4242))
    runtime.last_heartbeat_at = datetime.now(timezone.utc)

    class _Reader:
        async def readline(self) -> bytes:
            return b"{}\n"

    class _Writer:
        def write(self, data: bytes) -> None:
            _ = data

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            return None

        async def wait_closed(self) -> None:
            return None

    async def _fake_open_unix_connection(path: str) -> tuple[_Reader, _Writer]:
        _ = path
        return _Reader(), _Writer()

    def _fake_parse_command_result(raw_response: bytes, command: object) -> WorkerCommandResult:
        _ = raw_response
        assert isinstance(command, WorkerCommand)
        return WorkerCommandResult(
            command=WorkerCommandType.TALK_STREAM_OPEN,
            command_id=command.command_id,
            generation=runtime.generation,
            correlation_id=runtime.correlation_id,
            camera_name="front",
            error_code=WorkerCommandErrorCode.CAMERA_NOT_FOUND,
            error_message="missing camera",
        )

    monkeypatch.setattr(asyncio, "open_unix_connection", _fake_open_unix_connection)
    monkeypatch.setattr(controller, "_parse_command_result", _fake_parse_command_result)

    try:
        # When: Opening a talk stream through the subprocess controller.
        # Then: The controller raises the typed camera-not-found error.
        with pytest.raises(TalkCameraNotFoundError):
            await controller.open_talk_stream(
                runtime,
                "front",
                session_id="tk_1",
                input_format=TalkInputFormat(),
            )
    finally:
        runtime.process = None
        await controller._finalize_handle(runtime)


@pytest.mark.asyncio
async def test_subprocess_controller_uses_extended_timeout_for_talk_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TALK_STOP_SESSION should use the talk-specific response timeout."""
    controller = SubprocessRuntimeController(
        command_timeout_s=0.01,
        talk_command_timeout_s=0.2,
    )
    runtime = cast(
        SubprocessRuntimeHandle,
        await controller.build_candidate(
            _make_config(
                watch_dir="/tmp/talk-stop-timeout",
                source_backend="rtsp",
            ),
            1,
        ),
    )
    runtime.process = cast(asyncio.subprocess.Process, _FakeProcess(pid=4242))
    runtime.last_heartbeat_at = datetime.now(timezone.utc)
    captured_command: WorkerCommand | None = None

    class _SlowReader:
        async def readline(self) -> bytes:
            await asyncio.sleep(0.05)
            assert captured_command is not None
            return (
                WorkerCommandResult(
                    command=WorkerCommandType.TALK_STOP_SESSION,
                    command_id=captured_command.command_id,
                    generation=runtime.generation,
                    correlation_id=runtime.correlation_id,
                    camera_name="front",
                    talk_stop_result=WorkerTalkStopPayload(
                        accepted=True,
                        state=TalkState.IDLE,
                    ),
                )
                .model_dump_json()
                .encode("utf-8")
                + b"\n"
            )

    class _CapturingWriter:
        def write(self, data: bytes) -> None:
            nonlocal captured_command
            captured_command = WorkerCommand.model_validate_json(data.decode("utf-8"))

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            return None

        async def wait_closed(self) -> None:
            return None

    async def _fake_open_unix_connection(path: str) -> tuple[_SlowReader, _CapturingWriter]:
        _ = path
        return _SlowReader(), _CapturingWriter()

    monkeypatch.setattr(asyncio, "open_unix_connection", _fake_open_unix_connection)

    try:
        # Given: A worker stop response slower than the generic command timeout
        # When: Stopping a talk session through the subprocess controller
        result = await controller.stop_talk_session(
            runtime,
            "front",
            session_id="tk_1",
        )

        # Then: The controller waits for the extended talk timeout
        assert result.accepted is True
        assert result.state is TalkState.IDLE
    finally:
        runtime.process = None
        await controller._finalize_handle(runtime)


@pytest.mark.asyncio
async def test_subprocess_controller_talk_prepare_rejects_stale_worker_without_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Talk prepare should fail fast when the worker heartbeat is stale."""
    controller = SubprocessRuntimeController(heartbeat_stale_s=0.01)
    runtime = cast(
        SubprocessRuntimeHandle,
        await controller.build_candidate(
            _make_config(
                watch_dir="/tmp/talk-prepare-stale",
                source_backend="rtsp",
            ),
            1,
        ),
    )
    runtime.process = cast(asyncio.subprocess.Process, _FakeProcess(pid=4242))
    runtime.last_heartbeat_at = datetime.now(timezone.utc) - timedelta(seconds=60)

    async def _unexpected_send_command(*_: object, **__: object) -> WorkerCommandResult:
        raise AssertionError("stale workers should not receive talk prepare commands")

    monkeypatch.setattr(controller, "_send_command", _unexpected_send_command)

    try:
        # Given: A runtime worker whose heartbeat is stale
        # When: Preparing a talk session through the subprocess controller
        result = await controller.prepare_talk_session(
            runtime,
            "front",
            session_id="tk_stale",
            input_format=TalkInputFormat(),
        )

        # Then: The request is refused locally without writing to the dead worker socket
        assert isinstance(result, CameraTalkStartRefusal)
        assert result.reason == TalkRefusalReason.RUNTIME_UNAVAILABLE
        assert "heartbeat timed out" in result.message
    finally:
        runtime.process = None
        await controller._finalize_handle(runtime)


@pytest.mark.asyncio
async def test_subprocess_controller_talk_status_reports_stale_worker_without_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Talk status should report stale runtime state without touching worker IPC."""
    controller = SubprocessRuntimeController(heartbeat_stale_s=0.01)
    runtime = cast(
        SubprocessRuntimeHandle,
        await controller.build_candidate(
            _make_config(
                watch_dir="/tmp/talk-status-stale",
                source_backend="rtsp",
            ),
            1,
        ),
    )
    runtime.process = cast(asyncio.subprocess.Process, _FakeProcess(pid=4242))
    runtime.last_heartbeat_at = datetime.now(timezone.utc) - timedelta(seconds=60)

    async def _unexpected_send_command(*_: object, **__: object) -> WorkerCommandResult:
        raise AssertionError("stale workers should not receive talk status commands")

    monkeypatch.setattr(controller, "_send_command", _unexpected_send_command)

    try:
        # Given: A runtime worker whose heartbeat is stale
        # When: Reading talk status through the subprocess controller
        status = await controller.get_talk_status(runtime, "front")

        # Then: Status reports runtime error state without writing to the dead worker socket
        assert status.enabled is True
        assert status.policy_enabled is True
        assert status.state == TalkState.ERROR
        assert status.last_error == "runtime worker heartbeat timed out"
    finally:
        runtime.process = None
        await controller._finalize_handle(runtime)


@pytest.mark.asyncio
async def test_subprocess_controller_open_talk_stream_rejects_stale_worker_without_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Talk stream attach should fail fast when the active worker heartbeat is stale."""
    # Given: A runtime worker whose heartbeat is stale.
    controller = SubprocessRuntimeController(heartbeat_stale_s=0.01)
    runtime = cast(
        SubprocessRuntimeHandle,
        await controller.build_candidate(
            _make_config(
                watch_dir="/tmp/talk-open-stale",
                source_backend="rtsp",
            ),
            1,
        ),
    )
    runtime.process = cast(asyncio.subprocess.Process, _FakeProcess(pid=4242))
    runtime.last_heartbeat_at = datetime.now(timezone.utc) - timedelta(seconds=60)

    async def _unexpected_open_unix_connection(*_: object, **__: object) -> object:
        raise AssertionError("stale workers should not open talk command sockets")

    monkeypatch.setattr(asyncio, "open_unix_connection", _unexpected_open_unix_connection)

    try:
        # When: Opening a talk stream through the subprocess controller.
        # Then: The controller fails before command-socket attachment.
        with pytest.raises(TalkRuntimeUnavailableError, match="heartbeat timed out"):
            await controller.open_talk_stream(
                runtime,
                "front",
                session_id="tk_stale",
                input_format=TalkInputFormat(),
            )
    finally:
        runtime.process = None
        await controller._finalize_handle(runtime)


@pytest.mark.parametrize(
    ("response_updates", "expected_message"),
    [
        ({"generation": 2}, "wrong generation"),
        ({"correlation_id": "wrong-correlation"}, "wrong correlation id"),
        ({"command_id": "wrong-command-id"}, "wrong command"),
        ({"command": WorkerCommandType.PREVIEW_STATUS}, "wrong command type"),
        ({"camera_name": "back"}, "wrong camera"),
    ],
)
def test_subprocess_controller_rejects_mismatched_worker_talk_responses(
    response_updates: dict[str, object],
    expected_message: str,
) -> None:
    """Worker responses must match the request before they affect runtime state."""
    # Given: A talk command response whose protocol identity does not match the request.
    command = WorkerCommand(
        command=WorkerCommandType.TALK_STATUS,
        command_id="cmd-talk-status",
        generation=1,
        correlation_id="expected-correlation",
        camera_name="front",
    )
    response = WorkerCommandResult(
        command=WorkerCommandType.TALK_STATUS,
        command_id="cmd-talk-status",
        generation=1,
        correlation_id="expected-correlation",
        camera_name="front",
        talk_status=WorkerTalkStatusPayload(
            enabled=True,
            policy_enabled=True,
            state=TalkState.IDLE,
        ),
    ).model_copy(update=response_updates)

    raw_response = response.model_dump_json().encode("utf-8")

    # When: Parsing the response for the original command.
    # Then: The controller rejects it before using the worker payload.
    with pytest.raises(RuntimeError, match=expected_message):
        SubprocessRuntimeController._parse_command_result(raw_response, command)


@pytest.mark.asyncio
async def test_subprocess_controller_open_talk_stream_closes_writer_when_worker_returns_no_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dead worker stream should not leak the controller-side command socket."""
    controller = SubprocessRuntimeController(command_timeout_s=1.0)
    runtime = cast(
        SubprocessRuntimeHandle,
        await controller.build_candidate(
            _make_config(
                watch_dir="/tmp/talk-open-no-response",
                source_backend="rtsp",
            ),
            1,
        ),
    )
    runtime.process = cast(asyncio.subprocess.Process, _FakeProcess(pid=4242))
    runtime.last_heartbeat_at = datetime.now(timezone.utc)

    class _NoResponseReader:
        async def readline(self) -> bytes:
            return b""

    class _CapturingWriter:
        def __init__(self) -> None:
            self.closed = False
            self.waited_closed = False
            self.writes: list[bytes] = []

        def write(self, data: bytes) -> None:
            self.writes.append(data)

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

        async def wait_closed(self) -> None:
            self.waited_closed = True

    writer = _CapturingWriter()

    async def _fake_open_unix_connection(path: str) -> tuple[_NoResponseReader, _CapturingWriter]:
        _ = path
        return _NoResponseReader(), writer

    monkeypatch.setattr(asyncio, "open_unix_connection", _fake_open_unix_connection)

    try:
        # Given: A worker command socket that closes without returning TALK_STREAM_OPEN
        # When: The controller attaches a talk stream
        with pytest.raises(TalkRuntimeUnavailableError, match="without a response"):
            await controller.open_talk_stream(
                runtime,
                "front",
                session_id="tk_1",
                input_format=TalkInputFormat(),
            )

        # Then: The command socket writer is closed instead of being leaked
        assert writer.writes
        assert writer.closed is True
        assert writer.waited_closed is True
    finally:
        runtime.process = None
        await controller._finalize_handle(runtime)


@pytest.mark.asyncio
@pytest.mark.subprocess
async def test_subprocess_controller_escalates_to_sigkill_when_worker_ignores_term() -> None:
    """Controller should SIGKILL runtime worker when graceful TERM does not stop it."""
    # Given: A harness worker configured to ignore SIGTERM
    controller = SubprocessRuntimeController(
        startup_timeout_s=3.0,
        shutdown_timeout_s=0.1,
        kill_timeout_s=1.0,
        worker_heartbeat_interval_s=0.05,
        heartbeat_stale_s=1.0,
        worker_module="homesec.runtime.test_worker_harness",
        worker_extra_args=("--harness-scenario", "ignore-term"),
    )
    runtime = cast(
        SubprocessRuntimeHandle,
        await controller.build_candidate(_make_config(watch_dir="/tmp/b"), 1),
    )

    # When: Starting and shutting down the worker
    await controller.start_runtime(runtime)
    await controller.shutdown_runtime(runtime)

    # Then: Shutdown escalates and process exits due to SIGKILL
    assert runtime.worker_exit_code is not None
    assert runtime.worker_exit_code < 0
    assert abs(runtime.worker_exit_code) == signal.SIGKILL
    assert runtime.is_running is False


@pytest.mark.asyncio
@pytest.mark.subprocess
async def test_runtime_manager_rolls_back_when_subprocess_candidate_fails_startup() -> None:
    """Reload should rollback to prior generation when candidate worker fails startup."""
    # Given: Runtime manager with generation 1 active using harness worker
    controller = SubprocessRuntimeController(
        startup_timeout_s=3.0,
        shutdown_timeout_s=1.0,
        kill_timeout_s=1.0,
        worker_heartbeat_interval_s=0.05,
        heartbeat_stale_s=1.0,
        worker_module="homesec.runtime.test_worker_harness",
    )
    manager = RuntimeManager(controller)
    config_v1 = _make_config(watch_dir="/tmp/v1")
    config_v2 = _make_config(watch_dir="/tmp/v2")
    await manager.start_initial_runtime(config_v1)

    try:
        # When: Reloading with a candidate configured to fail startup
        controller.worker_extra_args = ("--harness-scenario", "startup-fail")
        request = manager.request_reload(config_v2)
        result = await manager.wait_for_reload()

        # Then: Reload fails and generation 1 remains active and running
        assert request.accepted is True
        assert result is not None
        assert result.success is False
        assert result.generation == 1
        active = manager.active_runtime
        assert isinstance(active, SubprocessRuntimeHandle)
        assert active.generation == 1
        assert active.is_running is True
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_build_candidate_cleans_temp_dir_when_socket_bind_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_candidate should clean temporary artifacts when IPC endpoint setup fails."""

    class _FailingLoop:
        async def create_datagram_endpoint(self, *args: object, **kwargs: object) -> object:
            _ = (args, kwargs)
            raise RuntimeError("socket bind failed")

    uuid_values = iter(
        [
            uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"),
            uuid.UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"),
        ]
    )
    monkeypatch.setattr(
        "homesec.runtime.subprocess_controller.uuid.uuid4",
        lambda: next(uuid_values),
    )
    monkeypatch.setattr(
        "homesec.runtime.subprocess_controller.asyncio.get_running_loop",
        lambda: _FailingLoop(),
    )

    # Given: Controller candidate creation where socket binding fails after temp files are written
    controller = SubprocessRuntimeController()
    expected_temp_dir = Path(tempfile.gettempdir()) / "hsrt-aaaaaaaaaa"

    # When: Building a candidate runtime
    with pytest.raises(RuntimeError, match="socket bind failed"):
        await controller.build_candidate(_make_config(watch_dir="/tmp/fail"), generation=1)

    # Then: Temporary directory and config artifacts are cleaned up
    assert not expected_temp_dir.exists()


def test_worker_event_protocol_drops_mismatched_correlation_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Worker protocol should reject events with a mismatched correlation_id."""
    # Given: Worker protocol configured for generation 1 and correlation 'expected'
    queue: asyncio.Queue[WorkerEvent] = asyncio.Queue()
    protocol = _WorkerEventProtocol(queue, generation=1, correlation_id="expected")
    event = WorkerEvent(
        event=WorkerEventType.HEARTBEAT,
        generation=1,
        correlation_id="unexpected",
        pid=1234,
    )

    # When: Receiving a datagram from a mismatched correlation id
    with caplog.at_level("WARNING"):
        protocol.datagram_received(event.model_dump_json().encode("utf-8"), ("", 0))

    # Then: Event is dropped and warning is emitted
    assert queue.empty()
    assert "Dropped worker event with mismatched correlation id" in caplog.text


def test_signal_process_group_logs_warning_on_getpgid_permission_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Process-group signaling should warn on unexpected getpgid OS errors."""

    def _raise_permission_error(pid: int) -> int:
        _ = pid
        raise PermissionError("permission denied")

    # Given: getpgid unexpectedly fails with permission error
    monkeypatch.setattr("homesec.runtime.subprocess_controller.os.getpgid", _raise_permission_error)

    # When: Signaling the process group
    with caplog.at_level("WARNING"):
        SubprocessRuntimeController._signal_process_group(1234, signal.SIGTERM)

    # Then: Controller logs a warning instead of silently swallowing the error
    assert "Failed to resolve process group" in caplog.text


def test_signal_process_group_logs_warning_on_killpg_permission_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Process-group signaling should warn on unexpected killpg OS errors."""

    def _return_pgid(pid: int) -> int:
        return pid

    def _raise_permission_error(pgid: int, sig: signal.Signals) -> None:
        _ = (pgid, sig)
        raise PermissionError("permission denied")

    # Given: getpgid succeeds but killpg fails with permission error
    monkeypatch.setattr("homesec.runtime.subprocess_controller.os.getpgid", _return_pgid)
    monkeypatch.setattr("homesec.runtime.subprocess_controller.os.killpg", _raise_permission_error)

    # When: Signaling the process group
    with caplog.at_level("WARNING"):
        SubprocessRuntimeController._signal_process_group(1234, signal.SIGTERM)

    # Then: Controller logs a warning for unexpected killpg failure
    assert "Failed to signal process group" in caplog.text
