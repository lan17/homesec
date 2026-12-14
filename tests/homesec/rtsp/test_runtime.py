"""Hermetic tests for RTSPSource reconnect and recording behavior."""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from queue import Queue
from threading import Event, Thread, current_thread
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError
from tests.homesec.inspection_helpers import inspection_helper, inspection_requests

from homesec.models.clip import Clip
from homesec.models.config import CameraTalkConfig, TalkConfig
from homesec.models.talk import (
    TalkCapabilityProbeResult,
    TalkCapabilityState,
    TalkRefusalReason,
    TalkSessionOpenRequest,
    TalkSessionPrepareRequest,
    TalkState,
)
from homesec.sources.rtsp.core import RTSPRunState, RTSPSource, RTSPSourceConfig
from homesec.sources.rtsp.discovery import ProbeStreamInfo
from homesec.sources.rtsp.inspection import InspectionFailure, InspectionGroup
from homesec.sources.rtsp.live_publisher import (
    LivePublisherRefusalReason,
    LivePublisherStartRefusal,
    LivePublisherState,
    LivePublisherStatus,
)
from homesec.sources.rtsp.preflight import (
    CameraPreflightDiagnostics,
    CameraPreflightOutcome,
    PreflightError,
)
from homesec.sources.rtsp.recorder import RecordingHandle
from homesec.sources.rtsp.recording_profile import MotionProfile, build_default_recording_profile
from homesec.sources.rtsp.talk.errors import RTSPAuthenticationError
from homesec.sources.rtsp.talk.manager import TalkManagerError


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)

    def now(self) -> float:
        return self._now

    def sleep(self, seconds: float) -> None:
        self._now += float(seconds)


class FakeFramePipeline:
    def __init__(
        self,
        *,
        frames: list[bytes] | None = None,
        fail_start_times: int = 0,
        fail_urls: set[str] | None = None,
        on_empty: Callable[[], None] | None = None,
    ) -> None:
        self.frame_width = 2
        self.frame_height = 2
        self._frames = list(frames or [])
        self._fail_start_times = int(fail_start_times)
        self._fail_urls = set(fail_urls or set())
        self._on_empty = on_empty
        self.start_calls: list[str] = []
        self._running = False
        self._exit_code: int | None = None
        self.frames_read = 0

    def start(self, rtsp_url: str) -> None:
        self.start_calls.append(rtsp_url)
        if self._fail_start_times > 0 or rtsp_url in self._fail_urls:
            if self._fail_start_times > 0:
                self._fail_start_times -= 1
            self._running = False
            self._exit_code = 1
            raise RuntimeError("start failed")
        self._running = True
        self._exit_code = None

    def stop(self) -> None:
        self._running = False
        self._exit_code = 0

    def read_frame(self, timeout_s: float) -> bytes | None:
        if not self._running:
            return None
        if self._frames:
            self.frames_read += 1
            return self._frames.pop(0)
        if self._on_empty:
            self._on_empty()
        return None

    def is_running(self) -> bool:
        return self._running

    def exit_code(self) -> int | None:
        return self._exit_code


@dataclass(frozen=True)
class DummyProc:
    pid: int
    returncode: int | None = None


class FakeRecorder:
    def __init__(
        self, *, finalized: bool | None = None, stop_error: Exception | None = None
    ) -> None:
        self.started: list[Path] = []
        self.stopped: list[RecordingHandle] = []
        self.dead: set[RecordingHandle] = set()
        self.calls: list[str] = []
        self.finalized = finalized
        self.stop_error = stop_error
        self.fail_start = False
        self.start_calls = 0
        self._pid = 1000

    def start(self, output_file: Path, stderr_log: Path) -> DummyProc | None:
        _ = stderr_log
        self.calls.append("start")
        self.start_calls += 1
        if self.fail_start:
            return None
        proc = DummyProc(pid=self._pid)
        self._pid += 1
        self.started.append(output_file)
        return proc

    def stop(self, proc: RecordingHandle, output_file: Path | None) -> bool | None:
        _ = output_file
        self.calls.append("stop")
        self.stopped.append(proc)
        if self.stop_error is not None:
            raise self.stop_error
        return self.finalized

    def is_alive(self, proc: RecordingHandle) -> bool:
        return proc not in self.dead


class FakeLivePublisher:
    def __init__(self) -> None:
        self._status = LivePublisherStatus(state=LivePublisherState.IDLE)
        self.ensure_result: LivePublisherStatus | LivePublisherStartRefusal = self._status
        self.viewer_activity: list[str | None] = []
        self.recording_active: list[bool] = []
        self.concurrent_preview_downgrades: list[str] = []
        self.stop_calls = 0
        self.shutdown_calls = 0

    def status(self) -> LivePublisherStatus:
        return self._status

    def ensure_active(self) -> LivePublisherStatus | LivePublisherStartRefusal:
        return self.ensure_result

    def downgrade_concurrent_preview(self, reason: str) -> None:
        self.concurrent_preview_downgrades.append(reason)

    def request_stop(self) -> None:
        self.stop_calls += 1

    def note_viewer_activity(self, viewer_id: str | None = None) -> None:
        self.viewer_activity.append(viewer_id)

    def sync_recording_active(self, recording_active: bool) -> None:
        self.recording_active.append(recording_active)

    def shutdown(self) -> None:
        self.shutdown_calls += 1


class RaisingLivePublisher:
    def __init__(self, *, methods: set[str]) -> None:
        self._methods = methods

    def _raise_if_configured(self, method: str) -> None:
        if method in self._methods:
            raise RuntimeError(f"{method} boom")

    def status(self) -> LivePublisherStatus:
        self._raise_if_configured("status")
        return LivePublisherStatus(state=LivePublisherState.READY)

    def ensure_active(self) -> LivePublisherStatus | LivePublisherStartRefusal:
        self._raise_if_configured("ensure_active")
        return LivePublisherStatus(state=LivePublisherState.READY)

    def downgrade_concurrent_preview(self, reason: str) -> None:
        _ = reason
        self._raise_if_configured("downgrade_concurrent_preview")

    def request_stop(self) -> None:
        self._raise_if_configured("request_stop")

    def note_viewer_activity(self, viewer_id: str | None = None) -> None:
        _ = viewer_id
        self._raise_if_configured("note_viewer_activity")

    def sync_recording_active(self, recording_active: bool) -> None:
        _ = recording_active
        self._raise_if_configured("sync_recording_active")

    def shutdown(self) -> None:
        self._raise_if_configured("shutdown")


def _make_config(tmp_path: Path, **overrides: object) -> RTSPSourceConfig:
    data: dict[str, object] = {
        "rtsp_url": "rtsp://host/stream",
        "output_dir": str(tmp_path),
        "stream": {"disable_hwaccel": True},
    }
    for key in ("motion", "recording", "stream", "reconnect", "runtime"):
        if key in overrides:
            data.setdefault(key, {})
            data[key].update(overrides.pop(key))
    data.update(overrides)
    return RTSPSourceConfig.model_validate(data)


@pytest.mark.parametrize("pre_roll_s", [-0.1, 5.1])
def test_recording_rejects_out_of_range_pre_roll(tmp_path: Path, pre_roll_s: float) -> None:
    # Given: A history duration outside the supported zero-to-five second range.
    recording = {"pre_roll_s": pre_roll_s}

    # When: Validating the camera configuration.
    # Then: The error identifies the invalid recording setting.
    with pytest.raises(ValidationError, match=r"recording\.pre_roll_s"):
        _make_config(tmp_path, recording=recording)


def test_rtsp_url_env_overrides_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """RTSP URL env var should override explicit config."""
    # Given: a config RTSP URL and a matching env var
    monkeypatch.setenv("RTSP_URL", "rtsp://env/stream")
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://config/stream",
        rtsp_url_env="RTSP_URL",
    )

    # When: initializing the source
    source = RTSPSource(config, camera_name="cam")

    # Then: the env var value wins
    assert source.rtsp_url == "rtsp://env/stream"


def test_rtsp_url_env_missing_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """RTSP source should raise when env var is missing and no URL is provided."""
    # Given: only an env var name with no value set
    monkeypatch.delenv("MISSING_RTSP_URL", raising=False)
    config = _make_config(tmp_path, rtsp_url=None, rtsp_url_env="MISSING_RTSP_URL")

    # When: Initializing the source
    # Then: Missing URL configuration fails before runtime startup
    with pytest.raises(ValueError, match="rtsp_url_env or rtsp_url required"):
        RTSPSource(config, camera_name="cam")


def test_detect_rtsp_url_env_overrides_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Detect RTSP env var should override explicit detect URL."""
    # Given: a detect RTSP URL and a matching env var
    monkeypatch.setenv("DETECT_URL", "rtsp://env/detect")
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://host/stream",
        detect_rtsp_url="rtsp://config/detect",
        detect_rtsp_url_env="DETECT_URL",
    )

    # When: initializing the source
    source = RTSPSource(config, camera_name="cam")

    # Then: detect URL comes from the env var
    assert source.detect_rtsp_url == "rtsp://env/detect"
    assert source._detect_rtsp_url_source == "explicit"


def test_detect_rtsp_url_env_missing_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing detect env var should fall back to explicit detect URL."""
    # Given: a detect RTSP URL and a missing env var
    monkeypatch.delenv("DETECT_URL", raising=False)
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://host/stream?subtype=0",
        detect_rtsp_url="rtsp://config/detect",
        detect_rtsp_url_env="DETECT_URL",
    )

    # When: initializing the source
    source = RTSPSource(config, camera_name="cam")

    # Then: explicit detect URL is used
    assert source.detect_rtsp_url == "rtsp://config/detect"
    assert source._detect_rtsp_url_source == "explicit"


def test_detect_stream_explicit_overrides_derived(tmp_path: Path) -> None:
    """Explicit detect stream should be used even when subtype=0 is present."""
    # Given: an explicit detect stream URL alongside subtype=0
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://host/stream?subtype=0",
        detect_rtsp_url="rtsp://host/stream?subtype=2",
    )

    # When: initializing the source
    source = RTSPSource(config, camera_name="cam")

    # Then: explicit detect stream is chosen
    assert source.detect_rtsp_url == "rtsp://host/stream?subtype=2"
    assert source._detect_rtsp_url_source == "explicit"
    assert source._detect_stream_available


@pytest.mark.parametrize(
    ("main_codec", "pre_roll_s", "disable_hwaccel", "expected"),
    [
        ("h264", 5, False, "main"),
        ("hevc", 5, False, "low"),
        ("h264", 0, False, "low"),
        ("h264", 5, True, None),
    ],
)
def test_hardware_detection_checks_only_selected_motion_input(
    tmp_path: Path, main_codec: str, pre_roll_s: int, disable_hwaccel: bool, expected: str | None
) -> None:
    # Given: Main and motion inputs with different resolutions and potentially different codecs.
    helper = inspection_helper(
        tmp_path,
        behavior=(
            "if command == 'inspect_metadata':\n"
            "    main = request['rtsp_url'].endswith('/main')\n"
            f"    inspection = dict(kind='metadata',video_codec={main_codec!r} if main else 'h264',"
            "audio_codec='aac',width=1920 if main else 320,height=1080 if main else 180,"
            "fps=15.0,fps_raw='15/1')"
        ),
    )
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://camera/main",
        detect_rtsp_url="rtsp://camera/low",
        stream={"disable_hwaccel": disable_hwaccel},
        recording={"pre_roll_s": pre_roll_s},
        __runtime_preview__={"enabled": False, "config": {"helper_path": str(helper)}},
    )
    source = RTSPSource(config, camera_name="cam")

    # When: The source selects the motion profile and checks hardware support.
    source._run_startup_preflight()

    # Then: Only the negotiated input is probed and opt-out avoids all hardware probes.
    probes = [req for req in inspection_requests(tmp_path) if req["command"] == "inspect_decode"]
    assert [r["rtsp_url"] for r in probes] == ([f"rtsp://camera/{expected}"] if expected else [])
    assert source.hwaccel_config.hwaccel == (probes[0]["backend"] if probes else None)


def test_runtime_preview_publisher_receives_hwaccel_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preview runtime wiring should pass detected hwaccel config into the publisher."""

    # Given: A hardware-capable inspection helper and an HLS preview configuration.
    captured_kwargs: dict[str, object] = {}

    class CapturingLivePublisher(FakeLivePublisher):
        def __init__(self, **kwargs: object) -> None:
            super().__init__()
            captured_kwargs.update(kwargs)

    helper = inspection_helper(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    (tmp_path / "homesec-webrtc").symlink_to(helper)
    monkeypatch.setattr("homesec.sources.rtsp.core.HLSLivePublisher", CapturingLivePublisher)
    config = _make_config(
        tmp_path,
        stream={"disable_hwaccel": False},
        __runtime_preview__={
            "enabled": True,
            "backend": "hls",
            "recording_policy": "allow_during_recording",
        },
    )

    # When: initializing the source and selecting the motion decoder
    source = RTSPSource(config, camera_name="cam")
    source._run_startup_preflight()

    # Then: the live publisher receives the detected hwaccel config
    assert isinstance(source._live_publisher, CapturingLivePublisher)
    assert source.hwaccel_config.is_available
    assert captured_kwargs["hwaccel_config"] == source.hwaccel_config
    assert captured_kwargs["recording_policy"] == "allow_during_recording"


def test_detect_stream_derived_from_subtype(tmp_path: Path) -> None:
    """Subtype=0 URLs should derive a subtype=1 detect stream."""
    # Given: a subtype=0 main stream with no explicit detect stream
    config = _make_config(tmp_path, rtsp_url="rtsp://host/stream?subtype=0")

    # When: initializing the source
    source = RTSPSource(config, camera_name="cam")

    # Then: detect stream is derived
    assert source.detect_rtsp_url == "rtsp://host/stream?subtype=1"
    assert source._detect_rtsp_url_source == "derived_subtype=1"
    assert source._detect_stream_available


def test_detect_stream_derived_from_stream1(tmp_path: Path) -> None:
    """Trailing /stream1 URLs should derive /stream2 detect streams."""
    # Given: a /stream1 main stream with no explicit detect stream
    config = _make_config(tmp_path, rtsp_url="rtsp://host/camera/stream1")

    # When: initializing the source
    source = RTSPSource(config, camera_name="cam")

    # Then: detect stream is derived from stream sibling
    assert source.detect_rtsp_url == "rtsp://host/camera/stream2"
    assert source._detect_rtsp_url_source == "derived_stream2"
    assert source._detect_stream_available


def test_detect_stream_defaults_to_main(tmp_path: Path) -> None:
    """Detect stream should default to main stream when no subtype is available."""
    # Given: a main stream without subtype and no detect stream
    config = _make_config(tmp_path, rtsp_url="rtsp://host/stream")

    # When: initializing the source
    source = RTSPSource(config, camera_name="cam")

    # Then: detect stream equals main stream
    assert source.detect_rtsp_url == source.rtsp_url
    assert source._detect_rtsp_url_source == "same_as_rtsp_url"
    assert not source._detect_stream_available


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_stage", ["connect", "session_limit", "session_validation"])
async def test_rtsp_start_degrades_when_startup_preflight_fails(
    tmp_path: Path,
    failed_stage: str,
) -> None:
    """RTSP start() should not raise just because the camera is offline."""

    class _FailingPreflight:
        def cancel(self) -> None:
            pass

        def __init__(self) -> None:
            self.calls = 0

        def run(
            self,
            *,
            camera_name: str,
            primary_rtsp_url: str,
            detect_rtsp_url: str,
            preview_rtsp_url: str | None = None,
            preview_probe_rtsp_url: str | None = None,
            preview_audio_enabled: bool = False,
            shared_media: bool = False,
            shared_preview: bool = False,
            prefer_shared_main: bool = False,
        ) -> PreflightError:
            _ = camera_name, primary_rtsp_url, detect_rtsp_url
            _ = preview_rtsp_url, preview_probe_rtsp_url, preview_audio_enabled
            self.calls += 1
            return PreflightError(
                camera_key="cam-key",
                stage=failed_stage,
                message="camera unavailable",
            )

    # Given: RTSP source with a startup preflight that always fails
    pipeline = FakeFramePipeline(frames=[b"0000"])
    recorder = FakeRecorder()
    config = _make_config(tmp_path, reconnect={"max_attempts": 1})
    source = RTSPSource(
        config,
        camera_name="cam",
        frame_pipeline=pipeline,
        recorder=recorder,
    )
    failing_preflight = _FailingPreflight()
    source._preflight = failing_preflight  # noqa: SLF001

    # When: starting the RTSP source
    await source.start()

    deadline = time.monotonic() + 1.0
    while source._thread is not None and time.monotonic() < deadline:  # noqa: SLF001
        time.sleep(0.01)

    # Then: startup should degrade without raising and without starting the frame pipeline
    assert failing_preflight.calls == 1
    assert pipeline.start_calls == []
    assert not source.is_healthy()
    await source.shutdown()


@pytest.mark.parametrize("disable_hwaccel", [False, True])
def test_source_requires_capture_protocol_before_camera_or_hardware_probes(
    tmp_path: Path, disable_hwaccel: bool
) -> None:
    # Given: A real helper process understands inspection but predates safe capture teardown.
    helper = inspection_helper(tmp_path, capture_version=None)
    config = _make_config(
        tmp_path,
        stream={"disable_hwaccel": disable_hwaccel},
        __runtime_preview__={"enabled": False, "config": {"helper_path": str(helper)}},
    )
    source = RTSPSource(config, camera_name="cam")
    try:
        # When: Startup selects the normal software or hardware-enabled camera path.
        with pytest.raises(RuntimeError, match="capture_protocol_mismatch.*make dev-setup"):
            source._run_startup_preflight()

        # Then: Neither hardware detection nor startup sent an RTSP address to the helper.
        calls = inspection_requests(tmp_path, include_handshake=True)
        assert any(call.get("report_capture_protocol") for call in calls)
        assert all(call["command"] in {"inspect_capabilities", "stop"} for call in calls)
        assert all("rtsp_url" not in call for call in calls)
    finally:
        source.cleanup()


def test_startup_preflight_retries_until_ready(tmp_path: Path) -> None:
    """Transient RTSP preflight failures should retry inside the source thread path."""

    class _FlakyPreflight:
        def cancel(self) -> None:
            pass

        def __init__(self) -> None:
            self.calls = 0

        def run(
            self,
            *,
            camera_name: str,
            primary_rtsp_url: str,
            detect_rtsp_url: str,
            preview_rtsp_url: str | None = None,
            preview_probe_rtsp_url: str | None = None,
            preview_audio_enabled: bool = False,
            shared_media: bool = False,
            shared_preview: bool = False,
            prefer_shared_main: bool = False,
        ) -> CameraPreflightOutcome | PreflightError:
            _ = camera_name, preview_rtsp_url, preview_probe_rtsp_url, preview_audio_enabled
            self.calls += 1
            if self.calls == 1:
                return PreflightError(
                    camera_key="cam-key",
                    stage="connect",
                    message="temporary camera outage",
                )
            recording_profile = build_default_recording_profile(primary_rtsp_url)
            return CameraPreflightOutcome(
                camera_key="cam-key",
                motion_profile=MotionProfile(input_url=detect_rtsp_url),
                recording_profile=recording_profile,
                diagnostics=CameraPreflightDiagnostics(
                    attempted_urls=[primary_rtsp_url, detect_rtsp_url],
                    probes=[],
                    selected_motion_url=detect_rtsp_url,
                    selected_recording_url=primary_rtsp_url,
                    selected_recording_profile=recording_profile.profile_id(),
                    session_mode="dual_stream",
                ),
            )

    # Given: an RTSP source with fake clock and flaky startup preflight
    config = _make_config(tmp_path)
    source = RTSPSource(config, camera_name="cam", clock=FakeClock())
    flaky_preflight = _FlakyPreflight()
    source._preflight = flaky_preflight  # noqa: SLF001

    # When: preflight retries until ready
    assert source._run_startup_preflight_until_ready()  # noqa: SLF001

    # Then: preflight should succeed on retry and persist its outcome
    assert flaky_preflight.calls == 2
    assert source._preflight_outcome is not None  # noqa: SLF001


@pytest.mark.parametrize(("recording", "history_s"), [({}, 5.0), ({"pre_roll_s": 0.0}, 0.0)])
def test_startup_preflight_passes_actual_preview_input_url_when_concurrency_requested(
    tmp_path: Path, recording: dict[str, float], history_s: float
) -> None:
    """RTSPSource should validate the preview input URL used by the HLS publisher."""

    class _FakePreflight:
        def cancel(self) -> None:
            pass

        def __init__(self) -> None:
            self.preview_rtsp_url: str | None = None
            self.preview_probe_rtsp_url: str | None = None
            self.preview_audio_enabled: bool | None = None
            self.prefer_shared_main: bool | None = None

        def run(
            self,
            *,
            camera_name: str,
            primary_rtsp_url: str,
            detect_rtsp_url: str,
            preview_rtsp_url: str | None = None,
            preview_probe_rtsp_url: str | None = None,
            preview_audio_enabled: bool = False,
            shared_media: bool = False,
            shared_preview: bool = False,
            prefer_shared_main: bool = False,
        ) -> CameraPreflightOutcome:
            # Given: source startup asks preflight to validate current runtime topology
            _ = camera_name
            self.preview_rtsp_url = preview_rtsp_url
            self.preview_probe_rtsp_url = preview_probe_rtsp_url
            self.preview_audio_enabled = preview_audio_enabled
            self.prefer_shared_main = prefer_shared_main
            recording_profile = build_default_recording_profile(primary_rtsp_url)
            return CameraPreflightOutcome(
                camera_key="cam-key",
                motion_profile=MotionProfile(input_url=detect_rtsp_url),
                recording_profile=recording_profile,
                concurrent_preview_supported=True,
                diagnostics=CameraPreflightDiagnostics(
                    attempted_urls=[primary_rtsp_url, detect_rtsp_url],
                    probes=[],
                    selected_motion_url=detect_rtsp_url,
                    selected_recording_url=primary_rtsp_url,
                    selected_preview_url=preview_rtsp_url,
                    selected_preview_probe_url=preview_probe_rtsp_url,
                    selected_recording_profile=recording_profile.profile_id(),
                    session_mode="dual_stream",
                    concurrent_preview_supported=True,
                ),
            )

    # Given: an RTSP source configured for concurrent preview while recording
    publisher = FakeLivePublisher()
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://host/main",
        detect_rtsp_url="rtsp://host/detect",
        recording=recording,
        __runtime_preview__={
            "enabled": True,
            "backend": "hls",
            "recording_policy": "allow_during_recording",
        },
    )
    source = RTSPSource(config, camera_name="cam", live_publisher=publisher)
    fake_preflight = _FakePreflight()
    source._preflight = fake_preflight  # noqa: SLF001

    # When: startup preflight runs
    source._run_startup_preflight()  # noqa: SLF001

    # Then: pre-roll controls the motion preference while HLS keeps the same main URL.
    assert config.recording.pre_roll_s == history_s
    assert fake_preflight.prefer_shared_main is (history_s > 0)
    assert fake_preflight.preview_rtsp_url == "rtsp://host/main"
    assert fake_preflight.preview_probe_rtsp_url == "rtsp://host/main"
    assert fake_preflight.preview_audio_enabled is True
    assert publisher.concurrent_preview_downgrades == []


def test_startup_preflight_downgrade_reaches_live_publisher(tmp_path: Path) -> None:
    """RTSPSource should apply failed preview classification to the live publisher."""
    # Given: a preflight outcome that marks concurrent preview unsupported
    publisher = FakeLivePublisher()
    config = _make_config(
        tmp_path,
        __runtime_preview__={
            "enabled": True,
            "backend": "hls",
            "recording_policy": "allow_during_recording",
        },
    )
    source = RTSPSource(config, camera_name="cam", live_publisher=publisher)
    recording_profile = build_default_recording_profile(source.rtsp_url)
    outcome = CameraPreflightOutcome(
        camera_key="cam-key",
        motion_profile=MotionProfile(input_url=source.detect_rtsp_url),
        recording_profile=recording_profile,
        concurrent_preview_supported=False,
        concurrent_preview_downgrade_reason=("concurrent_preview_unsupported_by_startup_preflight"),
        diagnostics=CameraPreflightDiagnostics(
            attempted_urls=[source.rtsp_url],
            probes=[],
            selected_motion_url=source.detect_rtsp_url,
            selected_recording_url=source.rtsp_url,
            selected_preview_url=source.rtsp_url,
            selected_recording_profile=recording_profile.profile_id(),
            session_mode="dual_stream",
            concurrent_preview_supported=False,
            concurrent_preview_downgrade_reason=(
                "concurrent_preview_unsupported_by_startup_preflight"
            ),
        ),
    )

    # When: applying startup preflight output
    source._apply_preflight_outcome(outcome)  # noqa: SLF001

    # Then: the publisher receives the process-local downgrade reason
    assert publisher.concurrent_preview_downgrades == [
        "concurrent_preview_unsupported_by_startup_preflight"
    ]


def test_startup_preflight_downgrade_failure_does_not_abort_source(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Preview downgrade sync errors should not take the RTSP source offline."""
    # Given: a preflight outcome that marks concurrent preview unsupported
    publisher = RaisingLivePublisher(methods={"downgrade_concurrent_preview"})
    config = _make_config(
        tmp_path,
        __runtime_preview__={
            "enabled": True,
            "backend": "hls",
            "recording_policy": "allow_during_recording",
        },
    )
    source = RTSPSource(config, camera_name="cam", live_publisher=publisher)
    recording_profile = build_default_recording_profile(source.rtsp_url)
    outcome = CameraPreflightOutcome(
        camera_key="cam-key",
        motion_profile=MotionProfile(input_url=source.detect_rtsp_url),
        recording_profile=recording_profile,
        concurrent_preview_supported=False,
        concurrent_preview_downgrade_reason=("concurrent_preview_unsupported_by_startup_preflight"),
        diagnostics=CameraPreflightDiagnostics(
            attempted_urls=[source.rtsp_url],
            probes=[],
            selected_motion_url=source.detect_rtsp_url,
            selected_recording_url=source.rtsp_url,
            selected_preview_url=source.rtsp_url,
            selected_recording_profile=recording_profile.profile_id(),
            session_mode="dual_stream",
            concurrent_preview_supported=False,
            concurrent_preview_downgrade_reason=(
                "concurrent_preview_unsupported_by_startup_preflight"
            ),
        ),
    )

    # When: applying startup preflight output while the live publisher raises
    with caplog.at_level("WARNING", logger="homesec.sources.rtsp.core"):
        source._apply_preflight_outcome(outcome)  # noqa: SLF001

    # Then: the source keeps the preflight profiles and logs the preview-only sync failure
    assert source._preflight_outcome == outcome  # noqa: SLF001
    assert any(
        "Preview concurrent downgrade sync failed" in record.message for record in caplog.records
    )


def test_default_preview_seam_refuses_until_backend_is_wired(tmp_path: Path) -> None:
    """RTSP preview seam should fail closed until a real publisher is configured."""
    # Given: An RTSP source with the default no-op live publisher seam
    config = _make_config(tmp_path, rtsp_url="rtsp://host/stream")
    source = RTSPSource(config, camera_name="cam")

    # When: Requesting preview activation
    preview_result = source.ensure_preview_active()

    # Then: Preview activation is refused and status remains idle
    assert isinstance(preview_result, LivePublisherStartRefusal)
    assert preview_result.reason == LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE
    assert source.preview_status() == LivePublisherStatus(state=LivePublisherState.IDLE)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("runtime_talk", "camera_talk", "expected_policy_enabled"),
    [
        (TalkConfig(enabled=False), CameraTalkConfig(mode="auto"), True),
        (TalkConfig(enabled=True), CameraTalkConfig(mode="disabled"), False),
    ],
)
async def test_talk_disabled_by_policy_does_not_build_camera_backchannel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runtime_talk: TalkConfig,
    camera_talk: CameraTalkConfig,
    expected_policy_enabled: bool,
) -> None:
    """Disabled talk policy should stop before ONVIF/RTSP backchannel construction."""

    def _unexpected_adapter(*_: object, **__: object) -> object:
        raise AssertionError("disabled talk should not construct the ONVIF backchannel adapter")

    monkeypatch.setattr(
        "homesec.sources.rtsp.talk.backend.ONVIFBackchannelAdapter",
        _unexpected_adapter,
    )
    config = _make_config(
        tmp_path,
        **{
            "__runtime_talk__": runtime_talk,
            "__camera_talk__": camera_talk,
        },
    )
    source = RTSPSource(config, camera_name="cam")

    # Given: Talk is disabled by global config or per-camera policy
    # When: Reading status and attempting to prepare a talk session
    status = source.talk_status()
    prepared = await source.prepare_talk_session(
        TalkSessionPrepareRequest(session_id="tk_disabled")
    )

    # Then: The source reports disabled state without touching camera backchannel I/O
    assert status.enabled is False
    assert status.policy_enabled is expected_policy_enabled
    assert status.state == TalkState.DISABLED
    assert status.backend is None
    assert status.backend_reason is None
    assert prepared.accepted is False
    assert prepared.refusal_reason == TalkRefusalReason.TALK_DISABLED


@pytest.mark.asyncio
async def test_unknown_explicit_talk_backend_reports_config_error_without_onvif_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown explicit talk backends should not fallback or look policy-disabled."""

    def _unexpected_adapter(*_: object, **__: object) -> object:
        raise AssertionError("future backend should not construct the ONVIF backchannel adapter")

    monkeypatch.setattr(
        "homesec.sources.rtsp.talk.backend.ONVIFBackchannelAdapter",
        _unexpected_adapter,
    )
    config = _make_config(
        tmp_path,
        **{
            "__runtime_talk__": TalkConfig(enabled=True),
            "__camera_talk__": CameraTalkConfig(backend="future_backend"),
        },
    )

    # Given: A camera explicitly configured for a future talk backend.
    source = RTSPSource(config, camera_name="cam")

    # When: Refreshing capability and attempting to reserve a talk session.
    status = await source.refresh_talk_status()
    prepared = await source.prepare_talk_session(
        TalkSessionPrepareRequest(session_id="tk_future_backend")
    )

    # Then: The source reports selection/config diagnostics, not disabled policy.
    assert status.enabled is True
    assert status.policy_enabled is True
    assert status.capability == TalkCapabilityState.CONFIG_ERROR
    assert status.state == TalkState.ERROR
    assert status.last_error == "Talk backend 'future_backend' is not registered in this runtime"
    assert status.backend == "future_backend"
    assert status.backend_reason == "Talk backend 'future_backend' is not registered"
    assert prepared.accepted is False
    assert prepared.refusal_reason == TalkRefusalReason.TALK_CONFIG_ERROR
    assert prepared.message == status.last_error


@pytest.mark.asyncio
async def test_talk_missing_explicit_credential_env_reports_config_error_without_breaking_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing talk-only credential env vars should not break RTSP source startup."""
    monkeypatch.delenv("MISSING_TALK_USER", raising=False)
    monkeypatch.delenv("MISSING_TALK_PASSWORD", raising=False)
    config = _make_config(
        tmp_path,
        **{
            "__runtime_talk__": TalkConfig(enabled=True),
            "__camera_talk__": CameraTalkConfig(
                mode="auto",
                config={
                    "rtsp_url": "rtsp://host/talk",
                    "username_env": "MISSING_TALK_USER",
                    "password_env": "MISSING_TALK_PASSWORD",
                },
            ),
        },
    )

    # Given: The main RTSP source is valid but talk-specific credential env vars are absent.
    # When: Constructing the source and asking for talk capability.
    source = RTSPSource(config, camera_name="cam")
    status = await source.refresh_talk_status()

    # Then: Talk reports a config/capability error while the source itself survives.
    assert source.rtsp_url == "rtsp://host/stream"
    assert status.enabled is True
    assert status.policy_enabled is True
    assert status.capability == TalkCapabilityState.CONFIG_ERROR
    assert status.state == TalkState.ERROR
    assert status.last_error == (
        "Talk backend 'onvif_rtsp_backchannel' config is invalid: "
        "RTSP credential environment variable is not set: MISSING_TALK_USER"
    )
    assert status.backend == "onvif_rtsp_backchannel"
    assert status.backend_reason == status.last_error
    assert "rtsp://host/talk" not in status.backend_reason

    prepared = await source.prepare_talk_session(
        TalkSessionPrepareRequest(session_id="tk_missing_credentials")
    )
    assert prepared.accepted is False
    assert prepared.refusal_reason == TalkRefusalReason.TALK_CONFIG_ERROR
    assert prepared.message == status.last_error


@pytest.mark.asyncio
async def test_talk_backchannel_uses_dedicated_rtsp_url_env_for_capability_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Talk adapter construction should honor a dedicated camera speaker RTSP URL."""
    captured: dict[str, object] = {}

    class _FakeONVIFBackchannelAdapter:
        def __init__(self, config: object, *, rtsp_url: str, camera_name: str) -> None:
            captured["config"] = config
            captured["rtsp_url"] = rtsp_url
            captured["camera_name"] = camera_name

        async def probe(self) -> TalkCapabilityProbeResult:
            captured["probed"] = True
            return TalkCapabilityProbeResult(
                capability=TalkCapabilityState.SUPPORTED,
                offered_codecs=["PCMA/8000"],
                selected_codec="PCMA/8000",
            )

    monkeypatch.setattr(
        "homesec.sources.rtsp.talk.backend.ONVIFBackchannelAdapter",
        _FakeONVIFBackchannelAdapter,
    )
    monkeypatch.setenv("TALK_RTSP_URL", "rtsp://camera.local/talk")
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://camera.local/live",
        **{
            "__runtime_talk__": TalkConfig(enabled=True),
            "__camera_talk__": CameraTalkConfig(config={"rtsp_url_env": "TALK_RTSP_URL"}),
        },
    )
    source = RTSPSource(config, camera_name="cam")

    # Given: A camera with a dedicated talk RTSP URL configured through the environment
    # When: Refreshing talk capability
    status = await source.refresh_talk_status()

    # Then: The talk adapter uses the talk URL, not the recording/preview stream URL
    assert captured["rtsp_url"] == "rtsp://camera.local/talk"
    assert captured["camera_name"] == "cam"
    assert captured["probed"] is True
    assert status.capability == TalkCapabilityState.SUPPORTED
    assert status.state == TalkState.IDLE
    assert status.selected_codec == "PCMA/8000"
    assert status.backend == "onvif_rtsp_backchannel"
    assert (
        status.backend_reason == "Selected ONVIF RTSP backchannel by standards-first auto probing"
    )


@pytest.mark.asyncio
async def test_talk_backchannel_inherits_source_rtsp_url_when_no_override_is_configured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Talk should inherit the source stream URL only when no talk override exists."""
    captured: dict[str, object] = {}

    class _FakeONVIFBackchannelAdapter:
        def __init__(self, config: object, *, rtsp_url: str, camera_name: str) -> None:
            captured["config"] = config
            captured["rtsp_url"] = rtsp_url
            captured["camera_name"] = camera_name

        async def probe(self) -> TalkCapabilityProbeResult:
            return TalkCapabilityProbeResult(capability=TalkCapabilityState.SUPPORTED)

    monkeypatch.setattr(
        "homesec.sources.rtsp.talk.backend.ONVIFBackchannelAdapter",
        _FakeONVIFBackchannelAdapter,
    )
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://camera.local/live",
        **{
            "__runtime_talk__": TalkConfig(enabled=True),
            "__camera_talk__": CameraTalkConfig(),
        },
    )

    # Given: An RTSP camera without a dedicated talk URL override
    source = RTSPSource(config, camera_name="cam")

    # When: Refreshing talk capability
    status = await source.refresh_talk_status()

    # Then: The talk adapter inherits the source RTSP URL
    assert captured["rtsp_url"] == "rtsp://camera.local/live"
    assert status.capability == TalkCapabilityState.SUPPORTED


@pytest.mark.asyncio
async def test_manual_rtsp_auto_discovers_tapo_after_onvif_unsupported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Manual RTSP cameras should get passive Tapo auto discovery after ONVIF fails."""
    calls: list[str] = []

    class _UnsupportedONVIFBackchannelAdapter:
        supported_codecs = ["PCMA/8000"]

        def __init__(self, config: object, *, rtsp_url: str, camera_name: str) -> None:
            _ = config, rtsp_url, camera_name

        async def probe(self) -> TalkCapabilityProbeResult:
            calls.append("onvif:probe")
            return TalkCapabilityProbeResult(
                capability=TalkCapabilityState.UNSUPPORTED,
                refusal_reason=TalkRefusalReason.UNSUPPORTED_CAMERA,
                message="ONVIF backchannel unsupported",
            )

    async def _detect_tapo_endpoint(*_: object, **__: object) -> object:
        calls.append("tapo:discover")
        return None

    async def _probe_tapo_endpoint(*_: object, **__: object) -> None:
        calls.append("tapo:probe")

    monkeypatch.setattr(
        "homesec.sources.rtsp.talk.backend.ONVIFBackchannelAdapter",
        _UnsupportedONVIFBackchannelAdapter,
    )
    monkeypatch.setattr(
        "homesec.sources.rtsp.core.detect_tapo_local_endpoint",
        _detect_tapo_endpoint,
    )
    monkeypatch.setattr(
        "homesec.talk.tapo.backend.probe_tapo_local_endpoint",
        _probe_tapo_endpoint,
    )
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://admin:secret@camera.local/live",
        **{
            "__runtime_talk__": TalkConfig(enabled=True),
            "__camera_talk__": CameraTalkConfig(backend="auto"),
        },
    )

    # Given: A manually entered RTSP camera where ONVIF backchannel probing is unsupported
    source = RTSPSource(config, camera_name="cam")

    # When: Refreshing talk capability
    status = await source.refresh_talk_status()

    # Then: The source passively fingerprints Tapo and falls back to the Tapo backend
    assert status.capability == TalkCapabilityState.SUPPORTED
    assert status.backend == "tapo_local"
    assert status.backend_reason == "Selected talk backend 'tapo_local' by safe camera detector"
    assert calls == ["onvif:probe", "tapo:discover", "onvif:probe", "tapo:probe"]


@pytest.mark.asyncio
async def test_rtsp_source_uses_persisted_tapo_identity_after_onvif_unsupported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persisted ONVIF identity should be enough to safely consider Tapo fallback."""
    calls: list[str] = []

    class _UnsupportedONVIFBackchannelAdapter:
        supported_codecs = ["PCMA/8000"]

        def __init__(self, config: object, *, rtsp_url: str, camera_name: str) -> None:
            _ = config, rtsp_url, camera_name

        async def probe(self) -> TalkCapabilityProbeResult:
            calls.append("onvif:probe")
            return TalkCapabilityProbeResult(
                capability=TalkCapabilityState.UNSUPPORTED,
                refusal_reason=TalkRefusalReason.UNSUPPORTED_CAMERA,
                message="ONVIF backchannel unsupported",
            )

    async def _unexpected_passive_discovery(*_: object, **__: object) -> object:
        raise AssertionError("persisted Tapo identity should skip passive discovery")

    async def _probe_tapo_endpoint(*_: object, **__: object) -> None:
        calls.append("tapo:probe")

    monkeypatch.setattr(
        "homesec.sources.rtsp.talk.backend.ONVIFBackchannelAdapter",
        _UnsupportedONVIFBackchannelAdapter,
    )
    monkeypatch.setattr(
        "homesec.sources.rtsp.core.detect_tapo_local_endpoint",
        _unexpected_passive_discovery,
    )
    monkeypatch.setattr(
        "homesec.talk.tapo.backend.probe_tapo_local_endpoint",
        _probe_tapo_endpoint,
    )
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://admin:secret@camera.local/live",
        camera_identity={
            "manufacturer": "TP-Link",
            "model": "Tapo C120",
            "firmware": "1.0.0",
            "profile_names": ["Main stream"],
        },
        **{
            "__runtime_talk__": TalkConfig(enabled=True),
            "__camera_talk__": CameraTalkConfig(backend="auto"),
        },
    )

    # Given: An ONVIF-created RTSP camera with persisted Tapo identity metadata
    source = RTSPSource(config, camera_name="cam")

    # When: Refreshing talk capability after ONVIF reports unsupported
    status = await source.refresh_talk_status()

    # Then: Tapo is selected from identity metadata without a separate passive scan
    assert status.capability == TalkCapabilityState.SUPPORTED
    assert status.backend == "tapo_local"
    assert calls == ["onvif:probe", "tapo:probe"]


@pytest.mark.asyncio
async def test_manual_rtsp_auto_keeps_onvif_before_tapo_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Manual RTSP Tapo discovery should not run when ONVIF is already supported."""
    calls: list[str] = []

    class _SupportedONVIFBackchannelAdapter:
        supported_codecs = ["PCMA/8000"]

        def __init__(self, config: object, *, rtsp_url: str, camera_name: str) -> None:
            _ = config, rtsp_url, camera_name

        async def probe(self) -> TalkCapabilityProbeResult:
            calls.append("onvif:probe")
            return TalkCapabilityProbeResult(
                capability=TalkCapabilityState.SUPPORTED,
                offered_codecs=["PCMA/8000"],
                selected_codec="PCMA/8000",
            )

    async def _unexpected_tapo_discovery(*_: object, **__: object) -> object:
        raise AssertionError("Tapo discovery should not run while ONVIF is supported")

    monkeypatch.setattr(
        "homesec.sources.rtsp.talk.backend.ONVIFBackchannelAdapter",
        _SupportedONVIFBackchannelAdapter,
    )
    monkeypatch.setattr(
        "homesec.sources.rtsp.core.detect_tapo_local_endpoint",
        _unexpected_tapo_discovery,
    )
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://admin:secret@camera.local/live",
        **{
            "__runtime_talk__": TalkConfig(enabled=True),
            "__camera_talk__": CameraTalkConfig(backend="auto"),
        },
    )

    # Given: A manually entered RTSP camera whose ONVIF backchannel probe succeeds
    source = RTSPSource(config, camera_name="cam")

    # When: Refreshing talk capability
    status = await source.refresh_talk_status()

    # Then: ONVIF remains selected and proprietary discovery is skipped
    assert status.capability == TalkCapabilityState.SUPPORTED
    assert status.backend == "onvif_rtsp_backchannel"
    assert calls == ["onvif:probe"]


@pytest.mark.asyncio
async def test_talk_backchannel_missing_explicit_rtsp_url_env_reports_config_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit talk URL env override should not silently fall back to source URL."""

    def _unexpected_adapter(*_: object, **__: object) -> object:
        raise AssertionError("missing talk rtsp_url_env should not construct the adapter")

    monkeypatch.setattr(
        "homesec.sources.rtsp.talk.backend.ONVIFBackchannelAdapter",
        _unexpected_adapter,
    )
    monkeypatch.delenv("MISSING_TALK_RTSP_URL", raising=False)
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://camera.local/live",
        **{
            "__runtime_talk__": TalkConfig(enabled=True),
            "__camera_talk__": CameraTalkConfig(config={"rtsp_url_env": "MISSING_TALK_RTSP_URL"}),
        },
    )

    # Given: A camera with an explicit talk RTSP URL env var that is not set
    source = RTSPSource(config, camera_name="cam")

    # When: Refreshing capability and trying to prepare a talk session
    status = await source.refresh_talk_status()
    prepared = await source.prepare_talk_session(
        TalkSessionPrepareRequest(session_id="tk_missing_env")
    )

    # Then: Talk reports a clear config error without falling back to the live stream URL
    assert status.enabled is True
    assert status.state == TalkState.ERROR
    assert status.capability == TalkCapabilityState.CONFIG_ERROR
    assert status.last_error == (
        "Talk backend 'onvif_rtsp_backchannel' config is invalid: "
        "RTSP URL environment variable is not set: MISSING_TALK_RTSP_URL"
    )
    assert status.backend == "onvif_rtsp_backchannel"
    assert status.backend_reason == status.last_error
    assert "rtsp://camera.local/live" not in status.backend_reason
    assert prepared.accepted is False
    assert prepared.refusal_reason == TalkRefusalReason.TALK_CONFIG_ERROR
    assert prepared.message == status.last_error


@pytest.mark.asyncio
async def test_talk_backchannel_malformed_rtsp_url_env_name_is_not_exposed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsafe env-name values should not be echoed in public talk diagnostics."""

    def _unexpected_adapter(*_: object, **__: object) -> object:
        raise AssertionError("missing unsafe talk rtsp_url_env should not construct the adapter")

    unsafe_env_name = "rtsp://alice:secret@camera.local/talk"
    monkeypatch.setattr(
        "homesec.sources.rtsp.talk.backend.ONVIFBackchannelAdapter",
        _unexpected_adapter,
    )
    monkeypatch.delenv(unsafe_env_name, raising=False)
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://camera.local/live",
        **{
            "__runtime_talk__": TalkConfig(enabled=True),
            "__camera_talk__": CameraTalkConfig(config={"rtsp_url_env": unsafe_env_name}),
        },
    )

    # Given: A camera with an unsafe string in the talk URL env-name field
    source = RTSPSource(config, camera_name="cam")

    # When: Refreshing capability and trying to prepare a talk session
    status = await source.refresh_talk_status()
    prepared = await source.prepare_talk_session(
        TalkSessionPrepareRequest(session_id="tk_bad_env_name")
    )

    # Then: Talk reports a config error without exposing the unsafe raw value
    assert status.capability == TalkCapabilityState.CONFIG_ERROR
    assert status.last_error == "Talk backend 'onvif_rtsp_backchannel' config is invalid"
    assert status.backend_reason == status.last_error
    assert unsafe_env_name not in status.last_error
    assert prepared.accepted is False
    assert prepared.refusal_reason == TalkRefusalReason.TALK_CONFIG_ERROR
    assert prepared.message == status.last_error


@pytest.mark.parametrize("talk_config", [{"rtsp_url": ""}, {"rtsp_url_env": ""}])
def test_talk_backchannel_blank_explicit_rtsp_url_does_not_inherit_source_url(
    tmp_path: Path,
    talk_config: dict[str, str],
) -> None:
    """A blank explicit talk URL override should be rejected instead of inherited."""

    # Given: A camera with a blank explicit talk RTSP URL override
    # When: Validating the RTSP source configuration
    # Then: The talk config is rejected rather than inheriting the source RTSP URL
    with pytest.raises(ValueError, match="rtsp_url_env or rtsp_url"):
        _make_config(
            tmp_path,
            rtsp_url="rtsp://camera.local/live",
            **{
                "__runtime_talk__": TalkConfig(enabled=True),
                "__camera_talk__": CameraTalkConfig(config=talk_config),
            },
        )


@pytest.mark.asyncio
async def test_talk_backchannel_missing_explicit_credential_env_reports_config_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing explicit talk credentials should not break RTSP source construction."""
    monkeypatch.delenv("MISSING_TALK_RTSP_USER", raising=False)
    monkeypatch.delenv("MISSING_TALK_RTSP_PASSWORD", raising=False)
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://camera.local/live",
        **{
            "__runtime_talk__": TalkConfig(enabled=True),
            "__camera_talk__": CameraTalkConfig(
                config={
                    "username_env": "MISSING_TALK_RTSP_USER",
                    "password_env": "MISSING_TALK_RTSP_PASSWORD",
                }
            ),
        },
    )

    # Given: A camera with explicit talk credential env vars that are not set
    source = RTSPSource(config, camera_name="cam")

    # When: Refreshing capability and trying to prepare a talk session
    status = await source.refresh_talk_status()
    prepared = await source.prepare_talk_session(
        TalkSessionPrepareRequest(session_id="tk_missing_credentials")
    )

    # Then: Recording source construction survives and talk reports a config error
    assert status.enabled is True
    assert status.state == TalkState.ERROR
    assert status.capability == TalkCapabilityState.CONFIG_ERROR
    assert status.last_error == (
        "Talk backend 'onvif_rtsp_backchannel' config is invalid: "
        "RTSP credential environment variable is not set: MISSING_TALK_RTSP_USER"
    )
    assert prepared.accepted is False
    assert prepared.refusal_reason == TalkRefusalReason.TALK_CONFIG_ERROR
    assert prepared.message == status.last_error


@pytest.mark.asyncio
async def test_talk_backchannel_open_auth_failure_reports_talk_auth_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Camera credential rejection should not collapse into generic backchannel failure."""

    class _FakeONVIFBackchannelAdapter:
        def __init__(self, config: object, *, rtsp_url: str, camera_name: str) -> None:
            _ = config, rtsp_url, camera_name

        async def probe(self) -> TalkCapabilityProbeResult:
            return TalkCapabilityProbeResult(
                capability=TalkCapabilityState.SUPPORTED,
                offered_codecs=["PCMU/8000"],
                selected_codec="PCMU/8000",
            )

        async def open_session(
            self,
            *,
            session_id: str,
            input_sample_rate: int,
        ) -> object:
            _ = session_id, input_sample_rate
            raise RTSPAuthenticationError("RTSP authentication was rejected by the camera")

    monkeypatch.setattr(
        "homesec.sources.rtsp.talk.backend.ONVIFBackchannelAdapter",
        _FakeONVIFBackchannelAdapter,
    )
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://camera.local/live",
        **{
            "__runtime_talk__": TalkConfig(enabled=True),
            "__camera_talk__": CameraTalkConfig(),
        },
    )
    source = RTSPSource(config, camera_name="cam")
    input_format = TalkConfig().input

    # Given: Capability probing succeeds but the camera rejects RTSP talk credentials.
    prepared = await source.prepare_talk_session(
        TalkSessionPrepareRequest(session_id="tk_auth_failure", input=input_format)
    )

    assert prepared.accepted is True

    # When: Opening the reserved talk session
    # Then: The source maps auth rejection to the stable talk-auth refusal reason.
    with pytest.raises(TalkManagerError) as exc_info:
        await source.open_talk_session(
            TalkSessionOpenRequest(session_id="tk_auth_failure", input=input_format)
        )
    assert exc_info.value.reason == TalkRefusalReason.TALK_AUTH_FAILED


@pytest.mark.asyncio
async def test_talk_backchannel_open_io_failure_reports_camera_backchannel_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raw RTSP I/O failures should remain camera-backchannel errors across source boundary."""

    class _FakeONVIFBackchannelAdapter:
        def __init__(self, config: object, *, rtsp_url: str, camera_name: str) -> None:
            _ = config, rtsp_url, camera_name

        async def probe(self) -> TalkCapabilityProbeResult:
            return TalkCapabilityProbeResult(
                capability=TalkCapabilityState.SUPPORTED,
                offered_codecs=["PCMU/8000"],
                selected_codec="PCMU/8000",
            )

        async def open_session(
            self,
            *,
            session_id: str,
            input_sample_rate: int,
        ) -> object:
            _ = session_id, input_sample_rate
            raise asyncio.TimeoutError("RTSP DESCRIBE timed out")

    monkeypatch.setattr(
        "homesec.sources.rtsp.talk.backend.ONVIFBackchannelAdapter",
        _FakeONVIFBackchannelAdapter,
    )
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://camera.local/live",
        **{
            "__runtime_talk__": TalkConfig(enabled=True),
            "__camera_talk__": CameraTalkConfig(),
        },
    )
    source = RTSPSource(config, camera_name="cam")
    input_format = TalkConfig().input

    # Given: Capability probing succeeds but opening the camera RTSP session times out
    prepared = await source.prepare_talk_session(
        TalkSessionPrepareRequest(session_id="tk_io_failure", input=input_format)
    )

    assert prepared.accepted is True

    # When: Opening the reserved talk session
    # Then: The source maps raw I/O failure to a camera-backchannel refusal reason
    with pytest.raises(TalkManagerError) as exc_info:
        await source.open_talk_session(
            TalkSessionOpenRequest(session_id="tk_io_failure", input=input_format)
        )
    assert exc_info.value.reason == TalkRefusalReason.CAMERA_BACKCHANNEL_FAILED


def test_preview_methods_delegate_to_live_publisher(tmp_path: Path) -> None:
    """RTSPSource should delegate preview lifecycle calls to the live publisher seam."""
    # Given: An RTSP source with an injected live publisher
    publisher = FakeLivePublisher()
    publisher.ensure_result = LivePublisherStatus(
        state=LivePublisherState.READY,
        viewer_count=2,
        idle_shutdown_at=12.0,
    )
    config = _make_config(tmp_path, rtsp_url="rtsp://host/stream")
    source = RTSPSource(config, camera_name="cam", live_publisher=publisher)

    # When: Querying preview status and exercising preview lifecycle calls
    status_before = source.preview_status()
    ensure_result = source.ensure_preview_active()
    source.note_preview_viewer_activity("viewer-1")
    source.stop_preview()

    # Then: RTSPSource forwards the calls to the live publisher
    assert status_before == LivePublisherStatus(state=LivePublisherState.IDLE)
    assert ensure_result == publisher.ensure_result
    assert publisher.viewer_activity == ["viewer-1"]
    assert publisher.stop_calls == 1


def test_recording_state_changes_are_forwarded_to_live_publisher(tmp_path: Path) -> None:
    """Preview seam should observe recording-active transitions from RTSPSource."""
    # Given: An RTSP source with a fake recorder and live publisher
    publisher = FakeLivePublisher()
    recorder = FakeRecorder()
    clock = FakeClock()
    config = _make_config(tmp_path, rtsp_url="rtsp://host/stream")
    source = RTSPSource(
        config,
        camera_name="cam",
        recorder=recorder,
        live_publisher=publisher,
        clock=clock,
    )

    # When: Starting and then stopping a recording
    source.start_recording()
    source.stop_recording()

    # Then: The live publisher sees the recording transition edges
    assert publisher.recording_active == [True, False]


def test_cleanup_shuts_down_live_publisher(tmp_path: Path) -> None:
    """RTSP cleanup should shut down the injected live publisher seam."""
    # Given: An RTSP source with an injected live publisher
    publisher = FakeLivePublisher()
    config = _make_config(tmp_path, rtsp_url="rtsp://host/stream")
    source = RTSPSource(config, camera_name="cam", live_publisher=publisher)

    # When: Cleaning up the source
    source.cleanup()

    # Then: The live publisher is shut down
    assert publisher.shutdown_calls == 1


@pytest.mark.asyncio
async def test_shutdown_shuts_down_live_publisher_even_before_start(tmp_path: Path) -> None:
    """RTSP shutdown should release preview resources for unstarted sources."""
    # Given: An RTSP source with an injected live publisher that has not started
    publisher = FakeLivePublisher()
    config = _make_config(tmp_path, rtsp_url="rtsp://host/stream")
    source = RTSPSource(config, camera_name="cam", live_publisher=publisher)

    # When: Shutting down the source before its worker thread starts
    await source.shutdown()

    # Then: The live publisher is still shut down
    assert publisher.shutdown_calls == 1


def test_preview_failures_degrade_without_raising(tmp_path: Path) -> None:
    """Preview control APIs should fail closed when the live publisher raises."""
    # Given: An RTSP source whose live publisher raises for preview methods
    publisher = RaisingLivePublisher(
        methods={"status", "ensure_active", "request_stop", "note_viewer_activity"}
    )
    config = _make_config(tmp_path, rtsp_url="rtsp://host/stream")
    source = RTSPSource(config, camera_name="cam", live_publisher=publisher)

    # When: Querying and controlling preview
    status = source.preview_status()
    ensure_result = source.ensure_preview_active()
    source.note_preview_viewer_activity("viewer-1")
    source.stop_preview()

    # Then: The source reports preview failure without raising
    assert status.state == LivePublisherState.ERROR
    assert status.last_error == "Preview publisher status unavailable"
    assert isinstance(ensure_result, LivePublisherStartRefusal)
    assert ensure_result.reason == LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE
    assert ensure_result.message == "Preview publisher activation failed"


def test_recording_lifecycle_tolerates_live_publisher_sync_failures(tmp_path: Path) -> None:
    """Recording start/stop should still work if preview state sync fails."""
    # Given: An RTSP source whose live publisher raises during recording-state sync
    publisher = RaisingLivePublisher(methods={"sync_recording_active"})
    recorder = FakeRecorder()
    clock = FakeClock()
    config = _make_config(tmp_path, rtsp_url="rtsp://host/stream")
    source = RTSPSource(
        config,
        camera_name="cam",
        recorder=recorder,
        live_publisher=publisher,
        clock=clock,
    )

    # When: Starting and then stopping a recording
    source.start_recording()
    source.stop_recording()

    # Then: Recording lifecycle still completes
    assert len(recorder.started) == 1
    assert len(recorder.stopped) == 1
    assert source.recording_process is None


def test_reconnect_retries_until_success(tmp_path: Path) -> None:
    """Reconnect should retry until a pipeline starts when attempts are infinite."""
    # Given: a pipeline that fails twice then succeeds
    pipeline = FakeFramePipeline(frames=[b"0000"], fail_start_times=2)
    recorder = FakeRecorder()
    clock = FakeClock()
    config = _make_config(tmp_path, reconnect={"max_attempts": 0})
    source = RTSPSource(
        config,
        camera_name="cam",
        frame_pipeline=pipeline,
        recorder=recorder,
        clock=clock,
    )

    # When: reconnecting aggressively
    ok = source._reconnect_frame_pipeline(aggressive=True)

    # Then: reconnect succeeds after multiple attempts
    assert ok
    assert len(pipeline.start_calls) == 3


def test_reconnect_respects_max_attempts_exact(tmp_path: Path) -> None:
    """Reconnect should attempt exactly max_attempts times."""
    # Given: a pipeline that always fails to start
    pipeline = FakeFramePipeline(fail_start_times=5)
    recorder = FakeRecorder()
    clock = FakeClock()
    config = _make_config(tmp_path, reconnect={"max_attempts": 2})
    source = RTSPSource(
        config,
        camera_name="cam",
        frame_pipeline=pipeline,
        recorder=recorder,
        clock=clock,
    )

    # When: reconnecting aggressively with a finite max
    ok = source._reconnect_frame_pipeline(aggressive=True)

    # Then: reconnect fails after exactly max attempts
    assert not ok
    assert len(pipeline.start_calls) == 2


def test_reconnect_no_frames_exhausts(tmp_path: Path) -> None:
    """Reconnect should stop when no frames arrive and attempts are exhausted."""
    # Given: a frame pipeline that starts but yields no frames
    pipeline = FakeFramePipeline(frames=[])
    recorder = FakeRecorder()
    clock = FakeClock()
    config = _make_config(tmp_path, reconnect={"max_attempts": 1})
    source = RTSPSource(
        config,
        camera_name="cam",
        frame_pipeline=pipeline,
        recorder=recorder,
        clock=clock,
    )

    # When: reconnecting aggressively with no frames available
    ok = source._reconnect_frame_pipeline(aggressive=True)

    # Then: reconnect stops after the single attempt
    assert not ok
    assert pipeline.start_calls == [source.detect_rtsp_url]
    assert not pipeline.is_running()


def test_reconnect_exhausted_returns_true(tmp_path: Path) -> None:
    """Reconnect exhaustion should return true once max attempts are reached."""
    # Given: a source with a finite reconnect limit
    pipeline = FakeFramePipeline()
    recorder = FakeRecorder()
    clock = FakeClock()
    config = _make_config(tmp_path, reconnect={"max_attempts": 2})
    source = RTSPSource(
        config,
        camera_name="cam",
        frame_pipeline=pipeline,
        recorder=recorder,
        clock=clock,
    )

    # When: below the max attempt threshold
    source.reconnect_count = 1
    exhausted_before = source._reconnect_exhausted(aggressive=True)

    # Then: reconnect is not exhausted yet
    assert not exhausted_before

    # When: attempts reach the max
    source.reconnect_count = 2
    exhausted_after = source._reconnect_exhausted(aggressive=True)

    # Then: reconnect is exhausted
    assert exhausted_after


def test_detect_fallback_after_attempts(tmp_path: Path) -> None:
    """Detect fallback should switch to main stream after failures."""
    # Given: a derived detect stream that fails and a main stream that works
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://host/stream?subtype=0",
        reconnect={"detect_fallback_attempts": 2, "max_attempts": 5},
    )
    detect_url = RTSPSource(config, camera_name="cam").detect_rtsp_url
    pipeline = FakeFramePipeline(frames=[b"0000"], fail_urls={detect_url})
    recorder = FakeRecorder()
    clock = FakeClock()
    source = RTSPSource(
        config,
        camera_name="cam",
        frame_pipeline=pipeline,
        recorder=recorder,
        clock=clock,
    )

    # When: reconnecting with repeated detect failures
    ok = source._reconnect_frame_pipeline(aggressive=True)

    # Then: reconnect succeeds using the main stream fallback
    assert ok
    assert pipeline.start_calls[:2] == [detect_url, detect_url]
    assert pipeline.start_calls[-1] == source.rtsp_url
    assert source._detect_fallback_active


def test_reconnect_retries_detect_stream_when_fallback_fails(tmp_path: Path) -> None:
    """Reconnect should probe the detect stream again when fallback cannot recover."""
    # Given: detect stream fails twice, fallback stream fails, then detect recovers
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://host/stream?subtype=0",
        reconnect={"detect_fallback_attempts": 2, "max_attempts": 6},
    )
    initial_source = RTSPSource(config, camera_name="cam")
    detect_url = initial_source.detect_rtsp_url
    pipeline = FakeFramePipeline(
        frames=[b"0000"],
        fail_start_times=2,
        fail_urls={initial_source.rtsp_url},
    )
    recorder = FakeRecorder()
    clock = FakeClock()
    source = RTSPSource(
        config,
        camera_name="cam",
        frame_pipeline=pipeline,
        recorder=recorder,
        clock=clock,
    )

    # When: reconnecting after fallback activation with a failing fallback stream
    ok = source._reconnect_frame_pipeline(aggressive=True)

    # Then: reconnect alternates back to detect stream and succeeds
    assert ok
    assert pipeline.start_calls[:4] == [
        detect_url,
        detect_url,
        source.rtsp_url,
        detect_url,
    ]
    assert not source._detect_fallback_active
    assert source._motion_rtsp_url == detect_url


def test_reconnect_defers_detect_fallback_while_recording(tmp_path: Path) -> None:
    """Reconnect should defer detect fallback when recording is active."""
    # Given: detect stream always fails while recording is active
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://host/stream?subtype=0",
        reconnect={"detect_fallback_attempts": 1, "max_attempts": 1},
    )
    detect_url = RTSPSource(config, camera_name="cam").detect_rtsp_url
    pipeline = FakeFramePipeline(fail_urls={detect_url})
    recorder = FakeRecorder()
    clock = FakeClock()
    source = RTSPSource(
        config,
        camera_name="cam",
        frame_pipeline=pipeline,
        recorder=recorder,
        clock=clock,
    )
    source.recording_process = DummyProc(pid=1, returncode=None)

    # When: reconnecting hits detect failures
    ok = source._reconnect_frame_pipeline(aggressive=True)

    # Then: reconnect fails, fallback is deferred, and detect URL is retained
    assert not ok
    assert source._detect_fallback_deferred
    assert not source._detect_fallback_active
    assert source._motion_rtsp_url == detect_url


def test_detect_fallback_deferred_while_recording(tmp_path: Path) -> None:
    """Detect fallback should defer while recording is active."""
    # Given: detect stream failures during an active recording
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://host/stream?subtype=0",
        reconnect={"detect_fallback_attempts": 1},
    )
    source = RTSPSource(config, camera_name="cam")
    source.recording_process = DummyProc(pid=7, returncode=None)

    # When: a detect failure is noted
    triggered = source._note_detect_failure(0.0)

    # Then: fallback is deferred
    assert not triggered
    assert not source._detect_fallback_active
    assert source._detect_failure_count == source.detect_fallback_attempts


def test_detect_fallback_activates_after_recording_stops(tmp_path: Path) -> None:
    """Detect fallback should activate once recording stops."""
    # Given: a deferred detect fallback while recording
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://host/stream?subtype=0",
        reconnect={"detect_fallback_attempts": 1},
    )
    source = RTSPSource(config, camera_name="cam")
    source.recording_process = DummyProc(pid=9, returncode=None)
    _ = source._note_detect_failure(0.0)
    source.recording_process = None

    # When: another detect failure occurs after recording stops
    triggered = source._note_detect_failure(1.0)

    # Then: fallback activates to the main stream
    assert triggered
    assert source._detect_fallback_active
    assert source._motion_rtsp_url == source.rtsp_url


def test_recording_threshold_is_more_sensitive(tmp_path: Path) -> None:
    """Recording threshold should be lower than idle threshold."""
    # Given: a source with a 2x recording sensitivity factor
    config = _make_config(
        tmp_path,
        motion={
            "min_changed_pct": 30.0,
            "recording_sensitivity_factor": 2.0,
            "pixel_threshold": 1,
            "blur_kernel": 0,
        },
    )
    idle_source = RTSPSource(config, camera_name="cam")
    recording_source = RTSPSource(config, camera_name="cam")
    frame_a = np.zeros((2, 2), dtype=np.uint8)
    frame_b = frame_a.copy()
    frame_b[0, 0] = 255

    # When: detecting motion while idle (threshold 30%)
    _ = idle_source.detect_motion(frame_a, threshold=idle_source.min_changed_pct)
    idle_motion = idle_source.detect_motion(frame_b, threshold=idle_source.min_changed_pct)

    # Then: idle detection does not trigger (25% < 30%)
    assert not idle_motion

    # When: detecting motion while recording (threshold 15%)
    recording_threshold = recording_source._recording_threshold()
    _ = recording_source.detect_motion(frame_a, threshold=recording_threshold)
    recording_motion = recording_source.detect_motion(frame_b, threshold=recording_threshold)

    # Then: recording detection triggers (25% >= 15%)
    assert recording_motion


def test_stop_delay_resets_on_motion(tmp_path: Path) -> None:
    """Motion should reset the stop-delay countdown while recording."""
    # Given: an active recording with a stop_delay of 10s
    recorder = FakeRecorder()
    clock = FakeClock()
    config = _make_config(tmp_path, recording={"stop_delay": 10.0})
    source = RTSPSource(config, camera_name="cam", recorder=recorder, clock=clock)
    proc = DummyProc(pid=1, returncode=None)
    source.recording_process = proc
    source.last_motion_time = 0.0

    # When: motion is detected again at t=9s
    source._handle_motion_detected(9.0, frame_count=1)

    # Then: the stop-delay window is reset
    assert source.last_motion_time == 9.0

    # When: updating state shortly after (t=10.5s)
    source._update_recording_state(10.5)

    # Then: recording is still active
    assert source.recording_process is proc

    # When: updating state after the new stop-delay expires (t=19.1s)
    source._update_recording_state(19.1)

    # Then: recording stops
    assert source.recording_process is None
    assert source.last_motion_time is None


def test_rotation_duration_starts_after_the_new_recorder_is_ready(tmp_path: Path) -> None:
    # Given: A recorder whose second startup waits three seconds for a usable keyframe.
    clock = FakeClock()

    class KeyframeRecorder(FakeRecorder):
        def start(self, output_file: Path, stderr_log: Path) -> DummyProc | None:
            proc = super().start(output_file, stderr_log)
            if self.start_calls == 2:
                clock.sleep(3.0)
            return proc

    recorder = KeyframeRecorder()
    source = RTSPSource(
        _make_config(tmp_path, recording={"max_recording_s": 5.0}),
        camera_name="cam",
        recorder=recorder,
        clock=clock,
    )
    source.start_recording()
    clock.sleep(5.0)
    source.last_motion_time = clock.now()
    source._rotate_recording_if_needed()

    # When: Four seconds of the new usable clip elapse while motion continues.
    clock.sleep(4.0)
    source.last_motion_time = clock.now()
    source._rotate_recording_if_needed()

    # Then: Startup waiting does not prematurely rotate the new clip.
    assert recorder.calls == ["start", "start", "stop"]
    source.stop_recording()


def test_recording_rotates_after_max_duration(tmp_path: Path) -> None:
    """Recording should rotate when max duration is exceeded during motion."""
    # Given: a recording that has exceeded max_recording_s with recent motion
    recorder = FakeRecorder()
    clock = FakeClock()
    config = _make_config(tmp_path, recording={"max_recording_s": 5.0, "stop_delay": 10.0})
    source = RTSPSource(config, camera_name="cam", recorder=recorder, clock=clock)
    old_proc = DummyProc(pid=42, returncode=None)
    old_output = tmp_path / "old_motion.mp4"
    old_log = tmp_path / "old_recording.log"
    source._set_recording_state(
        proc=old_proc,
        output_file=old_output,
        stderr_log=old_log,
        start_mono=0.0,
        start_wall=datetime.now(),
    )
    source.last_motion_time = 4.0
    clock.sleep(6.0)

    # When: checking for rotation at t=6s
    source._rotate_recording_if_needed()

    # Then: a new recording is started and the old one is stopped
    assert recorder.started
    assert recorder.stopped == [old_proc]
    assert source.recording_process is not old_proc
    assert source.recording_start_time == clock.now()
    assert source.last_motion_time == clock.now()


@pytest.mark.parametrize("finalized", [True, False, None])
@pytest.mark.parametrize("finish", ["stop", "health_failure", "rotation", "rotation_start_failure"])
def test_recording_handoff_requires_successful_finalization(
    tmp_path: Path, finalized: bool | None, finish: str
) -> None:
    # Given: a recorder-owned handle and nonempty bytes that may still lack a finalized container
    recorder = FakeRecorder(finalized=finalized)
    clock = FakeClock(start=1.0)
    config = _make_config(tmp_path, recording={"max_recording_s": 5.0, "stop_delay": 10.0})
    source = RTSPSource(config, camera_name="cam", recorder=recorder, clock=clock)
    clips: list[Clip] = []
    source.register_callback(clips.append)
    source.start_recording()
    output = recorder.started[0]
    output.write_bytes(b"container bytes awaiting the recorder's finalization decision")
    handle = source.recording_process
    assert handle is not None

    # When: each recording completion path stops the owner and receives its finalization result
    if finish == "stop":
        source.stop_recording()
    elif finish == "health_failure":
        recorder.dead.add(handle)
        assert not source.check_recording_health()
    else:
        source.last_motion_time = clock.now()
        clock.sleep(6.0)
        recorder.fail_start = finish == "rotation_start_failure"
        source._rotate_recording_if_needed()

    # Then: only successful or legacy finalization reaches the pipeline callback
    assert [clip.local_path for clip in clips] == ([output] if finalized is not False else [])
    assert recorder.stopped == [handle]
    if finish == "rotation":
        assert recorder.calls == ["start", "start", "stop"]
        assert len(recorder.started) == 2
    elif finish == "rotation_start_failure":
        assert recorder.calls == ["start", "start", "stop", "start"]
    else:
        assert recorder.calls == ["start", "stop"]


def test_recording_finalization_exception_refuses_clip_handoff(tmp_path: Path) -> None:
    # Given: a recorder that raises before it can confirm a nonempty container was finalized
    recorder = FakeRecorder(stop_error=OSError("cannot flush recording trailer"))
    source = RTSPSource(_make_config(tmp_path), camera_name="cam", recorder=recorder)
    clips: list[Clip] = []
    source.register_callback(clips.append)
    source.start_recording()
    output = recorder.started[0]
    output.write_bytes(b"unfinished container")

    # When: recording stops after the finalization error
    source.stop_recording()

    # Then: the source releases the recording lifetime without delivering unfinished bytes
    assert clips == []
    assert recorder.calls == ["start", "stop"]
    source.start_recording()
    assert recorder.calls == ["start", "stop", "start"]


def test_stall_grace_applies_while_recording(tmp_path: Path) -> None:
    """Recording should enter stall grace window when frames are missing."""
    # Given: an active recording with recent motion
    pipeline = FakeFramePipeline(frames=[])
    recorder = FakeRecorder()
    clock = FakeClock()
    config = _make_config(tmp_path, recording={"stop_delay": 10.0})
    source = RTSPSource(
        config,
        camera_name="cam",
        frame_pipeline=pipeline,
        recorder=recorder,
        clock=clock,
    )
    source.recording_process = DummyProc(pid=1, returncode=None)
    start_now = clock.now()
    source.last_motion_time = start_now

    # When: a missing frame triggers reconnect handling
    with patch.object(source, "_handle_frame_timeout", return_value=False):
        ok = source._handle_missing_frame(start_now)

    # Then: stall grace is set and we enter STALLED state
    assert ok
    assert source._stall_grace_until == start_now + source.motion_stop_delay
    assert source._run_state == RTSPRunState.STALLED


def test_recording_restarts_when_dead(tmp_path: Path) -> None:
    """Recording should restart immediately if it dies during recent motion."""
    # Given: a recording process marked dead with recent motion
    recorder = FakeRecorder()
    pipeline = FakeFramePipeline(frames=[b"0000"])
    clock = FakeClock()
    config = _make_config(tmp_path)
    source = RTSPSource(
        config,
        camera_name="cam",
        frame_pipeline=pipeline,
        recorder=recorder,
        clock=clock,
    )
    dead_proc = DummyProc(pid=42, returncode=1)
    recorder.dead.add(dead_proc)
    source.recording_process = dead_proc
    source.last_motion_time = 0.0

    # When: ensuring recording at t=5s
    source._ensure_recording(5.0)

    # Then: a new recording is started
    assert source.recording_process is not dead_proc
    assert len(recorder.started) == 1


def test_recording_start_backoff_throttles_retries(tmp_path: Path) -> None:
    """Recording start should respect backoff when failures occur."""
    # Given: a recorder that fails to start
    recorder = FakeRecorder()
    recorder.fail_start = True
    clock = FakeClock()
    config = _make_config(tmp_path)
    source = RTSPSource(config, camera_name="cam", recorder=recorder, clock=clock)

    # When: start is called twice without advancing time
    source.start_recording()
    source.start_recording()

    # Then: only one attempt is made
    assert recorder.start_calls == 1

    # When: time advances past the backoff window
    clock.sleep(0.6)
    source.start_recording()

    # Then: another attempt is made (still failing)
    assert recorder.start_calls == 2


def test_recovery_metadata_uses_selected_native_helper(tmp_path: Path) -> None:
    # Given: runtime uses a configured helper override even with preview disabled
    helper = inspection_helper(tmp_path)
    config = _make_config(
        tmp_path, __runtime_preview__={"enabled": False, "config": {"helper_path": str(helper)}}
    )
    source = RTSPSource(config, camera_name="cam")
    # When: recovery requests fresh stream metadata
    info = source._probe_stream_info(source.rtsp_url, timeout_s=1)
    # Then: recovery shares native discovery and preserves its operation budget
    assert info is not None
    assert info.video_codec == "hevc"
    assert info.width == 1280
    requests = inspection_requests(tmp_path)
    assert requests[0]["command"] == "inspect_metadata"
    assert requests[0]["operation_timeout_s"] <= 1


def test_recording_survives_short_stall(tmp_path: Path) -> None:
    """Recording should remain active during brief frame stalls."""

    class TestRTSPSource(RTSPSource):
        def _log_startup_info(self) -> None:
            return

        def cleanup(self) -> None:
            return

    # Given: a pipeline that detects motion then stalls briefly
    frame_a = np.zeros((2, 2), dtype=np.uint8)
    frame_b = frame_a.copy()
    frame_b[0, 0] = 255
    pipeline = FakeFramePipeline(frames=[frame_a.tobytes(), frame_b.tobytes()])
    recorder = FakeRecorder()
    clock = FakeClock()
    config = _make_config(
        tmp_path,
        motion={"blur_kernel": 0, "min_changed_pct": 1.0},
        recording={"stop_delay": 10.0},
        runtime={"frame_timeout_s": 0.1},
        reconnect={"max_attempts": 1},
    )
    source = TestRTSPSource(
        config,
        camera_name="cam",
        frame_pipeline=pipeline,
        recorder=recorder,
        clock=clock,
    )
    source._apply_preflight_outcome(  # noqa: SLF001
        CameraPreflightOutcome(
            camera_key="cam-key",
            motion_profile=MotionProfile(input_url=source.detect_rtsp_url),
            recording_profile=build_default_recording_profile(source.rtsp_url),
            diagnostics=CameraPreflightDiagnostics(
                attempted_urls=[source.rtsp_url, source.detect_rtsp_url],
                probes=[],
                selected_motion_url=source.detect_rtsp_url,
                selected_recording_url=source.rtsp_url,
                selected_recording_profile=build_default_recording_profile(
                    source.rtsp_url
                ).profile_id(),
                session_mode="dual_stream",
            ),
        )
    )
    pipeline._on_empty = source._stop_event.set
    source._stop_event.clear()

    # When: running until the first stall
    source._run()

    # Then: recording is still active and never stopped
    assert recorder.started
    assert not recorder.stopped
    assert source.recording_process is not None
    assert pipeline.frames_read == 2


@pytest.mark.parametrize("next_action", ["recovery", "stop", "recording"])
def test_recovery_cleanup_failure_preserves_capture_and_retries_owned_inspection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, next_action: str
) -> None:
    # Given: A healthy recorder on fallback and a transient failure closing a real metadata helper.
    helper = inspection_helper(tmp_path)
    recorder = FakeRecorder()
    source = RTSPSource(
        _make_config(
            tmp_path,
            rtsp_url="rtsp://host/stream?subtype=0",
            __runtime_preview__={"enabled": False, "config": {"helper_path": str(helper)}},
        ),
        camera_name="cam",
        frame_pipeline=FakeFramePipeline(frames=[b"0000"]),
        recorder=recorder,
        clock=FakeClock(),
    )
    source._session_admission.configure(
        limit=2,
        validated_sessions=2,
        motion_shared_url=source.rtsp_url,
        recording_shared_url=source.rtsp_url,
        stop_preview=lambda: None,
    )
    close = InspectionGroup.close
    attempts: list[InspectionGroup] = []

    def fail_initial_closes(inspection: InspectionGroup) -> None:
        attempts.append(inspection)
        if len(attempts) <= 2:
            raise InspectionFailure("cleanup_failed")
        close(inspection)

    monkeypatch.setattr(InspectionGroup, "close", fail_initial_closes)
    source.start_recording()
    source._activate_detect_fallback(0)
    try:
        # When: Recovery encounters failed cleanup, and another probe tries to take its slot.
        assert not source._maybe_recover_detect_stream(30)
        assert not source._session_admission.acquire(object(), role="inspection")
        assert not source._maybe_recover_detect_stream(31)
        assert [r["command"] for r in inspection_requests(tmp_path)] == ["inspect_metadata"]
        assert recorder.started and not recorder.stopped

        # Then: Demand from recording can reap the inspector immediately, as can stop or recovery.
        if next_action == "recording":
            claimant = object()
            assert source._session_admission.acquire(claimant, role="recording")
            source._session_admission.release(claimant)
        elif next_action == "stop":
            source.stop()
        else:
            assert source._maybe_recover_detect_stream(60)
        assert attempts[0] is attempts[1] is attempts[2]
        assert source._session_admission.acquire(object(), role="inspection")
        assert not recorder.stopped
    finally:
        source.cleanup()


def test_detect_stream_recovers_after_probe(tmp_path: Path) -> None:
    """Detect fallback should restore the detect stream after a successful probe."""
    # Given: fallback active with a successful detect probe
    config = _make_config(
        tmp_path,
        rtsp_url="rtsp://host/stream?subtype=0",
        reconnect={"detect_fallback_attempts": 1},
    )
    pipeline = FakeFramePipeline(frames=[b"0000"])
    recorder = FakeRecorder()
    clock = FakeClock()
    source = RTSPSource(
        config,
        camera_name="cam",
        frame_pipeline=pipeline,
        recorder=recorder,
        clock=clock,
    )
    now = clock.now()
    source._activate_detect_fallback(now)
    source._detect_next_probe_at = now

    def _probe(rtsp_url: str, *, timeout_s: float = 10.0) -> ProbeStreamInfo | None:
        _ = rtsp_url
        _ = timeout_s
        return ProbeStreamInfo(
            url=rtsp_url, width=640, height=480, fps=30, fps_raw="30/1", probe_ok=True
        )

    source._probe_stream_info = _probe  # type: ignore[assignment]

    # When: attempting to recover the detect stream
    ok = source._maybe_recover_detect_stream(now)

    # Then: detect stream is restored
    assert ok
    assert not source._detect_fallback_active
    assert source._motion_rtsp_url == source.detect_rtsp_url
    assert pipeline.start_calls[-1] == source.detect_rtsp_url


def test_detect_probe_schedules_backoff(tmp_path: Path) -> None:
    """Failed detect probe should schedule a backoff before retry."""
    # Given: detect fallback active and a failing probe
    config = _make_config(tmp_path, rtsp_url="rtsp://host/stream?subtype=0")
    source = RTSPSource(config, camera_name="cam")
    now = 0.0
    source._activate_detect_fallback(now)
    source._detect_next_probe_at = 0.0

    def _probe(_: str, *, timeout_s: float = 3.0) -> ProbeStreamInfo | None:
        _ = timeout_s
        return None

    source._probe_stream_info = _probe  # type: ignore[assignment]

    # When: attempting to recover the detect stream
    ok = source._maybe_recover_detect_stream(now)

    # Then: probe is scheduled with backoff and recovery fails
    assert not ok
    assert source._detect_next_probe_at == now + 25.0
    assert source._detect_probe_backoff_s == 40.0


def test_detect_switch_failure_falls_back(tmp_path: Path) -> None:
    """Detect switch failure should fall back to main stream and reschedule probes."""
    # Given: detect fallback active and a successful probe result
    config = _make_config(tmp_path, rtsp_url="rtsp://host/stream?subtype=0")
    source = RTSPSource(config, camera_name="cam")
    now = 0.0
    source._activate_detect_fallback(now)
    source._detect_next_probe_at = now

    def _probe(_: str, *, timeout_s: float = 3.0) -> ProbeStreamInfo | None:
        _ = timeout_s
        return ProbeStreamInfo(url="rtsp://host/stream", width=640, height=480, probe_ok=True)

    def _fail_start() -> None:
        raise RuntimeError("switch failed")

    source._probe_stream_info = _probe  # type: ignore[assignment]
    source._start_frame_pipeline = _fail_start  # type: ignore[assignment]

    # When: attempting to recover the detect stream
    ok = source._maybe_recover_detect_stream(now)

    # Then: fallback remains active and a new probe is scheduled
    assert not ok
    assert source._detect_fallback_active
    assert source._motion_rtsp_url == source.rtsp_url
    assert source._detect_next_probe_at == now + 25.0
    assert source._detect_probe_backoff_s == 40.0


def test_probe_stream_info_returns_none_on_error(tmp_path: Path) -> None:
    # Given: a source-owned native helper reports a camera connection failure
    helper = inspection_helper(tmp_path, behavior="error = 'connection_failed'")
    config = _make_config(
        tmp_path, __runtime_preview__={"enabled": False, "config": {"helper_path": str(helper)}}
    )
    source = RTSPSource(config, camera_name="cam")
    # When: recovery inspects metadata
    info = source._probe_stream_info(source.rtsp_url)
    # Then: failed metadata preserves recovery's existing retry policy
    assert info is None


def test_probe_stream_info_handles_missing_helper(tmp_path: Path) -> None:
    # Given: the configured helper override is unavailable
    config = _make_config(
        tmp_path,
        __runtime_preview__={
            "enabled": False,
            "config": {"helper_path": str(tmp_path / "missing-helper")},
        },
    )
    source = RTSPSource(config, camera_name="cam")
    # When: recovery inspects the stream
    info = source._probe_stream_info(source.rtsp_url)
    # Then: it cannot silently select another local media implementation
    assert info is None


@pytest.mark.asyncio
async def test_source_shutdown_joins_worker_when_inspection_cancellation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A running source with a cancellation failure at the inspection boundary.
    source = RTSPSource(
        _make_config(tmp_path),
        camera_name="cam",
        frame_pipeline=FakeFramePipeline(),
        recorder=FakeRecorder(),
    )
    workers: Queue[Thread] = Queue()
    release_worker = Event()
    calls: list[str] = []
    failure = InspectionFailure("cleanup_failed", terminal=True)

    def run_worker() -> None:
        workers.put(current_thread())
        release_worker.wait(timeout=5)

    def cancel_startup() -> None:
        calls.append("cancel startup inspection")
        raise failure

    recovery = InspectionGroup(total_timeout_s=1)
    monkeypatch.setattr(recovery, "cancel", lambda: calls.append("cancel recovery inspection"))
    monkeypatch.setattr(source, "_recovery_inspection", recovery)
    monkeypatch.setattr(source._preflight, "cancel", cancel_startup)
    monkeypatch.setattr(source, "_run", run_worker)
    await source.start()
    worker = workers.get(timeout=2)
    join = worker.join
    join_timeouts: list[float | None] = []

    def join_worker(timeout: float | None = None) -> None:
        calls.append("join source worker")
        join_timeouts.append(timeout)
        release_worker.set()
        join(timeout)

    monkeypatch.setattr(worker, "join", join_worker)
    try:
        # When: The runtime shuts down the source with an explicit join budget.
        with pytest.raises(InspectionFailure) as raised:
            await source.shutdown(timeout=1.25)

        # Then: The original error is reported after both cancellations and the bounded join.
        assert raised.value is failure
        assert calls == [
            "cancel startup inspection",
            "cancel recovery inspection",
            "join source worker",
        ]
        assert join_timeouts == [1.25]
        assert not worker.is_alive()
    finally:
        release_worker.set()
        join(timeout=2)


@pytest.mark.asyncio
async def test_source_shutdown_cancels_actual_native_startup_work(tmp_path: Path) -> None:
    # Given: startup is blocked in a real helper process owning camera work
    marker = tmp_path / "startup.pid"
    helper = inspection_helper(
        tmp_path,
        behavior=f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid()))\nwhile True: time.sleep(.01)",
    )
    config = _make_config(
        tmp_path, __runtime_preview__={"enabled": False, "config": {"helper_path": str(helper)}}
    )
    source = RTSPSource(
        config, camera_name="cam", frame_pipeline=FakeFramePipeline(), recorder=FakeRecorder()
    )
    await source.start()
    deadline = time.monotonic() + 2
    while not marker.exists() and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    assert marker.exists()
    # When: the runtime shuts down the source
    await source.shutdown()
    # Then: native work is reaped before shutdown returns and background retry opens no more inputs
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)
    assert len(inspection_requests(tmp_path)) == 1
