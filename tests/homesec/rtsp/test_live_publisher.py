from __future__ import annotations

import logging
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Thread, current_thread
from typing import Literal, cast
from unittest.mock import patch

import pytest
from tests.homesec.inspection_helpers import inspection_helper, inspection_requests

from homesec.sources.rtsp.admission import CameraSessionAdmission
from homesec.sources.rtsp.discovery import CameraProbeResult, ProbeStreamInfo
from homesec.sources.rtsp.hardware import H264HardwareEncoder, HardwareAccelConfig
from homesec.sources.rtsp.hls_client import HlsOptions, HlsWorker, _HlsReply
from homesec.sources.rtsp.inspection import InspectionFailure, InspectionGroup
from homesec.sources.rtsp.live_publisher import (
    CONCURRENT_PREVIEW_RUNTIME_DOWNGRADE_REASON,
    HLSLivePublisher,
    LivePublisherRefusalReason,
    LivePublisherStartRefusal,
    LivePublisherState,
    LivePublisherStatus,
)


def test_classifies_session_limit_when_reply_drains_during_worker_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A worker exits after emitting a terminal message still on its pipe.
    helper = tmp_path / "hls-worker"
    helper.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "print(json.dumps({'event': 'ready', 'ok': True}), flush=True)\n"
        "request = json.loads(sys.stdin.readline())\n"
        "print(json.dumps({'request_id': request['request_id'], 'ok': True}), flush=True)\n"
        "print(json.dumps({'event': 'hls_failed', 'error_code': 'session_limit'}), flush=True)\n"
    )
    helper.chmod(0o700)
    cleanup_started = Event()
    on_message = HlsWorker._on_message
    stop = HlsWorker.stop

    def wait_for_cleanup(worker: HlsWorker, message: _HlsReply) -> None:
        if message.event == "hls_failed":
            cleanup_started.wait(timeout=2.0)
        on_message(worker, message)

    def release_reply(worker: HlsWorker) -> None:
        cleanup_started.set()
        stop(worker)

    monkeypatch.setattr(HlsWorker, "_on_message", wait_for_cleanup)
    monkeypatch.setattr(HlsWorker, "stop", release_reply)
    publisher = HLSLivePublisher(
        camera_name="entrance",
        rtsp_url="rtsp://camera.test/front",
        storage_dir=tmp_path / "hls",
        segment_duration_ms=500,
        live_window_segments=3,
        idle_timeout_s=30,
        audio_enabled=False,
        video_codec="copy",
        rtsp_connect_timeout_s=2,
        rtsp_io_timeout_s=2,
        inspection_helper_path=str(helper),
        background_maintenance=False,
    )

    # When: Preview observes worker exit and reaps the child.
    try:
        result = publisher.ensure_active()

        # Then: The typed camera refusal reaches its caller.
        assert isinstance(result, LivePublisherStartRefusal)
        assert result.reason is LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED
        assert publisher.status().last_error == "session_limit"
    finally:
        publisher.shutdown()


class FakeClock:
    def __init__(
        self,
        start: float = 0.0,
        *,
        on_sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._now = float(start)
        self._on_sleep = on_sleep

    def now(self) -> float:
        return self._now

    def sleep(self, seconds: float) -> None:
        self._now += float(seconds)
        if self._on_sleep is not None:
            self._on_sleep(self._now)


class FakeDiscovery:
    def __init__(self, stream: ProbeStreamInfo | None) -> None:
        self._stream = stream
        self.calls = 0

    def probe(
        self,
        *,
        camera_key: str,
        candidate_urls: list[str],
    ) -> CameraProbeResult:
        self.calls += 1
        return CameraProbeResult(
            camera_key=camera_key,
            streams=[] if self._stream is None else [self._stream],
            attempted_urls=list(candidate_urls),
            duration_ms=0,
        )


class SlowDiscovery:
    def __init__(self, stream: ProbeStreamInfo) -> None:
        self._stream = stream
        self.started = Event()
        self.release = Event()

    def probe(
        self,
        *,
        camera_key: str,
        candidate_urls: list[str],
    ) -> CameraProbeResult:
        self.started.set()
        self.release.wait(timeout=1.0)
        return CameraProbeResult(
            camera_key=camera_key,
            streams=[self._stream],
            attempted_urls=list(candidate_urls),
            duration_ms=0,
        )


class FakeProc:
    def __init__(self, *, pid: int, returncode: int | None = None) -> None:
        self.pid = pid
        self.returncode = returncode
        self.error_code: str | None = None
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_timeouts: list[float | None] = []

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminate_calls += 1
        self.returncode = 0

    def wait(self, timeout: float | None = None) -> int | None:
        self.wait_timeouts.append(timeout)
        return self.returncode

    def kill(self) -> None:
        self.kill_calls += 1
        self.returncode = -9


class FakeWorker:
    def __init__(self, start: Callable[[HlsOptions], FakeProc]) -> None:
        self._start = start
        self.proc: FakeProc | None = None

    @property
    def error_code(self) -> str | None:
        return self.proc.error_code if self.proc is not None else None

    def start(self, options: HlsOptions) -> None:
        self.proc = self._start(options)

    def poll(self) -> int | None:
        return self.proc.poll() if self.proc is not None else None

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()


def _worker_factory(start: Callable[[HlsOptions], FakeProc]) -> Callable[[str], FakeWorker]:
    def construct(_helper_path: str) -> FakeWorker:
        return FakeWorker(start)

    return construct


def _write_live_output(*, playlist_path: Path, segment_pattern: Path) -> None:
    playlist_path.parent.mkdir(parents=True, exist_ok=True)
    playlist_path.write_text(
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXTINF:1.0,\nsegment_000000.ts\n",
        encoding="utf-8",
    )
    Path(str(segment_pattern).replace("%06d", "000000")).write_bytes(b"segment")


def _probe_stream(
    *,
    video_codec: str,
    audio_codec: str | None,
) -> ProbeStreamInfo:
    return ProbeStreamInfo(
        url="rtsp://host/main",
        video_codec=video_codec,
        audio_codec=audio_codec,
        width=1920,
        height=1080,
        fps=15.0,
        fps_raw="15/1",
        probe_ok=True,
        error=None,
    )


def _make_publisher(
    tmp_path: Path,
    *,
    clock: FakeClock | None = None,
    discovery: FakeDiscovery | None = None,
    admission: CameraSessionAdmission | None = None,
    idle_timeout_s: float = 5.0,
    recording_policy: Literal["stop_on_recording", "allow_during_recording"] = (
        "stop_on_recording"
    ),
    audio_codec: Literal["auto", "copy", "aac"] = "auto",
    video_codec: Literal["auto", "copy", "h264"] = "auto",
    hwaccel_config: HardwareAccelConfig | None = None,
    background_maintenance: bool = False,
    maintenance_interval_s: float | None = None,
) -> HLSLivePublisher:
    return HLSLivePublisher(
        camera_name="Front Door #1",
        rtsp_url="rtsp://host/main",
        storage_dir=tmp_path,
        segment_duration_ms=1000,
        live_window_segments=4,
        idle_timeout_s=idle_timeout_s,
        admission=admission,
        recording_policy=recording_policy,
        audio_enabled=True,
        audio_codec=audio_codec,
        video_codec=video_codec,
        rtsp_connect_timeout_s=1.0,
        rtsp_io_timeout_s=1.0,
        hwaccel_config=hwaccel_config,
        clock=clock or FakeClock(),
        stream_discovery=discovery
        or FakeDiscovery(_probe_stream(video_codec="h264", audio_codec="aac")),
        background_maintenance=background_maintenance,
        maintenance_interval_s=maintenance_interval_s,
    )


def _fake_start_factory(
    calls: list[dict[str, object]],
    *,
    make_output: bool = True,
    returncode: int | None = None,
    error_code: str | None = None,
    on_spawn: Callable[[FakeProc, HlsOptions], None] | None = None,
) -> Callable[[HlsOptions], FakeProc]:
    def start(options: HlsOptions) -> FakeProc:
        proc = FakeProc(pid=900_000_000 + len(calls), returncode=returncode)
        proc.error_code = error_code
        calls.append({"options": options, "proc": proc})
        if on_spawn is not None:
            on_spawn(proc, options)
        if make_output:
            output_dir = Path(options.output_dir)
            _write_live_output(
                playlist_path=output_dir / "playlist.m3u8",
                segment_pattern=output_dir / "segment_%06d.ts",
            )
        return proc

    return start


def _fake_worker_factory(
    calls: list[dict[str, object]],
    *,
    make_output: bool = True,
    returncode: int | None = None,
    error_code: str | None = None,
    on_spawn: Callable[[FakeProc, HlsOptions], None] | None = None,
) -> Callable[[str], FakeWorker]:
    return _worker_factory(
        _fake_start_factory(
            calls,
            make_output=make_output,
            returncode=returncode,
            error_code=error_code,
            on_spawn=on_spawn,
        )
    )


def test_hls_probe_and_worker_share_one_admitted_slot_until_stop(tmp_path: Path) -> None:
    # Given: Motion owns one connection and another input is using the camera's last slot.
    admission = CameraSessionAdmission()
    admission.configure(
        limit=2,
        validated_sessions=2,
        motion_shared_url="rtsp://host/main",
        recording_shared_url="rtsp://host/main",
        stop_preview=lambda: None,
    )
    assert admission.acquire(object(), role="motion", shared_url="rtsp://host/main")
    other = object()
    assert admission.acquire(other, role="inspection")
    discovery = FakeDiscovery(_probe_stream(video_codec="h264", audio_codec="aac"))
    publisher = _make_publisher(tmp_path, admission=admission, discovery=discovery)
    calls: list[dict[str, object]] = []

    # When: HLS requests the busy slot, then retries after it becomes available.
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker", side_effect=_fake_worker_factory(calls)
    ):
        refused = publisher.ensure_active()
        assert isinstance(refused, LivePublisherStartRefusal)
        assert refused.reason is LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED
        assert discovery.calls == 0
        assert calls == []
        admission.release(other)
        assert isinstance(publisher.ensure_active(), LivePublisherStatus)
        assert len(calls) == discovery.calls == 1
        assert not admission.acquire(other, role="inspection")
        publisher.request_stop()

    # Then: Confirmed worker exit makes the HLS slot available for a new input.
    assert admission.acquire(other, role="inspection")


def test_capture_can_use_hls_slot_before_cancelled_readiness_waiter_wakes(tmp_path: Path) -> None:
    # Given: Motion uses one connection and HLS is waiting for its first segment on the other.
    waiting, wake = Event(), Event()

    def pause_readiness(_now: float) -> None:
        waiting.set()
        assert wake.wait(timeout=3)

    admission = CameraSessionAdmission()
    publisher = _make_publisher(
        tmp_path, admission=admission, clock=FakeClock(on_sleep=pause_readiness)
    )
    admission.configure(
        limit=2,
        validated_sessions=2,
        motion_shared_url="rtsp://host/low",
        recording_shared_url="rtsp://host/main",
        stop_preview=publisher.request_stop,
    )
    assert admission.acquire(object(), role="motion", shared_url="rtsp://host/low")
    results: list[LivePublisherStatus | LivePublisherStartRefusal] = []
    calls: list[dict[str, object]] = []
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls, make_output=False),
    ):
        waiter = Thread(target=lambda: results.append(publisher.ensure_active()))
        waiter.start()
        try:
            assert waiting.wait(timeout=2)
            # When: Recording preempts HLS while its startup thread is paused.
            assert admission.acquire(object(), role="recording", shared_url="rtsp://host/main")
            assert waiter.is_alive()
            proc = calls[0]["proc"]
            assert isinstance(proc, FakeProc) and proc.poll() is not None
        finally:
            wake.set()
            waiter.join(timeout=2)

    # Then: The cancelled startup returns idle and never opens a replacement worker.
    assert results == [LivePublisherStatus(state=LivePublisherState.IDLE, viewer_count=0)]
    assert len(calls) == 1


def test_capture_retries_failed_hls_probe_cleanup_without_another_viewer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: The HLS inspector initially fails to confirm that it released its connection.
    admission = CameraSessionAdmission()
    publisher = _make_publisher(tmp_path, admission=admission)
    admission.configure(
        limit=2,
        validated_sessions=2,
        motion_shared_url="rtsp://host/low",
        recording_shared_url="rtsp://host/main",
        stop_preview=publisher.request_stop,
    )
    assert admission.acquire(object(), role="motion", shared_url="rtsp://host/low")
    attempts: list[InspectionGroup] = []
    close = InspectionGroup.close

    def delayed_close(owner: InspectionGroup) -> None:
        attempts.append(owner)
        if len(attempts) == 1:
            raise InspectionFailure("cleanup_failed")
        close(owner)

    monkeypatch.setattr(InspectionGroup, "close", delayed_close)

    # When: Preview fails and the next recording asks for the remaining connection.
    assert isinstance(publisher.ensure_active(), LivePublisherStartRefusal)
    assert not admission.acquire(object(), role="inspection")
    admitted = admission.acquire(object(), role="recording", shared_url="rtsp://host/main")

    # Then: Capture stops the orphaned probe and can proceed without a new preview request.
    assert admitted
    assert len(attempts) == 2 and attempts[0] is attempts[1]


def test_ensure_active_is_idempotent_and_cleans_stale_window(tmp_path: Path) -> None:
    """ensure_active should start once and replace stale playlist state."""
    # Given: A publisher with stale preview files from a prior session
    clock = FakeClock()
    publisher = _make_publisher(tmp_path, clock=clock)
    stale_dir = tmp_path / "homesec" / "Front_Door_1"
    stale_dir.mkdir(parents=True, exist_ok=True)
    stale_file = stale_dir / "old.ts"
    stale_file.write_text("stale", encoding="utf-8")
    calls: list[dict[str, object]] = []

    # When: Activating preview twice
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls),
    ):
        first = publisher.ensure_active()
        second = publisher.ensure_active()

    # Then: HLS worker starts once and the live window is recreated in the camera-scoped path
    assert first == LivePublisherStatus(
        state=LivePublisherState.READY,
        viewer_count=0,
        idle_shutdown_at=clock.now() + 5.0,
    )
    assert second == first
    assert len(calls) == 1
    assert not stale_file.exists()
    assert (stale_dir / "playlist.m3u8").exists()
    assert (stale_dir / "segment_000000.ts").exists()
    options = cast(HlsOptions, calls[0]["options"])
    assert options.segment_duration_ms == 1000
    assert options.live_window_segments == 4


def test_ensure_active_refuses_when_stale_window_cannot_be_cleaned(tmp_path: Path) -> None:
    """Startup should fail closed when stale preview output cannot be removed."""
    # Given: A publisher with stale HLS files that cannot be cleaned before restart
    publisher = _make_publisher(tmp_path)
    stale_dir = tmp_path / "homesec" / "Front_Door_1"
    _write_live_output(
        playlist_path=stale_dir / "playlist.m3u8",
        segment_pattern=stale_dir / "segment_%06d.ts",
    )
    calls: list[dict[str, object]] = []

    # When: Activation is attempted while directory cleanup fails
    with (
        patch(
            "homesec.sources.rtsp.live_publisher.shutil.rmtree",
            side_effect=OSError("device busy"),
        ),
        patch(
            "homesec.sources.rtsp.live_publisher.HlsWorker",
            side_effect=_fake_worker_factory(calls, make_output=False),
        ),
    ):
        result = publisher.ensure_active()

    # Then: Startup is refused before HLS worker spawn instead of reusing stale readiness signals
    assert isinstance(result, LivePublisherStartRefusal)
    assert result.reason == LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE
    assert calls == []
    assert publisher.status() == LivePublisherStatus(
        state=LivePublisherState.ERROR,
        viewer_count=0,
        last_error="Preview storage directory could not be prepared",
    )


def test_auto_codec_prefers_copy_for_h264_and_aac(tmp_path: Path) -> None:
    """auto codec mode should copy browser-safe source codecs."""
    # Given: A publisher whose source probe reports H.264 video and AAC audio
    publisher = _make_publisher(
        tmp_path,
        discovery=FakeDiscovery(_probe_stream(video_codec="h264", audio_codec="aac")),
    )
    calls: list[dict[str, object]] = []

    # When: Activating preview
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls),
    ):
        result = publisher.ensure_active()

    # Then: The HLS HLS worker path copy-remuxes both tracks
    assert result == LivePublisherStatus(
        state=LivePublisherState.READY,
        viewer_count=0,
        idle_shutdown_at=5.0,
    )
    options = cast(HlsOptions, calls[0]["options"])
    assert options.video_mode == "copy"
    assert options.audio_mode == "copy"


def test_auto_codec_transcodes_mp4_safe_but_hls_unsafe_audio(tmp_path: Path) -> None:
    """auto codec mode should transcode non-browser HLS audio even if recording can copy it."""
    # Given: A publisher whose source probe reports H.264 video and AC-3 audio
    publisher = _make_publisher(
        tmp_path,
        discovery=FakeDiscovery(_probe_stream(video_codec="h264", audio_codec="ac3")),
    )
    calls: list[dict[str, object]] = []

    # When: Activating preview
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls),
    ):
        result = publisher.ensure_active()

    # Then: The preview keeps video copy but transcodes audio to AAC for browser playback
    assert result == LivePublisherStatus(
        state=LivePublisherState.READY,
        viewer_count=0,
        idle_shutdown_at=5.0,
    )
    options = cast(HlsOptions, calls[0]["options"])
    assert options.video_mode == "copy"
    assert options.audio_mode == "aac"


def test_h264_codec_copies_already_h264_video(tmp_path: Path) -> None:
    """h264 video mode should avoid transcoding sources that already satisfy the output codec."""
    # Given: A forced-H.264 preview whose source video is already H.264
    publisher = _make_publisher(
        tmp_path,
        discovery=FakeDiscovery(_probe_stream(video_codec="h264", audio_codec="aac")),
        audio_codec="aac",
        video_codec="h264",
    )
    calls: list[dict[str, object]] = []

    # When: Activating preview
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls),
    ):
        result = publisher.ensure_active()

    # Then: The publisher copy-remuxes video while preserving the requested AAC output
    assert result == LivePublisherStatus(
        state=LivePublisherState.READY,
        viewer_count=0,
        idle_shutdown_at=5.0,
    )
    options = cast(HlsOptions, calls[0]["options"])
    assert options.video_mode == "copy"
    assert options.audio_mode == "aac"


def test_auto_codec_transcodes_non_browser_safe_source(tmp_path: Path) -> None:
    """auto codec mode should transcode unsupported source codecs to browser-safe outputs."""
    # Given: A publisher whose source probe reports H.265 video and PCMA audio
    publisher = _make_publisher(
        tmp_path,
        discovery=FakeDiscovery(_probe_stream(video_codec="hevc", audio_codec="pcm_alaw")),
    )
    calls: list[dict[str, object]] = []

    # When: Activating preview
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls),
    ):
        result = publisher.ensure_active()

    # Then: The HLS HLS worker path transcodes to H.264 video and AAC audio
    assert result == LivePublisherStatus(
        state=LivePublisherState.READY,
        viewer_count=0,
        idle_shutdown_at=5.0,
    )
    options = cast(HlsOptions, calls[0]["options"])
    assert options.video_mode == "libx264"
    assert options.audio_mode == "aac"


def test_transcode_prefers_matching_hardware_encoder_when_available(tmp_path: Path) -> None:
    """Transcode mode should use the matching hardware H.264 encoder before software."""
    # Given: A non-H.264 preview source and a supported VideoToolbox encoder
    publisher = _make_publisher(
        tmp_path,
        discovery=FakeDiscovery(_probe_stream(video_codec="hevc", audio_codec="aac")),
        hwaccel_config=HardwareAccelConfig(hwaccel="videotoolbox"),
    )
    calls: list[dict[str, object]] = []

    # When: Activating preview
    with (
        patch(
            "homesec.sources.rtsp.hardware.HardwareAccelDetector.select_h264_encoder",
            return_value=H264HardwareEncoder(ffmpeg_encoder="h264_videotoolbox"),
        ),
        patch(
            "homesec.sources.rtsp.live_publisher.HlsWorker",
            side_effect=_fake_worker_factory(calls),
        ),
    ):
        result = publisher.ensure_active()

    # Then: The preview transcodes with the matching hardware encoder
    assert result == LivePublisherStatus(
        state=LivePublisherState.READY,
        viewer_count=0,
        idle_shutdown_at=5.0,
    )
    options = cast(HlsOptions, calls[0]["options"])
    assert options.video_mode == "h264_videotoolbox"


def test_hardware_transcode_falls_back_to_software_when_encoder_startup_fails(
    tmp_path: Path,
) -> None:
    """Hardware transcode failures should retry once with the software H.264 path."""
    # Given: A non-H.264 preview source whose supported NVENC path fails immediately
    publisher = _make_publisher(
        tmp_path,
        discovery=FakeDiscovery(_probe_stream(video_codec="hevc", audio_codec="aac")),
        hwaccel_config=HardwareAccelConfig(hwaccel="cuda"),
    )
    calls: list[dict[str, object]] = []
    hardware_spawn = _fake_start_factory(
        calls,
        make_output=False,
        returncode=1,
        error_code="preview_encoder_unavailable",
    )
    software_spawn = _fake_start_factory(calls)

    def fake_start(options: HlsOptions) -> FakeProc:
        video_encoder = options.video_mode
        if video_encoder == "h264_nvenc":
            return hardware_spawn(options)
        return software_spawn(options)

    # When: Activating preview
    with (
        patch(
            "homesec.sources.rtsp.hardware.HardwareAccelDetector.select_h264_encoder",
            return_value=H264HardwareEncoder(ffmpeg_encoder="h264_nvenc"),
        ),
        patch(
            "homesec.sources.rtsp.live_publisher.HlsWorker",
            side_effect=_worker_factory(fake_start),
        ),
    ):
        result = publisher.ensure_active()

    # Then: Preview retries with libx264 and becomes ready
    assert result == LivePublisherStatus(
        state=LivePublisherState.READY,
        viewer_count=0,
        idle_shutdown_at=5.0,
    )
    assert len(calls) == 2
    first = cast(HlsOptions, calls[0]["options"])
    second = cast(HlsOptions, calls[1]["options"])
    assert first.video_mode == "h264_nvenc"
    assert second.video_mode == "libx264"


def test_hardware_transcode_does_not_retry_software_on_session_budget_exhaustion(
    tmp_path: Path,
) -> None:
    """Session-limit refusals should not hide behind a software fallback retry."""
    # Given: A non-H.264 preview source whose hardware attempt hits the camera session limit
    publisher = _make_publisher(
        tmp_path,
        discovery=FakeDiscovery(_probe_stream(video_codec="hevc", audio_codec="aac")),
        hwaccel_config=HardwareAccelConfig(hwaccel="cuda"),
    )
    calls: list[dict[str, object]] = []

    # When: Activating preview
    with (
        patch(
            "homesec.sources.rtsp.hardware.HardwareAccelDetector.select_h264_encoder",
            return_value=H264HardwareEncoder(ffmpeg_encoder="h264_nvenc"),
        ),
        patch(
            "homesec.sources.rtsp.live_publisher.HlsWorker",
            side_effect=_fake_worker_factory(
                calls,
                make_output=False,
                returncode=1,
                error_code="session_limit",
            ),
        ),
    ):
        result = publisher.ensure_active()

    # Then: Preview reports the session-budget refusal without retrying software encode
    assert isinstance(result, LivePublisherStartRefusal)
    assert result.reason == LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED
    assert len(calls) == 1
    options = cast(HlsOptions, calls[0]["options"])
    assert options.video_mode == "h264_nvenc"


def test_request_stop_terminates_process_and_removes_live_window(tmp_path: Path) -> None:
    """Explicit stop should terminate HLS worker and remove playlist and segments."""
    # Given: An active preview publisher
    publisher = _make_publisher(tmp_path)
    calls: list[dict[str, object]] = []
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls),
    ):
        _ = publisher.ensure_active()

    proc = calls[0]["proc"]
    assert isinstance(proc, FakeProc)
    camera_dir = tmp_path / "homesec" / "Front_Door_1"

    # When: Force-stopping preview
    publisher.request_stop()

    # Then: HLS worker is terminated and the live files are cleaned up
    assert proc.terminate_calls == 1
    assert not camera_dir.exists()
    assert publisher.status() == LivePublisherStatus(state=LivePublisherState.IDLE, viewer_count=0)


def test_request_stop_reports_error_when_process_does_not_stop_cleanly(tmp_path: Path) -> None:
    """Explicit stop should fail closed when HLS worker teardown does not complete."""
    # Given: An active preview publisher whose HLS worker stop path reports failure
    publisher = _make_publisher(tmp_path)
    calls: list[dict[str, object]] = []
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls),
    ):
        _ = publisher.ensure_active()

    camera_dir = tmp_path / "homesec" / "Front_Door_1"

    # When: Force-stopping preview while process teardown reports failure
    with patch.object(
        publisher,
        "_terminate_process",
        return_value="Preview HLS worker could not be stopped cleanly",
    ):
        publisher.request_stop()

    # Then: The publisher surfaces the stop failure instead of reporting a clean idle stop
    assert camera_dir.exists()
    assert isinstance(publisher.ensure_active(), LivePublisherStartRefusal)
    assert len(calls) == 1
    assert publisher.status() == LivePublisherStatus(
        state=LivePublisherState.ERROR,
        viewer_count=0,
        last_error="Preview HLS worker could not be stopped cleanly",
    )


def test_request_stop_reports_error_when_live_window_cleanup_fails(tmp_path: Path) -> None:
    """Explicit stop should fail closed when live HLS cleanup cannot finish."""
    # Given: An active preview publisher whose live window cannot be removed
    publisher = _make_publisher(tmp_path)
    calls: list[dict[str, object]] = []
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls),
    ):
        _ = publisher.ensure_active()

    proc = calls[0]["proc"]
    assert isinstance(proc, FakeProc)
    camera_dir = tmp_path / "homesec" / "Front_Door_1"

    # When: Force-stopping preview while live-window cleanup fails
    with patch(
        "homesec.sources.rtsp.live_publisher.shutil.rmtree",
        side_effect=OSError("device busy"),
    ):
        publisher.request_stop()

    # Then: The publisher preserves an error state instead of claiming preview is idle
    assert proc.terminate_calls == 1
    assert camera_dir.exists()
    assert publisher.status() == LivePublisherStatus(
        state=LivePublisherState.ERROR,
        viewer_count=0,
        last_error="Preview live output could not be removed",
    )


def test_request_stop_allows_maintenance_thread_to_exit(tmp_path: Path) -> None:
    """Explicit stop should not leave a permanent maintenance thread behind."""
    # Given: An active preview publisher with background maintenance enabled
    publisher = _make_publisher(
        tmp_path,
        background_maintenance=True,
        maintenance_interval_s=0.01,
    )
    calls: list[dict[str, object]] = []
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls),
    ):
        _ = publisher.ensure_active()

    maintenance_thread = publisher._maintenance_thread
    assert maintenance_thread is not None
    assert maintenance_thread.is_alive()

    # When: Force-stopping preview
    publisher.request_stop()
    maintenance_thread.join(timeout=0.5)

    # Then: The maintenance thread exits once the publisher is idle
    assert not maintenance_thread.is_alive()
    assert publisher._maintenance_thread is None


def test_idle_shutdown_stops_preview_after_viewers_go_inactive(tmp_path: Path) -> None:
    """Idle timeout should stop the publisher after recent viewers disappear."""
    # Given: An active preview publisher with one recent viewer
    clock = FakeClock()
    publisher = _make_publisher(tmp_path, clock=clock, idle_timeout_s=5.0)
    calls: list[dict[str, object]] = []
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls),
    ):
        _ = publisher.ensure_active()
    publisher.note_viewer_activity("viewer-1")
    proc = calls[0]["proc"]
    assert isinstance(proc, FakeProc)

    # When: The viewer ages out of the recent-consumer window but idle timeout has not fired yet
    clock.sleep(2.1)
    status_before_timeout = publisher.status()

    # Then: Preview is still ready with no active viewers and a pending idle shutdown time
    assert status_before_timeout.state == LivePublisherState.READY
    assert status_before_timeout.viewer_count == 0
    assert status_before_timeout.idle_shutdown_at == 5.0

    # When: Advancing beyond the idle timeout
    clock.sleep(3.0)
    status_after_timeout = publisher.status()

    # Then: Preview stops and the live window is removed
    assert status_after_timeout == LivePublisherStatus(
        state=LivePublisherState.IDLE,
        viewer_count=0,
    )
    assert proc.terminate_calls == 1
    assert not (tmp_path / "homesec" / "Front_Door_1").exists()


def test_recording_priority_sheds_active_preview_and_refuses_restart(
    tmp_path: Path,
    caplog,
) -> None:
    """Recording-active sync should stop preview and refuse new activation."""
    # Given: An active preview publisher
    publisher = _make_publisher(tmp_path)
    calls: list[dict[str, object]] = []
    with caplog.at_level(logging.INFO, logger="homesec.sources.rtsp.live_publisher"):
        with patch(
            "homesec.sources.rtsp.live_publisher.HlsWorker",
            side_effect=_fake_worker_factory(calls),
        ):
            _ = publisher.ensure_active()
        proc = calls[0]["proc"]
        assert isinstance(proc, FakeProc)

        # When: Recording becomes active and preview is requested again
        publisher.sync_recording_active(True)
        restart_result = publisher.ensure_active()

    # Then: The existing preview is stopped and future starts are refused
    assert proc.terminate_calls == 1
    assert isinstance(restart_result, LivePublisherStartRefusal)
    assert restart_result.reason == LivePublisherRefusalReason.RECORDING_PRIORITY
    assert publisher.status() == LivePublisherStatus(state=LivePublisherState.IDLE, viewer_count=0)
    assert any(
        "Stopping preview because recording became active" in record.message
        for record in caplog.records
    )
    assert any(
        "Refusing preview activation because recording is active" in record.message
        for record in caplog.records
    )


def test_allow_during_recording_keeps_active_preview_and_allows_restart(
    tmp_path: Path,
    caplog,
) -> None:
    """Concurrent-preview mode should keep preview alive when recording becomes active."""
    # Given: An active preview publisher configured to allow preview during recording
    publisher = _make_publisher(tmp_path, recording_policy="allow_during_recording")
    calls: list[dict[str, object]] = []
    with (
        caplog.at_level(logging.INFO, logger="homesec.sources.rtsp.live_publisher"),
        patch(
            "homesec.sources.rtsp.live_publisher.HlsWorker",
            side_effect=_fake_worker_factory(calls),
        ),
    ):
        first = publisher.ensure_active()
        proc = calls[0]["proc"]
        assert isinstance(proc, FakeProc)

        # When: Recording becomes active and preview is requested again
        publisher.sync_recording_active(True)
        second = publisher.ensure_active()

    # Then: The existing preview keeps running and no refusal is returned
    assert first == LivePublisherStatus(
        state=LivePublisherState.READY,
        viewer_count=0,
        idle_shutdown_at=5.0,
    )
    assert second == first
    assert proc.terminate_calls == 0
    assert publisher.status() == first
    assert any(
        "preview remains allowed by configuration" in record.message for record in caplog.records
    )
    assert not any(
        "Stopping preview because recording became active" in record.message
        or "Refusing preview activation because recording is active" in record.message
        for record in caplog.records
    )


def test_allow_during_recording_allows_start_while_recording_is_active(tmp_path: Path) -> None:
    """Concurrent-preview mode should allow startup even when recording is already active."""
    # Given: A publisher configured to allow preview while recording is active
    publisher = _make_publisher(tmp_path, recording_policy="allow_during_recording")
    calls: list[dict[str, object]] = []
    publisher.sync_recording_active(True)

    # When: Activating preview during recording
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls),
    ):
        result = publisher.ensure_active()

    # Then: Preview starts normally instead of returning a recording-priority refusal
    assert result == LivePublisherStatus(
        state=LivePublisherState.READY,
        viewer_count=0,
        idle_shutdown_at=5.0,
    )
    assert len(calls) == 1
    assert publisher.status() == result


def test_concurrent_preview_downgrade_blocks_only_while_recording(tmp_path: Path) -> None:
    """A process-local downgrade should preserve preview outside recording windows."""
    # Given: A concurrent-preview publisher downgraded by startup preflight
    reason = "concurrent_preview_unsupported_by_startup_preflight"
    publisher = _make_publisher(tmp_path, recording_policy="allow_during_recording")
    calls: list[dict[str, object]] = []
    publisher.downgrade_concurrent_preview(reason)

    # When: Preview starts while the camera is not recording
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls),
    ):
        started = publisher.ensure_active()
        proc = calls[0]["proc"]
        assert isinstance(proc, FakeProc)
        publisher.sync_recording_active(True)
        refused = publisher.ensure_active()

    # Then: Preview is allowed before recording and blocked with an API-visible reason during recording
    assert started == LivePublisherStatus(
        state=LivePublisherState.DEGRADED,
        viewer_count=0,
        degraded_reason=reason,
        idle_shutdown_at=5.0,
    )
    assert proc.terminate_calls == 1
    assert isinstance(refused, LivePublisherStartRefusal)
    assert refused.reason == LivePublisherRefusalReason.RECORDING_PRIORITY
    assert "downgraded" in refused.message
    assert publisher.status() == LivePublisherStatus(
        state=LivePublisherState.IDLE,
        viewer_count=0,
        degraded_reason=reason,
    )

    # When: Recording ends
    publisher.sync_recording_active(False)

    # Then: The downgrade reason remains visible while idle preview can start later
    assert publisher.status() == LivePublisherStatus(
        state=LivePublisherState.IDLE,
        viewer_count=0,
        degraded_reason=reason,
    )


def test_downgraded_preview_crash_reports_error_when_not_recording(tmp_path: Path) -> None:
    """A downgraded camera should still report local preview crashes as errors."""
    # Given: A downgraded concurrent-preview publisher running outside a recording window
    reason = "concurrent_preview_unsupported_by_startup_preflight"
    publisher = _make_publisher(tmp_path, recording_policy="allow_during_recording")
    calls: list[dict[str, object]] = []
    publisher.downgrade_concurrent_preview(reason)

    # When: Preview starts because recording is inactive, then HLS worker exits unexpectedly
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(
            calls,
            error_code="hls_write_failed",
        ),
    ):
        started = publisher.ensure_active()
        proc = calls[0]["proc"]
        assert isinstance(proc, FakeProc)
        proc.returncode = 1
        status_after_exit = publisher.status()

    # Then: The downgrade reason remains visible but the dead preview is not reported as playable
    assert isinstance(started, LivePublisherStatus)
    assert started.state == LivePublisherState.DEGRADED
    assert status_after_exit == LivePublisherStatus(
        state=LivePublisherState.ERROR,
        viewer_count=0,
        degraded_reason=reason,
        last_error="hls_write_failed",
    )


def test_repeated_start_failures_while_recording_downgrade_concurrent_preview(
    tmp_path: Path,
    caplog,
) -> None:
    """Two preview startup failures during recording should trigger a runtime downgrade."""
    # Given: A concurrent-preview publisher whose HLS worker start fails while recording is active
    publisher = _make_publisher(tmp_path, recording_policy="allow_during_recording")
    calls: list[dict[str, object]] = []
    publisher.sync_recording_active(True)

    # When: Preview startup fails twice during the same recording window
    with (
        caplog.at_level(logging.WARNING, logger="homesec.sources.rtsp.live_publisher"),
        patch(
            "homesec.sources.rtsp.live_publisher.HlsWorker",
            side_effect=_fake_worker_factory(
                calls,
                make_output=False,
                returncode=1,
                error_code="session_limit",
            ),
        ),
    ):
        first = publisher.ensure_active()
        second = publisher.ensure_active()
        third = publisher.ensure_active()

    # Then: The first noisy failure is returned directly, the second downgrades, and later starts are blocked
    assert isinstance(first, LivePublisherStartRefusal)
    assert first.reason == LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED
    assert isinstance(second, LivePublisherStartRefusal)
    assert second.reason == LivePublisherRefusalReason.RECORDING_PRIORITY
    assert isinstance(third, LivePublisherStartRefusal)
    assert third.reason == LivePublisherRefusalReason.RECORDING_PRIORITY
    assert len(calls) == 2
    assert publisher.status() == LivePublisherStatus(
        state=LivePublisherState.IDLE,
        viewer_count=0,
        degraded_reason=CONCURRENT_PREVIEW_RUNTIME_DOWNGRADE_REASON,
    )
    assert any(
        "Downgrading concurrent preview while recording" in record.message
        for record in caplog.records
    )


def test_temporary_start_failures_while_recording_do_not_downgrade_concurrent_preview(
    tmp_path: Path,
) -> None:
    """Local preview setup failures should not classify the camera as concurrency-limited."""
    # Given: A concurrent-preview publisher whose start failures are local preview errors
    publisher = _make_publisher(tmp_path, recording_policy="allow_during_recording")
    calls: list[dict[str, object]] = []
    publisher.sync_recording_active(True)

    def fake_start(options: HlsOptions) -> FakeProc:
        call_index = len(calls)
        proc = FakeProc(
            pid=905_000_000 + call_index,
            returncode=1 if call_index < 2 else None,
        )
        calls.append(
            {
                "options": options,
                "proc": proc,
            }
        )
        if call_index < 2:
            return proc
        playlist_path = Path(options.output_dir) / "playlist.m3u8"
        segment_pattern = Path(options.output_dir) / "segment_%06d.ts"
        _write_live_output(
            playlist_path=playlist_path,
            segment_pattern=segment_pattern,
        )
        return proc

    # When: Preview startup fails twice without a session-budget signal, then succeeds
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker", side_effect=_worker_factory(fake_start)
    ):
        first = publisher.ensure_active()
        second = publisher.ensure_active()
        third = publisher.ensure_active()

    # Then: The local failures remain temporary refusals and do not force recording-priority mode
    assert isinstance(first, LivePublisherStartRefusal)
    assert first.reason == LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE
    assert isinstance(second, LivePublisherStartRefusal)
    assert second.reason == LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE
    assert isinstance(third, LivePublisherStatus)
    assert third.state == LivePublisherState.READY
    assert publisher.status().degraded_reason is None


def test_successful_start_resets_recording_failure_counter(tmp_path: Path) -> None:
    """A successful concurrent preview start should break a failure streak."""
    # Given: A concurrent-preview publisher with one session-budget failure followed by success
    publisher = _make_publisher(tmp_path, recording_policy="allow_during_recording")
    calls: list[dict[str, object]] = []
    publisher.sync_recording_active(True)

    def fake_start(options: HlsOptions) -> FakeProc:
        call_index = len(calls)
        proc = FakeProc(
            pid=910_000_000 + call_index,
            returncode=1 if call_index in (0, 2) else None,
        )
        calls.append(
            {
                "options": options,
                "proc": proc,
            }
        )
        if call_index == 1:
            playlist_path = Path(options.output_dir) / "playlist.m3u8"
            segment_pattern = Path(options.output_dir) / "segment_%06d.ts"
            _write_live_output(
                playlist_path=playlist_path,
                segment_pattern=segment_pattern,
            )
        else:
            proc.error_code = "session_limit"
        return proc

    # When: A start failure is separated from the next failure by a successful preview
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker", side_effect=_worker_factory(fake_start)
    ):
        first = publisher.ensure_active()
        second = publisher.ensure_active()
        publisher.request_stop()
        third = publisher.ensure_active()

    # Then: The later failure is treated as a new streak, not the second consecutive strike
    assert isinstance(first, LivePublisherStartRefusal)
    assert first.reason == LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED
    assert isinstance(second, LivePublisherStatus)
    assert second.state == LivePublisherState.READY
    assert isinstance(third, LivePublisherStartRefusal)
    assert third.reason == LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED
    assert publisher.status() == LivePublisherStatus(
        state=LivePublisherState.ERROR,
        viewer_count=0,
        last_error="session_limit",
    )
    assert len(calls) == 3


def test_intervening_temporary_start_failure_resets_recording_failure_counter(
    tmp_path: Path,
) -> None:
    """A non-session start failure should break a session-budget failure streak."""
    # Given: A concurrent-preview publisher with mixed start failures while recording
    publisher = _make_publisher(tmp_path, recording_policy="allow_during_recording")
    calls: list[dict[str, object]] = []
    publisher.sync_recording_active(True)
    error_by_call = [
        "session_limit",
        "hls_header_failed",
        "session_limit",
    ]

    def fake_start(options: HlsOptions) -> FakeProc:
        call_index = len(calls)
        proc = FakeProc(pid=916_000_000 + call_index, returncode=1)
        calls.append(
            {
                "options": options,
                "proc": proc,
            }
        )
        proc.error_code = error_by_call[call_index]
        return proc

    # When: A generic preview failure lands between two session-budget failures
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker", side_effect=_worker_factory(fake_start)
    ):
        first = publisher.ensure_active()
        second = publisher.ensure_active()
        third = publisher.ensure_active()

    # Then: The later session-budget failure starts a new streak instead of downgrading
    assert isinstance(first, LivePublisherStartRefusal)
    assert first.reason == LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED
    assert isinstance(second, LivePublisherStartRefusal)
    assert second.reason == LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE
    assert isinstance(third, LivePublisherStartRefusal)
    assert third.reason == LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED
    assert publisher.status() == LivePublisherStatus(
        state=LivePublisherState.ERROR,
        viewer_count=0,
        last_error="session_limit",
    )
    assert len(calls) == 3


def test_successful_start_separates_start_failure_from_early_exit(
    tmp_path: Path,
) -> None:
    """A start failure followed by a successful preview should not combine with an early exit."""
    # Given: A concurrent-preview publisher with one session-budget failure followed by success
    publisher = _make_publisher(tmp_path, recording_policy="allow_during_recording")
    calls: list[dict[str, object]] = []
    publisher.sync_recording_active(True)

    def fake_start(options: HlsOptions) -> FakeProc:
        call_index = len(calls)
        proc = FakeProc(
            pid=915_000_000 + call_index,
            returncode=1 if call_index == 0 else None,
        )
        calls.append(
            {
                "options": options,
                "proc": proc,
            }
        )
        if call_index == 0:
            proc.error_code = "session_limit"
        elif call_index == 1:
            playlist_path = Path(options.output_dir) / "playlist.m3u8"
            segment_pattern = Path(options.output_dir) / "segment_%06d.ts"
            _write_live_output(
                playlist_path=playlist_path,
                segment_pattern=segment_pattern,
            )
        return proc

    # When: The successful preview exits early after the initial start failure
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker", side_effect=_worker_factory(fake_start)
    ):
        first = publisher.ensure_active()
        second = publisher.ensure_active()
        second_proc = calls[1]["proc"]
        assert isinstance(second_proc, FakeProc)
        second_proc.returncode = 1
        status_after_exit = publisher.status()

    # Then: The early exit starts its own streak instead of downgrading immediately
    assert isinstance(first, LivePublisherStartRefusal)
    assert first.reason == LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED
    assert isinstance(second, LivePublisherStatus)
    assert second.state == LivePublisherState.READY
    assert status_after_exit.state == LivePublisherState.ERROR
    assert status_after_exit.degraded_reason is None
    assert len(calls) == 2


def test_repeated_early_exits_while_recording_downgrade_concurrent_preview(
    tmp_path: Path,
) -> None:
    """Two early preview exits during recording should trigger a runtime downgrade."""
    # Given: A concurrent-preview publisher where startup succeeds during recording
    publisher = _make_publisher(tmp_path, recording_policy="allow_during_recording")
    calls: list[dict[str, object]] = []
    publisher.sync_recording_active(True)

    # When: Two started preview HLS worker processes exit early while recording is active
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(
            calls,
            error_code="session_limit",
        ),
    ):
        first_start = publisher.ensure_active()
        first_proc = calls[0]["proc"]
        assert isinstance(first_proc, FakeProc)
        first_proc.returncode = 1
        first_status = publisher.status()

        second_start = publisher.ensure_active()
        second_proc = calls[1]["proc"]
        assert isinstance(second_proc, FakeProc)
        second_proc.returncode = 1
        second_status = publisher.status()
        after_downgrade = publisher.ensure_active()
        publisher.sync_recording_active(False)
        after_recording = publisher.status()
        restarted = publisher.ensure_active()

    # Then: The second early exit downgrades concurrent preview without a sticky error state
    assert isinstance(first_start, LivePublisherStatus)
    assert first_start.state == LivePublisherState.READY
    assert first_status.state == LivePublisherState.ERROR
    assert first_status.degraded_reason is None
    assert isinstance(second_start, LivePublisherStatus)
    assert second_start.state == LivePublisherState.READY
    assert second_status == LivePublisherStatus(
        state=LivePublisherState.IDLE,
        viewer_count=0,
        degraded_reason=CONCURRENT_PREVIEW_RUNTIME_DOWNGRADE_REASON,
        last_error="session_limit",
    )
    assert isinstance(after_downgrade, LivePublisherStartRefusal)
    assert after_downgrade.reason == LivePublisherRefusalReason.RECORDING_PRIORITY
    assert after_recording == LivePublisherStatus(
        state=LivePublisherState.IDLE,
        viewer_count=0,
        degraded_reason=CONCURRENT_PREVIEW_RUNTIME_DOWNGRADE_REASON,
    )
    assert isinstance(restarted, LivePublisherStatus)
    assert restarted.state == LivePublisherState.DEGRADED
    assert restarted.degraded_reason == CONCURRENT_PREVIEW_RUNTIME_DOWNGRADE_REASON
    assert len(calls) == 3


def test_non_session_early_exits_while_recording_do_not_downgrade_concurrent_preview(
    tmp_path: Path,
) -> None:
    """Early exits without session-limit signals should not force recording-priority mode."""
    # Given: A concurrent-preview publisher whose preview exits early with local HLS worker errors
    publisher = _make_publisher(tmp_path, recording_policy="allow_during_recording")
    calls: list[dict[str, object]] = []
    publisher.sync_recording_active(True)

    # When: Two started preview HLS worker processes exit early for non-session reasons
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(
            calls,
            error_code="hls_write_failed",
        ),
    ):
        first_start = publisher.ensure_active()
        first_proc = calls[0]["proc"]
        assert isinstance(first_proc, FakeProc)
        first_proc.returncode = 1
        first_status = publisher.status()

        second_start = publisher.ensure_active()
        second_proc = calls[1]["proc"]
        assert isinstance(second_proc, FakeProc)
        second_proc.returncode = 1
        second_status = publisher.status()

        third_start = publisher.ensure_active()

    # Then: The exits remain ordinary preview errors and concurrent preview is still attempted
    assert isinstance(first_start, LivePublisherStatus)
    assert first_start.state == LivePublisherState.READY
    assert first_status.state == LivePublisherState.ERROR
    assert first_status.degraded_reason is None
    assert isinstance(second_start, LivePublisherStatus)
    assert second_start.state == LivePublisherState.READY
    assert second_status.state == LivePublisherState.ERROR
    assert second_status.degraded_reason is None
    assert isinstance(third_start, LivePublisherStatus)
    assert third_start.state == LivePublisherState.READY
    assert len(calls) == 3


def test_intervening_non_session_early_exit_resets_recording_failure_counter(
    tmp_path: Path,
) -> None:
    """A non-session early exit should break a session-budget early-exit streak."""
    # Given: A concurrent-preview publisher with mixed early exits while recording
    publisher = _make_publisher(tmp_path, recording_policy="allow_during_recording")
    calls: list[dict[str, object]] = []
    publisher.sync_recording_active(True)
    error_by_call = [
        "session_limit",
        "hls_write_failed",
        "session_limit",
    ]

    def fake_start(options: HlsOptions) -> FakeProc:
        call_index = len(calls)
        proc = FakeProc(pid=925_000_000 + call_index)
        calls.append(
            {
                "options": options,
                "proc": proc,
            }
        )
        proc.error_code = error_by_call[call_index]
        playlist_path = Path(options.output_dir) / "playlist.m3u8"
        segment_pattern = Path(options.output_dir) / "segment_%06d.ts"
        _write_live_output(
            playlist_path=playlist_path,
            segment_pattern=segment_pattern,
        )
        return proc

    # When: A generic early exit lands between two session-budget early exits
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker", side_effect=_worker_factory(fake_start)
    ):
        first_start = publisher.ensure_active()
        first_proc = calls[0]["proc"]
        assert isinstance(first_proc, FakeProc)
        first_proc.returncode = 1
        first_status = publisher.status()

        second_start = publisher.ensure_active()
        second_proc = calls[1]["proc"]
        assert isinstance(second_proc, FakeProc)
        second_proc.returncode = 1
        second_status = publisher.status()

        third_start = publisher.ensure_active()
        third_proc = calls[2]["proc"]
        assert isinstance(third_proc, FakeProc)
        third_proc.returncode = 1
        third_status = publisher.status()

    # Then: The later session-budget early exit starts a new streak instead of downgrading
    assert isinstance(first_start, LivePublisherStatus)
    assert first_start.state == LivePublisherState.READY
    assert first_status.state == LivePublisherState.ERROR
    assert first_status.degraded_reason is None
    assert isinstance(second_start, LivePublisherStatus)
    assert second_start.state == LivePublisherState.READY
    assert second_status.state == LivePublisherState.ERROR
    assert second_status.degraded_reason is None
    assert isinstance(third_start, LivePublisherStatus)
    assert third_start.state == LivePublisherState.READY
    assert third_status.state == LivePublisherState.ERROR
    assert third_status.degraded_reason is None
    assert len(calls) == 3


def test_recording_activation_starts_early_exit_window_for_existing_preview(
    tmp_path: Path,
) -> None:
    """A stable preview should still count if it exits right after recording starts."""
    # Given: A concurrent-preview publisher with preview already stable before recording starts
    clock = FakeClock()
    publisher = _make_publisher(
        tmp_path,
        clock=clock,
        idle_timeout_s=20.0,
        recording_policy="allow_during_recording",
    )
    calls: list[dict[str, object]] = []

    # When: recording starts after the preview is stable, then two previews exit immediately
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(
            calls,
            error_code="session_limit",
        ),
    ):
        first_start = publisher.ensure_active()
        first_proc = calls[0]["proc"]
        assert isinstance(first_proc, FakeProc)
        clock.sleep(7.0)
        publisher.sync_recording_active(True)
        first_proc.returncode = 1
        first_status = publisher.status()

        second_start = publisher.ensure_active()
        second_proc = calls[1]["proc"]
        assert isinstance(second_proc, FakeProc)
        second_proc.returncode = 1
        second_status = publisher.status()

    # Then: the recording transition starts the failure window and the second exit downgrades
    assert isinstance(first_start, LivePublisherStatus)
    assert first_start.state == LivePublisherState.READY
    assert first_status.state == LivePublisherState.ERROR
    assert first_status.degraded_reason is None
    assert isinstance(second_start, LivePublisherStatus)
    assert second_start.state == LivePublisherState.READY
    assert second_status == LivePublisherStatus(
        state=LivePublisherState.IDLE,
        viewer_count=0,
        degraded_reason=CONCURRENT_PREVIEW_RUNTIME_DOWNGRADE_REASON,
        last_error="session_limit",
    )
    assert len(calls) == 2


def test_later_preview_exits_while_recording_do_not_downgrade_concurrent_preview(
    tmp_path: Path,
) -> None:
    """Stable previews should not be treated as noisy concurrent-preview failures."""
    # Given: A concurrent-preview publisher with a preview that stays up past the early-exit window
    clock = FakeClock()
    publisher = _make_publisher(
        tmp_path,
        clock=clock,
        recording_policy="allow_during_recording",
    )
    calls: list[dict[str, object]] = []
    publisher.sync_recording_active(True)

    # When: Two preview processes exit after they have been stable for a while
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls),
    ):
        first_start = publisher.ensure_active()
        first_proc = calls[0]["proc"]
        assert isinstance(first_proc, FakeProc)
        clock.sleep(7.0)
        first_proc.returncode = 1
        first_status = publisher.status()

        second_start = publisher.ensure_active()
        second_proc = calls[1]["proc"]
        assert isinstance(second_proc, FakeProc)
        clock.sleep(7.0)
        second_proc.returncode = 1
        second_status = publisher.status()

        third_start = publisher.ensure_active()

    # Then: Later exits remain ordinary preview errors and concurrent preview is still attempted
    assert isinstance(first_start, LivePublisherStatus)
    assert first_start.state == LivePublisherState.READY
    assert first_status.state == LivePublisherState.ERROR
    assert first_status.degraded_reason is None
    assert isinstance(second_start, LivePublisherStatus)
    assert second_start.state == LivePublisherState.READY
    assert second_status.state == LivePublisherState.ERROR
    assert second_status.degraded_reason is None
    assert isinstance(third_start, LivePublisherStatus)
    assert third_start.state == LivePublisherState.READY
    assert len(calls) == 3


def test_start_failure_maps_session_budget_refusal_and_cleans_storage(tmp_path: Path) -> None:
    """A typed session-limit failure should return a session-budget refusal."""
    # Given: A publisher whose HLS worker start fails with a session-limit error
    publisher = _make_publisher(tmp_path)
    calls: list[dict[str, object]] = []

    # When: Activating preview
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(
            calls,
            make_output=False,
            returncode=1,
            error_code="session_limit",
        ),
    ):
        result = publisher.ensure_active()

    # Then: The publisher surfaces a session-budget refusal and removes partial live output
    assert isinstance(result, LivePublisherStartRefusal)
    assert result.reason == LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED
    status = publisher.status()
    assert status.state == LivePublisherState.ERROR
    assert status.last_error is not None
    assert status.last_error == "session_limit"
    assert not (tmp_path / "homesec" / "Front_Door_1").exists()


def test_hardware_fallback_aborts_when_failed_start_teardown_cannot_clean_up(
    tmp_path: Path,
) -> None:
    """Hardware fallback should preserve ownership when failed-start cleanup is incomplete."""
    # Given: A publisher whose failed start cannot fully clean its live window
    publisher = _make_publisher(
        tmp_path,
        discovery=FakeDiscovery(_probe_stream(video_codec="hevc", audio_codec="aac")),
        hwaccel_config=HardwareAccelConfig(hwaccel="cuda"),
    )
    calls: list[dict[str, object]] = []
    cleanup_calls = 0
    original_cleanup = publisher._cleanup_live_dir_locked

    def cleanup_with_failed_stop() -> bool:
        nonlocal cleanup_calls
        cleanup_calls += 1
        if cleanup_calls == 2:
            return False
        return original_cleanup()

    # When: The hardware worker exits before readiness and cleanup fails
    with (
        patch(
            "homesec.sources.rtsp.hardware.HardwareAccelDetector.select_h264_encoder",
            return_value=H264HardwareEncoder(ffmpeg_encoder="h264_nvenc"),
        ),
        patch.object(
            publisher,
            "_cleanup_live_dir_locked",
            side_effect=cleanup_with_failed_stop,
        ),
        patch(
            "homesec.sources.rtsp.live_publisher.HlsWorker",
            side_effect=_fake_worker_factory(
                calls,
                make_output=False,
                returncode=1,
                error_code="hls_write_failed",
            ),
        ),
    ):
        result = publisher.ensure_active()

    # Then: Startup reports cleanup failure and does not launch the software worker
    assert isinstance(result, LivePublisherStartRefusal)
    assert result.reason == LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE
    assert len(calls) == 1
    status = publisher.status()
    assert status.state == LivePublisherState.ERROR
    assert status.last_error is not None
    assert "Preview live output could not be removed" in status.last_error


def test_media_write_failure_does_not_report_session_budget_exhaustion(tmp_path: Path) -> None:
    """Non-session HLS worker errors should not be misclassified as session-budget refusals."""
    # Given: A publisher whose HLS worker start fails with a generic write error
    publisher = _make_publisher(tmp_path)
    calls: list[dict[str, object]] = []

    # When: Activating preview
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(
            calls,
            make_output=False,
            returncode=1,
            error_code="hls_write_failed",
        ),
    ):
        result = publisher.ensure_active()

    # Then: The refusal stays generic instead of claiming the camera session budget is exhausted
    assert isinstance(result, LivePublisherStartRefusal)
    assert result.reason == LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE
    assert publisher.status().state == LivePublisherState.ERROR


def test_startup_requires_running_process_when_ready_deadline_expires(tmp_path: Path) -> None:
    """Startup should refuse readiness when HLS worker exits before the deadline check completes."""
    # Given: A publisher whose HLS worker produces HLS files but exits at the startup deadline
    calls: list[dict[str, object]] = []
    spawn: dict[str, FakeProc | Path] = {}

    def on_sleep(now: float) -> None:
        proc = spawn.get("proc")
        playlist_path = spawn.get("playlist_path")
        segment_pattern = spawn.get("segment_pattern")
        if (
            now < 6.0
            or not isinstance(proc, FakeProc)
            or not isinstance(playlist_path, Path)
            or not isinstance(segment_pattern, Path)
            or proc.returncode is not None
        ):
            return

        _write_live_output(
            playlist_path=playlist_path,
            segment_pattern=segment_pattern,
        )
        proc.returncode = 1

    clock = FakeClock(on_sleep=on_sleep)
    publisher = _make_publisher(tmp_path, clock=clock)

    def on_spawn(proc: FakeProc, options: HlsOptions) -> None:
        spawn["proc"] = proc
        spawn["playlist_path"] = Path(options.output_dir) / "playlist.m3u8"
        spawn["segment_pattern"] = Path(options.output_dir) / "segment_%06d.ts"

    # When: Activating preview
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(
            calls,
            make_output=False,
            on_spawn=on_spawn,
        ),
    ):
        result = publisher.ensure_active()

    # Then: Startup fails closed instead of reporting READY for a dead HLS worker process
    assert isinstance(result, LivePublisherStartRefusal)
    assert result.reason == LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE
    status = publisher.status()
    assert status.state == LivePublisherState.ERROR
    assert status.last_error == "hls_worker_exited"
    assert not (tmp_path / "homesec" / "Front_Door_1").exists()


def test_slow_startup_arms_idle_timeout_from_ready_time(tmp_path: Path) -> None:
    """Slow startup should not age out the idle window before preview becomes ready."""
    # Given: A publisher whose HLS output does not appear until the readiness deadline
    calls: list[dict[str, object]] = []
    spawn: dict[str, FakeProc | Path] = {}

    def on_sleep(now: float) -> None:
        playlist_path = spawn.get("playlist_path")
        segment_pattern = spawn.get("segment_pattern")
        if (
            now < 6.0
            or not isinstance(playlist_path, Path)
            or not isinstance(segment_pattern, Path)
            or playlist_path.exists()
        ):
            return

        _write_live_output(
            playlist_path=playlist_path,
            segment_pattern=segment_pattern,
        )

    clock = FakeClock(on_sleep=on_sleep)
    publisher = _make_publisher(tmp_path, clock=clock, idle_timeout_s=5.0)

    def on_spawn(proc: FakeProc, options: HlsOptions) -> None:
        spawn["proc"] = proc
        spawn["playlist_path"] = Path(options.output_dir) / "playlist.m3u8"
        spawn["segment_pattern"] = Path(options.output_dir) / "segment_%06d.ts"

    # When: Activating preview after a slow HLS startup
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(
            calls,
            make_output=False,
            on_spawn=on_spawn,
        ),
    ):
        result = publisher.ensure_active()

    # Then: The idle timeout starts from readiness instead of expiring during startup
    assert result.state == LivePublisherState.READY
    assert result.viewer_count == 0
    assert result.idle_shutdown_at == clock.now() + 5.0

    status_while_ready = publisher.status()
    assert status_while_ready.state == LivePublisherState.READY
    assert status_while_ready.viewer_count == 0
    assert status_while_ready.idle_shutdown_at == result.idle_shutdown_at
    proc = calls[0]["proc"]
    assert isinstance(proc, FakeProc)
    assert proc.terminate_calls == 0

    clock.sleep(4.9)
    assert publisher.status() == status_while_ready

    clock.sleep(0.2)
    assert publisher.status() == LivePublisherStatus(
        state=LivePublisherState.IDLE,
        viewer_count=0,
    )
    assert proc.terminate_calls == 1


def test_waiting_activation_does_not_return_ready_until_start_completes(tmp_path: Path) -> None:
    """Concurrent callers should queue behind startup (even after spawn) and share its result."""

    # Given: A publisher whose HLS worker spawns but never produces HLS output
    class _ThreadClock:
        def now(self) -> float:
            return time.monotonic()

        def sleep(self, seconds: float) -> None:
            time.sleep(seconds)

    publisher = _make_publisher(tmp_path, clock=_ThreadClock())
    publisher._startup_timeout_s = 0.3
    calls: list[dict[str, object]] = []
    spawned = Event()
    start_results: dict[str, LivePublisherStatus | LivePublisherStartRefusal] = {}

    def on_spawn(proc: FakeProc, options: HlsOptions) -> None:
        _ = proc
        _ = options
        spawned.set()

    def run_ensure_active(name: str) -> None:
        start_results[name] = publisher.ensure_active()

    # When: A second caller arrives while the first startup is still waiting for readiness
    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(
            calls,
            make_output=False,
            on_spawn=on_spawn,
        ),
    ):
        first_thread = Thread(target=run_ensure_active, args=("first",))
        second_thread = Thread(target=run_ensure_active, args=("second",))
        first_thread.start()
        assert spawned.wait(timeout=0.5)
        second_thread.start()
        first_thread.join(timeout=1.0)
        second_thread.join(timeout=1.0)

    # Then: Both callers share the eventual failed start instead of returning READY early
    assert not first_thread.is_alive()
    assert not second_thread.is_alive()
    assert len(calls) == 1
    first_result = start_results["first"]
    second_result = start_results["second"]
    assert isinstance(first_result, LivePublisherStartRefusal)
    assert second_result == first_result


def test_waiting_activation_restarts_when_process_exits_before_waiter_wakes(tmp_path: Path) -> None:
    """Queued activation callers should not return a stale READY after HLS worker has already exited."""

    # Given: A publisher whose first startup is slow enough for a second caller to queue behind it
    class _ControlledClock:
        def __init__(self) -> None:
            self.waiter_sleep_started = Event()
            self.waiter_sleep_release = Event()

        def now(self) -> float:
            return time.monotonic()

        def sleep(self, seconds: float) -> None:
            if current_thread().name == "waiter":
                self.waiter_sleep_started.set()
                self.waiter_sleep_release.wait()
                return
            time.sleep(seconds)

    clock = _ControlledClock()
    publisher = _make_publisher(tmp_path, clock=clock)
    publisher._startup_timeout_s = 1.0

    calls: list[dict[str, object]] = []
    spawned = Event()
    first_proc: FakeProc | None = None
    start_results: dict[str, LivePublisherStatus | LivePublisherStartRefusal] = {}

    def on_spawn(proc: FakeProc, options: HlsOptions) -> None:
        _ = options
        nonlocal first_proc
        if first_proc is None:
            first_proc = proc
            spawned.set()

    first_spawn = _fake_start_factory(
        calls,
        make_output=False,
        on_spawn=on_spawn,
    )
    second_spawn = _fake_start_factory(calls)

    def fake_start(options: HlsOptions) -> FakeProc:
        factory = first_spawn if len(calls) == 0 else second_spawn
        return factory(options)

    def run_ensure_active(name: str) -> None:
        start_results[name] = publisher.ensure_active()

    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_worker_factory(fake_start),
    ):
        starter_thread = Thread(
            target=run_ensure_active,
            args=("starter",),
            name="starter",
            daemon=True,
        )
        waiter_thread = Thread(
            target=run_ensure_active,
            args=("waiter",),
            name="waiter",
            daemon=True,
        )
        try:
            starter_thread.start()
            assert spawned.wait(timeout=0.5)
            waiter_thread.start()
            assert clock.waiter_sleep_started.wait(timeout=0.5)

            camera_dir = tmp_path / "homesec" / "Front_Door_1"
            _write_live_output(
                playlist_path=camera_dir / "playlist.m3u8",
                segment_pattern=camera_dir / "segment_%06d.ts",
            )

            starter_thread.join(timeout=1.0)
            assert not starter_thread.is_alive()
            starter_result = start_results["starter"]
            assert isinstance(starter_result, LivePublisherStatus)
            assert starter_result.state == LivePublisherState.READY
            assert starter_result.viewer_count == 0

            # When: The underlying process exits before the queued waiter observes the completed start
            assert isinstance(first_proc, FakeProc)
            first_proc.returncode = 1
            clock.waiter_sleep_release.set()
            waiter_thread.join(timeout=1.0)
        finally:
            clock.waiter_sleep_release.set()
            starter_thread.join(timeout=1.0)
            waiter_thread.join(timeout=1.0)

    # Then: The queued waiter restarts preview instead of returning a stale READY result
    assert not waiter_thread.is_alive()
    assert len(calls) == 2
    waiter_result = start_results["waiter"]
    assert isinstance(waiter_result, LivePublisherStatus)
    assert waiter_result.state == LivePublisherState.READY


def test_request_stop_preempts_slow_startup_without_error(tmp_path: Path) -> None:
    """Explicit stop should cancel a slow startup instead of surfacing preview failure."""

    # Given: A publisher whose HLS worker process stays alive but never produces HLS output
    class _ThreadClock:
        def now(self) -> float:
            return time.monotonic()

        def sleep(self, seconds: float) -> None:
            time.sleep(seconds)

    publisher = _make_publisher(tmp_path, clock=_ThreadClock())
    publisher._startup_timeout_s = 0.5
    calls: list[dict[str, object]] = []
    spawned = Event()
    start_result: dict[str, LivePublisherStatus | LivePublisherStartRefusal] = {}

    def on_spawn(proc: FakeProc, options: HlsOptions) -> None:
        _ = proc
        _ = options
        spawned.set()

    def run_ensure_active() -> None:
        with patch(
            "homesec.sources.rtsp.live_publisher.HlsWorker",
            side_effect=_fake_worker_factory(
                calls,
                make_output=False,
                on_spawn=on_spawn,
            ),
        ):
            start_result["result"] = publisher.ensure_active()

    ensure_thread = Thread(target=run_ensure_active)
    ensure_thread.start()
    assert spawned.wait(timeout=0.2)

    # When: Preview is explicitly stopped while startup is still waiting for HLS readiness
    publisher.request_stop()
    ensure_thread.join(timeout=0.3)

    # Then: Startup resolves as an idle cancellation instead of forcing ERROR state
    assert not ensure_thread.is_alive()
    result = start_result["result"]
    assert result == LivePublisherStatus(state=LivePublisherState.IDLE, viewer_count=0)
    proc = calls[0]["proc"]
    assert isinstance(proc, FakeProc)
    assert proc.terminate_calls == 1
    assert publisher.status() == LivePublisherStatus(state=LivePublisherState.IDLE, viewer_count=0)


def test_recording_priority_preempts_slow_startup(tmp_path: Path, caplog) -> None:
    """Recording activation should preempt a slow preview startup without blocking."""

    # Given: A publisher whose HLS worker process stays alive but never produces HLS output
    class _ThreadClock:
        def now(self) -> float:
            return time.monotonic()

        def sleep(self, seconds: float) -> None:
            time.sleep(seconds)

    publisher = _make_publisher(tmp_path, clock=_ThreadClock())
    publisher._startup_timeout_s = 0.5
    calls: list[dict[str, object]] = []
    spawned = Event()
    start_result: dict[str, LivePublisherStatus | LivePublisherStartRefusal] = {}

    def on_spawn(proc: FakeProc, options: HlsOptions) -> None:
        _ = proc
        _ = options
        spawned.set()

    def run_ensure_active() -> None:
        with patch(
            "homesec.sources.rtsp.live_publisher.HlsWorker",
            side_effect=_fake_worker_factory(
                calls,
                make_output=False,
                on_spawn=on_spawn,
            ),
        ):
            start_result["result"] = publisher.ensure_active()

    with caplog.at_level(logging.INFO, logger="homesec.sources.rtsp.live_publisher"):
        ensure_thread = Thread(target=run_ensure_active)
        ensure_thread.start()
        assert spawned.wait(timeout=0.2)

        sync_completed = Event()

        # When: Recording becomes active while startup is still waiting for HLS readiness
        def run_sync_recording_active() -> None:
            publisher.sync_recording_active(True)
            sync_completed.set()

        sync_thread = Thread(target=run_sync_recording_active)
        sync_thread.start()

        # Then: Recording-priority preemption does not block on the startup wait loop
        sync_thread.join(timeout=0.3)
        ensure_thread.join(timeout=0.3)

    assert sync_completed.is_set()
    assert not sync_thread.is_alive()
    assert not ensure_thread.is_alive()
    result = start_result["result"]
    assert isinstance(result, LivePublisherStartRefusal)
    assert result.reason == LivePublisherRefusalReason.RECORDING_PRIORITY
    proc = calls[0]["proc"]
    assert isinstance(proc, FakeProc)
    assert proc.terminate_calls == 1
    assert publisher.status() == LivePublisherStatus(state=LivePublisherState.IDLE, viewer_count=0)
    assert any(
        (
            "Stopping preview because recording became active" in record.message
            or "Cancelling preview startup because recording became active" in record.message
        )
        for record in caplog.records
    )


def test_request_stop_clears_racing_start_failure_error(tmp_path: Path) -> None:
    """Explicit stop should win over a concurrent startup-failure error transition."""

    # Given: A publisher timing out during startup while error reporting is delayed
    class _ThreadClock:
        def now(self) -> float:
            return time.monotonic()

        def sleep(self, seconds: float) -> None:
            time.sleep(seconds)

    publisher = _make_publisher(tmp_path, clock=_ThreadClock())
    publisher._startup_timeout_s = 0.2
    calls: list[dict[str, object]] = []
    spawned = Event()
    error_transition_started = Event()
    allow_error_transition = Event()

    original_set_error_locked = publisher._set_error_locked

    def on_spawn(proc: FakeProc, options: HlsOptions) -> None:
        _ = proc
        _ = options
        spawned.set()

    def delayed_set_error_locked(
        *,
        reason: LivePublisherRefusalReason,
        message: str,
        last_error: str,
    ) -> LivePublisherStartRefusal:
        error_transition_started.set()
        allow_error_transition.wait(timeout=1.0)
        return original_set_error_locked(
            reason=reason,
            message=message,
            last_error=last_error,
        )

    def run_ensure_active() -> None:
        with (
            patch(
                "homesec.sources.rtsp.live_publisher.HlsWorker",
                side_effect=_fake_worker_factory(
                    calls,
                    make_output=False,
                    on_spawn=on_spawn,
                ),
            ),
            patch.object(
                publisher,
                "_set_error_locked",
                side_effect=delayed_set_error_locked,
            ),
        ):
            _ = publisher.ensure_active()

    ensure_thread = Thread(target=run_ensure_active)
    ensure_thread.start()
    assert spawned.wait(timeout=0.2)
    assert error_transition_started.wait(timeout=1.0)

    stop_completed = Event()

    # When: Explicit stop races the startup-failure error transition
    def run_request_stop() -> None:
        publisher.request_stop()
        stop_completed.set()

    stop_thread = Thread(target=run_request_stop)
    stop_thread.start()
    time.sleep(0.05)
    allow_error_transition.set()
    ensure_thread.join(timeout=1.0)
    stop_thread.join(timeout=1.0)

    # Then: The later stop request leaves the publisher idle instead of ERROR
    assert stop_completed.is_set()
    assert not ensure_thread.is_alive()
    assert not stop_thread.is_alive()
    assert publisher.status() == LivePublisherStatus(state=LivePublisherState.IDLE, viewer_count=0)


def test_request_stop_preempts_slow_probe_before_spawn(tmp_path: Path) -> None:
    """Explicit stop should cancel startup before HLS worker spawn when probing is slow."""

    # Given: A publisher whose codec probe is still in flight
    class _ThreadClock:
        def now(self) -> float:
            return time.monotonic()

        def sleep(self, seconds: float) -> None:
            time.sleep(seconds)

    discovery = SlowDiscovery(_probe_stream(video_codec="h264", audio_codec="aac"))
    publisher = _make_publisher(tmp_path, clock=_ThreadClock(), discovery=discovery)
    calls: list[dict[str, object]] = []
    start_result: dict[str, LivePublisherStatus | LivePublisherStartRefusal] = {}

    def run_ensure_active() -> None:
        with patch(
            "homesec.sources.rtsp.live_publisher.HlsWorker",
            side_effect=_fake_worker_factory(calls),
        ):
            start_result["result"] = publisher.ensure_active()

    ensure_thread = Thread(target=run_ensure_active)
    ensure_thread.start()
    assert discovery.started.wait(timeout=0.2)

    # When: Preview is explicitly stopped before the probe has released
    publisher.request_stop()
    discovery.release.set()
    ensure_thread.join(timeout=0.3)

    # Then: Startup finishes idle without spawning preview HLS worker
    assert not ensure_thread.is_alive()
    result = start_result["result"]
    assert result == LivePublisherStatus(state=LivePublisherState.IDLE, viewer_count=0)
    assert calls == []
    assert publisher.status() == LivePublisherStatus(state=LivePublisherState.IDLE, viewer_count=0)


def test_request_stop_cancels_waiting_activation_queue(tmp_path: Path) -> None:
    """Explicit stop should prevent queued activation callers from immediately restarting preview."""

    # Given: One preview activation probing slowly while a second caller waits behind it
    class _ThreadClock:
        def __init__(self) -> None:
            self.wait_started = Event()

        def now(self) -> float:
            return time.monotonic()

        def sleep(self, seconds: float) -> None:
            self.wait_started.set()
            time.sleep(seconds)

    clock = _ThreadClock()
    discovery = SlowDiscovery(_probe_stream(video_codec="h264", audio_codec="aac"))
    publisher = _make_publisher(tmp_path, clock=clock, discovery=discovery)
    calls: list[dict[str, object]] = []
    start_results: dict[str, LivePublisherStatus | LivePublisherStartRefusal] = {}

    def run_ensure_active(name: str) -> None:
        start_results[name] = publisher.ensure_active()

    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls),
    ):
        first_thread = Thread(target=run_ensure_active, args=("first",))
        second_thread = Thread(target=run_ensure_active, args=("second",))
        first_thread.start()
        assert discovery.started.wait(timeout=0.2)
        second_thread.start()
        assert clock.wait_started.wait(timeout=0.2)

        # When: Preview is explicitly stopped while a second caller is queued behind startup
        publisher.request_stop()
        discovery.release.set()
        first_thread.join(timeout=1.0)
        second_thread.join(timeout=1.0)

    # Then: Both in-flight activation calls resolve idle and no new HLS worker process is spawned
    assert not first_thread.is_alive()
    assert not second_thread.is_alive()
    assert start_results["first"] == LivePublisherStatus(
        state=LivePublisherState.IDLE,
        viewer_count=0,
    )
    assert start_results["second"] == LivePublisherStatus(
        state=LivePublisherState.IDLE,
        viewer_count=0,
    )
    assert calls == []
    assert publisher.status() == LivePublisherStatus(state=LivePublisherState.IDLE, viewer_count=0)


def test_request_stop_cancels_activation_that_queued_after_stop(tmp_path: Path) -> None:
    """Explicit stop should fence callers that queue behind a start already being cancelled."""

    # Given: One preview activation probing slowly while a later caller arrives after stop
    class _ThreadClock:
        def __init__(self) -> None:
            self.wait_started = Event()

        def now(self) -> float:
            return time.monotonic()

        def sleep(self, seconds: float) -> None:
            self.wait_started.set()
            time.sleep(seconds)

    clock = _ThreadClock()
    discovery = SlowDiscovery(_probe_stream(video_codec="h264", audio_codec="aac"))
    publisher = _make_publisher(tmp_path, clock=clock, discovery=discovery)
    calls: list[dict[str, object]] = []
    start_results: dict[str, LivePublisherStatus | LivePublisherStartRefusal] = {}

    def run_ensure_active(name: str) -> None:
        start_results[name] = publisher.ensure_active()

    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls),
    ):
        first_thread = Thread(target=run_ensure_active, args=("first",))
        second_thread = Thread(target=run_ensure_active, args=("second",))
        first_thread.start()
        assert discovery.started.wait(timeout=0.2)

        # When: Preview is explicitly stopped before a second caller queues behind startup
        publisher.request_stop()
        second_thread.start()
        assert clock.wait_started.wait(timeout=0.2)

        discovery.release.set()
        first_thread.join(timeout=1.0)
        second_thread.join(timeout=1.0)

    # Then: The late-queued activation also resolves idle and does not restart HLS worker
    assert not first_thread.is_alive()
    assert not second_thread.is_alive()
    assert start_results["first"] == LivePublisherStatus(
        state=LivePublisherState.IDLE,
        viewer_count=0,
    )
    assert start_results["second"] == LivePublisherStatus(
        state=LivePublisherState.IDLE,
        viewer_count=0,
    )
    assert calls == []
    assert publisher.status() == LivePublisherStatus(state=LivePublisherState.IDLE, viewer_count=0)


def test_request_stop_keeps_cancelled_queue_from_observing_later_restart(tmp_path: Path) -> None:
    """Explicit stop should keep stale queued callers from inheriting a later restart."""

    # Given: One queued activation is already waiting when an explicit stop cancels startup
    class _ThreadClock:
        def __init__(self) -> None:
            self.wait_started = Event()
            self.release_wait = Event()

        def now(self) -> float:
            return time.monotonic()

        def sleep(self, seconds: float) -> None:
            _ = seconds
            self.wait_started.set()
            self.release_wait.wait(timeout=1.0)

    clock = _ThreadClock()
    discovery = SlowDiscovery(_probe_stream(video_codec="h264", audio_codec="aac"))
    publisher = _make_publisher(tmp_path, clock=clock, discovery=discovery)
    calls: list[dict[str, object]] = []
    start_results: dict[str, LivePublisherStatus | LivePublisherStartRefusal] = {}

    def run_ensure_active(name: str) -> None:
        start_results[name] = publisher.ensure_active()

    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls),
    ):
        first_thread = Thread(target=run_ensure_active, args=("first",))
        second_thread = Thread(target=run_ensure_active, args=("second",))
        third_thread = Thread(target=run_ensure_active, args=("third",))
        first_thread.start()
        assert discovery.started.wait(timeout=0.2)
        second_thread.start()
        assert clock.wait_started.wait(timeout=0.2)

        # When: A later restart succeeds before the stale queued caller wakes up
        publisher.request_stop()
        discovery.release.set()
        first_thread.join(timeout=1.0)
        third_thread.start()
        third_thread.join(timeout=1.0)
        clock.release_wait.set()
        second_thread.join(timeout=1.0)

    # Then: The stale queued activation resolves to the stop result instead of piggybacking on restart
    assert not first_thread.is_alive()
    assert not second_thread.is_alive()
    assert not third_thread.is_alive()
    assert start_results["first"] == LivePublisherStatus(
        state=LivePublisherState.IDLE,
        viewer_count=0,
    )
    assert start_results["second"] == LivePublisherStatus(
        state=LivePublisherState.IDLE,
        viewer_count=0,
    )
    third_result = start_results["third"]
    assert isinstance(third_result, LivePublisherStatus)
    assert third_result.state == LivePublisherState.READY
    assert third_result.viewer_count == 0
    assert third_result.idle_shutdown_at is not None
    assert len(calls) == 1
    assert publisher.status() == third_result


def test_waiting_activation_inherits_failed_start_result(tmp_path: Path) -> None:
    """Queued activation callers should share the failed start they were waiting on."""

    # Given: One preview activation probing slowly while a second caller waits behind it
    class _ThreadClock:
        def __init__(self) -> None:
            self.wait_started = Event()

        def now(self) -> float:
            return time.monotonic()

        def sleep(self, seconds: float) -> None:
            self.wait_started.set()
            time.sleep(seconds)

    clock = _ThreadClock()
    discovery = SlowDiscovery(_probe_stream(video_codec="h264", audio_codec="aac"))
    publisher = _make_publisher(tmp_path, clock=clock, discovery=discovery)
    calls: list[dict[str, object]] = []
    start_results: dict[str, LivePublisherStatus | LivePublisherStartRefusal] = {}

    def run_ensure_active(name: str) -> None:
        start_results[name] = publisher.ensure_active()

    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(
            calls,
            make_output=False,
            returncode=1,
            error_code="session_limit",
        ),
    ):
        first_thread = Thread(target=run_ensure_active, args=("first",))
        second_thread = Thread(target=run_ensure_active, args=("second",))
        first_thread.start()
        assert discovery.started.wait(timeout=0.2)
        second_thread.start()
        assert clock.wait_started.wait(timeout=0.2)

        # When: The in-flight activation fails with a session-budget refusal
        discovery.release.set()
        first_thread.join(timeout=1.0)
        second_thread.join(timeout=1.0)

    # Then: The waiting caller receives the same refusal without starting HLS worker again
    assert not first_thread.is_alive()
    assert not second_thread.is_alive()
    first_result = start_results["first"]
    second_result = start_results["second"]
    assert isinstance(first_result, LivePublisherStartRefusal)
    assert first_result.reason == LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED
    assert second_result == first_result
    assert len(calls) == 1
    assert publisher.status().state == LivePublisherState.ERROR


def test_waiting_activation_keeps_failed_result_after_later_restart(tmp_path: Path) -> None:
    """Queued activation callers should not inherit a later restart after their start already failed."""

    # Given: One preview activation probing slowly while a second caller waits behind it
    class _ThreadClock:
        def __init__(self) -> None:
            self.wait_started = Event()
            self.release_wait = Event()

        def now(self) -> float:
            return time.monotonic()

        def sleep(self, seconds: float) -> None:
            _ = seconds
            self.wait_started.set()
            self.release_wait.wait(timeout=1.0)

    clock = _ThreadClock()
    discovery = SlowDiscovery(_probe_stream(video_codec="h264", audio_codec="aac"))
    publisher = _make_publisher(tmp_path, clock=clock, discovery=discovery)
    calls: list[dict[str, object]] = []
    start_results: dict[str, LivePublisherStatus | LivePublisherStartRefusal] = {}
    failed_start = _fake_start_factory(
        calls,
        make_output=False,
        returncode=1,
        error_code="session_limit",
    )
    successful_restart = _fake_start_factory(calls)

    def run_ensure_active(name: str) -> None:
        start_results[name] = publisher.ensure_active()

    def fake_start(options: HlsOptions) -> FakeProc:
        factory = failed_start if len(calls) == 0 else successful_restart
        return factory(options)

    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_worker_factory(fake_start),
    ):
        first_thread = Thread(target=run_ensure_active, args=("first",))
        second_thread = Thread(target=run_ensure_active, args=("second",))
        third_thread = Thread(target=run_ensure_active, args=("third",))
        first_thread.start()
        assert discovery.started.wait(timeout=0.2)
        second_thread.start()
        assert clock.wait_started.wait(timeout=0.2)

        # When: The original start fails and a later caller restarts preview before the waiter wakes
        discovery.release.set()
        first_thread.join(timeout=1.0)
        third_thread.start()
        third_thread.join(timeout=1.0)
        clock.release_wait.set()
        second_thread.join(timeout=1.0)

    # Then: The waiting caller still receives the failed start instead of inheriting the restart
    assert not first_thread.is_alive()
    assert not second_thread.is_alive()
    assert not third_thread.is_alive()
    first_result = start_results["first"]
    second_result = start_results["second"]
    third_result = start_results["third"]
    assert isinstance(first_result, LivePublisherStartRefusal)
    assert first_result.reason == LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED
    assert second_result == first_result
    assert isinstance(third_result, LivePublisherStatus)
    assert third_result.state == LivePublisherState.READY
    assert third_result.viewer_count == 0
    assert third_result.idle_shutdown_at is not None
    assert len(calls) == 2
    assert publisher.status() == third_result


def test_recording_priority_preempts_slow_probe_before_spawn(tmp_path: Path) -> None:
    """Recording activation should interrupt startup before HLS worker spawn when probing is slow."""

    # Given: A publisher whose codec probe is still in flight
    class _ThreadClock:
        def now(self) -> float:
            return time.monotonic()

        def sleep(self, seconds: float) -> None:
            time.sleep(seconds)

    discovery = SlowDiscovery(_probe_stream(video_codec="h264", audio_codec="aac"))
    publisher = _make_publisher(tmp_path, clock=_ThreadClock(), discovery=discovery)
    calls: list[dict[str, object]] = []
    start_result: dict[str, LivePublisherStatus | LivePublisherStartRefusal] = {}

    def run_ensure_active() -> None:
        with patch(
            "homesec.sources.rtsp.live_publisher.HlsWorker",
            side_effect=_fake_worker_factory(calls),
        ):
            start_result["result"] = publisher.ensure_active()

    ensure_thread = Thread(target=run_ensure_active)
    ensure_thread.start()
    assert discovery.started.wait(timeout=0.2)

    sync_completed = Event()

    # When: Recording becomes active before the probe has released
    def run_sync_recording_active() -> None:
        publisher.sync_recording_active(True)
        sync_completed.set()

    sync_thread = Thread(target=run_sync_recording_active)
    sync_thread.start()
    sync_thread.join(timeout=0.3)

    discovery.release.set()
    ensure_thread.join(timeout=0.3)

    # Then: Recording-priority preemption finishes without spawning preview HLS worker
    assert sync_completed.is_set()
    assert not sync_thread.is_alive()
    assert not ensure_thread.is_alive()
    result = start_result["result"]
    assert isinstance(result, LivePublisherStartRefusal)
    assert result.reason == LivePublisherRefusalReason.RECORDING_PRIORITY
    assert calls == []
    assert publisher.status() == LivePublisherStatus(state=LivePublisherState.IDLE, viewer_count=0)


def test_recording_priority_cancels_stale_probe_when_recording_ends_before_release(
    tmp_path: Path,
) -> None:
    """Recording preemption should fence a slow probe even if recording ends before it returns."""

    # Given: A publisher whose codec probe is still in flight
    class _ThreadClock:
        def now(self) -> float:
            return time.monotonic()

        def sleep(self, seconds: float) -> None:
            time.sleep(seconds)

    discovery = SlowDiscovery(_probe_stream(video_codec="h264", audio_codec="aac"))
    publisher = _make_publisher(tmp_path, clock=_ThreadClock(), discovery=discovery)
    calls: list[dict[str, object]] = []
    start_result: dict[str, LivePublisherStatus | LivePublisherStartRefusal] = {}

    def run_ensure_active() -> None:
        with patch(
            "homesec.sources.rtsp.live_publisher.HlsWorker",
            side_effect=_fake_worker_factory(calls),
        ):
            start_result["result"] = publisher.ensure_active()

    ensure_thread = Thread(target=run_ensure_active)
    ensure_thread.start()
    assert discovery.started.wait(timeout=0.2)

    # When: Recording briefly preempts preview before the slow probe returns
    publisher.sync_recording_active(True)
    publisher.sync_recording_active(False)
    discovery.release.set()
    ensure_thread.join(timeout=0.3)

    # Then: The stale activation stays cancelled and does not restart preview
    assert not ensure_thread.is_alive()
    result = start_result["result"]
    assert isinstance(result, LivePublisherStartRefusal)
    assert result.reason == LivePublisherRefusalReason.RECORDING_PRIORITY
    assert calls == []
    assert publisher.status() == LivePublisherStatus(state=LivePublisherState.IDLE, viewer_count=0)


def test_recording_priority_cancels_waiting_activation_after_recording_window(
    tmp_path: Path,
) -> None:
    """Recording preemption should fence queued activations after recording has ended."""

    # Given: One preview activation probing slowly while a second caller waits behind it
    class _ThreadClock:
        def __init__(self) -> None:
            self.wait_started = Event()
            self.release_wait = Event()

        def now(self) -> float:
            return time.monotonic()

        def sleep(self, seconds: float) -> None:
            _ = seconds
            self.wait_started.set()
            self.release_wait.wait(timeout=1.0)

    clock = _ThreadClock()
    discovery = SlowDiscovery(_probe_stream(video_codec="h264", audio_codec="aac"))
    publisher = _make_publisher(tmp_path, clock=clock, discovery=discovery)
    calls: list[dict[str, object]] = []
    start_results: dict[str, LivePublisherStatus | LivePublisherStartRefusal] = {}

    def run_ensure_active(name: str) -> None:
        start_results[name] = publisher.ensure_active()

    with patch(
        "homesec.sources.rtsp.live_publisher.HlsWorker",
        side_effect=_fake_worker_factory(calls),
    ):
        first_thread = Thread(target=run_ensure_active, args=("first",))
        second_thread = Thread(target=run_ensure_active, args=("second",))
        first_thread.start()
        assert discovery.started.wait(timeout=0.2)
        second_thread.start()
        assert clock.wait_started.wait(timeout=0.2)

        # When: Recording briefly preempts preview before the waiting caller can wake
        publisher.sync_recording_active(True)
        publisher.sync_recording_active(False)
        discovery.release.set()
        first_thread.join(timeout=1.0)
        clock.release_wait.set()
        second_thread.join(timeout=1.0)

    # Then: Both stale activation attempts resolve as recording-priority refusals
    assert not first_thread.is_alive()
    assert not second_thread.is_alive()
    first_result = start_results["first"]
    second_result = start_results["second"]
    assert isinstance(first_result, LivePublisherStartRefusal)
    assert first_result.reason == LivePublisherRefusalReason.RECORDING_PRIORITY
    assert isinstance(second_result, LivePublisherStartRefusal)
    assert second_result.reason == LivePublisherRefusalReason.RECORDING_PRIORITY
    assert calls == []
    assert publisher.status() == LivePublisherStatus(state=LivePublisherState.IDLE, viewer_count=0)


@pytest.mark.parametrize("action", ["stop", "shutdown", "recording_priority"])
def test_native_hls_metadata_cancellation_closes_actual_camera_work(
    tmp_path: Path, action: str
) -> None:
    # Given: native HLS planning owns a stalled metadata input
    marker = tmp_path / "metadata.pid"
    helper = inspection_helper(
        tmp_path,
        behavior=f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid()))\nwhile True: time.sleep(.01)",
    )
    publisher = HLSLivePublisher(
        camera_name="camera",
        rtsp_url="rtsp://camera/live",
        storage_dir=tmp_path,
        segment_duration_ms=1000,
        live_window_segments=4,
        idle_timeout_s=5,
        recording_policy="stop_on_recording",
        audio_enabled=True,
        audio_codec="auto",
        video_codec="auto",
        rtsp_connect_timeout_s=1,
        rtsp_io_timeout_s=1,
        inspection_helper_path=str(helper),
        background_maintenance=False,
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(publisher.ensure_active)
        deadline = time.monotonic() + 2
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker.exists()
        # When: preview is cancelled or recording priority takes over
        if action == "stop":
            publisher.request_stop()
        elif action == "shutdown":
            publisher.shutdown()
        else:
            publisher.sync_recording_active(True)
        result = future.result(timeout=2)
    # Then: optional native work is dead before completion and no preview executor starts
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)
    assert len(inspection_requests(tmp_path)) == 1
    if action == "recording_priority":
        assert isinstance(result, LivePublisherStartRefusal)
        assert result.reason is LivePublisherRefusalReason.RECORDING_PRIORITY
    else:
        assert isinstance(result, LivePublisherStatus)
        assert result.state is LivePublisherState.IDLE
