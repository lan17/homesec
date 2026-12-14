"""Shared source consumers tested at a real executable control boundary."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import Literal

import pytest

from homesec.models.clip import Clip
from homesec.models.config import WebRTCPreviewConfig
from homesec.models.preview import PreviewAnswer, PreviewOffer
from homesec.recordings import RecordingRoots
from homesec.sources.rtsp.admission import CameraSessionAdmission
from homesec.sources.rtsp.core import RTSPSource, RTSPSourceConfig
from homesec.sources.rtsp.discovery import ProbeStreamInfo
from homesec.sources.rtsp.hardware import HardwareAccelConfig
from homesec.sources.rtsp.helper_client import HelperClient, HelperError
from homesec.sources.rtsp.live_publisher import (
    LivePublisherRefusalReason,
    LivePublisherStartRefusal,
    LivePublisherState,
)
from homesec.sources.rtsp.motion_input import MotionInput, MotionObservation
from homesec.sources.rtsp.preflight import CameraPreflightDiagnostics, CameraPreflightOutcome
from homesec.sources.rtsp.recording_profile import (
    MotionProfile,
    RecordingProfile,
    build_recording_profile_candidates,
)
from homesec.sources.rtsp.rust_motion import _MotionHelper, _MotionSettings, build_motion_input
from homesec.sources.rtsp.shared_media import (
    NativeRecorder,
    SharedMediaSession,
    _SharedReply,
    _SharedRequest,
)
from homesec.sources.rtsp.webrtc_publisher import RustWebRTCLivePublisher, _PreviewHelper

_HELPER = r"""import json, os, sys, time
from pathlib import Path

mode = MODE
trace = Path(__file__).with_suffix('.calls')
if trace.exists() and mode in (
    'reject_start', 'finish_failure', 'exit_on_status', 'lost_stop_reply',
    'missing_stop_ownership', 'lost_start_and_stop_replies', 'unretirable',
    'publish_then_exit', 'publish_during_teardown', 'shared_input_limit', 'shared_partial',
):
    mode = 'normal'
recordings = {}
completions = {}
completed_recordings = set()
pending_recordings = set()
peers = {}
preview = False
native_preview = False
pending = None
motion_id = None
motion_reads = 0

def emit(value):
    if value.get('recording_finalized') and mode != 'missing_completion':
        value['recording_completion'] = completions.get(value['recording_id'])
    print(json.dumps(value), flush=True)

emit({'event': 'ready', 'video_port': 20001, 'audio_port': 20003, 'media_port': 8189,
      'recording_clock_selection': mode != 'legacy_clock',
      **({} if mode == 'legacy_motion' else {'motion_hardware_decode': True}),
      **({} if mode == 'legacy_pre_roll' else {'recording_pre_roll': True}),
      **({} if mode == 'legacy_shared_recording' else {'wallclock_aac_pre_roll': True}),
      'recording_completion_version': None if mode == 'legacy_completion' else 1,
      'capture_protocol_version': None if mode == 'old_capture_protocol' else 1,
      'native_preview': '--shared' in sys.argv and mode != 'legacy_preview',
      'isolated_preview': mode != 'legacy_isolation'})
for line in sys.stdin:
    request = json.loads(line)
    with trace.open('a') as stream:
        stream.write(json.dumps({'pid': os.getpid(), 'request': request}) + '\n')
    command = request['command']
    reply = {'request_id': request['request_id'], 'ok': True}
    if 'recording_id' in request:
        reply['recording_id'] = request['recording_id']
    peers = {k: v for k, v in peers.items() if v > time.monotonic()}
    if command == 'start_motion':
        if motion_id is not None:
            reply.update(ok=False, error_code='motion_already_active')
        else:
            motion_id = request.get('motion_id')
            motion_reads = 0
            if mode == 'refuse_backend' and 'backend' in request:
                reply.update(ok=False, error_code='motion_hardware_decoder_unavailable')
            elif mode == 'software_recovery':
                emit({'event': 'frame', 'motion_id': motion_id, 'motion_backend': 'software'})
            elif mode == 'accelerated':
                emit({'event': 'frame', 'motion_id': 'old', 'motion_backend': 'software'})
                emit({'event': 'frame', 'motion_id': motion_id, 'motion_backend': 'vaapi'})
            else:
                emit({'event': 'frame'})
    elif command in ('read_motion', 'discard_frame') and mode == 'delayed_first_frame' and motion_reads == 0:
        motion_reads += 1
        time.sleep(request['wait_timeout_s'])
        reply['frame_available'] = False
    elif command == 'read_motion' and mode == 'between_keyframes' and motion_reads == 1:
        motion_reads += 1
        reply.update(frame_available=False, motion_backend='software')
    elif command == 'read_motion':
        if motion_id is None or request.get('motion_id') != motion_id:
            reply.update(ok=False, error_code='motion_generation_mismatch')
        elif mode == 'pending_motion':
            pending = request['request_id']
            continue
        else:
            if mode == 'slow_first_observation' and motion_reads == 0:
                time.sleep(1.65)
            motion_reads += 1
            fresh = mode == 'motion_generations' and motion_reads == 1
            reply['observation'] = {
                'motion': False if fresh else 25.0 >= request['threshold'],
                'changed_pixels': 0 if fresh else 19200,
                'changed_pct': 0.0 if fresh else 25.0,
            }
    elif command == 'discard_frame':
        if motion_id is None or request.get('motion_id') != motion_id:
            reply.update(ok=False, error_code='motion_generation_mismatch')
        elif mode == 'pending_motion':
            pending = request['request_id']
            continue
        elif mode == 'complete_during_reconnect':
            for recording_id, path in list(recordings.items()):
                path.with_name(path.name + '.partial').replace(path)
                completed_recordings.add(recording_id)
                del recordings[recording_id]
            reply['frame_available'] = False
        else:
            reply['frame_available'] = True
    elif command == 'stop_motion':
        if mode == 'lost_motion_stop_reply':
            continue
        if mode == 'motion_stop_failure':
            reply.update(ok=False, error_code='motion_stop_failed')
        elif motion_id is not None and request.get('motion_id') != motion_id:
            reply.update(ok=False, error_code='motion_generation_mismatch')
        else:
            motion_id = None
            if pending is not None:
                emit({'request_id': pending, 'ok': False, 'error_code': 'cancelled'})
                pending = None
    elif command == 'start_recording':
        if mode == 'writer_spawn_failure':
            reply.update(ok=False, error_code='recording_worker_failed')
        elif mode == 'shared_partial' and not trace.with_suffix('.warmed').exists():
            Path(request['output_path'] + '.partial').write_bytes(b'unpublished')
            reply.update(ok=False, error_code='rtsp_keyframe_timeout')
        elif mode == 'shared_input_limit':
            reply.update(ok=False, error_code='camera_session_budget_exceeded')
        elif mode == 'reject_start' or trace.with_suffix('.reject-recording').exists():
            reply.update(ok=False, error_code='rtsp_keyframe_timeout')
        elif mode == 'unsafe_recording_error':
            reply.update(ok=False, error_code='rtsp://private-user:private-password@camera/main')
        else:
            path = Path(request['output_path'])
            if path.exists() or path.is_symlink():
                emit({'request_id': request['request_id'], 'ok': False, 'error_code': 'recording_path_exists'})
                continue
            data = (
                Path(FINALIZED_FIXTURE).read_bytes()
                if mode == 'exit_after_finalized_status'
                else b'container pending finish'
            )
            path.with_name(path.name + '.partial').write_bytes(data)
            recordings[request['recording_id']] = path
            completions[request['recording_id']] = {
                'version': 1, 'source_backend': 'rtsp',
                'identity': {
                    'completion_id': request['recording_id'],
                    'camera_name': request['completion_camera'],
                    'clip_id': 'other' if mode == 'wrong_completion' else path.stem,
                },
                'start_us': 1700000000123456, 'end_us': 1700000001211111, 'duration_us': 1087655,
            }
            reply['recording_active'] = True
            if mode == 'pending_recording_start' or (
                mode == 'pending_recording_rotation' and len(recordings) > 1
            ):
                pending_recordings.add(request['recording_id'])
                continue
            if mode == 'publish_then_exit':
                path.with_name(path.name + '.partial').replace(path)
                sys.exit(0)
            if mode in ('lost_start_reply', 'lost_start_and_stop_replies', 'unretirable', 'publish_during_teardown'):
                continue
    elif command == 'stop_recording':
        if mode in ('lost_start_and_stop_replies', 'lost_stop_reply', 'unretirable'):
            continue
        if mode in ('writer_spawn_failure', 'failed_retiring_reader', 'lost_failed_receipt'):
            recordings.pop(request['recording_id'], None)
            if mode == 'lost_failed_receipt':
                continue
            emit(dict(reply, ok=False, error_code='recording_finalize_failed',
                      recording_active=True, recording_finished=True, recording_finalized=False))
            continue
        if mode == 'missing_stop_ownership':
            emit({'request_id': request['request_id'], 'ok': False, 'error_code': 'recording_failed'})
            continue
        path = recordings.pop(request['recording_id'], None)
        if request['recording_id'] in pending_recordings:
            pending_recordings.remove(request['recording_id'])
            reply['recording_finalized'] = False
        elif path is not None and mode != 'finish_failure':
            path.with_name(path.name + '.partial').replace(path)
            completed_recordings.add(request['recording_id'])
            reply['recording_finalized'] = True
            if mode == 'lost_finalized_receipt':
                continue
            if mode == 'other_finalized_receipt':
                reply['recording_id'] = 'other-writer'
            if mode == 'publish_during_teardown':
                sys.exit(0)
        elif path is not None:
            reply.update(ok=False, error_code='recording_finalize_failed')
        elif request['recording_id'] in completed_recordings:
            reply['recording_finalized'] = True
        reply['recording_active'] = mode in ('retiring_reader', 'other_finalized_receipt')
    elif command == 'recording_status':
        if mode in ('writer_spawn_failure', 'failed_retiring_reader', 'lost_failed_receipt') and request['recording_id'] not in recordings:
            emit(dict(reply, recording_active=not trace.with_suffix('.detached').exists(),
                      recording_finished=True, recording_finalized=False))
            continue
        if mode == 'exit_on_status':
            sys.exit(2)
        if mode == 'exit_after_finalized_status':
            path = recordings.pop(request['recording_id'])
            path.with_name(path.name + '.partial').replace(path)
            emit(dict(reply, recording_active=False, recording_finalized=True))
            break
        reply['recording_active'] = request['recording_id'] in recordings
        reply['recording_finalized'] = request['recording_id'] in completed_recordings
        if mode in ('retiring_reader', 'lost_finalized_receipt') and reply['recording_finalized']:
            reply['recording_active'] = not trace.with_suffix('.detached').exists()
    elif command == 'start':
        if preview:
            reply.update(ok=False, error_code='preview_already_active')
        else:
            preview = True
            preview_options = request.get('preview_settings', {})
            if mode == 'legacy_isolation' and 'isolated_input' in preview_options:
                sys.exit(0)
            native_preview = not preview_options.get('isolated_input', False)
            if native_preview and mode in ('legacy_isolation', 'reject_native_preview', 'native_preview_detach_refused', 'native_preview_detach_lost'):
                reply.update(ok=False, error_code='unsupported_codec')
            if native_preview and mode == 'lost_native_preview_start':
                continue
            if mode == 'reject_both_preview_starts':
                reasons = json.loads(trace.with_suffix('.refusals').read_text())
                reply.update(ok=False, error_code=reasons['shared' if native_preview else 'isolated'])
    elif command == 'offer':
        peers[request['session_id']] = time.monotonic() + request['lease_seconds']
        reply['sdp'] = 'v=0\r\ns=answer\r\n'
    elif command == 'renew':
        peers[request['session_id']] = time.monotonic() + request['lease_seconds']
    elif command == 'close':
        peers.pop(request['session_id'], None)
    elif command == 'stop_preview':
        if mode in ('lost_preview_stop_reply', 'native_preview_detach_lost'):
            continue
        if mode in ('preview_stop_failure', 'native_preview_detach_refused') or trace.with_suffix('.hold-preview').exists():
            reply.update(ok=False, error_code='preview_stop_failed')
        else:
            preview = False
            peers.clear()
    elif command == 'stop' and mode == 'unretirable':
        continue
    reply.update(viewer_count=len(peers), active_session_count=len(peers), media_active=preview)
    if command == 'status' and native_preview and mode == 'native_preview_media_failure':
        reply.update(media_active=False, state='error', error_code='preview_timestamp_invalid')
    emit(reply)
    if command == 'stop':
        break
"""


def helper_script(
    tmp_path: Path, mode: str = "normal", *, finalized_fixture: Path | None = None
) -> Path:
    path = tmp_path / "shared-helper"
    path.write_text(
        f"#!{sys.executable}\n"
        f"FINALIZED_FIXTURE = {str(finalized_fixture)!r}\n" + _HELPER.replace("MODE", repr(mode))
    )
    path.chmod(0o700)
    return path


def requests(helper: Path) -> list[dict[str, object]]:
    trace = helper.with_suffix(".calls")
    return [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []


def commands(helper: Path) -> list[str]:
    return [record["request"]["command"] for record in requests(helper)]


class LegacyMotion:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def start(self, rtsp_url: str) -> None:
        self.calls.append(("start", rtsp_url))

    def stop(self) -> None:
        self.calls.append(("stop", None))

    def set_motion_profile(self, profile: MotionProfile) -> None:
        self.calls.append(("profile", profile))

    def read_motion(self, timeout_s: float, threshold: float) -> MotionObservation | None:
        self.calls.append(("read", threshold))
        return None

    def discard_frame(self, timeout_s: float) -> bool:
        return False

    def is_running(self) -> bool:
        return False

    def exit_code(self) -> int | None:
        return None


def profile(audio_codec: str | None = "aac", audio_mode: str = "copy") -> RecordingProfile:
    return next(
        selected
        for selected in build_recording_profile_candidates(
            input_url="rtsp://camera/main",
            audio_codec=audio_codec,
        )
        if selected.audio_mode == audio_mode
    )


def recorder(
    session: SharedMediaSession, helper: Path, admission: CameraSessionAdmission | None = None
) -> NativeRecorder:
    result = NativeRecorder(
        camera_name="front",
        session=session,
        admission=admission,
        helper_path=str(helper),
        connect_timeout_s=0.02,
        io_timeout_s=2.0,
    )
    result.configure_profile(profile(), video_codec="h264", audio_codec="aac")
    return result


def motion(
    session: SharedMediaSession,
    helper: Path,
    fallback: LegacyMotion,
    stop_event: Event | None = None,
) -> MotionInput:
    return build_motion_input(
        fallback=fallback,
        pixel_threshold=47,
        min_changed_pct=30.0,
        blur_kernel=7,
        recording_sensitivity_factor=2.0,
        frame_queue_size=3,
        rtsp_connect_timeout_s=2.0,
        rtsp_io_timeout_s=3.0,
        hwaccel_active=False,
        helper_path=str(helper),
        on_frame=lambda: None,
        helper_factory=session.motion_client,
        stop_event=stop_event,
    )


def start_motion(client: _MotionHelper, *, url: str = "rtsp://camera/main") -> None:
    assert client.request(
        "start",
        rtsp_url=url,
        motion_config=_MotionSettings(
            pixel_threshold=47,
            min_changed_pct=30.0,
            blur_kernel=7,
            recording_sensitivity_factor=2.0,
        ),
        frame_queue_size=3,
        connect_timeout_s=2.0,
        io_timeout_s=3.0,
    ).ok


def preview(
    session: SharedMediaSession,
    config: WebRTCPreviewConfig,
    admission: CameraSessionAdmission | None = None,
) -> RustWebRTCLivePublisher:
    return RustWebRTCLivePublisher(
        camera_name="front",
        rtsp_url="rtsp://camera/main",
        config=config,
        idle_timeout_s=5.0,
        recording_policy="allow_during_recording",
        rtsp_connect_timeout_s=2.0,
        rtsp_io_timeout_s=3.0,
        helper_factory=session.preview_client,
        admission=admission,
    )


@pytest.mark.parametrize("video_codec", ["copy", "h264"])
@pytest.mark.parametrize("audio_enabled", [False, True])
@pytest.mark.parametrize("audio_available", [False, True])
def test_shared_preview_preserves_video_mode_and_discovered_audio(
    tmp_path: Path,
    video_codec: Literal["copy", "h264"],
    audio_enabled: bool,
    audio_available: bool,
) -> None:
    # Given: A capable shared helper and audio discovered by the existing source preflight.
    helper = helper_script(tmp_path)
    config = WebRTCPreviewConfig(
        helper_path=str(helper),
        advertised_ip="127.0.0.1",
        video_codec=video_codec,
        audio_enabled=audio_enabled,
    )
    session = SharedMediaSession(
        helper_path=str(helper), preview_config=config, connect_timeout_s=2.0, io_timeout_s=3.0
    )
    publisher = preview(session, config)
    publisher.set_audio_available(audio_available)
    try:
        # When: Two viewers negotiate against this publisher.
        first = publisher.negotiate(PreviewOffer(sdp="v=0"), time.time() + 10)
        second = publisher.negotiate(PreviewOffer(sdp="v=0"), time.time() + 10)

        # Then: One native input carries typed intent and optional audio without an extra probe.
        assert isinstance(first, PreviewAnswer) and isinstance(second, PreviewAnswer)
        starts = [
            record["request"]
            for record in requests(helper)
            if record["request"]["command"] == "start"
        ]
        assert len(starts) == 1
        assert starts[0]["rtsp_url"] == "rtsp://camera/main"
        assert starts[0]["preview_settings"] == {
            "video_codec": video_codec,
            "audio_enabled": audio_enabled and audio_available,
        }
        assert starts[0]["connect_timeout_s"] == 2.0
        assert starts[0]["io_timeout_s"] == 3.0
        assert "ffmpeg_args" not in starts[0]
    finally:
        publisher.shutdown()
        session.shutdown()


def test_older_shared_helper_refuses_unsupported_native_conversion(
    tmp_path: Path,
) -> None:
    # Given: An installed shared helper predates the native transcoding capability.
    helper = helper_script(tmp_path, "legacy_preview")
    config = WebRTCPreviewConfig(helper_path=str(helper), advertised_ip="127.0.0.1")
    session = SharedMediaSession(helper_path=str(helper), preview_config=config)
    publisher = preview(session, config)
    publisher.set_audio_available(True)
    try:
        # When: Default H.264 and audio preview activates.
        result = publisher.ensure_active()

        # Then: Unsupported conversion is refused without asking the helper to open media.
        assert isinstance(result, LivePublisherStartRefusal)
        assert "start" not in commands(helper)
    finally:
        publisher.shutdown()
        session.shutdown()


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"ffmpeg_args": []},
        {"ffmpeg_args": ["-i", "input"], "rtsp_url": "rtsp://camera/main"},
        {
            "rtsp_url": "rtsp://camera/main",
            "preview_settings": {"video_codec": "hevc", "audio_enabled": True},
        },
        {
            "ffmpeg_args": ["-i", "input"],
            "preview_settings": {"video_codec": "h264", "audio_enabled": True},
        },
    ],
)
def test_shared_preview_rejects_invalid_input_before_dispatch(
    tmp_path: Path, fields: dict[str, object]
) -> None:
    # Given: A shared consumer using the typed request transport.
    helper = helper_script(tmp_path)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    client = session.preview_client([str(helper)])
    try:
        # When: A malformed native or compatible input is submitted before a valid command.
        with pytest.raises(HelperError, match="Invalid media helper command"):
            client.request("start", **fields)
        response = client.request("status")

        # Then: Validation keeps the connection usable and never allocates a media input.
        assert response.ok
        assert commands(helper) == ["status"]
    finally:
        session.shutdown()


@pytest.mark.parametrize(
    ("shared_reason", "isolated_reason", "expected_shared", "expected_isolated"),
    [
        (
            "unsupported_preview_codec",
            "rtsp_keyframe_timeout",
            "unsupported_preview_codec",
            "rtsp_keyframe_timeout",
        ),
        (
            "rtsp://user:secret@camera/main",
            "private_camera_name",
            "preview_media_unavailable",
            "preview_media_unavailable",
        ),
    ],
    ids=["native-reasons", "untrusted-helper-text"],
)
def test_preview_logs_refusals_for_each_input_without_exposing_helper_text(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    shared_reason: str,
    isolated_reason: str,
    expected_shared: str,
    expected_isolated: str,
) -> None:
    # Given: A camera helper that refuses both the shared start and its isolated retry.
    helper = helper_script(tmp_path, "reject_both_preview_starts")
    helper.with_suffix(".refusals").write_text(
        json.dumps({"shared": shared_reason, "isolated": isolated_reason})
    )
    config = WebRTCPreviewConfig(helper_path=str(helper), advertised_ip="127.0.0.1")
    session = SharedMediaSession(helper_path=str(helper), preview_config=config)
    publisher = preview(session, config)
    try:
        # When: Preview activation exhausts both inputs.
        with caplog.at_level(logging.INFO):
            result = publisher.ensure_active()

        # Then: Telemetry identifies each refusal, and the viewer gets a generic failure.
        assert isinstance(result, LivePublisherStartRefusal)
        assert result.reason is LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE
        assert publisher.status().last_error == "WebRTC preview helper is unavailable"
        events = {
            getattr(record, "event_type", None): getattr(record, "reason", None)
            for record in caplog.records
        }
        assert events["preview_backend_fallback"] == expected_shared
        assert events["preview_start_failed"] == expected_isolated
        for record in caplog.records:
            assert "rtsp://user:secret" not in str(vars(record))
            assert "private_camera_name" not in str(vars(record))
    finally:
        publisher.shutdown()
        session.shutdown()


@pytest.mark.parametrize(
    "mode", ["reject_native_preview", "native_preview_media_failure", "lost_native_preview_start"]
)
def test_native_preview_failure_detaches_before_separate_input_and_preserves_recording(
    tmp_path: Path, mode: str
) -> None:
    # Given: A healthy native recorder and preview whose native media fails or loses startup.
    helper = helper_script(tmp_path, mode)
    config = WebRTCPreviewConfig(helper_path=str(helper), advertised_ip="127.0.0.1")
    session = SharedMediaSession(helper_path=str(helper), preview_config=config)
    publisher = preview(session, config)
    publisher.set_audio_available(True)
    recording = recorder(session, helper)
    output = tmp_path / "clip.mp4"
    try:
        handle = recording.start(output, tmp_path / "clip.log")
        assert handle is not None

        # When: Native startup or maintenance encounters failure, then preview restarts.
        result = publisher.ensure_active()
        assert not isinstance(result, LivePublisherStartRefusal)
        deadline = time.monotonic() + 4
        while not any(
            record["request"].get("preview_settings", {}).get("isolated_input")
            for record in requests(helper)
        ):
            assert time.monotonic() < deadline, "Preview did not reach its separate native input"
            time.sleep(0.02)
        publisher.request_stop()
        restarted = publisher.negotiate(PreviewOffer(sdp="v=0"), time.time() + 10)

        # Then: Confirmed consumer detach precedes fallback and the same recorder keeps its input.
        assert isinstance(restarted, PreviewAnswer)
        records = requests(helper)
        starts = [
            record["request"] for record in records if record["request"]["command"] == "start"
        ]
        assert len(starts) == 3
        assert "isolated_input" not in starts[0]["preview_settings"]
        assert all(start["preview_settings"]["isolated_input"] for start in starts[1:])
        operations = [record["request"]["command"] for record in records]
        first_start = operations.index("start")
        fallback_start = operations.index("start", first_start + 1)
        assert "stop_preview" in operations[first_start + 1 : fallback_start]
        assert "stop" not in operations
        assert len({record["pid"] for record in records}) == 1
        assert recording.is_alive(handle)
        assert recording.stop(handle, output)
        assert output.exists()
    finally:
        publisher.shutdown()
        session.shutdown()


def test_failed_preview_detach_preserves_the_reported_media_failure(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Given: The shared helper loses media after startup and cannot confirm detach.
    helper = helper_script(tmp_path, "native_preview_media_failure")
    hold = helper.with_suffix(".hold-preview")
    hold.touch()
    config = WebRTCPreviewConfig(helper_path=str(helper), advertised_ip="127.0.0.1")
    session = SharedMediaSession(helper_path=str(helper), preview_config=config)
    publisher = preview(session, config)
    try:
        # When: Maintenance observes the failed media and attempts recovery.
        assert not isinstance(publisher.ensure_active(), LivePublisherStartRefusal)
        deadline = time.monotonic() + 4
        while publisher.status().state != LivePublisherState.ERROR:
            assert time.monotonic() < deadline, "Preview did not report the media failure"
            time.sleep(0.02)

        # Then: The original native reason survives the refused detach, with no second input.
        assert "stop_preview" in commands(helper)
        assert commands(helper).count("start") == 1
        assert [
            record.reason
            for record in caplog.records
            if getattr(record, "event_type", None) == "preview_media_failed"
        ] == ["preview_timestamp_invalid"]
    finally:
        hold.unlink()
        publisher.shutdown()
        session.shutdown()


def test_preview_recovery_keeps_recording_when_old_helper_cannot_isolate(tmp_path: Path) -> None:
    # Given: The previous shared helper accepts recording and native preview without isolation.
    helper = helper_script(tmp_path, "legacy_isolation")
    config = WebRTCPreviewConfig(helper_path=str(helper), advertised_ip="127.0.0.1")
    session = SharedMediaSession(helper_path=str(helper), preview_config=config)
    publisher = preview(session, config)
    recording = recorder(session, helper)
    output = tmp_path / "clip.mp4"
    try:
        handle = recording.start(output, tmp_path / "clip.log")
        assert handle is not None

        # When: The shared camera cannot start preview.
        result = publisher.ensure_active()

        # Then: The older helper remains alive and finalizes the clip.
        assert isinstance(result, LivePublisherStartRefusal)
        assert commands(helper).count("start") == 1
        assert recording.is_alive(handle)
        assert recording.stop(handle, output)
        assert output.exists()
    finally:
        publisher.shutdown()
        session.shutdown()


@pytest.mark.parametrize("mode", ["native_preview_detach_refused", "native_preview_detach_lost"])
def test_unconfirmed_native_preview_detach_never_starts_fallback_or_kills_recording(
    tmp_path: Path, mode: str
) -> None:
    # Given: Native preview startup fails while a healthy recorder owns the shared helper.
    helper = helper_script(tmp_path, mode)
    config = WebRTCPreviewConfig(helper_path=str(helper), advertised_ip="127.0.0.1")
    session = SharedMediaSession(helper_path=str(helper), preview_config=config)
    publisher = preview(session, config)
    recording = recorder(session, helper)
    output = tmp_path / "clip.mp4"
    try:
        handle = recording.start(output, tmp_path / "clip.log")
        assert handle is not None

        # When: Detach is refused or its acknowledgement is lost, and activation is retried.
        refused = publisher.ensure_active()
        retried = publisher.ensure_active()

        # Then: Unknown ownership refuses the successor while recording remains healthy.
        assert isinstance(refused, LivePublisherStartRefusal)
        assert isinstance(retried, LivePublisherStartRefusal)
        assert publisher.status().state == LivePublisherState.ERROR
        starts = [
            record["request"]
            for record in requests(helper)
            if record["request"]["command"] == "start"
        ]
        assert len(starts) == 1 and "preview_settings" in starts[0]
        assert "stop" not in commands(helper)
        assert recording.is_alive(handle)
        assert recording.stop(handle, output)
        os.kill(handle.pid, 0)
    finally:
        publisher.shutdown()
        session.shutdown()


@pytest.mark.parametrize(
    ("mode", "backends"),
    [
        ("accelerated", ["vaapi", "vaapi"]),
        ("legacy_motion", [None, None]),
        ("software_recovery", ["vaapi", None]),
        ("between_keyframes", ["vaapi", None]),
        ("refuse_backend", ["vaapi", None, None]),
    ],
)
def test_shared_hardware_motion_keeps_history_across_decoder_selection(
    tmp_path: Path, mode: str, backends: list[str | None]
) -> None:
    # Given: A shared camera with hardware enabled and a five-second recording buffer.
    helper = helper_script(tmp_path, mode)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    session.configure_pre_roll(profile(), 5)
    failures: list[bool] = []
    source = build_motion_input(
        pixel_threshold=47,
        min_changed_pct=30.0,
        blur_kernel=7,
        recording_sensitivity_factor=2.0,
        frame_queue_size=3,
        rtsp_connect_timeout_s=2.0,
        rtsp_io_timeout_s=3.0,
        hwaccel_active=True,
        hwaccel_config=HardwareAccelConfig("vaapi", "/dev/dri/renderD128"),
        on_hwaccel_failure=lambda: failures.append(True),
        helper_path=str(helper),
        on_frame=lambda: None,
        helper_factory=session.motion_client,
    )
    try:
        # When: Motion starts, triggers a clip, and reconnects during recording.
        source.start(profile().input_url)
        assert source.read_motion(0.2, 20.0) is not None
        first = recording.start(tmp_path / "event.mp4", tmp_path / "event.log", use_pre_roll=True)
        assert first is not None
        assert source.read_motion(0.2, 20.0) is not None
        source.start(profile().input_url)
        assert source.discard_frame(0.2)
        assert recording.stop(first, None)
    finally:
        source.stop()
        session.shutdown()

    # Then: The same helper owns the writer. Only a current decoder failure disables hardware.
    trace = requests(helper)
    assert len({r["pid"] for r in trace}) == 1
    calls = [r["request"] for r in trace]
    starts = [call for call in calls if call["command"] == "start_motion"]
    assert [call.get("backend") for call in starts] == backends
    assert all(call.get("pre_roll_s") == 5 for call in starts)
    assert all(
        call.get("device") == ("/dev/dri/renderD128" if call.get("backend") else None)
        for call in starts
    )
    assert [call["use_pre_roll"] for call in calls if call["command"] == "start_recording"] == [
        True
    ]
    assert failures == ([] if mode == "accelerated" else [True])


@pytest.mark.parametrize("audio_mode", ["copy", "none"])
def test_pre_roll_follows_motion_audio_and_only_starts_a_new_event(
    tmp_path: Path, audio_mode: str
) -> None:
    # Given: An eligible recording profile and motion on the same input.
    helper = helper_script(tmp_path)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    selected = profile(audio_mode=audio_mode)
    recording.configure_profile(selected, video_codec="h264", audio_codec="aac")
    session.configure_pre_roll(selected, 2.5)
    try:
        # When: An event starts and rotates while motion continues.
        start_motion(session.motion_client(lambda _: None))
        first = recording.start(tmp_path / "one.mp4", tmp_path / "one.log", use_pre_roll=True)
        second = recording.start(tmp_path / "two.mp4", tmp_path / "two.log")
        assert first is not None and second is not None
        assert recording.stop(first, None)
        assert recording.stop(second, None)

        # Then: Motion buffers only the negotiated tracks and the successor starts live.
        calls = [record["request"] for record in requests(helper)]
        assert calls[0]["command"] == "start_motion"
        assert calls[0]["pre_roll_s"] == 2.5
        assert calls[0]["audio_mode"] == audio_mode
        assert calls[1]["command"] == "start_recording"
        assert calls[2]["command"] == "start_recording"
        assert all("pre_roll_s" not in call for call in calls[1:])
        assert calls[1]["use_pre_roll"] is True
        assert [call for call in calls if "use_pre_roll" in call] == [calls[1]]
    finally:
        session.shutdown()


@pytest.mark.parametrize(
    ("clock", "codec", "audio_mode", "capable"),
    [
        ("wallclock", "pcm_alaw", "aac", True),
        ("wallclock", "aac", "copy", True),
        ("wallclock", None, "none", True),
        ("stream", "pcm_mulaw", "aac", True),
        ("wallclock", "pcm_alaw", "aac", False),
        ("stream", "pcm_mulaw", "aac", False),
    ],
)
def test_shared_pre_roll_preview_first_and_recording_rotation(
    tmp_path: Path, clock: str, codec: str | None, audio_mode: str, capable: bool
) -> None:
    # Given: Preflight selected a compatible input, but the runtime helper
    # could be older than the inspection binary.
    helper = helper_script(tmp_path, "normal" if capable else "legacy_shared_recording")
    config = WebRTCPreviewConfig(helper_path=str(helper), advertised_ip="127.0.0.1")
    session = SharedMediaSession(helper_path=str(helper), preview_config=config)
    publisher = preview(session, config)
    recording = recorder(session, helper)
    selected = profile(codec, audio_mode).model_copy(update={"timestamp_mode": clock})
    recording.configure_profile(
        selected, video_codec="h264", audio_codec=codec, shared_pre_roll=True
    )
    session.configure_pre_roll(selected, 5)
    try:
        # When: A viewer opens first, motion starts and the writer rotates once.
        assert not isinstance(publisher.ensure_active(), LivePublisherStartRefusal)
        client = session.motion_client(lambda _: None)
        start_motion(client)
        first = recording.start(tmp_path / "one.mp4", tmp_path / "one.log", use_pre_roll=True)
        second = recording.start(tmp_path / "two.mp4", tmp_path / "two.log")
        assert first is not None and second is not None
        assert recording.stop(first, None)
        assert recording.stop(second, None)

        # Then: All shared consumers select the same clock before the first clip.
        # Old helpers keep both writers independent and preserve the negotiated profile.
        starts = [
            r["request"] for r in requests(helper) if r["request"]["command"].startswith("start")
        ]
        viewer, motion_start, event, rotation = starts
        assert viewer["command"] == "start" and motion_start["command"] == "start_motion"
        for request in (viewer, motion_start):
            assert request.get("timestamp_mode") == (
                clock if capable and clock == "wallclock" else None
            )
            assert request.get("repair_small_stream_dts") is (
                True if capable and clock == "stream" else None
            )
        assert motion_start.get("pre_roll_s") == (5 if capable else None)
        assert motion_start.get("audio_mode") == (audio_mode if capable else None)
        assert event.get("use_pre_roll") is (True if capable else None)
        assert "use_pre_roll" not in rotation
        for request in (event, rotation):
            assert request["timestamp_mode"] == clock
            assert request.get("repair_small_stream_dts") is (True if clock == "stream" else None)
            assert request["audio_mode"] == audio_mode
        assert (first.pid == client.process.pid) is capable
        assert (second.pid == client.process.pid) is capable
    finally:
        publisher.shutdown()
        session.shutdown()


@pytest.mark.parametrize("case", ["legacy_pre_roll", "disabled", "different_input"])
def test_pre_roll_unavailable_keeps_live_recording(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, case: str
) -> None:
    # Given: The worker, configuration or motion URL rules out pre-roll.
    helper = helper_script(tmp_path, case)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    session.configure_pre_roll(profile(), 0 if case == "disabled" else 5)
    url = "rtsp://camera/sub" if case == "different_input" else profile().input_url
    try:
        # When: Motion and an event start through the shared helper.
        start_motion(session.motion_client(lambda _: None), url=url)
        handle = recording.start(tmp_path / "event.mp4", tmp_path / "event.log", use_pre_roll=True)

        # Then: No unsupported fields are sent and the event still publishes.
        assert handle is not None and recording.stop(handle, None)
        calls = [record["request"] for record in requests(helper)]
        assert "audio_mode" not in calls[0]
        assert all("pre_roll_s" not in call and "use_pre_roll" not in call for call in calls)
        assert ("lacks pre-roll support" in caplog.text) == (case == "legacy_pre_roll")
        assert "rtsp://" not in caplog.text
    finally:
        session.shutdown()


@pytest.mark.parametrize("case", ["detach", "profile_change", "reject_start"])
def test_pre_roll_never_crosses_motion_or_recording_owners(tmp_path: Path, case: str) -> None:
    # Given: A shared helper buffering the main stream with audio.
    helper = helper_script(tmp_path, case)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    session.configure_pre_roll(profile(), 5)
    try:
        client = session.motion_client(lambda _: None)
        start_motion(client)

        # When: Motion stops, the profile changes, or the shared writer refuses startup.
        if case == "detach":
            client.stop()
        elif case == "profile_change":
            recording.configure_profile(profile(None, "none"), video_codec="h264", audio_codec=None)
        handle = recording.start(tmp_path / "event.mp4", tmp_path / "event.log", use_pre_roll=True)

        # Then: Only the original shared writer can ever request the buffered packets.
        assert handle is not None and recording.stop(handle, None)
        starts = [
            record["request"]
            for record in requests(helper)
            if record["request"]["command"] == "start_recording"
        ]
        if case == "reject_start":
            assert handle.pid != client.process.pid
            assert len(starts) == 2 and starts[0]["use_pre_roll"] is True
        assert "use_pre_roll" not in starts[-1]
    finally:
        session.shutdown()


@pytest.mark.parametrize("audio_codec", ["aac", "ac3"])
def test_consumers_share_helper_and_detach_without_interrupting_rotation(
    tmp_path: Path, audio_codec: str
) -> None:
    # Given: motion, a negotiated H.264 audio-copy recorder, and video-only preview
    helper = helper_script(tmp_path)
    config = WebRTCPreviewConfig(
        helper_path=str(helper),
        advertised_ip="127.0.0.1",
        video_codec="copy",
        audio_enabled=False,
    )
    session = SharedMediaSession(helper_path=str(helper), preview_config=config)
    legacy_motion = LegacyMotion()
    recording = recorder(session, helper)
    recording.configure_profile(profile(audio_codec), video_codec="h264", audio_codec=audio_codec)
    detection = motion(session, helper, legacy_motion)
    publisher = preview(session, config)
    one_path, two_path = tmp_path / "one.mp4", tmp_path / "two.mp4"
    try:
        # When: rotation overlaps two writers, viewers detach, and motion reconnects
        detection.start("rtsp://camera/sub")
        assert detection.discard_frame(0.1)
        observation = detection.read_motion(0.1, 15.0)
        assert observation == MotionObservation(motion=True, changed_pixels=19200, changed_pct=25.0)
        one = recording.start(one_path, tmp_path / "one.log")
        two = recording.start(two_path, tmp_path / "two.log")
        assert one is not None and two is not None
        first = publisher.negotiate(PreviewOffer(sdp="v=0"), time.time() + 10)
        second = publisher.negotiate(PreviewOffer(sdp="v=0"), time.time() + 10)
        assert isinstance(first, PreviewAnswer) and isinstance(second, PreviewAnswer)
        publisher.close(first.session_id)
        publisher.request_stop()
        detection.stop()
        assert recording.is_alive(one) and recording.is_alive(two)
        assert recording.stop(one, one_path)
        assert recording.is_alive(two)
        detection.start("rtsp://camera/main")
        assert detection.discard_frame(0.1)
        assert recording.stop(two, two_path)
        publisher.shutdown()
        detection.stop()

        # Then: the camera source owns one process; only completed files reach final paths
        records = requests(helper)
        assert {record["pid"] for record in records} == {one.pid, two.pid}
        assert "stop" not in commands(helper)
        starts = [
            record["request"]
            for record in records
            if record["request"]["command"] == "start_recording"
        ]
        assert len({start["recording_id"] for start in starts}) == 2
        assert all(start["audio_mode"] == "copy" for start in starts)
        settings = next(
            record["request"]["motion_config"]
            for record in records
            if record["request"]["command"] == "start_motion"
        )
        assert settings == {
            "pixel_threshold": 47,
            "min_changed_pct": 30.0,
            "blur_kernel": 7,
            "recording_sensitivity_factor": 2.0,
        }
        assert one_path.read_bytes() == two_path.read_bytes() == b"container pending finish"
        assert not list(tmp_path.glob("*.partial"))
        assert not any(call[0] == "start" for call in legacy_motion.calls)
    finally:
        publisher.shutdown()
        detection.stop()
        session.shutdown()
    assert commands(helper)[-1] == "stop"


@pytest.mark.parametrize(
    "mode", ["normal", "finish_failure", "exit_on_status", "complete_during_reconnect"]
)
@pytest.mark.parametrize("video_codec", ["copy", "h264"])
def test_source_hands_off_only_finalized_native_files(
    tmp_path: Path,
    mode: str,
    video_codec: Literal["copy", "h264"],
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Given: the actual source wiring with a negotiated H264/AAC profile and helper boundary
    helper = helper_script(tmp_path, mode)
    config = RTSPSourceConfig.model_validate(
        {
            "rtsp_url": "rtsp://camera/main",
            "detect_rtsp_url": "rtsp://camera/sub",
            "output_dir": str(tmp_path / "recordings"),
            "stream": {"disable_hwaccel": True},
            "reconnect": {"max_attempts": 2},
            "__runtime_preview__": {
                "enabled": True,
                "backend": "webrtc",
                "recording_policy": "allow_during_recording",
                "config": {
                    "helper_path": str(helper),
                    "advertised_ip": "127.0.0.1",
                    "video_codec": video_codec,
                    "audio_enabled": True,
                },
            },
        }
    )
    source = RTSPSource(config, camera_name="front")
    clips: list[Clip] = []
    source.register_callback(clips.append)
    source._apply_preflight_outcome(
        CameraPreflightOutcome(
            camera_key="synthetic-camera",
            motion_profile=MotionProfile(input_url="rtsp://camera/sub"),
            recording_profile=profile(),
            diagnostics=CameraPreflightDiagnostics(
                attempted_urls=["rtsp://camera/main"],
                probes=[
                    ProbeStreamInfo(
                        url="rtsp://camera/main",
                        probe_ok=True,
                        video_codec="h264",
                        audio_codec="aac",
                    )
                ],
            ),
        )
    )
    try:
        # When: preview yields its consumer while recording finishes or its owner fails
        source.start_recording()
        offer = source.negotiate_preview(PreviewOffer(sdp="v=0"), time.time() + 10)
        assert isinstance(offer, PreviewAnswer)
        source.stop_preview()
        if mode == "complete_during_reconnect":
            assert not source._reconnect_frame_pipeline(aggressive=True)
        elif mode == "exit_on_status":
            assert not source.check_recording_health()
        else:
            assert source.check_recording_health()
            source.stop_recording()

        # Then: only finalized bytes reach the clip callback, even when motion stays down
        finalized = mode in ("normal", "complete_during_reconnect")
        assert len(clips) == int(finalized)
        final_files = list((tmp_path / "recordings").glob("*.mp4"))
        partial_files = list((tmp_path / "recordings").glob("*.partial"))
        assert len(final_files) == int(finalized)
        assert len(partial_files) == int(not finalized)
        if mode == "complete_during_reconnect":
            media_requests = requests(helper)
            recording_pid = next(
                record["pid"]
                for record in media_requests
                if record["request"]["command"] == "start_recording"
            )
            media_commands = [
                record["request"]["command"]
                for record in media_requests
                if record["pid"] == recording_pid
            ]
            status_checks = [
                offset
                for offset, command in enumerate(media_commands)
                if command == "recording_status"
            ]
            assert len(status_checks) == 2
            assert status_checks[0] < media_commands.index("discard_frame") < status_checks[1]
            assert "stop_recording" not in media_commands
            assert "stop" not in media_commands
            assert "recording_process_died" not in {
                getattr(record, "event_type", None) for record in caplog.records
            }
        if clips:
            assert clips[0].local_path == final_files[0]
            assert clips[0].camera_name == "front"
            assert clips[0].clip_id == final_files[0].stem
            assert clips[0].start_ts.isoformat() == "2023-11-14T22:13:20.123456+00:00"
            assert clips[0].end_ts.isoformat() == "2023-11-14T22:13:21.211111+00:00"
            assert clips[0].duration_s == 1.087655
            assert str(clips[0].completion_id) == next(
                entry["request"]["recording_id"]
                for entry in requests(helper)
                if entry["request"]["command"] == "start_recording"
            )
        assert (
            len(
                {
                    record["pid"]
                    for record in requests(helper)
                    if record["request"]["command"]
                    in (
                        "start_recording",
                        "recording_status",
                        "stop_recording",
                        "offer",
                        "stop_preview",
                    )
                }
            )
            == 1
        )
        start_recording = next(
            record["request"]
            for record in requests(helper)
            if record["request"]["command"] == "start_recording"
        )
        assert "repair_small_stream_dts" not in start_recording
        preview_start = next(
            record["request"]
            for record in requests(helper)
            if record["request"]["command"] == "start"
        )
        assert preview_start["preview_settings"] == {
            "video_codec": video_codec,
            "audio_enabled": True,
        }
        assert "ffmpeg_args" not in preview_start
    finally:
        source.cleanup()


def _source_with_compatible_recording(helper: Path, output_dir: Path) -> RTSPSource:
    url = "rtsp://camera/main"
    config = RTSPSourceConfig.model_validate(
        {
            "rtsp_url": url,
            "output_dir": str(output_dir),
            "stream": {"disable_hwaccel": True, "connect_timeout_s": 2.0, "io_timeout_s": 2.0},
            "__runtime_preview__": {"enabled": False, "config": {"helper_path": str(helper)}},
        }
    )
    source = RTSPSource(config, camera_name="front")
    source._apply_preflight_outcome(
        CameraPreflightOutcome(
            camera_key="synthetic-camera",
            motion_profile=MotionProfile(input_url=url),
            recording_profile=profile("pcm_mulaw", "aac"),
            diagnostics=CameraPreflightDiagnostics(attempted_urls=[url], probes=[]),
        )
    )
    return source


def test_source_keeps_native_finalization_receipt_after_helper_exit(tmp_path: Path) -> None:
    # Given: An independent recorder will publish a complete clip before acknowledging status.
    fixture = (
        Path(__file__).resolve().parents[3]
        / "native/webrtc/tests/fixtures/recording/h264-aac-bframes.mp4"
    )
    helper = helper_script(tmp_path, "exit_after_finalized_status", finalized_fixture=fixture)
    source = _source_with_compatible_recording(helper, tmp_path / "recordings")
    clips: list[Clip] = []
    roots = RecordingRoots([source.recording_root()])
    scanned: list[Path] = []

    def delayed_callback(clip: Clip) -> None:
        scanned.extend(path for batch in roots.batches() for path in batch)
        clips.append(clip)

    source.register_callback(delayed_callback)

    try:
        # When: The helper acknowledges finalization and exits before another request.
        source.start_recording()
        assert not source.check_recording_health()

        # Then: The confirmed playable file is handed off once without another stop RPC.
        assert commands(helper) == ["start_recording", "recording_status"]
        assert len(clips) == 1
        assert clips[0].local_path.read_bytes() == fixture.read_bytes()
        assert not scanned
        assert [path for batch in roots.batches() for path in batch] == [clips[0].local_path]
    finally:
        source.cleanup()
    assert len(clips) == 1


@pytest.mark.asyncio
async def test_source_shutdown_cancels_unacknowledged_recording_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A source whose independent helper accepts a writer but awaits the first keyframe.
    helper = helper_script(tmp_path, "pending_recording_start")
    source = _source_with_compatible_recording(helper, tmp_path / "recordings")
    cleaned_up = Event()

    def recording_worker() -> None:
        try:
            source.start_recording()
        finally:
            source.cleanup()
            cleaned_up.set()

    monkeypatch.setattr(source, "_run", recording_worker)
    await source.start()
    try:
        async with asyncio.timeout(2.0):
            while commands(helper).count("start_recording") != 1:
                await asyncio.sleep(0.01)

        # When: The source shuts down before the recorder acknowledges playable media.
        await source.shutdown(timeout=1.0)

        # Then: Cleanup stopped its exact pending writer and reaped the helper before returning.
        assert cleaned_up.is_set()
        calls = [entry["request"] for entry in requests(helper)]
        assert [entry["command"] for entry in calls] == [
            "start_recording",
            "stop_recording",
            "stop",
        ]
        assert calls[0]["recording_id"] == calls[1]["recording_id"]
        assert not list((tmp_path / "recordings").glob("*.mp4"))
        with pytest.raises(ProcessLookupError):
            os.kill(requests(helper)[0]["pid"], 0)
    finally:
        await asyncio.to_thread(cleaned_up.wait, 12)


def test_cancelled_rotation_detaches_only_the_pending_writer(tmp_path: Path) -> None:
    # Given: A confirmed clip and a new writer awaiting its first keyframe on the same helper.
    helper = helper_script(tmp_path, "pending_recording_rotation")
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    stop = Event()
    recording = NativeRecorder(
        camera_name="front",
        session=session,
        helper_path=str(helper),
        connect_timeout_s=2.0,
        io_timeout_s=2.0,
        stop_event=stop,
    )
    recording.configure_profile(profile(), video_codec="h264", audio_codec="aac")
    first = tmp_path / "old.mp4"
    next_clip = tmp_path / "next.mp4"
    try:
        handle = recording.start(first, tmp_path / "old.log")
        assert handle is not None
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(recording.start, next_clip, tmp_path / "next.log")
            try:
                deadline = time.monotonic() + 2.0
                while commands(helper).count("start_recording") != 2:
                    assert time.monotonic() < deadline
                    time.sleep(0.01)
            finally:
                # When: The source cancels the pending start.
                stop.set()
            assert pending.result(timeout=1) is None

        # Then: Only the new writer is detached; ordinary cleanup can still finalize the old clip.
        calls = [entry["request"] for entry in requests(helper)]
        assert [entry["command"] for entry in calls] == [
            "start_recording",
            "start_recording",
            "stop_recording",
        ]
        assert calls[1]["recording_id"] == calls[2]["recording_id"] != calls[0]["recording_id"]
        assert recording.is_alive(handle)
        assert recording.stop(handle, first)
        assert first.exists()
        assert not next_clip.exists()
    finally:
        session.shutdown()


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("reject_start", "rtsp_keyframe_timeout"),
        ("unsafe_recording_error", "recording_start_failed"),
    ],
)
def test_native_recording_logs_typed_reason_without_a_fake_stderr_path(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, mode: str, reason: str
) -> None:
    # Given: A native recorder refuses a requested profile over its typed control channel.
    helper = helper_script(tmp_path, mode)
    source = _source_with_compatible_recording(helper, tmp_path / "recordings")
    try:
        # When: Starting the selected recording fails.
        source.start_recording()

        # Then: Telemetry carries a safe reason and no nonexistent FFmpeg log or camera credentials.
        failures = [
            record
            for record in caplog.records
            if getattr(record, "event_type", None) == "recording_start_error"
        ]
        assert len(failures) == 1
        assert failures[0].__dict__["reason"] == reason
        assert "stderr_log" not in failures[0].__dict__
        assert "private-password" not in caplog.text
        assert not list((tmp_path / "recordings").glob("*.log"))
    finally:
        source.cleanup()


@pytest.mark.parametrize(
    ("video_codec", "audio_codec", "audio_mode", "timestamp_mode"),
    [
        ("hevc", "aac", "copy", "stream"),
        ("h264", "mp3", "copy", "stream"),
        ("h264", "pcm_mulaw", "aac", "stream"),
        ("h264", "aac", "copy", "wallclock"),
        ("h264", "ac3", "copy", "wallclock"),
    ],
)
def test_compatible_profiles_use_separate_native_recording(
    tmp_path: Path,
    video_codec: str,
    audio_codec: str,
    audio_mode: str,
    timestamp_mode: str,
) -> None:
    # Given: An active shared helper and a profile that requires a separate input.
    helper = helper_script(tmp_path)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    selected = profile(audio_codec, audio_mode).model_copy(
        update={"timestamp_mode": timestamp_mode}
    )
    recording = recorder(session, helper)
    recording.configure_profile(selected, video_codec=video_codec, audio_codec=audio_codec)
    output = tmp_path / "clip.mp4"
    control = session.motion_client(lambda _: None)
    assert control.request("status").ok
    try:
        # When: The source starts the negotiated recording profile.
        handle = recording.start(output, tmp_path / "clip.log")

        # Then: A separate helper uses the negotiated audio mode and timing, then exits.
        assert handle is not None
        assert handle.pid != control.process.pid
        assert recording.stop(handle, output) is True
        records = requests(helper)
        start = next(
            record["request"]
            for record in records
            if record["request"]["command"] == "start_recording"
        )
        assert start["audio_mode"] == audio_mode
        assert start["timestamp_mode"] == timestamp_mode
        assert start.get("repair_small_stream_dts") is (
            True if timestamp_mode == "stream" else None
        )
        assert output.exists()
        with pytest.raises(ProcessLookupError):
            os.kill(handle.pid, 0)
        assert control.request("status").ok
    finally:
        session.shutdown()


@pytest.mark.parametrize("mode", ["missing_completion", "wrong_completion"])
def test_unverified_native_receipt_never_emits_a_clip(tmp_path: Path, mode: str) -> None:
    # Given: The worker publishes a file but cannot prove its completion identity.
    helper = helper_script(tmp_path, mode)
    source = _source_with_compatible_recording(helper, tmp_path / "recordings")
    clips: list[Clip] = []
    source.register_callback(clips.append)
    try:
        # When: The worker acknowledges stop without giving a matching completion.
        source.start_recording()
        source.stop_recording()

        # Then: Leave the file for recovery. Do not synthesize a clip from the path.
        assert clips == []
        assert len(list((tmp_path / "recordings").glob("*.mp4"))) == 1
    finally:
        source.cleanup()


@pytest.mark.parametrize("mode", ["legacy_completion", "old_capture_protocol"])
def test_mismatched_helper_refuses_writer_without_opening_any_camera(
    tmp_path: Path, mode: str
) -> None:
    # Given: A configured helper predates reader retirement or recording completion.
    helper = helper_script(tmp_path, mode)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    try:
        # When: A writer is requested directly through its usual native entry point.
        handle = recording.start(tmp_path / "clip.mp4", tmp_path / "clip.log")
        # Then: Compatibility failure stops the selected helper before sending a camera command.
        assert handle is None
        assert recording.failure_reason == "capture_protocol_mismatch"
        assert commands(helper) == ["stop"]
    finally:
        session.shutdown()


def test_wallclock_profile_refuses_an_older_recording_worker(tmp_path: Path) -> None:
    # Given: A wall-clock profile and a helper that can only use stream timestamps.
    helper = helper_script(tmp_path, "legacy_clock")
    recorder = NativeRecorder(
        camera_name="front",
        session=None,
        helper_path=str(helper),
        connect_timeout_s=2.0,
        io_timeout_s=3.0,
    )
    selected = profile().model_copy(update={"timestamp_mode": "wallclock"})
    recorder.configure_profile(selected, video_codec="h264", audio_codec="aac")

    # When: The source attempts to start recording.
    output = tmp_path / "wallclock.mp4"
    assert recorder.start(output, tmp_path / "wallclock.log") is None

    # Then: The old worker is stopped without silently recording with a different clock.
    assert commands(helper) == ["stop"]
    assert not output.exists()
    with pytest.raises(ProcessLookupError):
        os.kill(requests(helper)[0]["pid"], 0)


@pytest.mark.parametrize(
    "mode", ["lost_start_reply", "lost_start_and_stop_replies", "reject_start"]
)
def test_uncertain_shared_start_cannot_race_separate_recording(tmp_path: Path, mode: str) -> None:
    # Given: a helper whose startup reply is lost or whose supported stream cannot be opened
    helper = helper_script(tmp_path, mode)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    output = tmp_path / "clip.mp4"
    try:
        # When: the recorder resolves writer ownership before choosing the compatibility path
        handle = recording.start(output, tmp_path / "clip.log")

        # Then: a completed writer is handed off, an unknown writer is retried, and refusal falls back
        assert commands(helper)[:2] == ["start_recording", "stop_recording"]
        if mode == "lost_start_reply":
            assert handle is not None
            assert recording.stop(handle, output) is True
            assert output.exists()
        elif mode == "lost_start_and_stop_replies":
            assert handle is None
            assert not output.exists()
            assert output.with_name(output.name + ".partial").exists()
            retired_pid = requests(helper)[0]["pid"]
            with pytest.raises(ProcessLookupError):
                os.kill(retired_pid, 0)
            retry_path = tmp_path / "retry.mp4"
            retry = recording.start(retry_path, tmp_path / "retry.log")
            assert retry is not None and retry.pid != retired_pid
            assert recording.stop(retry, retry_path)
        else:
            assert handle is not None and handle.pid != requests(helper)[0]["pid"]
            assert recording.stop(handle, output)
    finally:
        session.shutdown()


@pytest.mark.parametrize("mode", ["publish_then_exit", "publish_during_teardown"])
def test_lost_reply_preserves_final_clip_published_before_helper_death(
    tmp_path: Path, mode: str
) -> None:
    # Given: an executable publishes its final clip but exits before startup or teardown replies
    helper = helper_script(tmp_path, mode)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    output = tmp_path / "published.mp4"
    try:
        # When: native recovery and a later policy retry encounter that same completed path
        assert recording.start(output, tmp_path / "published.log") is None
        assert recording.start(output, tmp_path / "published.log") is None

        # Then: completed bytes remain replayable and fallback starts only at a fresh filename
        assert output.read_bytes() == b"container pending finish"
        assert not output.with_name(output.name + ".partial").exists()
        assert commands(helper).count("start_recording") == 1
        fresh_output = tmp_path / "fresh.mp4"
        fresh = recording.start(fresh_output, tmp_path / "fresh.log")
        assert fresh is not None and fresh.pid != requests(helper)[0]["pid"]
        assert recording.stop(fresh, fresh_output)
        assert output.read_bytes() == b"container pending finish"
    finally:
        session.shutdown()


@pytest.mark.parametrize("existing_kind", ["file", "dangling_symlink"])
def test_native_path_collision_never_opens_an_occupied_output(
    tmp_path: Path, existing_kind: str
) -> None:
    # Given: native recording refuses an occupied final pathname
    helper = helper_script(tmp_path)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    output = tmp_path / "occupied.mp4"
    target = tmp_path / "absent-target.mp4"
    if existing_kind == "file":
        output.write_bytes(b"previous completed clip")
    else:
        output.symlink_to(target)
    try:
        # When: initial refusal and a pinned compatibility retry use the occupied filename
        assert recording.start(output, tmp_path / "occupied.log") is None
        assert recording.start(output, tmp_path / "occupied.log") is None

        # Then: Neither worker opens the occupied path or follows the directory entry.
        assert commands(helper) == []
        if existing_kind == "file":
            assert output.read_bytes() == b"previous completed clip"
        else:
            assert output.is_symlink() and output.readlink() == target
            assert not target.exists()
    finally:
        session.shutdown()


@pytest.mark.parametrize("cancel", ["detach", "source_read", "source_discard"])
def test_motion_cancellation_preserves_active_recording(tmp_path: Path, cancel: str) -> None:
    # Given: An active writer and a motion read waiting on the same helper process.
    helper = helper_script(tmp_path, "pending_motion")
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    stop = Event()
    fallback = LegacyMotion()
    detection = motion(session, helper, fallback, stop_event=stop)
    try:
        detection.start("rtsp://camera/main")
        handle = recording.start(tmp_path / "clip.mp4", tmp_path / "clip.log")
        assert handle is not None
        with ThreadPoolExecutor(max_workers=1) as executor:
            discard = cancel == "source_discard"
            read: Future[bool] | Future[MotionObservation | None]
            if discard:
                read = executor.submit(detection.discard_frame, 120.0)
            else:
                read = executor.submit(detection.read_motion, 120.0, 30.0)
            try:
                deadline = time.monotonic() + 2.0
                while ("discard_frame" if discard else "read_motion") not in commands(helper):
                    assert time.monotonic() < deadline
                    time.sleep(0.005)

                # When: The source stops or a reconnect detaches the current consumer.
                if cancel == "detach":
                    detection.stop()
                else:
                    stop.set()

                # Then: The pending read returns without switching inputs or disturbing the writer.
                assert read.result(timeout=1.0) is (False if discard else None)
                assert ("start", "rtsp://camera/main") not in fallback.calls
                assert recording.is_alive(handle)
                assert "stop" not in commands(helper)
                assert recording.stop(handle, tmp_path / "clip.mp4")
            finally:
                detection.stop()
    finally:
        detection.stop()
        session.shutdown()


@pytest.mark.parametrize("detach_first", [False, True])
def test_old_motion_teardown_cannot_stop_new_consumer(tmp_path: Path, detach_first: bool) -> None:
    # Given: the executable permits one motion consumer, active or already detached
    helper = helper_script(tmp_path)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    try:
        old = session.motion_client(lambda reply: None)
        start_motion(old)
        if detach_first:
            old.stop()
        current = session.motion_client(lambda reply: None)
        start_motion(current)

        # When: the retired generation repeats teardown after its successor starts
        old.stop()
        assert current.request("discard_frame", wait_timeout_s=0.1).frame_available
        result = current.request("read_motion", wait_timeout_s=0.1, threshold=15.0)

        # Then: the new lifetime remains usable and all motion commands name their exact owner
        assert result.observation == MotionObservation(
            motion=True, changed_pixels=19200, changed_pct=25.0
        )
        motion_requests = [
            record["request"]
            for record in requests(helper)
            if record["request"]["command"]
            in {"start_motion", "read_motion", "discard_frame", "stop_motion"}
        ]
        assert [request["command"] for request in motion_requests] == [
            "start_motion",
            "stop_motion",
            "start_motion",
            "discard_frame",
            "read_motion",
        ]
        old_id, new_id = motion_requests[0]["motion_id"], motion_requests[2]["motion_id"]
        assert old_id != new_id
        assert motion_requests[1]["motion_id"] == old_id
        assert all(request["motion_id"] == new_id for request in motion_requests[2:])
        assert len({record["pid"] for record in requests(helper)}) == 1
        current.stop()
    finally:
        session.shutdown()


def test_delayed_old_motion_read_cannot_advance_successor_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a consumed-frame read paused before executable dispatch, with recording active
    helper = helper_script(tmp_path, "motion_generations")
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    legacy_motion = LegacyMotion()
    detection = motion(session, helper, legacy_motion)
    recording = recorder(session, helper)
    paused, release = Event(), Event()
    original_request = HelperClient.request_cancellable

    def delayed_request(
        client: HelperClient[_SharedRequest, _SharedReply],
        command: str,
        *,
        timeout_s: float,
        cancel_event: Event | None,
        **fields: object,
    ) -> _SharedReply:
        if command == "read_motion" and not paused.is_set():
            paused.set()
            if not release.wait(timeout=3.0):
                raise HelperError("Synthetic dispatch pause timed out")
        return original_request(
            client, command, timeout_s=timeout_s, cancel_event=cancel_event, **fields
        )

    monkeypatch.setattr(HelperClient, "request_cancellable", delayed_request)
    try:
        detection.start("rtsp://camera/main")
        handle = recording.start(tmp_path / "clip.mp4", tmp_path / "clip.log")
        assert handle is not None
        with ThreadPoolExecutor(max_workers=2) as executor:
            old_read = executor.submit(detection.read_motion, 0.1, 15.0)
            assert paused.wait(timeout=1.0)

            # When: stop/start replaces motion without waiting for the paused read or detector
            replacement = executor.submit(detection.start, "rtsp://camera/main")
            try:
                replacement.result(timeout=1.0)
                assert recording.is_alive(handle)
            finally:
                release.set()
            assert old_read.result(timeout=1.0) is None
        fresh = detection.read_motion(0.1, 15.0)
        next_frame = detection.read_motion(0.1, 15.0)

        # Then: native ownership refuses the late read, leaving the successor baseline untouched
        assert fresh == MotionObservation(motion=False, changed_pixels=0, changed_pct=0.0)
        assert next_frame == MotionObservation(motion=True, changed_pixels=19200, changed_pct=25.0)
        motion_requests = [
            record["request"]
            for record in requests(helper)
            if record["request"]["command"] in {"start_motion", "read_motion", "stop_motion"}
        ]
        assert [request["command"] for request in motion_requests] == [
            "start_motion",
            "stop_motion",
            "start_motion",
            "read_motion",
            "read_motion",
            "read_motion",
        ]
        old_id, new_id = motion_requests[0]["motion_id"], motion_requests[2]["motion_id"]
        assert old_id != new_id
        assert motion_requests[1]["motion_id"] == motion_requests[3]["motion_id"] == old_id
        assert all(request["motion_id"] == new_id for request in motion_requests[4:])
        assert not any(call[0] == "start" for call in legacy_motion.calls)
        assert "stop" not in commands(helper)
        assert recording.stop(handle, tmp_path / "clip.mp4")
    finally:
        release.set()
        detection.stop()
        session.shutdown()


@pytest.mark.parametrize("mode", ["motion_stop_failure", "lost_motion_stop_reply"])
def test_failed_motion_detach_blocks_replacement_and_preserves_recording(
    tmp_path: Path, mode: str
) -> None:
    # Given: a healthy writer and motion consumer whose detach cannot be confirmed
    helper = helper_script(tmp_path, mode)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    output = tmp_path / "clip.mp4"
    try:
        handle = recording.start(output, tmp_path / "clip.log")
        assert handle is not None
        old = session.motion_client(lambda reply: None)
        start_motion(old)

        # When: a failed detach is followed by a request for a successor consumer
        with pytest.raises(HelperError):
            old.stop()
        with pytest.raises(HelperError):
            session.motion_client(lambda reply: None)

        # Then: old ownership stays retained while recording continues in its healthy process
        assert commands(helper).count("start_motion") == 1
        assert "stop" not in commands(helper)
        assert recording.is_alive(handle)
        assert recording.stop(handle, output)
        os.kill(handle.pid, 0)
    finally:
        session.shutdown()


@pytest.mark.parametrize("detach_first", [False, True])
def test_old_preview_teardown_cannot_stop_new_consumer(tmp_path: Path, detach_first: bool) -> None:
    # Given: native input permits one preview, with the old consumer active or already detached
    helper = helper_script(tmp_path)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    try:
        old = session.preview_client([str(helper)])
        assert old.request("start", rtsp_url="rtsp://camera/main").ok
        if detach_first:
            old.stop()
        current = session.preview_client([str(helper)])
        assert current.request("start", rtsp_url="rtsp://camera/main").ok

        # When: the old generation attempts teardown again
        old.stop()

        # Then: the current media remains active and the helper process is retained
        assert current.request("status").media_active
        assert commands(helper).count("stop_preview") == 1
        current.stop()
    finally:
        session.shutdown()


def test_delayed_old_offer_cannot_attach_viewer_to_successor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an authorized offer paused at the control-transport boundary before executable dispatch
    helper = helper_script(tmp_path)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    paused, release, replacement_entered = Event(), Event(), Event()
    original_request = HelperClient.request

    def delayed_request(
        client: HelperClient[_SharedRequest, _SharedReply],
        command: str,
        *,
        timeout_s: float = 2.0,
        **fields: object,
    ) -> _SharedReply:
        if command == "offer" and fields.get("session_id") == "old-viewer":
            paused.set()
            if not release.wait(timeout=3.0):
                raise HelperError("Synthetic dispatch pause timed out")
        return original_request(client, command, timeout_s=timeout_s, **fields)

    monkeypatch.setattr(HelperClient, "request", delayed_request)
    try:
        handle = recording.start(tmp_path / "clip.mp4", tmp_path / "clip.log")
        assert handle is not None
        old = session.preview_client([str(helper)])
        assert old.request("start", rtsp_url="rtsp://camera/main").ok
        with ThreadPoolExecutor(max_workers=2) as executor:
            offer = executor.submit(
                old.request,
                "offer",
                session_id="old-viewer",
                sdp="v=0",
                lease_seconds=10.0,
            )
            assert paused.wait(timeout=1.0)

            def replace_preview() -> _PreviewHelper:
                replacement_entered.set()
                current = session.preview_client([str(helper)])
                assert current.request("start", rtsp_url="rtsp://camera/main").ok
                return current

            # When: preview replacement races the delayed offer while recording continues
            replacement = executor.submit(replace_preview)
            try:
                assert replacement_entered.wait(timeout=1.0)
                with pytest.raises(TimeoutError):
                    replacement.result(timeout=0.1)
                assert recording.is_alive(handle)
            finally:
                release.set()
            assert offer.result(timeout=1.0).ok
            current = replacement.result(timeout=1.0)

            # Then: replacement clears the old peer and no unsolicited viewer leaks into its lifetime
            assert current.request("status").active_session_count == 0
            assert commands(helper) == [
                "start_recording",
                "start",
                "recording_status",
                "offer",
                "stop_preview",
                "start",
                "status",
            ]
            assert recording.stop(handle, tmp_path / "clip.mp4")
            current.stop()
    finally:
        release.set()
        session.shutdown()


def test_native_process_death_never_marks_partial_file_complete(tmp_path: Path) -> None:
    # Given: a writer has only created its excluded partial path
    helper = helper_script(tmp_path)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    output = tmp_path / "clip.mp4"
    try:
        handle = recording.start(output, tmp_path / "clip.log")
        assert handle is not None

        # When: its owned helper dies before trailer, synchronization, and publication
        os.kill(handle.pid, signal.SIGKILL)
        deadline = time.monotonic() + 2.0
        while handle.returncode is None:
            assert time.monotonic() < deadline
            time.sleep(0.005)

        # Then: the source sees failure and cannot hand the incomplete file to its pipeline
        assert not recording.is_alive(handle)
        assert recording.stop(handle, output) is False
        assert not output.exists()
        assert output.with_name(output.name + ".partial").exists()
    finally:
        session.shutdown()


@pytest.mark.parametrize("mode", ["reject_start", "finish_failure", "exit_on_status"])
def test_native_failure_pins_compatible_recording_for_unchanged_profile(
    tmp_path: Path, mode: str
) -> None:
    # Given: a native startup, finalization, or runtime failure under a negotiated profile
    helper = helper_script(tmp_path, mode)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    first_output = tmp_path / "one.mp4"
    try:
        first = recording.start(first_output, tmp_path / "one.log")
        assert first is not None
        if mode == "finish_failure":
            assert recording.stop(first, first_output) is False
        elif mode == "exit_on_status":
            assert not recording.is_alive(first)
            assert recording.stop(first, first_output) is False
        native_start_count = commands(helper).count("start_recording")

        # When: policy retries with the same profile, including reapplying discovery metadata
        recording.configure_profile(profile(), video_codec="h264", audio_codec="aac")
        retry_output = tmp_path / "two.mp4"
        retry = recording.start(retry_output, tmp_path / "two.log")

        # Then: recording proceeds through the compatible path rather than losing every native clip
        assert retry is not None and retry.pid != first.pid
        assert recording.stop(retry, retry_output)
        assert commands(helper).count("start_recording") == native_start_count + 1
        if mode == "finish_failure":
            assert all(
                record["request"]["command"] != "stop"
                for record in requests(helper)
                if record["pid"] == first.pid
            )
            os.kill(first.pid, 0)
        if mode == "reject_start":
            assert recording.stop(first, first_output)
    finally:
        session.shutdown()


def test_negotiated_video_only_profile_stays_video_only_in_native_recorder(tmp_path: Path) -> None:
    # Given: preflight selected video-only recording rather than an audio conversion
    helper = helper_script(tmp_path)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    selected = profile(None, "none")
    recording.configure_profile(selected, video_codec="h264", audio_codec=None)
    output = tmp_path / "clip.mp4"
    try:
        # When: the source requests recording with the selected profile
        handle = recording.start(output, tmp_path / "clip.log")
        assert handle is not None
        assert recording.stop(handle, output)

        # Then: audio is omitted explicitly and no legacy audio policy is silently changed
        start = next(
            record["request"]
            for record in requests(helper)
            if record["request"]["command"] == "start_recording"
        )
        assert start["audio_mode"] == "none"
        assert output.exists()
    finally:
        session.shutdown()


@pytest.mark.parametrize(
    ("mode", "owner_exits"),
    [("retiring_reader", False), ("retiring_reader", True), ("lost_finalized_receipt", False)],
)
def test_finalized_writer_hands_off_before_releasing_its_camera_slot(
    tmp_path: Path, mode: str, owner_exits: bool
) -> None:
    # Given: A one-connection camera and a writer that publishes before its socket closes.
    helper = helper_script(tmp_path, mode)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    admission = CameraSessionAdmission()
    recording = recorder(session, helper, admission)
    url = profile().input_url
    admission.configure(
        limit=1,
        validated_sessions=1,
        motion_shared_url=url,
        recording_shared_url=url,
        stop_preview=lambda: None,
    )
    output = tmp_path / "finished.mp4"
    try:
        handle = recording.start(output, tmp_path / "finished.log")
        assert handle is not None

        # When: The supervisor receives finalization directly or recovers it after a lost reply.
        assert recording.stop(handle, output)
        assert output.is_file()
        assert recording.stop(handle, output)
        assert commands(helper).count("stop_recording") == 1
        os.kill(handle.pid, 0)
        next_motion = object()
        assert not admission.acquire(next_motion, role="motion", shared_url=url)

        # Then: A new camera open succeeds on its next demand after closure or owner death.
        if owner_exits:
            session.shutdown()
        else:
            helper.with_suffix(".detached").touch()
        assert admission.acquire(next_motion, role="motion", shared_url=url)
    finally:
        session.shutdown()


@pytest.mark.parametrize(
    "mode", ["failed_retiring_reader", "lost_failed_receipt", "writer_spawn_failure"]
)
def test_failed_writer_keeps_other_consumers_alive_and_its_reader_counted(
    tmp_path: Path, mode: str
) -> None:
    # Given: A writer and motion own two different readers in the same native helper.
    helper = helper_script(tmp_path, mode)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    admission = CameraSessionAdmission()
    recording = recorder(session, helper, admission)
    motion_url = "rtsp://camera/sub"
    url = profile().input_url
    admission.configure(
        limit=2,
        validated_sessions=2,
        motion_shared_url=motion_url,
        recording_shared_url=url,
        stop_preview=lambda: None,
    )
    assert admission.acquire(object(), role="motion", shared_url=motion_url)
    client = session.motion_client(lambda _: None)
    start_motion(client, url=motion_url)
    output = tmp_path / "failed.mp4"
    try:
        handle = recording.start(output, tmp_path / "failed.log")
        # When: The writer cannot be spawned or fails before publishing and its reader is retiring.
        if mode == "writer_spawn_failure":
            assert handle is None
        else:
            assert handle is not None and handle.pid == client.process.pid
            assert not recording.stop(handle, output)
        assert not output.exists()
        assert output.with_name(output.name + ".partial").is_file() == (
            mode != "writer_spawn_failure"
        )
        assert client.request("discard_frame", wait_timeout_s=0.1).frame_available
        assert not admission.acquire(object(), role="recording", shared_url=url)
        # Then: Motion survives the failed writer and its old slot becomes available after detach.
        helper.with_suffix(".detached").touch()
        assert admission.acquire(object(), role="recording", shared_url=url)
        os.kill(client.process.pid, 0)
    finally:
        session.shutdown()


@pytest.mark.parametrize("slots", [1, 2])
def test_failed_shared_partial_uses_compatible_recording_at_next_fresh_path(
    tmp_path: Path, slots: int
) -> None:
    # Given: The shared reader misses its first keyframe and leaves an unpublished partial.
    helper = helper_script(tmp_path, "shared_partial")
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    admission = CameraSessionAdmission()
    recording = recorder(session, helper, admission)
    url = profile().input_url
    admission.configure(
        limit=slots,
        validated_sessions=slots,
        motion_shared_url=url,
        recording_shared_url=url,
        stop_preview=lambda: None,
    )
    assert admission.acquire(object(), role="motion", shared_url=url)
    first = tmp_path / "first.mp4"
    try:
        assert recording.start(first, tmp_path / "first.log") is None
        original_pid = requests(helper)[0]["pid"]
        # When: Policy retries at a new path, with or without a spare independent reader.
        fresh = tmp_path / "fresh.mp4"
        handle = recording.start(fresh, tmp_path / "fresh.log")
        if slots == 1:
            assert handle is None and recording.failure_reason == "camera_session_budget_exceeded"
            helper.with_suffix(".warmed").touch()
            handle = recording.start(fresh, tmp_path / "fresh.log")
            assert handle is not None and handle.pid == original_pid
        else:
            assert handle is not None and handle.pid != original_pid
        # Then: The available recorder finalizes while the first partial remains untouched.
        assert recording.stop(handle, fresh)
        assert first.with_name(first.name + ".partial").read_bytes() == b"unpublished"
        assert not first.exists()
        assert fresh.is_file()
    finally:
        session.shutdown()


def test_other_recording_receipt_cannot_authorize_handoff(tmp_path: Path) -> None:
    # Given: A helper publishes a path but returns the completed receipt for another writer.
    helper = helper_script(tmp_path, "other_finalized_receipt")
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    output = tmp_path / "unconfirmed.mp4"
    try:
        handle = recording.start(output, tmp_path / "unconfirmed.log")
        assert handle is not None
        # When: The writer is stopped.
        authorized = recording.stop(handle, output)
        # Then: Even published bytes cannot replace this writer's finalization receipt.
        assert output.exists()
        assert not authorized
        assert recording.failure_reason == "recording_owner_unconfirmed"
    finally:
        session.shutdown()


def test_native_shared_input_limit_allows_preflight_validated_private_recorder(
    tmp_path: Path,
) -> None:
    # Given: Motion and preview use two different URLs and preflight verified a third for recording.
    helper = helper_script(tmp_path, "shared_input_limit")
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    admission = CameraSessionAdmission()
    recording = recorder(session, helper, admission)
    admission.configure(
        limit=3,
        validated_sessions=3,
        motion_shared_url="rtsp://camera/tiny",
        recording_shared_url=profile().input_url,
        stop_preview=lambda: pytest.fail("preview stopped"),
    )
    assert admission.acquire(object(), role="motion", shared_url="rtsp://camera/tiny")
    assert admission.acquire(object(), role="preview", shared_url="rtsp://camera/sub")
    output = tmp_path / "event.mp4"
    try:
        # When: The shared native worker refuses to open its third distinct URL.
        handle = recording.start(output, tmp_path / "event.log")
        # Then: The separately admitted recorder can publish while both consumers remain active.
        assert handle is not None
        starts = [
            r["pid"] for r in requests(helper) if r["request"]["command"] == "start_recording"
        ]
        assert len(starts) == 2
        assert starts[0] != starts[1] == handle.pid
        assert recording.stop(handle, output)
        os.kill(starts[0], 0)
    finally:
        session.shutdown()


def test_native_capacity_refusal_cannot_open_unverified_private_input(tmp_path: Path) -> None:
    # Given: Motion's claim is still held and the camera has only proven one open connection.
    helper = helper_script(tmp_path, "shared_input_limit")
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    admission = CameraSessionAdmission()
    recording = recorder(session, helper, admission)
    url = profile().input_url
    admission.configure(
        limit=None,
        validated_sessions=1,
        motion_shared_url=url,
        recording_shared_url=url,
        stop_preview=lambda: None,
    )
    assert admission.acquire(object(), role="motion", shared_url=url)
    try:
        # When: The native worker refuses a writer while its last reader is still closing.
        handle = recording.start(tmp_path / "event.mp4", tmp_path / "event.log")
        # Then: The supervisor waits for room instead of opening a second physical input.
        assert handle is None
        assert recording.failure_reason == "camera_session_budget_exceeded"
        assert commands(helper).count("start_recording") == 1
    finally:
        session.shutdown()


@pytest.mark.parametrize("mode", ["lost_stop_reply", "missing_stop_ownership"])
def test_unknown_writer_stop_retires_owner_before_rotation_fallback(
    tmp_path: Path, mode: str
) -> None:
    # Given: old and new rotation writers share a process that cannot confirm writer teardown
    helper = helper_script(tmp_path, mode)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    old_output, new_output = tmp_path / "old.mp4", tmp_path / "new.mp4"
    try:
        old = recording.start(old_output, tmp_path / "old.log")
        new = recording.start(new_output, tmp_path / "new.log")
        assert old is not None and new is not None
        assert old.pid == new.pid

        # When: stopping one writer loses the confirmation and policy must recover recording
        assert recording.stop(new, new_output) is False
        retry_output = tmp_path / "retry.mp4"
        retry = recording.start(retry_output, tmp_path / "retry.log")

        # Then: private-owner death is confirmed before fallback, including its overlapping writer
        with pytest.raises(ProcessLookupError):
            os.kill(old.pid, 0)
        assert not recording.is_alive(old)
        assert recording.stop(old, old_output) is False
        assert retry is not None and retry.pid != old.pid
        assert recording.stop(retry, retry_output)
        assert commands(helper).count("start_recording") == 3
        assert not old_output.exists() and not new_output.exists()
    finally:
        session.shutdown()


def test_unconfirmed_owner_death_retains_recording_id_and_blocks_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the operating-system boundary cannot retire an unresponsive owned helper
    helper = helper_script(tmp_path, "unretirable")
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    original_killpg = os.killpg

    def refuse_owned_group(group: int, requested_signal: int) -> None:
        records = requests(helper)
        if records and group == records[0]["pid"]:
            raise PermissionError("synthetic process supervisor failure")
        original_killpg(group, requested_signal)

    monkeypatch.setattr("homesec.sources.rtsp.helper_client.os.killpg", refuse_owned_group)
    try:
        # When: both native startup and teardown lose their replies, followed by a policy retry
        assert recording.start(tmp_path / "one.mp4", tmp_path / "one.log") is None
        assert recording.start(tmp_path / "two.mp4", tmp_path / "two.log") is None

        # Then: the original writer remains owned and no second recorder or writer starts
        assert commands(helper).count("start_recording") == 1
        owned_pid = requests(helper)[0]["pid"]
        os.kill(owned_pid, 0)

        # When: the process supervisor can confirm teardown again
        monkeypatch.undo()
        retry_output = tmp_path / "three.mp4"
        recovered = recording.start(retry_output, tmp_path / "three.log")

        # Then: fallback begins only after that same retained owner has died
        assert recovered is not None and recovered.pid != owned_pid
        assert recording.stop(recovered, retry_output)
        with pytest.raises(ProcessLookupError):
            os.kill(owned_pid, 0)
    finally:
        monkeypatch.undo()
        session.shutdown()


@pytest.mark.parametrize("mode", ["preview_stop_failure", "lost_preview_stop_reply"])
def test_failed_preview_detach_blocks_replacement_and_preserves_recording(
    tmp_path: Path, mode: str
) -> None:
    # Given: a healthy writer and native preview that will refuse or lose its detach confirmation
    helper = helper_script(tmp_path, mode)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    output = tmp_path / "clip.mp4"
    try:
        handle = recording.start(output, tmp_path / "clip.log")
        assert handle is not None
        old = session.preview_client([str(helper)])
        assert old.request("start", rtsp_url="rtsp://camera/main").ok

        # When: the source detaches preview and a subsequent activation requests a successor
        with pytest.raises(HelperError):
            old.stop()
        with pytest.raises(HelperError):
            session.preview_client([str(helper)])

        # Then: unknown preview ownership is retained without killing or interrupting recording
        assert commands(helper).count("start") == 1
        assert "stop" not in commands(helper)
        assert recording.is_alive(handle)
        assert recording.stop(handle, output)
        os.kill(handle.pid, 0)
    finally:
        session.shutdown()


@pytest.mark.parametrize(
    ("limit", "validated_sessions", "allow_fallback"),
    [(1, 1, False), (None, 1, False), (2, 2, True), (None, 2, True)],
)
def test_preview_fallback_requires_room_alongside_an_active_writer(
    tmp_path: Path, limit: int | None, validated_sessions: int, allow_fallback: bool
) -> None:
    # Given: Recording and preview can attach to the same input; the native preview rejects it.
    helper = helper_script(tmp_path, "reject_native_preview")
    config = WebRTCPreviewConfig(helper_path=str(helper), advertised_ip="127.0.0.1")
    session = SharedMediaSession(helper_path=str(helper), preview_config=config)
    admission = CameraSessionAdmission()
    publisher = preview(session, config, admission)
    recording = recorder(session, helper, admission)
    url = profile().input_url
    admission.configure(
        limit=limit,
        validated_sessions=validated_sessions,
        motion_shared_url=url,
        recording_shared_url=url,
        stop_preview=publisher.request_stop,
    )
    output = tmp_path / "event.mp4"
    try:
        handle = recording.start(output, tmp_path / "event.log")
        assert handle is not None

        # When: The viewer would need a separate upstream after its shared attempt fails.
        result = publisher.ensure_active()

        # Then: Only a validated spare permits the second startup, and the writer finalizes.
        starts = [r["request"] for r in requests(helper) if r["request"]["command"] == "start"]
        assert len(starts) == (2 if allow_fallback else 1)
        if allow_fallback:
            assert not isinstance(result, LivePublisherStartRefusal)
            assert starts[-1]["preview_settings"]["isolated_input"] is True
        else:
            assert isinstance(result, LivePublisherStartRefusal)
            assert result.reason is LivePublisherRefusalReason.SESSION_BUDGET_EXHAUSTED
        assert recording.is_alive(handle)
        assert recording.stop(handle, output)
    finally:
        publisher.shutdown()
        session.shutdown()


@pytest.mark.parametrize("owner_died", [False, True], ids=["detach-confirmed", "owner-exited"])
def test_writer_reclaims_uncertain_preview_without_another_viewer(
    tmp_path: Path, owner_died: bool
) -> None:
    # Given: An isolated preview will need to yield before a separate wall-clock writer opens.
    helper = helper_script(tmp_path, "reject_native_preview")
    config = WebRTCPreviewConfig(helper_path=str(helper), advertised_ip="127.0.0.1")
    session = SharedMediaSession(helper_path=str(helper), preview_config=config)
    admission = CameraSessionAdmission()
    publisher = preview(session, config, admission)
    recording = recorder(session, helper, admission)
    selected = profile().model_copy(update={"timestamp_mode": "wallclock"})
    recording.configure_profile(selected, video_codec="h264", audio_codec="aac")
    # The motion reader and isolated preview occupy the two slots before the trigger.
    admission.configure(
        limit=2,
        validated_sessions=1,
        motion_shared_url=selected.input_url,
        recording_shared_url=None,
        stop_preview=publisher.request_stop,
    )
    assert admission.acquire(object(), role="motion", shared_url=selected.input_url)
    output = tmp_path / "event.mp4"
    try:
        assert not isinstance(publisher.ensure_active(), LivePublisherStartRefusal)
        hold = helper.with_suffix(".hold-preview")
        hold.touch()
        publisher.request_stop()
        assert recording.start(output, tmp_path / "event.log") is None
        assert "start_recording" not in commands(helper)

        # When: The prior preview finally confirms closure or its process is reaped.
        if owner_died:
            session.shutdown()
        else:
            hold.unlink()
        handle = recording.start(output, tmp_path / "event.log")

        # Then: A writer can start without any viewer issuing a new activation.
        assert handle is not None
        assert recording.stop(handle, output)
        assert commands(helper).count("start") == 2
    finally:
        publisher.shutdown()
        session.shutdown()


def test_cancelled_preview_cannot_reacquire_an_input_during_isolated_retry(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Given: The helper rejects its shared input and pauses just before opening its replacement.
    helper = helper_script(tmp_path, "reject_native_preview")
    config = WebRTCPreviewConfig(helper_path=str(helper), advertised_ip="127.0.0.1")
    session = SharedMediaSession(helper_path=str(helper), preview_config=config)
    entering_retry, resume = Event(), Event()
    acquisitions: list[bool] = []

    class ObservedAdmission(CameraSessionAdmission):
        def acquire(
            self,
            owner: object,
            *,
            role: Literal["motion", "recording", "preview", "inspection"],
            shared_url: str | None = None,
            fallback: bool = False,
        ) -> bool:
            acquisitions.append(fallback)
            return super().acquire(owner, role=role, shared_url=shared_url, fallback=fallback)

    class PauseAtFallback(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if getattr(record, "event_type", None) == "preview_backend_fallback":
                entering_retry.set()
                assert resume.wait(timeout=3)

    logger = logging.getLogger("homesec.sources.rtsp.webrtc_publisher")
    caplog.set_level(logging.INFO, logger=logger.name)
    pause = PauseAtFallback()
    logger.addHandler(pause)
    publisher = preview(session, config, ObservedAdmission())
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            activation = pool.submit(publisher.ensure_active)
            assert entering_retry.wait(timeout=3)
            try:
                # When: The source cancels preview after shared detach but before fallback admission.
                publisher.request_stop()
            finally:
                resume.set()

            # Then: Only the original shared attach requested a connection.
            assert isinstance(activation.result(timeout=3), LivePublisherStartRefusal)
            assert acquisitions == [False]
            assert commands(helper).count("start") == 1
    finally:
        resume.set()
        logger.removeHandler(pause)
        publisher.shutdown()
        session.shutdown()


def test_failed_separate_writer_keeps_the_shared_input_retryable(tmp_path: Path) -> None:
    # Given: Both a shared admission and its separate replacement encounter a transient error.
    helper = helper_script(tmp_path)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    recording = recorder(session, helper)
    blocked = helper.with_suffix(".reject-recording")
    blocked.touch()
    try:
        assert recording.start(tmp_path / "first.mp4", tmp_path / "first.log") is None
        starts = [
            record["pid"]
            for record in requests(helper)
            if record["request"]["command"] == "start_recording"
        ]
        assert len(starts) == 2
        assert starts[0] != starts[1]

        # When: The camera recovers and the next recording starts.
        blocked.unlink()
        output = tmp_path / "second.mp4"
        recovered = recording.start(output, tmp_path / "second.log")

        # Then: The retry attaches to the original shared input and produces a finished clip.
        assert recovered is not None and recovered.pid == starts[0]
        assert recording.stop(recovered, output)
    finally:
        session.shutdown()


@pytest.mark.parametrize(
    ("mode", "readiness_poll", "frame_timeout_s", "slots"),
    [
        ("delayed_first_frame", False, 0.04, 1),
        ("delayed_first_frame", True, 0.04, 1),
        ("slow_first_observation", False, 5.0, 1),
        ("delayed_first_frame", False, 0.04, 2),
        ("delayed_first_frame", True, 0.04, 2),
    ],
    ids=["late-keyframe", "reconnect", "slow-detection", "shared-pre-roll", "shared-reconnect"],
)
def test_late_first_frame_keeps_the_recording_input_warm(
    tmp_path: Path, mode: str, readiness_poll: bool, frame_timeout_s: float, slots: int
) -> None:
    # Given: A camera with a slow first frame and optionally a spare session for preview.
    helper = helper_script(tmp_path, mode)
    session = SharedMediaSession(helper_path=str(helper), preview_config=None)
    url = profile().input_url
    admission = CameraSessionAdmission()
    admission.configure(
        limit=None,
        validated_sessions=slots,
        motion_shared_url=url,
        recording_shared_url=url,
        stop_preview=lambda: None,
    )
    motion_input = build_motion_input(
        pixel_threshold=47,
        min_changed_pct=30.0,
        blur_kernel=7,
        recording_sensitivity_factor=2.0,
        frame_queue_size=3,
        rtsp_connect_timeout_s=0.3,
        rtsp_io_timeout_s=0.3,
        hwaccel_active=False,
        helper_path=str(helper),
        on_frame=lambda: None,
        helper_factory=session.motion_client,
        admission=admission,
    )
    recording = recorder(session, helper, admission)
    if slots == 2:
        selected = profile("pcm_alaw", "aac").model_copy(update={"timestamp_mode": "wallclock"})
        recording.configure_profile(
            selected, video_codec="h264", audio_codec="pcm_alaw", shared_pre_roll=True
        )
        session.configure_pre_roll(selected, 5.0)
    output = tmp_path / "motion.mp4"
    try:
        # When: The camera delivers a late first frame on the original subscription.
        motion_input.start(url)
        if readiness_poll:
            assert motion_input.discard_frame(frame_timeout_s)
        else:
            observed = motion_input.read_motion(frame_timeout_s, threshold=10.0)
            assert observed is not None and observed.motion
        handle = recording.start(output, tmp_path / "motion.log")

        # Then: The recorder joins the original helper without replacing its warming input.
        assert handle is not None and recording.stop(handle, output)
        assert commands(helper).count("start_motion") == 1
        assert "stop_motion" not in commands(helper)
        assert len({request["pid"] for request in requests(helper)}) == 1
    finally:
        motion_input.stop()
        session.shutdown()
