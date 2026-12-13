"""Tests for RTSP startup preflight orchestration."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from homesec.sources.rtsp.discovery import CameraProbeResult, ProbeStreamInfo
from homesec.sources.rtsp.helper_client import HelperClient, HelperError
from homesec.sources.rtsp.inspection import InspectionGroup, InspectionRole
from homesec.sources.rtsp.preflight import (
    ConcurrentStreamOpenResult,
    PreflightError,
    RecordingValidationResult,
    RecordingValidationSignals,
    RTSPStartupPreflight,
)
from homesec.sources.rtsp.recording_profile import RecordingProfile
from tests.homesec.inspection_helpers import inspection_helper, inspection_requests


class _FakeDiscovery:
    def __init__(self, streams: list[ProbeStreamInfo]) -> None:
        self._streams = streams
        self.last_candidate_urls: list[str] = []

    def probe(self, *, camera_key: str, candidate_urls: list[str]) -> CameraProbeResult:
        self.last_candidate_urls = list(candidate_urls)
        streams = [stream for stream in self._streams if stream.url in candidate_urls]
        return CameraProbeResult(
            camera_key=camera_key,
            streams=streams,
            attempted_urls=candidate_urls,
            duration_ms=12,
        )


def test_preflight_selects_low_motion_and_high_recording_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preflight should pick the cheapest stream for motion and best stream for recording."""
    # Given: two viable streams with different resolutions
    streams = [
        ProbeStreamInfo(
            url="rtsp://cam/high",
            video_codec="h264",
            audio_codec="aac",
            width=1920,
            height=1080,
            fps=20.0,
            fps_raw="20/1",
            probe_ok=True,
        ),
        ProbeStreamInfo(
            url="rtsp://cam/low",
            video_codec="h264",
            audio_codec="aac",
            width=640,
            height=360,
            fps=10.0,
            fps_raw="10/1",
            probe_ok=True,
        ),
    ]
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2.0,
        rtsp_io_timeout_s=2.0,
        discovery=_FakeDiscovery(streams),
    )

    def _validate_profile(_profile: RecordingProfile) -> RecordingValidationResult:
        return RecordingValidationResult(ok=True)

    monkeypatch.setattr(preflight, "_validate_recording_profile", _validate_profile)
    monkeypatch.setattr(
        preflight,
        "_validate_concurrent_stream_opens",
        lambda _roles: ConcurrentStreamOpenResult.SUPPORTED,
    )

    # When: running startup preflight
    outcome = preflight.run(
        camera_name="garage",
        primary_rtsp_url="rtsp://cam/high",
        detect_rtsp_url="rtsp://cam/low",
    )

    # Then: motion uses low stream while recording uses high stream
    assert not isinstance(outcome, PreflightError)
    assert outcome.motion_profile.input_url == "rtsp://cam/low"
    assert outcome.recording_profile.input_url == "rtsp://cam/high"
    assert outcome.diagnostics.session_mode == "dual_stream"


@pytest.mark.parametrize(
    ("prefer_shared_main", "sharing_available", "video_codec", "expect_shared"),
    [
        (True, True, "h264", True),
        (True, False, "h264", False),
        (True, True, "hevc", False),
        (False, True, "h264", False),
    ],
)
def test_shared_main_preference_requires_a_shareable_recording_and_source(
    tmp_path: Path,
    prefer_shared_main: bool,
    sharing_available: bool,
    video_codec: str,
    expect_shared: bool,
) -> None:
    # Given: the best recording input differs from the configured primary URL.
    main = "rtsp://camera/main"
    sub = "rtsp://camera/sub"
    streams = [
        ProbeStreamInfo(url=sub, video_codec="h264", width=320, height=180, probe_ok=True),
        ProbeStreamInfo(url=main, video_codec=video_codec, width=1280, height=720, probe_ok=True),
    ]
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2,
        rtsp_io_timeout_s=2,
        discovery=_FakeDiscovery(streams),
        helper_path=str(inspection_helper(tmp_path)),
    )
    hardware_checks: list[str] = []

    def shared_media() -> bool:
        hardware_checks.append("detect")
        return sharing_available

    # When: setup checks whether motion can keep the negotiated recording stream open.
    outcome = preflight.run(
        camera_name="test",
        primary_rtsp_url=sub,
        detect_rtsp_url=main,
        shared_media=shared_media,
        prefer_shared_main=prefer_shared_main,
    )

    # Then: only an eligible preference spends a hardware check and joins the main input.
    assert not isinstance(outcome, PreflightError)
    assert hardware_checks == (["detect"] if prefer_shared_main and video_codec == "h264" else [])
    assert outcome.recording_profile.input_url == main
    assert outcome.motion_profile.input_url == (main if expect_shared else sub)
    assert outcome.diagnostics.selected_motion_url == outcome.motion_profile.input_url
    assert outcome.diagnostics.session_mode == ("single_stream" if expect_shared else "dual_stream")
    assert outcome.diagnostics.validated_sessions == (1 if expect_shared else 2)
    overlaps = [
        r["roles"] for r in inspection_requests(tmp_path) if r["command"] == "inspect_overlap"
    ]
    assert [[r["rtsp_url"] for r in roles] for roles in overlaps] == (
        [[main]] if expect_shared else [[sub, main]]
    )


@pytest.mark.parametrize(
    ("audio_codec", "unstable", "capable", "enabled", "expected_audio", "single"),
    [
        ("pcm_alaw", True, True, True, "aac", True),
        ("pcm_mulaw", False, True, True, "aac", True),
        ("aac", True, True, True, "copy", True),
        (None, True, True, True, "none", True),
        ("opus", True, True, True, "aac", False),
        ("pcm_alaw", True, False, True, "aac", False),
        ("pcm_alaw", True, True, False, "aac", False),
    ],
)
def test_shared_pre_roll_preserves_negotiated_clock_and_audio(
    tmp_path: Path,
    audio_codec: str | None,
    unstable: bool,
    capable: bool,
    enabled: bool,
    expected_audio: str,
    single: bool,
) -> None:
    # Given: A main stream, a smaller substream and a camera with measured timestamp behavior.
    main = "rtsp://camera/stream1"
    sub = "rtsp://camera/stream2"
    helper = inspection_helper(
        tmp_path,
        wallclock_aac_pre_roll=capable,
        behavior=(
            "if command == 'inspect_metadata':\n"
            "    width = 2560 if request['rtsp_url'].endswith('/stream1') else 320\n"
            f"    inspection = dict(kind='metadata',video_codec='h264',audio_codec={audio_codec!r},"
            "width=width,height=240)\n"
            "if command == 'inspect_recording':\n"
            "    pathlib.Path(request['output_path']).write_bytes(b'media')\n"
            f"    jitter = 8 if {unstable!r} and request['timestamp_mode'] == 'stream' else 0\n"
            "    inspection = dict(kind='recording',finalized=True,video_packets=5,audio_packets=3,"
            "output_bytes=5,signals=dict(non_monotonic_dts=jitter))"
        ),
    )
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2, rtsp_io_timeout_s=2, helper_path=str(helper)
    )

    # When: Preflight selects capture inputs and checks whether a viewer needs another session.
    outcome = preflight.run(
        camera_name="test",
        primary_rtsp_url=main,
        detect_rtsp_url=sub,
        preview_rtsp_url=main,
        shared_media=True,
        shared_preview=True,
        prefer_shared_main=enabled,
    )

    # Then: Only a supported main input joins all consumers on the negotiated recording clock.
    assert not isinstance(outcome, PreflightError)
    clock = "wallclock" if unstable else "stream"
    assert outcome.recording_profile.timestamp_mode == clock
    assert outcome.recording_profile.audio_mode == expected_audio
    assert outcome.motion_profile.input_url == (main if single else sub)
    assert outcome.diagnostics.session_mode == ("single_stream" if single else "dual_stream")
    overlaps = [
        r["roles"] for r in inspection_requests(tmp_path) if r["command"] == "inspect_overlap"
    ]
    assert [[r["role"] for r in roles] for roles in overlaps] == (
        [["motion"]] if single else [["motion", "recording"], ["motion", "recording", "preview"]]
    )
    assert overlaps[0][0]["timestamp_mode"] == (clock if single else "stream")
    if not single:
        assert all(roles[1]["timestamp_mode"] == clock for roles in overlaps)


@pytest.mark.parametrize("wallclock", [False, True])
def test_shared_main_motion_decode_failure_retries_substream_and_keeps_recording(
    tmp_path: Path,
    wallclock: bool,
) -> None:
    # Given: the shared main input provides packets but no decoded motion frames.
    main = "rtsp://camera/main"
    sub = "rtsp://camera/sub"
    helper = inspection_helper(
        tmp_path,
        behavior=(
            "if command == 'inspect_metadata':\n"
            "    width = 320 if request['rtsp_url'].endswith('/sub') else 1280\n"
            "    inspection = dict(kind='metadata',video_codec='h264',width=width,height=720)\n"
            "if command == 'inspect_recording':\n"
            "    pathlib.Path(request['output_path']).write_bytes(b'media')\n"
            f"    jitter = 8 if {wallclock!r} and request['timestamp_mode'] == 'stream' else 0\n"
            "    inspection = dict(kind='recording',finalized=True,video_packets=5,"
            "audio_packets=0,output_bytes=5,signals=dict(non_monotonic_dts=jitter))\n"
            "if command == 'inspect_overlap':\n"
            "    roles = [dict(role=r['role'],ok=True,video_packets=5,"
            "frames_decoded=0 if r['rtsp_url'].endswith('/main') else 5) "
            "for r in request['roles']]\n"
            "    inspection = dict(kind='overlap',status='supported',roles=roles)"
        ),
    )
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2, rtsp_io_timeout_s=2, helper_path=str(helper)
    )

    # When: motion prefers the recording input and preview can share it.
    outcome = preflight.run(
        camera_name="test",
        primary_rtsp_url=main,
        detect_rtsp_url=sub,
        shared_media=True,
        prefer_shared_main=True,
        preview_rtsp_url=main,
        shared_preview=True,
    )

    # Then: the verified alternative supplies the session plan for capture and preview.
    assert not isinstance(outcome, PreflightError)
    assert outcome.motion_profile.input_url == outcome.diagnostics.selected_motion_url == sub
    assert outcome.recording_profile.input_url == main
    assert outcome.diagnostics.session_mode == "dual_stream"
    assert outcome.diagnostics.validated_sessions == 2
    assert outcome.diagnostics.session_limit is None
    assert outcome.concurrent_preview_supported is None
    overlaps = [
        r["roles"] for r in inspection_requests(tmp_path) if r["command"] == "inspect_overlap"
    ]
    clock = "wallclock" if wallclock else "stream"
    motion = (sub, "decode", "stream")
    recording = (main, "metadata", clock)
    preview = (main, "decode", "stream")
    # With separate wall-clock recording the viewer needs its own camera connection.
    assert [
        [(r["rtsp_url"], r["kind"], r["timestamp_mode"]) for r in roles] for roles in overlaps
    ] == [
        [(main, "decode", clock)],
        [motion, recording],
        [motion, recording, preview] if wallclock else [motion, preview],
    ]


def test_preflight_retries_on_main_and_reports_independent_opens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A common URL can still need two independent connections."""
    # Given: dual-stream validation fails but single-stream succeeds
    streams = [
        ProbeStreamInfo(
            url="rtsp://cam/high",
            video_codec="h264",
            audio_codec="aac",
            width=1920,
            height=1080,
            fps=20.0,
            fps_raw="20/1",
            probe_ok=True,
        ),
        ProbeStreamInfo(
            url="rtsp://cam/low",
            video_codec="h264",
            audio_codec="aac",
            width=640,
            height=360,
            fps=10.0,
            fps_raw="10/1",
            probe_ok=True,
        ),
    ]
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2.0,
        rtsp_io_timeout_s=2.0,
        discovery=_FakeDiscovery(streams),
    )

    def _validate_profile(_profile: RecordingProfile) -> RecordingValidationResult:
        return RecordingValidationResult(ok=True)

    call_count = 0

    def _validate_session(_roles: list[InspectionRole]) -> ConcurrentStreamOpenResult:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ConcurrentStreamOpenResult.SESSION_LIMIT
        return ConcurrentStreamOpenResult.SUPPORTED

    monkeypatch.setattr(preflight, "_validate_recording_profile", _validate_profile)
    monkeypatch.setattr(preflight, "_validate_concurrent_stream_opens", _validate_session)

    # When: running startup preflight
    outcome = preflight.run(
        camera_name="garage",
        primary_rtsp_url="rtsp://cam/high",
        detect_rtsp_url="rtsp://cam/low",
    )

    # Then: both roles use the main URL and still need two camera opens.
    assert not isinstance(outcome, PreflightError)
    assert outcome.motion_profile.input_url == outcome.recording_profile.input_url
    assert outcome.diagnostics.session_mode == "dual_stream"


@pytest.mark.parametrize(
    ("capacity", "use_substream", "shared_preview", "video_codec", "sizes", "can_preview", "limit"),
    [
        (1, False, True, "h264", [1, 1], True, None),
        (1, True, True, "h264", [2, 1, 1], True, 1),
        (2, True, True, "h264", [2, 2], True, None),
        (2, True, False, "h264", [2, 3], False, 2),
        (2, False, True, "hevc", [2, 2], True, None),
    ],
)
def test_preflight_checks_actual_camera_inputs(
    tmp_path: Path,
    capacity: int,
    use_substream: bool,
    shared_preview: bool,
    video_codec: str,
    sizes: list[int],
    can_preview: bool,
    limit: int | None,
) -> None:
    # Given: a native peer reports working streams and rejects opens above camera capacity.
    main = "rtsp://camera/main"
    sub = "rtsp://camera/sub" if use_substream else main
    helper = inspection_helper(
        tmp_path,
        behavior=(
            "if command == 'inspect_metadata':\n"
            "    width = 320 if request['rtsp_url'].endswith('/sub') else 1280\n"
            f"    inspection = dict(kind='metadata',video_codec={video_codec!r},"
            "audio_codec='aac',width=width,height=720,fps=15)\n"
            f"if command == 'inspect_overlap' and len(request['roles']) > {capacity}:"
            " error = 'session_limit'"
        ),
    )
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2, rtsp_io_timeout_s=2, helper_path=str(helper)
    )

    # When: recording and audio-enabled preview negotiate sharing on the selected inputs.
    outcome = preflight.run(
        camera_name="test",
        primary_rtsp_url=main,
        detect_rtsp_url=sub,
        preview_rtsp_url=main,
        shared_media=True,
        shared_preview=shared_preview,
        preview_audio_enabled=True,
    )

    # Then: preflight counts physical inputs, carries stream evidence, and preserves recording.
    assert not isinstance(outcome, PreflightError)
    assert outcome.concurrent_preview_supported is can_preview
    assert outcome.diagnostics.session_limit == limit
    assert outcome.recording_profile.audio_mode == "copy"
    assert outcome.motion_profile.input_url == (main if capacity == 1 else sub)
    overlap = [
        r["roles"] for r in inspection_requests(tmp_path) if r["command"] == "inspect_overlap"
    ]
    assert [len(roles) for roles in overlap] == sizes
    if can_preview:
        assert any(r["rtsp_url"] == main and r["audio_mode"] == "copy" for r in overlap[-1])


def test_shared_preview_requires_evidence_for_a_discovered_audio_track(
    tmp_path: Path,
) -> None:
    # Given: a discovered H.264/AAC camera whose overlap inspection returns video only.
    helper = inspection_helper(
        tmp_path,
        behavior=(
            "if command == 'inspect_metadata':"
            " inspection = dict(kind='metadata', video_codec='h264', audio_codec='aac', width=1280, height=720)\n"
            "if command == 'inspect_overlap':"
            " inspection = dict(kind='overlap', status='supported', roles=["
            "dict(role=r['role'],ok=True,frames_decoded=5,audio_packets=0) for r in request['roles']])"
        ),
    )
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2, rtsp_io_timeout_s=2, helper_path=str(helper)
    )

    # When: preview asks for audio on the same input used for motion and recording.
    outcome = preflight.run(
        camera_name="test",
        primary_rtsp_url="rtsp://camera/live",
        detect_rtsp_url="rtsp://camera/live",
        preview_rtsp_url="rtsp://camera/live",
        preview_audio_enabled=True,
        shared_media=True,
        shared_preview=True,
    )

    # Then: capture is viable, but the missing media cannot prove preview or a camera limit.
    assert not isinstance(outcome, PreflightError)
    assert outcome.concurrent_preview_supported is None
    assert outcome.diagnostics.validated_sessions == 1
    assert outcome.diagnostics.session_limit is None


@pytest.mark.parametrize(
    ("status", "error", "ok"),
    [
        ("supported", None, True),
        ("failed", "timeout", False),
        ("session_limit", "connection_failed", False),
    ],
)
def test_failed_required_capture_evidence_cannot_trigger_session_limit_defaults(
    tmp_path: Path, status: str, error: str | None, ok: bool
) -> None:
    # Given: capture negotiation succeeds, but a required input has no decoded frames
    # or the reported capacity status lacks a matching per-input refusal.
    helper = inspection_helper(
        tmp_path,
        behavior=(
            f"if command == 'inspect_overlap': inspection = dict(kind='overlap', status={status!r},"
            f"roles=[dict(role=r['role'],ok={ok!r},error_code={error!r},frames_decoded=0,"
            "video_packets=3) for r in request['roles']])"
        ),
    )
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2, rtsp_io_timeout_s=2, helper_path=str(helper)
    )

    # When: the source checks its required motion and recording inputs.
    outcome = preflight.run(
        camera_name="test",
        primary_rtsp_url="rtsp://camera/live",
        detect_rtsp_url="rtsp://camera/live",
    )

    # Then: startup retries validation instead of discarding the negotiated recording profile.
    assert isinstance(outcome, PreflightError)
    assert outcome.stage == "session_validation"
    assert outcome.diagnostics is not None
    assert outcome.diagnostics.session_limit is None
    assert outcome.diagnostics.validated_sessions == 0
    assert outcome.diagnostics.selected_recording_profile == "mp4:v=copy:a=copy"


def test_capacity_denial_for_required_independent_capture_retains_evidence(tmp_path: Path) -> None:
    # Given: a one-session H.264 camera and a configuration that needs independent inputs.
    helper = inspection_helper(
        tmp_path,
        behavior=(
            "if command == 'inspect_metadata':"
            " inspection = dict(kind='metadata', video_codec='h264', audio_codec='aac', width=1280, height=720)\n"
            "if command == 'inspect_overlap' and len(request['roles']) > 1: error = 'session_limit'"
        ),
    )
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2, rtsp_io_timeout_s=2, helper_path=str(helper)
    )

    # When: capture is checked without a shared native helper.
    outcome = preflight.run(
        camera_name="test",
        primary_rtsp_url="rtsp://camera/live",
        detect_rtsp_url="rtsp://camera/live",
    )

    # Then: the source receives the refusal and discovery evidence to avoid an unsafe retry.
    assert isinstance(outcome, PreflightError)
    assert outcome.stage == "session_limit"
    assert outcome.diagnostics is not None
    assert outcome.diagnostics.session_limit == 1
    assert outcome.diagnostics.probes[0].audio_codec == "aac"


def test_wallclock_writer_keeps_separate_input_while_preview_shares_motion(tmp_path: Path) -> None:
    # Given: a native H.264 camera whose stream clock requires a wall-clock recording input.
    helper = inspection_helper(
        tmp_path,
        behavior=(
            "if command == 'inspect_metadata':"
            " inspection = dict(kind='metadata',video_codec='h264',audio_codec='aac',width=1280,height=720)\n"
            "if command == 'inspect_recording':\n"
            "    pathlib.Path(request['output_path']).write_bytes(b'media')\n"
            "    jitter = 0 if request['timestamp_mode'] == 'wallclock' else 8\n"
            "    inspection = dict(kind='recording',finalized=True,video_packets=5,audio_packets=3,"
            "output_bytes=5,signals=dict(non_monotonic_dts=jitter))"
        ),
    )
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2, rtsp_io_timeout_s=2, helper_path=str(helper)
    )
    url = "rtsp://camera/live"

    # When: all three consumers select the same URL and run on a sharing-capable source.
    outcome = preflight.run(
        camera_name="test",
        primary_rtsp_url=url,
        detect_rtsp_url=url,
        preview_rtsp_url=url,
        shared_media=True,
        shared_preview=True,
        preview_audio_enabled=True,
    )

    # Then: the preview joins motion while the writer keeps its independent demux clock.
    assert not isinstance(outcome, PreflightError)
    assert outcome.recording_profile.timestamp_mode == "wallclock"
    assert outcome.concurrent_preview_supported is True
    overlap = [
        r["roles"] for r in inspection_requests(tmp_path) if r["command"] == "inspect_overlap"
    ]
    assert [[role["role"] for role in roles] for roles in overlap] == [
        ["motion", "recording"],
        ["motion", "recording"],
    ]
    assert overlap[-1][0]["audio_mode"] == "copy"


def test_no_preview_request_validates_only_capture(tmp_path: Path) -> None:
    # Given: preview during recording was not requested.
    helper = inspection_helper(tmp_path)
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2, rtsp_io_timeout_s=2, helper_path=str(helper)
    )

    # When: the source runs its startup checks.
    outcome = preflight.run(
        camera_name="test",
        primary_rtsp_url="rtsp://camera/live",
        detect_rtsp_url="rtsp://camera/live",
    )

    # Then: no preview role was tested and the policy remains unclassified.
    assert not isinstance(outcome, PreflightError)
    assert outcome.concurrent_preview_supported is None
    overlap = [
        r["roles"] for r in inspection_requests(tmp_path) if r["command"] == "inspect_overlap"
    ]
    assert [[role["role"] for role in roles] for roles in overlap] == [["motion", "recording"]]


def test_preflight_returns_negotiation_error_for_unusable_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preflight should fail with negotiation error when all recording profiles fail."""
    # Given: one viable garage-style stream with pcm_alaw audio
    streams = [
        ProbeStreamInfo(
            url="rtsp://cam/garage",
            video_codec="h264",
            audio_codec="pcm_alaw",
            width=1280,
            height=720,
            fps=15.0,
            fps_raw="15/1",
            probe_ok=True,
        ),
    ]
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2.0,
        rtsp_io_timeout_s=2.0,
        discovery=_FakeDiscovery(streams),
    )

    def _validate_profile(_profile: RecordingProfile) -> RecordingValidationResult:
        return RecordingValidationResult(ok=False, error="simulated ffmpeg failure")

    monkeypatch.setattr(preflight, "_validate_recording_profile", _validate_profile)

    # When: running startup preflight
    outcome = preflight.run(
        camera_name="garage",
        primary_rtsp_url="rtsp://cam/garage",
        detect_rtsp_url="rtsp://cam/garage",
    )

    # Then: a typed preflight negotiation error is returned
    assert isinstance(outcome, PreflightError)
    assert outcome.stage == "negotiation"
    assert outcome.diagnostics is not None
    assert outcome.diagnostics.negotiation_attempts == ["mp4:v=copy:a=aac", "mp4:v=copy:a=none"]


def test_preflight_discovers_stream2_candidate_from_stream1_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preflight should probe /stream2 when configured with only /stream1."""
    # Given: discovery metadata for stream1 (high) and stream2 (low)
    streams = [
        ProbeStreamInfo(
            url="rtsp://cam/stream1",
            video_codec="h264",
            audio_codec="aac",
            width=1920,
            height=1080,
            fps=20.0,
            fps_raw="20/1",
            probe_ok=True,
        ),
        ProbeStreamInfo(
            url="rtsp://cam/stream2",
            video_codec="h264",
            audio_codec="aac",
            width=640,
            height=360,
            fps=10.0,
            fps_raw="10/1",
            probe_ok=True,
        ),
    ]
    fake_discovery = _FakeDiscovery(streams)
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2.0,
        rtsp_io_timeout_s=2.0,
        discovery=fake_discovery,
    )

    def _validate_profile(_profile: RecordingProfile) -> RecordingValidationResult:
        return RecordingValidationResult(ok=True)

    monkeypatch.setattr(preflight, "_validate_recording_profile", _validate_profile)
    monkeypatch.setattr(
        preflight,
        "_validate_concurrent_stream_opens",
        lambda _roles: ConcurrentStreamOpenResult.SUPPORTED,
    )

    # When: running startup preflight with only stream1 configured
    outcome = preflight.run(
        camera_name="garage",
        primary_rtsp_url="rtsp://cam/stream1",
        detect_rtsp_url="rtsp://cam/stream1",
    )

    # Then: stream2 is probed and selected for motion while stream1 stays for recording
    assert not isinstance(outcome, PreflightError)
    assert "rtsp://cam/stream2" in fake_discovery.last_candidate_urls
    assert outcome.motion_profile.input_url == "rtsp://cam/stream2"
    assert outcome.recording_profile.input_url == "rtsp://cam/stream1"


def test_preflight_enables_wallclock_timestamps_when_baseline_is_unstable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preflight should lock wallclock timestamps when validation shows DTS instability."""
    # Given: one viable stream with baseline timing instability warnings
    streams = [
        ProbeStreamInfo(
            url="rtsp://cam/high",
            video_codec="h264",
            audio_codec="aac",
            width=1920,
            height=1080,
            fps=20.0,
            fps_raw="20/1",
            probe_ok=True,
        ),
    ]
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2.0,
        rtsp_io_timeout_s=2.0,
        discovery=_FakeDiscovery(streams),
    )

    def _validate_profile(profile: RecordingProfile) -> RecordingValidationResult:
        if profile.timestamp_mode == "wallclock":
            return RecordingValidationResult(
                ok=True,
                signals=RecordingValidationSignals(
                    non_monotonic_dts=1,
                    queue_input_backward=0,
                    dts_discontinuity=0,
                ),
            )
        return RecordingValidationResult(
            ok=True,
            signals=RecordingValidationSignals(
                non_monotonic_dts=20,
                queue_input_backward=2,
                dts_discontinuity=0,
            ),
        )

    monkeypatch.setattr(preflight, "_validate_recording_profile", _validate_profile)
    monkeypatch.setattr(
        preflight,
        "_validate_concurrent_stream_opens",
        lambda _roles: ConcurrentStreamOpenResult.SUPPORTED,
    )

    # When: running startup preflight
    outcome = preflight.run(
        camera_name="garage",
        primary_rtsp_url="rtsp://cam/high",
        detect_rtsp_url="rtsp://cam/high",
    )

    # Then: wallclock timestamps are enabled for recording
    assert not isinstance(outcome, PreflightError)
    assert outcome.recording_profile.timestamp_mode == "wallclock"
    assert outcome.diagnostics.selected_recording_profile == "mp4:v=copy:a=copy:ts=wallclock"
    assert "mp4:v=copy:a=copy:ts=wallclock" in outcome.diagnostics.negotiation_attempts


def test_native_trials_and_overlap_preserve_independent_roles(tmp_path: Path) -> None:
    # Given: an executable native protocol peer and equal URLs for checked roles
    helper = inspection_helper(tmp_path)
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2, rtsp_io_timeout_s=2, helper_path=str(helper)
    )
    # When: recording and preview negotiation succeeds
    outcome = preflight.run(
        camera_name="test",
        primary_rtsp_url="rtsp://camera/live",
        detect_rtsp_url="rtsp://camera/live",
        preview_rtsp_url="rtsp://camera/live",
        preview_probe_rtsp_url="rtsp://camera/live",
        preview_audio_enabled=True,
    )
    # Then: no URL equality collapses conservative independent checks and trials are removed
    assert not isinstance(outcome, PreflightError)
    assert outcome.recording_profile.audio_mode == "copy"
    requests = inspection_requests(tmp_path)
    overlap = [request for request in requests if request["command"] == "inspect_overlap"]
    assert [len(request["roles"]) for request in overlap] == [2, 3, 3]
    assert all(request["duration_s"] == request["overlap_s"] == 1.0 for request in overlap)
    assert overlap[1]["roles"][2]["kind"] == "metadata"
    assert overlap[2]["roles"][2]["audio_mode"] == "copy"
    for request in requests:
        if request["command"] == "inspect_recording":
            assert request["duration_s"] == 2.0
            assert not Path(request["output_path"]).exists()


def test_failed_preflight_reap_keeps_the_trial_until_the_owner_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A helper holding the trial open and a supervisor whose first stop fails.
    helper = inspection_helper(
        tmp_path,
        behavior=(
            "if command == 'inspect_recording':\n"
            "    writer = open(request['output_path'], 'wb')\n"
            "    writer.write(b'active-writer')\n"
            "    writer.flush()\n"
            "    print(json.dumps(dict(request_id=request['request_id'],ok=True,"
            "inspection=dict(kind='metadata',video_codec='h264',width=160,height=120))),flush=True)\n"
            "    while True: time.sleep(.01)"
        ),
    )
    inspector = InspectionGroup(helper_path=str(helper), total_timeout_s=4)
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=1, rtsp_io_timeout_s=1, inspection=inspector
    )
    original_stop = HelperClient.stop
    stop_attempts = 0

    def fail_first_stop(self: HelperClient, *, timeout_s: float | None = None) -> None:
        nonlocal stop_attempts
        stop_attempts += 1
        if stop_attempts == 1:
            raise HelperError("Synthetic supervisor failure")
        original_stop(self, timeout_s=timeout_s)

    monkeypatch.setattr(HelperClient, "stop", fail_first_stop)
    try:
        # When: Preflight rejects the invalid evidence and cannot yet reap the peer.
        outcome = preflight.run(
            camera_name="test",
            primary_rtsp_url="rtsp://camera/live",
            detect_rtsp_url="rtsp://camera/live",
        )
        # Then: Failure aborts negotiation and the trial remains until explicit teardown.
        assert isinstance(outcome, PreflightError)
        assert outcome.stage == "inspection"
        assert outcome.message == "Native inspection: cleanup_failed"
        trials = [r for r in inspection_requests(tmp_path) if r["command"] == "inspect_recording"]
        (request,) = trials
        target = Path(str(request["output_path"]))
        assert target.exists()
    finally:
        inspector.close()
    assert not target.parent.exists()


def test_preflight_retry_reaps_and_replaces_its_failed_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A successful inspection whose first attempt to reap the helper fails.
    helper = inspection_helper(tmp_path)
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=1, rtsp_io_timeout_s=1, helper_path=str(helper)
    )
    original_stop = HelperClient.stop
    stop_attempts = 0

    def fail_first_stop(self: HelperClient, *, timeout_s: float | None = None) -> None:
        nonlocal stop_attempts
        stop_attempts += 1
        if stop_attempts == 1:
            raise HelperError("Synthetic supervisor failure")
        original_stop(self, timeout_s=timeout_s)

    monkeypatch.setattr(HelperClient, "stop", fail_first_stop)
    first = preflight.run(
        camera_name="test",
        primary_rtsp_url="rtsp://camera/live",
        detect_rtsp_url="rtsp://camera/live",
    )
    assert isinstance(first, PreflightError)
    assert first.message == "Native inspection: cleanup_failed"

    # When: The runtime retries startup preflight on the same instance.
    second = preflight.run(
        camera_name="test",
        primary_rtsp_url="rtsp://camera/live",
        detect_rtsp_url="rtsp://camera/live",
    )

    # Then: The failed owner is reaped before a fresh helper can open the camera.
    assert not isinstance(second, PreflightError)
    requests = inspection_requests(tmp_path)
    assert [request["command"] for request in requests] == [
        "inspect_metadata",
        "inspect_recording",
        "inspect_overlap",
        "stop",
        "inspect_metadata",
        "inspect_recording",
        "inspect_overlap",
        "stop",
    ]
    assert stop_attempts == 3


def test_native_missing_aac_capability_cannot_silently_remove_audio(tmp_path: Path) -> None:
    # Given: conversion support is missing in the linked build
    helper = inspection_helper(
        tmp_path,
        behavior="if command == 'inspect_recording': error = 'local_capability_unavailable'",
    )
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2, rtsp_io_timeout_s=2, helper_path=str(helper)
    )
    # When: preflight attempts audio negotiation
    outcome = preflight.run(
        camera_name="test",
        primary_rtsp_url="rtsp://camera/live",
        detect_rtsp_url="rtsp://camera/live",
    )
    # Then: this is an explicit local delivery failure, with no silent candidate attempted
    assert isinstance(outcome, PreflightError)
    assert "local_capability_unavailable" in outcome.message
    trials = [
        request
        for request in inspection_requests(tmp_path)
        if request["command"] == "inspect_recording"
    ]
    assert len(trials) == 1
    assert trials[0]["audio_mode"] == "copy"


def test_native_header_only_trial_cannot_pass(tmp_path: Path) -> None:
    # Given: a helper reports a finalized nonempty container with no video packets
    helper = inspection_helper(
        tmp_path,
        behavior="if command == 'inspect_recording':\n    pathlib.Path(request['output_path']).write_bytes(b'header')\n    inspection = dict(kind='recording',finalized=True,video_packets=0,audio_packets=1,output_bytes=6,signals={})",
    )
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2, rtsp_io_timeout_s=2, helper_path=str(helper)
    )
    # When: negotiating recording profiles
    outcome = preflight.run(
        camera_name="test",
        primary_rtsp_url="rtsp://camera/live",
        detect_rtsp_url="rtsp://camera/live",
    )
    # Then: empty-media output is rejected despite a successful helper reply
    assert isinstance(outcome, PreflightError)
    assert outcome.stage == "negotiation"


def test_startup_budget_allows_multiple_operations_beyond_one_command_cap(tmp_path: Path) -> None:
    # Given: several healthy operations each finish within the one-second operation cap
    helper = inspection_helper(tmp_path, behavior="time.sleep(.3)")
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=1,
        rtsp_io_timeout_s=1,
        command_timeout_s=1,
        helper_path=str(helper),
    )
    # When: the finite discovery/trial/overlap plan exceeds a single operation's duration
    outcome = preflight.run(
        camera_name="test",
        primary_rtsp_url="rtsp://camera/stream1",
        detect_rtsp_url="rtsp://camera/stream2",
        preview_rtsp_url="rtsp://camera/stream1",
    )
    # Then: startup completes under the derived plan budget, preserving per-operation caps
    assert not isinstance(outcome, PreflightError)
    requests = inspection_requests(tmp_path)
    metadata = [request for request in requests if request["command"] == "inspect_metadata"]
    assert len(metadata) >= 2
    assert all(request["operation_timeout_s"] <= 1 for request in metadata)
    assert sum(request["command"] != "stop" for request in requests) * 0.3 > 1


def test_native_failed_audio_trial_retains_conversion_and_silent_order(tmp_path: Path) -> None:
    # Given: genuine camera/media profile failures rather than missing build capabilities
    helper = inspection_helper(
        tmp_path,
        behavior="if command == 'inspect_recording' and request['audio_mode'] != 'none': error = 'profile_validation_failed'",
    )
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2, rtsp_io_timeout_s=2, helper_path=str(helper)
    )
    # When: profiles are negotiated
    outcome = preflight.run(
        camera_name="test",
        primary_rtsp_url="rtsp://camera/live",
        detect_rtsp_url="rtsp://camera/live",
    )
    # Then: copy, conversion, and silent candidates retain their established ordering
    assert not isinstance(outcome, PreflightError)
    assert outcome.recording_profile.audio_mode == "none"
    assert [
        request["audio_mode"]
        for request in inspection_requests(tmp_path)
        if request["command"] == "inspect_recording"
    ] == ["copy", "aac", "none"]


@pytest.mark.parametrize("retry", ["better", "same", "failed"])
def test_native_timestamp_retry_retains_only_the_more_stable_success(
    tmp_path: Path, retry: str
) -> None:
    # Given: native packet timing signals cross the existing baseline retry threshold
    helper = inspection_helper(
        tmp_path,
        behavior=(
            "if command == 'inspect_recording':\n"
            "    pathlib.Path(request['output_path']).write_bytes(b'media')\n"
            "    wallclock = request['timestamp_mode'] == 'wallclock'\n"
            f"    if wallclock and {retry!r} == 'failed': error = 'profile_validation_failed'\n"
            "    else:\n"
            f"        score = 0 if wallclock and {retry!r} == 'better' else 8\n"
            "        inspection = dict(kind='recording',finalized=True,video_packets=5,audio_packets=3,output_bytes=5,signals=dict(non_monotonic_dts=score))"
        ),
    )
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2, rtsp_io_timeout_s=2, helper_path=str(helper)
    )
    # When: Python compares the bounded native timing evidence
    outcome = preflight.run(
        camera_name="test",
        primary_rtsp_url="rtsp://camera/live",
        detect_rtsp_url="rtsp://camera/live",
    )
    # Then: only a successful strictly better retry changes timestamp mode
    assert not isinstance(outcome, PreflightError)
    assert outcome.recording_profile.timestamp_mode == (
        "wallclock" if retry == "better" else "stream"
    )
    assert [
        request["timestamp_mode"]
        for request in inspection_requests(tmp_path)
        if request["command"] == "inspect_recording"
    ] == ["stream", "wallclock"]


@pytest.mark.parametrize(
    "failure,denied",
    [
        ("session_limit", True),
        ("authentication_failed", False),
        ("connection_failed", False),
        ("timeout", False),
    ],
)
@pytest.mark.parametrize("metadata_role", [True, False])
def test_native_overlap_only_explicit_capacity_rejection_downgrades_preview(
    tmp_path: Path, failure: str, denied: bool, metadata_role: bool
) -> None:
    # Given: the optional metadata or preview role fails during conservative overlap
    selected_role = "preview_probe" if metadata_role else "preview"
    helper = inspection_helper(
        tmp_path,
        behavior=f"if command == 'inspect_overlap' and any(role['role'] == {selected_role!r} for role in request['roles']):\n    inspection = dict(kind='overlap',status={'session_limit' if denied else 'failed'!r},roles=[dict(role=role['role'],ok=False,error_code={failure!r},frames_decoded=0,video_packets=0,audio_packets=0) for role in request['roles']])",
    )
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2, rtsp_io_timeout_s=2, helper_path=str(helper)
    )
    # When: startup classifies preview coexistence with recording
    outcome = preflight.run(
        camera_name="test",
        primary_rtsp_url="rtsp://camera/live",
        detect_rtsp_url="rtsp://camera/live",
        preview_rtsp_url="rtsp://camera/live",
        preview_probe_rtsp_url="rtsp://camera/live" if metadata_role else None,
    )
    # Then: only explicit session denial selects recording-first behavior
    assert not isinstance(outcome, PreflightError)
    assert outcome.concurrent_preview_supported is (
        False if denied else (True if metadata_role else None)
    )
    assert (outcome.concurrent_preview_downgrade_reason is not None) == denied


def test_preflight_credentials_tokens_and_private_paths_stay_outside_logs_and_argv(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: camera secrets are supplied through the private control pipe
    helper = inspection_helper(tmp_path)
    real_popen = subprocess.Popen
    args_seen: list[str] = []

    def capture(args: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
        args_seen.extend(args)
        return real_popen(args, **kwargs)

    monkeypatch.setattr("homesec.sources.rtsp.helper_client.subprocess.Popen", capture)
    url = "rtsp://secret-user:secret-password@camera/secret-path?token=secret-token"
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2, rtsp_io_timeout_s=2, helper_path=str(helper)
    )
    # When: successful native startup selects a recording profile
    with caplog.at_level("DEBUG"):
        outcome = preflight.run(camera_name="test", primary_rtsp_url=url, detect_rtsp_url=url)
    # Then: process arguments and diagnostics logs contain no camera URL fragments
    assert not isinstance(outcome, PreflightError)
    for secret in ("secret-user", "secret-password", "secret-path", "secret-token"):
        assert secret not in caplog.text
        assert secret not in " ".join(args_seen)
    assert args_seen == [str(helper), "--inspect"]


def test_native_overlap_local_capability_failure_cannot_become_session_defaults(
    tmp_path: Path,
) -> None:
    # Given: metadata/trial work, but a required overlap decoder is missing locally
    helper = inspection_helper(
        tmp_path,
        behavior="if command == 'inspect_overlap': inspection = dict(kind='overlap',status='failed',roles=[dict(role=role['role'],ok=False,error_code='local_capability_unavailable',frames_decoded=0,video_packets=0,audio_packets=0) for role in request['roles']])",
    )
    preflight = RTSPStartupPreflight(
        rtsp_connect_timeout_s=2, rtsp_io_timeout_s=2, helper_path=str(helper)
    )
    # When: native overlap validation cannot perform a required operation
    outcome = preflight.run(
        camera_name="test",
        primary_rtsp_url="rtsp://camera/live",
        detect_rtsp_url="rtsp://camera/live",
    )
    # Then: the incomplete local build is reported without a camera-capacity fallback
    assert isinstance(outcome, PreflightError)
    assert outcome.stage == "inspection"
    assert "local_capability_unavailable" in outcome.message
