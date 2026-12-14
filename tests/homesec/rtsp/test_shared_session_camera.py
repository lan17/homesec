"""Exercise startup, recording and WebRTC media against a reader-limited RTSP server."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import socket
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

import pytest
import yaml

from homesec.models.clip import Clip
from homesec.sources.rtsp.core import RTSPSource, RTSPSourceConfig
from homesec.sources.rtsp.hardware import HardwareAccelConfig, HardwareAccelDetector
from homesec.sources.rtsp.live_publisher import (
    LivePublisherRefusalReason,
    LivePublisherStartRefusal,
    LivePublisherState,
    LivePublisherStatus,
)


def _wait_for(description: str, condition: Callable[[], bool], *, timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.05)
    pytest.fail(f"Timed out waiting for {description}")


@contextmanager
def _run_process(args: list[str]) -> Iterator[None]:
    with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL) as child:
        try:
            yield
        finally:
            child.terminate()
            try:
                child.wait(timeout=4)
            except subprocess.TimeoutExpired:
                child.kill()


@pytest.mark.subprocess
@pytest.mark.parametrize(
    ("with_substream", "disable_pre_roll", "audio_codec", "port_busy", "missing_device"),
    [
        (False, False, "aac", False, False),
        (True, False, "aac", False, False),
        (True, False, "pcm_alaw", False, False),
        (True, False, "pcm_alaw", True, False),
        (True, True, "aac", False, False),
        (True, False, "pcm_alaw", False, True),
    ],
    ids=[
        "one-input",
        "shared-main-with-substream",
        "shared-g711",
        "busy-preview-port",
        "separate-motion",
        "shared-hardware-fallback",
    ],
)
def test_shared_capture_and_preview_respect_camera_reader_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_substream: bool,
    disable_pre_roll: bool,
    audio_codec: str,
    port_busy: bool,
    missing_device: bool,
    caplog: pytest.LogCaptureFixture,
    unused_tcp_port_factory: Callable[[], int],
    unused_udp_port_factory: Callable[[], int],
) -> None:
    # Given: A camera with a hard limit of one reader per published stream.
    mediamtx = shutil.which("mediamtx")
    if mediamtx is None:
        pytest.skip("Local RTSP fixture requires MediaMTX")
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg, "The developer test fixture requires FFmpeg"
    target = Path(os.getenv("CARGO_TARGET_DIR", "native/webrtc/target"))
    binaries = (target / profile / "homesec-webrtc" for profile in ("debug", "release"))
    helper = next((str(binary.resolve()) for binary in binaries if binary.is_file()), None)
    assert helper, "Build the native helper before running the RTSP integration tests"

    rtsp_port = unused_tcp_port_factory()
    api_port = unused_tcp_port_factory()
    media_port = unused_udp_port_factory()
    names = ["main", "low"] if with_substream else ["main"]
    camera_log = tmp_path / "mediamtx.log"
    server_config = tmp_path / "mediamtx.yml"
    server_config.write_text(
        yaml.safe_dump(
            {
                "logDestinations": ["file"],
                "logFile": str(camera_log),
                "rtspAddress": f"127.0.0.1:{rtsp_port}",
                "rtspTransports": ["tcp"],
                "api": True,
                "apiAddress": f"127.0.0.1:{api_port}",
                "rtmp": False,
                "hls": False,
                "webrtc": False,
                "srt": False,
                "moq": False,
                "pathDefaults": {"maxReaders": 1},
                "paths": dict.fromkeys(names),
            }
        )
    )
    url = f"rtsp://127.0.0.1:{rtsp_port}"
    recordings = tmp_path / "recordings"
    if missing_device:
        # The hardware probe succeeded, but the device disappears before motion starts.
        caplog.set_level(logging.INFO, logger="homesec.sources.rtsp")
        monkeypatch.setattr(
            HardwareAccelDetector,
            "detect",
            lambda *_args, **_kwargs: HardwareAccelConfig(
                "vaapi", str(tmp_path / "missing-render")
            ),
        )
    source_config = RTSPSourceConfig.model_validate(
        {
            "rtsp_url": f"{url}/main",
            "detect_rtsp_url": f"{url}/{names[-1]}",
            "output_dir": str(recordings),
            "stream": {"disable_hwaccel": not missing_device},
            "recording": {"max_recording_s": 3, **({"pre_roll_s": 0} if disable_pre_roll else {})},
            "motion": {"pixel_threshold": 8, "min_changed_pct": 0.15, "blur_kernel": 0},
            "__runtime_preview__": {
                "enabled": True,
                "backend": "webrtc",
                "recording_policy": "allow_during_recording",
                "config": {
                    "helper_path": helper,
                    "advertised_ip": "127.0.0.1",
                    "udp_port_start": media_port,
                    "udp_port_end": media_port,
                    "audio_enabled": True,
                },
            },
        }
    )
    opener = build_opener(ProxyHandler({}))

    def camera_paths() -> dict[str, tuple[str, ...]]:
        with opener.open(f"http://127.0.0.1:{api_port}/v3/paths/list", timeout=2) as response:
            paths = json.load(response)["items"]
        return {
            item["name"]: tuple(reader["id"] for reader in item["readers"])
            for item in paths
            if item["ready"]
        }

    with ExitStack() as owned:
        if port_busy:
            reservation = owned.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            reservation.bind(("127.0.0.1", media_port))
        owned.enter_context(_run_process([mediamtx, str(server_config)]))

        def server_ready() -> bool:
            with socket.socket() as sock:
                return sock.connect_ex(("127.0.0.1", rtsp_port)) == 0

        _wait_for("RTSP listener", server_ready)
        for name in names:
            size = "320x180" if name == "main" else "160x90"
            owned.enter_context(
                _run_process(
                    [
                        ffmpeg,
                        "-loglevel",
                        "error",
                        "-nostdin",
                        "-re",
                        "-f",
                        "lavfi",
                        "-i",
                        f"testsrc2=size={size}:rate=15",
                        "-f",
                        "lavfi",
                        "-i",
                        "sine",
                        "-c:v",
                        "libx264",
                        "-threads:v",
                        "1",
                        "-tune",
                        "zerolatency",
                        "-preset",
                        "ultrafast",
                        "-g",
                        "15",
                        "-c:a",
                        audio_codec,
                        *(["-ar", "8000", "-ac", "1"] if audio_codec == "pcm_alaw" else []),
                        "-f",
                        "rtsp",
                        "-rtsp_transport",
                        "tcp",
                        f"{url}/{name}",
                    ]
                )
            )
        _wait_for("synthetic streams", lambda: set(camera_paths()) == set(names))
        monkeypatch.setenv("PATH", str(tmp_path))
        source = RTSPSource(source_config, camera_name="limited")
        clips: list[Clip] = []
        source.register_callback(clips.append)
        asyncio.run(source.start())
        try:
            # When: Motion starts a recording and the WebRTC publisher attaches and detaches.
            _wait_for("recording on motion", lambda: any(recordings.glob("*.partial")), timeout=45)
            readers = camera_paths()
            assert set(readers) == set(names)
            assert len(readers["main"]) == 1
            if with_substream:
                assert len(readers["low"]) == (1 if disable_pre_roll else 0)
            log_offset = camera_log.stat().st_size
            if port_busy:
                # Capture continues on the same input, and preview can retry after release.
                refused = source.ensure_preview_active()
                assert isinstance(refused, LivePublisherStartRefusal)
                assert refused.reason is LivePublisherRefusalReason.PREVIEW_TEMPORARILY_UNAVAILABLE
                assert camera_paths() == readers
                reservation.close()
            status = source.ensure_preview_active()
            assert (
                isinstance(status, LivePublisherStatus) and status.state is LivePublisherState.READY
            )
            assert camera_paths() == readers
            source.stop_preview()
            _wait_for("first complete clip after preview detaches", lambda: bool(clips))
            assert camera_paths() == readers
            # A refused extra open would leave the existing reader IDs unchanged.
            with camera_log.open("rb") as log:
                log.seek(log_offset)
                assert not any(b"[RTSP] [conn " in line and b"] opened" in line for line in log)
        finally:
            source.stop(timeout=10)

        # Then: The same readers served every role, shutdown released them, and the clip decodes.
        _wait_for("reader release", lambda: camera_paths() == dict.fromkeys(names, ()))
        if missing_device:
            starts = [
                r for r in caplog.records if getattr(r, "event_type", None) == "recording_start"
            ]
            assert starts
            assert all(r.hwaccel is None and r.hwaccel_device is None for r in starts)
            assert all(
                r.detect_stream_is_same and r.detect_stream_source == "recording_stream"
                for r in starts
            )
            assert (
                sum(
                    getattr(record, "event_type", None) == "motion_backend_fallback"
                    and getattr(record, "reason", None) == "shared_hardware_decode_failed"
                    for record in caplog.records
                )
                == 1
            )
        subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-xerror",
                "-i",
                str(clips[0].local_path),
                "-map",
                "0:v",
                "-map",
                "0:a",
                "-f",
                "null",
                "-",
            ],
            check=True,
            timeout=10,
        )
