"""Exercise startup, recording and WebRTC media against a reader-limited RTSP server."""

from __future__ import annotations

import asyncio
import json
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
from homesec.sources.rtsp.live_publisher import LivePublisherState, LivePublisherStatus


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
@pytest.mark.parametrize("separate_motion", [False, True], ids=["one-input", "main-and-substream"])
def test_shared_capture_and_preview_respect_camera_reader_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    separate_motion: bool,
    unused_tcp_port_factory: Callable[[], int],
    unused_udp_port_factory: Callable[[], int],
) -> None:
    # Given: A camera with a hard limit of one reader per published stream.
    mediamtx = shutil.which("mediamtx")
    if mediamtx is None:
        pytest.skip("Local RTSP fixture requires MediaMTX")
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg, "The developer test fixture requires FFmpeg"
    helper = shutil.which("homesec-webrtc")
    if helper is None:
        target = Path(os.getenv("CARGO_TARGET_DIR", "native/webrtc/target"))
        helper = next(
            (
                str(binary.resolve())
                for binary in target.glob("*/homesec-webrtc")
                if binary.is_file()
            ),
            None,
        )
    assert helper, "Build the native helper before running the RTSP integration tests"

    rtsp_port = unused_tcp_port_factory()
    api_port = unused_tcp_port_factory()
    media_port = unused_udp_port_factory()
    names = ["main", "low"] if separate_motion else ["main"]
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
    source_config = RTSPSourceConfig.model_validate(
        {
            "rtsp_url": f"{url}/main",
            "detect_rtsp_url": f"{url}/{names[-1]}",
            "output_dir": str(recordings),
            "stream": {"disable_hwaccel": True},
            "recording": {"max_recording_s": 3},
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
                        "aac",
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
            assert all(len(ids) == 1 for ids in readers.values())
            log_offset = camera_log.stat().st_size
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
