"""Exercise installed HomeSec against synthetic loopback RTSP cameras."""

import asyncio
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from multiprocessing import Pipe
from pathlib import Path
from typing import IO
from unittest.mock import patch

import cv2

from homesec import _native_media
from homesec.models.clip import Clip
from homesec.models.config import PreviewConfig
from homesec.plugins import discover_all_plugins
from homesec.plugins.analyzers._openai_preparation import _prepare_frames
from homesec.plugins.filters import yolo
from homesec.services.setup_probes import SetupProbeContext
from homesec.sources.rtsp.core import RTSPSource, RTSPSourceConfig
from homesec.sources.rtsp.discovery import CameraProbeResult, NativeStreamDiscovery
from homesec.sources.rtsp.inspection import inspect_completed_clip
from homesec.sources.rtsp.live_publisher import LivePublisherState, LivePublisherStatus
from homesec.sources.rtsp.setup_probe import rtsp_inspection_readiness, test_rtsp_camera_connection


def wait_for(description: str, condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 45
    while not condition():
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Timed out waiting for {description}")
        time.sleep(0.1)


async def check_setup(main: str, invalid: str) -> None:
    # Given: An installed application and a camera without video.
    discover_all_plugins()
    context = SetupProbeContext(preview=PreviewConfig())
    readiness = await rtsp_inspection_readiness(context=context, timeout_s=5)
    assert readiness.passed, readiness.message
    discovery = NativeStreamDiscovery(rtsp_connect_timeout_s=3, rtsp_io_timeout_s=3)

    # When: Discovery checks both candidates and Test Connection runs a recording trial.
    result = discovery.probe(camera_key="fixture", candidate_urls=[invalid, main])
    connection = await test_rtsp_camera_connection(
        config={"rtsp_url": main, "stream": {"disable_hwaccel": True}}, context=context
    )

    # Then: The bad candidate cannot hide the usable camera or disable audio.
    assert isinstance(result, CameraProbeResult)
    failed, usable = result.streams
    assert not failed.probe_ok
    assert usable.probe_ok and usable.audio_codec == "aac"
    assert connection.success, connection.message
    assert (
        connection.details
        and connection.details["selected_recording_profile"] == "mp4:v=copy:a=copy"
    )


class RecoveryEvents(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.events.append(getattr(record, "event_type", ""))


def check_clip_consumers(path: Path) -> None:
    # Given: A native MP4 and an offline model boundary. Neither worker may decode via OpenCV.
    cancellation, sender = Pipe(duplex=False)
    with (
        cancellation,
        sender,
        patch.object(yolo, "YOLO_CLASS") as model_class,
        patch.object(
            cv2, "VideoCapture", side_effect=AssertionError("OpenCV clip decoder")
        ) as opencv,
        patch.object(_native_media, "ClipReader", wraps=_native_media.ClipReader) as native,
    ):
        # When: Both installed consumers prepare frames.
        model = model_class.return_value.to.return_value
        model.return_value = []
        result = yolo._detect_worker(cancellation, str(path), "fixture.pt", [0], 0.5, 2, 0.1, 1)
        native.assert_called_once_with(str(path))
        native.reset_mock()
        frames = _prepare_frames(cancellation, path, max_frames=2, max_size=96, quality=85)

        # Then: The model receives writable BGR and the analyzer receives bounded JPEG samples.
        native.assert_called_once_with(str(path))
        opencv.assert_not_called()
        assert model.call_count == result.sampled_frames > 0
        assert model.call_args.args[0].flags.writeable
        assert len(frames) == 2 and all(frame.jpeg.startswith(b"\xff\xd8") for frame in frames)


def check_capture(root: Path, main: str, detect: str, camera: IO[str]) -> None:
    # Given: Shared WebRTC capture, then HLS with a separate detection stream.
    shared = main == detect
    backend = "webrtc" if shared else "hls"
    recordings = root / backend
    hls = root / "segments"
    config = RTSPSourceConfig.model_validate(
        {
            "rtsp_url": main,
            "detect_rtsp_url": detect,
            "output_dir": str(recordings),
            "stream": {"disable_hwaccel": True},
            # Exercise both the default shared main path and the operator's
            # substream opt-out, including recovery when that stream drops.
            "recording": {"max_recording_s": 3} if shared else {"pre_roll_s": 0},
            "motion": {
                "pixel_threshold": 8,
                "min_changed_pct": 0.1 if shared else 100,
                "blur_kernel": 0,
            },
            "reconnect": {"backoff_s": 0.1, "detect_fallback_attempts": 1},
            "__runtime_preview__": {
                "enabled": True,
                "backend": backend,
                "recording_policy": "allow_during_recording",
                "config": {"advertised_ip": "127.0.0.1", "audio_enabled": True}
                if shared
                else {"storage_dir": str(hls), "video_codec": "h264", "audio_codec": "aac"},
            },
        }
    )
    events = RecoveryEvents()
    logger = logging.getLogger("homesec.sources.rtsp.core")
    logger.addHandler(events)
    source = RTSPSource(config, camera_name=backend)
    clips: list[Clip] = []
    source.register_callback(clips.append)
    asyncio.run(source.start())
    try:
        # When: Preview starts alongside motion capture.
        if shared:
            wait_for("recording on motion", lambda: any(recordings.glob("*.partial")))
        else:
            wait_for("motion input", source.is_healthy)
        status = source.ensure_preview_active()
        assert (
            isinstance(status, LivePublisherStatus) and status.state is LivePublisherState.READY
        ), status

        # Then: Both backends produce media and native inspection restores the failed substream.
        if shared:
            wait_for("completed recording", lambda: bool(clips))
            clip = clips[0]
            assert (
                clip.completion_id
                and inspect_completed_clip(clip.local_path, root=recordings) == clip
            )
            assert b"mp4a" in clip.local_path.read_bytes()
            check_clip_consumers(clip.local_path)
        else:
            assert any(path.stat().st_size for path in hls.rglob("*.ts"))
            print("offline", file=camera, flush=True)
            wait_for("detect fallback", lambda: "detect_fallback_enabled" in events.events)
            print("online", file=camera, flush=True)
            wait_for("substream recovery", lambda: "detect_fallback_recovered" in events.events)
    finally:
        logger.removeHandler(events)
        source.stop(timeout=10)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    helper = shutil.which("homesec-webrtc")
    assert helper
    os.environ["PATH"] = str(Path(helper).parent)
    assert not shutil.which("ffmpeg") and not shutil.which("ffprobe")
    with (
        tempfile.TemporaryDirectory() as root,
        subprocess.Popen(
            [sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as fixture,
    ):
        assert fixture.stdout is not None and fixture.stdin is not None
        primary, detect, invalid = fixture.stdout.readline().split()
        asyncio.run(check_setup(primary, invalid))
        check_capture(Path(root), primary, primary, fixture.stdin)
        check_capture(Path(root), primary, detect, fixture.stdin)
    assert fixture.returncode == 0


if __name__ == "__main__":
    main()
