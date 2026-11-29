"""Tests for OpenAIVLM analyzer plugin."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import multiprocessing
import re
from multiprocessing.connection import Connection
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import cv2
import numpy as np
import pytest
from PIL import Image
from PIL.JpegImagePlugin import JpegImageFile

from homesec import _native_media
from homesec.models.enums import RiskLevel
from homesec.models.filter import FilterResult
from homesec.models.vlm import VLMConfig, VLMPreprocessConfig
from homesec.plugins._clip_workers import ClipWorkerPool, check_cancelled
from homesec.plugins.analyzers import openai as openai_plugin
from homesec.plugins.analyzers.openai import OpenAIConfig, OpenAIVLM


def _make_config(**overrides: Any) -> VLMConfig:
    """Create a VLMConfig with defaults for testing."""
    defaults: dict[str, Any] = {
        "backend": "openai",
        "trigger_classes": ["person"],
        "config": OpenAIConfig(
            api_key_env="OPENAI_API_KEY",
            model="gpt-4o",
            request_timeout=30.0,
        ),
    }
    defaults.update(overrides)
    return VLMConfig(**defaults)


def _make_vlm(config: VLMConfig | None = None) -> OpenAIVLM:
    """Create an OpenAIVLM."""
    if config is None:
        config = _make_config()
    llm_config = config.config
    if not isinstance(llm_config, OpenAIConfig):
        raise TypeError("Expected OpenAIConfig")

    return OpenAIVLM(llm_config)


def _make_filter_result(**overrides: Any) -> FilterResult:
    """Create a FilterResult with defaults for testing."""
    defaults: dict[str, Any] = {
        "detected_classes": ["person"],
        "confidence": 0.9,
        "model": "yolo",
        "sampled_frames": 10,
    }
    defaults.update(overrides)
    return FilterResult(**defaults)


def _create_test_video(path: Path, frames: int = 5, size: tuple[int, int] = (64, 64)) -> None:
    """Create a minimal test video file.

    Creates frames with different colors so we can verify extraction works.
    """
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(path), fourcc, 10.0, size)
    if not out.isOpened():
        pytest.skip("OpenCV VideoWriter (mp4v) not available")

    for i in range(frames):
        # Create frames with different content (gradient based on frame number)
        color = (i * 50) % 256
        frame = np.full((size[1], size[0], 3), color, dtype=np.uint8)
        out.write(frame)

    out.release()
    if not path.exists() or path.stat().st_size == 0:
        pytest.skip("OpenCV failed to write test video")


def _analysis_response(
    risk_level: str = "low",
    activity: str = "passerby",
    description: str = "Person walks by.",
) -> dict[str, Any]:
    """Create a valid OpenAI API response with SequenceAnalysis."""
    analysis = {
        "sequence_description": description,
        "max_risk_level": risk_level,
        "primary_activity": activity,
        "observations": ["person enters frame", "person leaves frame"],
        "entities_timeline": [],
        "requires_review": False,
        "frame_count": 2,
        "video_start_time": "00:00:00.00",
        "video_end_time": "00:00:01.00",
    }
    return {
        "choices": [{"message": {"content": json.dumps(analysis)}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
    }


def _make_async_cm(response: AsyncMock) -> AsyncMock:
    async_cm = AsyncMock()
    async_cm.__aenter__ = AsyncMock(return_value=response)
    async_cm.__aexit__ = AsyncMock(return_value=None)
    return async_cm


def _patch_session(
    monkeypatch: pytest.MonkeyPatch,
    *,
    async_cm: AsyncMock,
    capture: dict[str, Any] | None = None,
) -> MagicMock:
    session = MagicMock()

    def capture_post(url: str, json: dict[str, Any], headers: dict[str, str]) -> AsyncMock:
        if capture is not None:
            capture["url"] = url
            capture["json"] = json
            capture["headers"] = headers
        return async_cm

    session.post = capture_post if capture is not None else MagicMock(return_value=async_cm)

    async def _close() -> None:
        session.closed = True

    session.close = AsyncMock(side_effect=_close)
    session.closed = False

    monkeypatch.setattr(
        "homesec.plugins.analyzers.openai.aiohttp.ClientSession",
        lambda **_kw: session,
    )
    return session


def _capture_successful_request(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    captured_request: dict[str, Any] = {}
    response = AsyncMock(status=200)
    response.json = AsyncMock(return_value=_analysis_response())
    _patch_session(monkeypatch, async_cm=_make_async_cm(response), capture=captured_request)
    return captured_request


def _requested_frames(captured_request: dict[str, Any]) -> tuple[list[str], list[bytes]]:
    user_content = captured_request["json"]["messages"][1]["content"]
    labels = [
        entry["text"]
        for entry in user_content
        if entry["type"] == "text" and entry["text"].startswith("Frame at ")
    ]
    images = [
        base64.b64decode(entry["image_url"]["url"].split(",", 1)[1])
        for entry in user_content
        if entry["type"] == "image_url"
    ]
    return labels, images


class TestOpenAIVLMAnalyze:
    """Tests for the analyze method - mocking at HTTP boundary."""

    @pytest.mark.asyncio
    async def test_analyze_extracts_frames_and_calls_api(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Analyze extracts frames from real video and sends correct API request."""
        # Given: A real test video and an analyzer with mocked HTTP session
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        video_path = tmp_path / "clip.mp4"
        _create_test_video(video_path, frames=5)

        analyzer = _make_vlm()
        captured_request: dict[str, Any] = {}

        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.json = AsyncMock(return_value=_analysis_response())

        async_cm = _make_async_cm(mock_response)
        _patch_session(monkeypatch, async_cm=async_cm, capture=captured_request)

        # When: Analyzing the video
        result = await analyzer.analyze(video_path, _make_filter_result(), _make_config())

        # Then: API was called with correct structure
        assert captured_request["url"] == "https://api.openai.com/v1/chat/completions"
        assert captured_request["headers"]["Authorization"] == "Bearer test-api-key"

        payload = captured_request["json"]
        assert payload["model"] == "gpt-4o"
        assert "response_format" in payload

        # Then: Frames were extracted and encoded
        messages = payload["messages"]
        assert len(messages) == 2  # system + user
        user_content = messages[1]["content"]

        image_entries = [c for c in user_content if c.get("type") == "image_url"]
        assert len(image_entries) > 0

        for entry in image_entries:
            url = entry["image_url"]["url"]
            assert url.startswith("data:image/jpeg;base64,")
            b64_data = url.split(",")[1]
            decoded = base64.b64decode(b64_data)
            img = Image.open(io.BytesIO(decoded))
            assert img.format == "JPEG"

        # Then: Timestamps are formatted consistently
        frame_texts = [
            c["text"]
            for c in user_content
            if c.get("type") == "text" and c["text"].startswith("Frame at ")
        ]
        assert frame_texts
        for text in frame_texts:
            timestamp = text.split("Frame at ")[1].split(" (", 1)[0]
            assert re.match(r"^\d{2}:\d{2}:\d{2}\.\d{2}$", timestamp)

        # Then: Result is parsed correctly
        assert result.risk_level == RiskLevel.LOW
        assert result.activity_type == "passerby"
        assert result.prompt_tokens == 100

        await analyzer.shutdown()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("source_size", "max_frames", "max_size", "expected_size", "expected_indices"),
        [
            pytest.param((110, 74), 3, 68, (68, 45), [0, 3, 7], id="landscape-rounds-down"),
            pytest.param((74, 110), 3, 68, (45, 68), [0, 3, 7], id="portrait-rounds-down"),
            pytest.param((110, 74), 11, 128, (110, 74), list(range(11)), id="all-without-upscale"),
        ],
    )
    async def test_analyze_respects_preprocessing_limits(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        source_size: tuple[int, int],
        max_frames: int,
        max_size: int,
        expected_size: tuple[int, int],
        expected_indices: list[int],
    ) -> None:
        # Given: Distinguishable frames in a real video with non-square dimensions
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        preprocess = VLMPreprocessConfig(max_frames=max_frames, max_size=max_size, quality=85)
        config = _make_config(preprocessing=preprocess)
        video_path = tmp_path / "clip.mp4"
        _create_test_video(video_path, frames=11, size=source_size)

        analyzer = _make_vlm(config)
        captured_request = _capture_successful_request(monkeypatch)

        # When: Analyzing the video with the given frame and size limits
        await analyzer.analyze(video_path, _make_filter_result(), config)

        # Then: The provider receives the exact selected content and labels, with the
        # image's shorter dimension truncated when resizing and no upscaling
        labels, images = _requested_frames(captured_request)
        assert labels == [
            f"Frame at 00:00:{frame_index / 10:05.2f} ({number} of {len(expected_indices)}):"
            for number, frame_index in enumerate(expected_indices, start=1)
        ]
        assert len(images) == len(expected_indices)
        for image_bytes, frame_index in zip(images, expected_indices, strict=True):
            with Image.open(io.BytesIO(image_bytes)) as image:
                assert image.size == expected_size
                assert np.asarray(image).mean() == pytest.approx((frame_index * 50) % 256, abs=6)

        await analyzer.shutdown()

    @pytest.mark.asyncio
    async def test_analyze_skips_failed_samples_and_formats_decoder_timestamps(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: A decoder with a failed selected read and edge-case timestamps
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        timestamps = {0: -250.0, 4: 59_999.9, 6: 3_661_234.0}
        requested_indices: list[int] = []
        with io.BytesIO() as buffer:
            Image.new("RGB", (40, 20)).save(buffer, format="JPEG")
            jpeg = buffer.getvalue()
        reader = MagicMock()
        reader.metadata.return_value = SimpleNamespace(frame_count=9)
        reader.__enter__.return_value = reader

        def read(index: int, max_size: int, quality: int) -> SimpleNamespace | None:
            requested_indices.append(index)
            assert (max_size, quality) == (preprocessing.max_size, preprocessing.quality)
            if index == 2:
                return None
            return SimpleNamespace(data=jpeg, timestamp_ms=timestamps[index])

        async def run_inline(_pool: Any, worker: Any, *args: Any) -> Any:
            # Run the actual worker against a decoder double in this one boundary test.
            receiver, sender = multiprocessing.get_context("spawn").Pipe(duplex=False)
            with receiver, sender:
                return worker(receiver, *args)

        reader.read_jpeg.side_effect = read
        monkeypatch.setattr(_native_media, "ClipReader", lambda _path: reader)
        monkeypatch.setattr(ClipWorkerPool, "run", run_inline)
        captured_request = _capture_successful_request(monkeypatch)
        preprocessing = VLMPreprocessConfig(max_frames=4)
        config = _make_config(preprocessing=preprocessing)
        analyzer = _make_vlm(config)

        # When: The analyzer builds a provider request from surviving samples
        await analyzer.analyze(tmp_path / "clip.mp4", _make_filter_result(), config)

        # Then: A failed sample does not stop subsequent reads, and timestamps retain
        # zero clamping, centisecond rounding, and hour/minute formatting
        assert requested_indices == [0, 2, 4, 6]
        labels, images = _requested_frames(captured_request)
        assert labels == [
            "Frame at 00:00:00.00 (1 of 3):",
            "Frame at 00:00:60.00 (2 of 3):",
            "Frame at 01:01:01.23 (3 of 3):",
        ]
        assert len(images) == len(labels)
        reader.__exit__.assert_called_once_with(None, None, None)
        await analyzer.shutdown()

    @pytest.mark.asyncio
    async def test_analyze_preserves_effective_jpeg_quality(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: A real frame and several values accepted by the public quality field
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        video_path = tmp_path / "clip.mp4"
        _create_test_video(video_path, frames=1)
        analyzer = _make_vlm()
        captured_request = _capture_successful_request(monkeypatch)
        tables: dict[int, list[int]] = {}

        # When: Analyzing the same frame with different quality values
        for quality in (-2, -1, 0, 1, 75, 100, 101, 2**31, 2**32 - 1):
            config = _make_config(preprocessing=VLMPreprocessConfig(quality=quality))
            await analyzer.analyze(video_path, _make_filter_result(), config)
            _, (image_bytes,) = _requested_frames(captured_request)
            with Image.open(io.BytesIO(image_bytes)) as image:
                assert isinstance(image, JpegImageFile)
                tables[quality] = image.quantization[0]

        # Then: The emitted JPEG reflects Pillow's default, clamping and C int conversion
        assert tables[-2] == tables[0] == tables[2**31] == tables[1]
        assert tables[-1] == tables[2**32 - 1] == tables[75]
        assert tables[101] == tables[100]
        assert sum(tables[1]) > sum(tables[75]) > sum(tables[100])
        await analyzer.shutdown()

    @pytest.mark.asyncio
    async def test_analyze_handles_api_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Analyze raises RuntimeError with status code on API failure."""
        # Given: A video and analyzer with API returning 401
        monkeypatch.setenv("OPENAI_API_KEY", "bad-key")
        video_path = tmp_path / "clip.mp4"
        _create_test_video(video_path, frames=3)

        analyzer = _make_vlm()

        mock_response = AsyncMock()
        mock_response.status = 401
        mock_response.text = AsyncMock(return_value='{"error": "Invalid API key"}')

        async_cm = _make_async_cm(mock_response)
        _patch_session(monkeypatch, async_cm=async_cm)

        # When/Then: Analyze raises with status code
        with pytest.raises(RuntimeError) as exc_info:
            await analyzer.analyze(video_path, _make_filter_result(), _make_config())

        assert "401" in str(exc_info.value)
        await analyzer.shutdown()

    @pytest.mark.asyncio
    async def test_analyze_handles_malformed_json_response(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Analyze raises JSONDecodeError when API returns invalid JSON content."""
        # Given: A video and analyzer with API returning invalid JSON in content
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        video_path = tmp_path / "clip.mp4"
        _create_test_video(video_path, frames=3)

        analyzer = _make_vlm()

        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.json = AsyncMock(
            return_value={"choices": [{"message": {"content": "not valid json {"}}], "usage": {}}
        )

        async_cm = _make_async_cm(mock_response)
        _patch_session(monkeypatch, async_cm=async_cm)

        # When/Then: Analyze raises JSONDecodeError
        with pytest.raises(json.JSONDecodeError):
            await analyzer.analyze(video_path, _make_filter_result(), _make_config())

        await analyzer.shutdown()

    @pytest.mark.asyncio
    async def test_analyze_handles_schema_mismatch(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Analyze raises ValueError when response doesn't match schema."""
        # Given: A video and analyzer with API returning wrong schema
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        video_path = tmp_path / "clip.mp4"
        _create_test_video(video_path, frames=3)

        analyzer = _make_vlm()

        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.json = AsyncMock(
            return_value={"choices": [{"message": {"content": '{"wrong": "schema"}'}}], "usage": {}}
        )

        async_cm = _make_async_cm(mock_response)
        _patch_session(monkeypatch, async_cm=async_cm)

        # When/Then: Analyze raises ValueError
        with pytest.raises(ValueError, match="does not match SequenceAnalysis"):
            await analyzer.analyze(video_path, _make_filter_result(), _make_config())

        await analyzer.shutdown()

    @pytest.mark.asyncio
    async def test_analyze_raises_on_empty_video(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Analyze raises ValueError when no frames can be extracted."""
        # Given: An empty/corrupted video file
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        video_path = tmp_path / "empty.mp4"
        video_path.write_bytes(b"not a real video")

        analyzer = _make_vlm()
        captured_request = _capture_successful_request(monkeypatch)

        # When: Analysis attempts to prepare media from the unreadable file
        with pytest.raises(ValueError, match="No frames extracted") as failure:
            await analyzer.analyze(video_path, _make_filter_result(), _make_config())

        # Then: A preparation error is reported before any provider request
        assert str(video_path) in str(failure.value)
        assert captured_request == {}
        await analyzer.shutdown()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("preprocessing", "expected_error", "message"),
        [
            pytest.param({"max_frames": 0}, ZeroDivisionError, "division by zero", id="zero-count"),
            pytest.param(
                {"max_frames": -1}, ValueError, "No frames extracted", id="negative-count"
            ),
            pytest.param({"max_size": 0}, ValueError, "height and width", id="zero-size"),
            pytest.param({"max_size": -1}, ValueError, "height and width", id="negative-size"),
            pytest.param({"max_size": 1}, ValueError, "height and width", id="rounded-zero-side"),
            pytest.param({"quality": 2**63}, OverflowError, "too large", id="quality-overflow"),
        ],
    )
    async def test_analyze_reports_preprocessing_edge_errors_before_http(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        preprocessing: dict[str, int],
        expected_error: type[Exception],
        message: str,
    ) -> None:
        # Given: A readable video and an edge value allowed by the current config model
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        video_path = tmp_path / "clip.mp4"
        _create_test_video(video_path, frames=1, size=(64, 20))
        config = _make_config(preprocessing=VLMPreprocessConfig(**preprocessing))
        analyzer = _make_vlm(config)
        captured_request = _capture_successful_request(monkeypatch)

        # When: Preparing the clip with the edge value
        with pytest.raises(expected_error, match=message):
            await analyzer.analyze(video_path, _make_filter_result(), config)

        # Then: Preparation reports the existing error before making a request
        assert captured_request == {}
        await analyzer.shutdown()


class TestOpenAIVLMConfiguration:
    """Tests for configuration validation."""

    def test_raises_without_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Raises ValueError when API key env var is not set."""
        # Given: No API key in environment
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        # When/Then: Creating analyzer raises ValueError
        with pytest.raises(ValueError, match="API key not found"):
            _make_vlm()


def _wait_for_cancel(cancellation: Connection, started: Path, *_settings: int) -> list[object]:
    started.touch()
    if not cancellation.poll(10):
        raise TimeoutError("Preparation did not receive cancellation")
    check_cancelled(cancellation)
    return []


class TestOpenAIVLMShutdown:
    """Tests for shutdown behavior."""

    @pytest.mark.asyncio
    async def test_cancelled_preparation_never_sends_provider_request(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: A started preparation job in a real spawned worker and a provider spy.
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.setattr(openai_plugin, "_prepare_frames", _wait_for_cancel)
        captured_request = _capture_successful_request(monkeypatch)
        analyzer = _make_vlm()
        started = tmp_path / "worker-started"
        pending = asyncio.create_task(
            analyzer.analyze(started, _make_filter_result(), _make_config())
        )

        async def wait_for_worker() -> None:
            while not started.exists():
                await asyncio.sleep(0.01)

        try:
            await asyncio.wait_for(wait_for_worker(), timeout=8)

            # When: The caller cancels work after it reaches the process.
            pending.cancel()

            # Then: The caller sees cancellation and no provider API is invoked.
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert captured_request == {}
        finally:
            pending.cancel()
            await analyzer.shutdown(10)

    @pytest.mark.asyncio
    async def test_analyze_fails_after_shutdown(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Analyze raises RuntimeError after shutdown."""
        # Given: An analyzer that has been shut down
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        video_path = tmp_path / "clip.mp4"
        _create_test_video(video_path, frames=3)

        analyzer = _make_vlm()
        await analyzer.shutdown()

        # When/Then: Analyze raises RuntimeError
        with pytest.raises(RuntimeError, match="shut down"):
            await analyzer.analyze(video_path, _make_filter_result(), _make_config())

    @pytest.mark.asyncio
    async def test_closes_provider_session_while_preparation_is_draining(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: A real preparation pool, an open provider session, and a slow pool drain.
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        path = tmp_path / "clip.mp4"
        _create_test_video(path, frames=1)
        response = AsyncMock(status=200)
        response.json.return_value = _analysis_response()
        session = _patch_session(monkeypatch, async_cm=_make_async_cm(response))
        analyzer = _make_vlm()
        await analyzer.analyze(path, _make_filter_result(), _make_config())
        draining = asyncio.Event()
        release = asyncio.Event()
        shutdown = ClipWorkerPool.shutdown

        async def slow_drain(pool: ClipWorkerPool, timeout: float | None) -> None:
            draining.set()
            await release.wait()
            await shutdown(pool, timeout)

        monkeypatch.setattr(ClipWorkerPool, "shutdown", slow_drain)

        # When: Shutdown reaches the drain step.
        stopping = asyncio.create_task(analyzer.shutdown(10))
        try:
            await asyncio.wait_for(draining.wait(), timeout=5)

            # Then: The provider connection is already closed while the pool is draining.
            assert session.closed
        finally:
            release.set()
            await stopping

    @pytest.mark.asyncio
    async def test_drains_preparation_while_provider_session_close_waits(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: An analyzer with an initialized pool and a provider close that waits.
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        path = tmp_path / "clip.mp4"
        _create_test_video(path, frames=1)
        response = AsyncMock(status=200)
        response.json.return_value = _analysis_response()
        session = _patch_session(monkeypatch, async_cm=_make_async_cm(response))
        analyzer = _make_vlm()
        await analyzer.analyze(path, _make_filter_result(), _make_config())
        drained = asyncio.Event()
        release_provider = asyncio.Event()
        shutdown = ClipWorkerPool.shutdown

        async def slow_close() -> None:
            await release_provider.wait()

        async def observe_shutdown(pool: ClipWorkerPool, timeout: float | None) -> None:
            await shutdown(pool, timeout)
            drained.set()

        session.close.side_effect = slow_close
        monkeypatch.setattr(ClipWorkerPool, "shutdown", observe_shutdown)

        # When: Shutdown starts while provider close waits.
        stopping = asyncio.create_task(analyzer.shutdown(5))
        try:
            # Then: The pool drains without waiting for the provider connection.
            await asyncio.wait_for(drained.wait(), timeout=5)
            assert not release_provider.is_set()
        finally:
            release_provider.set()
            await stopping

    @pytest.mark.asyncio
    async def test_shutdown_closes_admission_in_the_same_event_loop_turn(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: An analyzer and its real pool after a successful stubbed provider call.
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        pools: list[ClipWorkerPool] = []

        def create_pool(capacity: int) -> ClipWorkerPool:
            pool = ClipWorkerPool(capacity)
            pools.append(pool)
            return pool

        monkeypatch.setattr(openai_plugin, "ClipWorkerPool", create_pool)
        _capture_successful_request(monkeypatch)
        clip = tmp_path / "clip.mp4"
        _create_test_video(clip, frames=1)
        analyzer = _make_vlm()
        await analyzer.analyze(clip, _make_filter_result(), _make_config())
        (pool,) = pools
        started = tmp_path / "late-job-started"

        # When: Shutdown and an already-runnable capacity waiter reach the loop in order.
        shutting_down = asyncio.create_task(analyzer.shutdown(5))
        waiter = asyncio.create_task(pool.run(_wait_for_cancel, started))
        try:
            # Then: The pool refuses submission before asynchronous cleanup starts.
            with pytest.raises(RuntimeError, match="pool has been shut down"):
                await asyncio.wait_for(waiter, timeout=5)
            assert not started.exists()
        finally:
            await shutting_down

    @pytest.mark.asyncio
    async def test_shutdown_is_idempotent(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Shutdown can be called multiple times safely."""
        # Given: An analyzer with an active session
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        video_path = tmp_path / "clip.mp4"
        _create_test_video(video_path, frames=3)
        analyzer = _make_vlm()

        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.json = AsyncMock(return_value=_analysis_response())

        async_cm = _make_async_cm(mock_response)
        session = _patch_session(monkeypatch, async_cm=async_cm)

        await analyzer.analyze(video_path, _make_filter_result(), _make_config())

        # When: Calling shutdown multiple times
        await analyzer.shutdown()
        await analyzer.shutdown()
        await analyzer.shutdown()

        # Then: Session is closed (shutdown state observable)
        assert session.closed is True
