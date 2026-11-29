"""Tests for YOLO filter worker logic."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from homesec import _native_media
from homesec.models.filter import FilterConfig, FilterOverrides, FilterResult
from homesec.plugins._clip_workers import ClipJobCancelled, ClipWorkerPool
from homesec.plugins.filters import load_filter
from homesec.plugins.filters import yolo as yolo_module


class _FakeXYXY:
    def __init__(self, values: list[float]) -> None:
        self._values = values

    def tolist(self) -> list[float]:
        return list(self._values)


class _FakeBox:
    def __init__(self, cls_id: int, conf: float, xyxy: list[float]) -> None:
        self.cls = [cls_id]
        self.conf = [conf]
        self.xyxy = [_FakeXYXY(xyxy)]


class _FakeResult:
    def __init__(self, boxes: list[_FakeBox]) -> None:
        self.boxes = boxes


class _FakeModel:
    def __init__(self, boxes: list[_FakeBox]) -> None:
        self._boxes = boxes

    def __call__(self, _frame: object, **_kwargs: object) -> list[_FakeResult]:
        return [_FakeResult(self._boxes)]


@dataclass(frozen=True)
class _Metadata:
    frame_count: int
    height: int


@dataclass(frozen=True)
class _Bgr:
    data: bytes
    width: int
    height: int


class _FakeReader:
    def __init__(
        self, total_frames: int = 3, height: int = 100, failed_frame: int | None = None
    ) -> None:
        self._metadata = _Metadata(total_frames, height)
        self._failed_frame = failed_frame
        self.requested_frames: list[int] = []
        self.close_calls: list[str] = []

    def __enter__(self) -> _FakeReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close_calls.append("close")

    def metadata(self) -> _Metadata:
        return self._metadata

    def read_bgr(self, index: int) -> _Bgr | None:
        self.requested_frames.append(index)
        if index >= self._metadata.frame_count or index == self._failed_frame:
            return None
        height = self._metadata.height
        return _Bgr(bytes((index, 17, 137)) * (height * 140), 140, height)


@pytest.fixture
def cancellation_pipe() -> Iterator[tuple[Connection, Connection]]:
    reader, writer = get_context("spawn").Pipe(duplex=False)
    with reader, writer:
        yield reader, writer


def _patch_env(
    monkeypatch: pytest.MonkeyPatch,
    model: Callable[..., list[_FakeResult]],
    reader: _FakeReader | None = None,
) -> None:
    video = reader if reader is not None else _FakeReader()
    monkeypatch.setattr(yolo_module, "_get_model", lambda *_args: model)
    monkeypatch.setattr(_native_media, "ClipReader", lambda _path: video)
    monkeypatch.setattr(yolo_module.torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(yolo_module.torch.cuda, "is_available", lambda: False)


def test_detect_worker_returns_detection(
    monkeypatch: pytest.MonkeyPatch, cancellation_pipe: tuple[Connection, Connection]
) -> None:
    """Detect worker should return a FilterResult when detection matches."""
    # Given a model that returns a person detection
    model = _FakeModel([_FakeBox(cls_id=0, conf=0.9, xyxy=[0, 0, 10, 60])])
    _patch_env(monkeypatch, model)

    # When running the worker
    result = yolo_module._detect_worker(
        cancellation_pipe[0],
        video_path="video.mp4",
        model_path="model.pt",
        target_class_ids=[0],
        min_confidence=0.5,
        sample_fps=1,
        min_box_h_ratio=0.1,
        min_hits=1,
    )

    # Then the detection is returned
    assert isinstance(result, FilterResult)
    assert result.detected_classes == ["person"]
    assert result.confidence == 0.9
    assert result.sampled_frames == 1


def test_detect_worker_filters_small_boxes(
    monkeypatch: pytest.MonkeyPatch, cancellation_pipe: tuple[Connection, Connection]
) -> None:
    """Detect worker should ignore boxes smaller than min_box_h_ratio."""
    # Given a model with a tiny detection
    model = _FakeModel([_FakeBox(cls_id=0, conf=0.9, xyxy=[0, 0, 10, 5])])
    _patch_env(monkeypatch, model, _FakeReader(total_frames=2))

    # When running the worker with strict box height
    result = yolo_module._detect_worker(
        cancellation_pipe[0],
        video_path="video.mp4",
        model_path="model.pt",
        target_class_ids=[0],
        min_confidence=0.5,
        sample_fps=1,
        min_box_h_ratio=0.5,
        min_hits=1,
    )

    # Then no classes are detected
    assert result.detected_classes == []
    assert result.confidence == 0.0
    assert result.sampled_frames == 2


def test_detect_worker_uses_stride_until_distinct_classes_reach_min_hits(
    monkeypatch: pytest.MonkeyPatch, cancellation_pipe: tuple[Connection, Connection]
) -> None:
    # Given: Two hits of one class, then a different class and an unreadable later frame
    reader = _FakeReader(total_frames=12, height=120, failed_frame=9)
    detections = {
        0: [
            _FakeBox(cls_id=16, conf=0.99, xyxy=[0, 0, 10, 29]),
            _FakeBox(cls_id=0, conf=0.5, xyxy=[0, 0, 10, 30]),
        ],
        3: [_FakeBox(cls_id=0, conf=0.85, xyxy=[0, 5, 10, 35])],
        6: [_FakeBox(cls_id=16, conf=0.65, xyxy=[0, 0, 10, 30])],
    }
    model_inputs: list[int] = []

    def model(
        frame: NDArray[np.uint8], *, verbose: bool, conf: float, classes: list[int]
    ) -> list[_FakeResult]:
        assert frame.shape == (120, 140, 3)
        assert frame.dtype == np.uint8 and frame.flags.writeable
        frame_id, green, red = map(int, frame[0, 0])
        assert (green, red) == (17, 137)
        assert (verbose, conf, classes) == (False, 0.5, [0, 16])
        model_inputs.append(frame_id)
        return [_FakeResult(detections[frame_id])]

    _patch_env(monkeypatch, model, reader)

    # When: The worker samples every third frame and requires two distinct classes
    result = yolo_module._detect_worker(
        cancellation_pipe[0],
        video_path="video.mp4",
        model_path="model.pt",
        target_class_ids=[0, 16],
        min_confidence=0.5,
        sample_fps=3,
        min_box_h_ratio=0.25,
        min_hits=2,
    )

    # Then: Exact-height boxes count, repeated classes don't end sampling, and the next
    # unreadable frame is never requested once the second class has been found
    assert reader.requested_frames == model_inputs == [0, 3, 6]
    assert reader.close_calls == ["close"]
    assert result.detected_classes == ["person", "dog"]
    assert result.confidence == 0.85
    assert result.model == "model.pt"
    assert result.sampled_frames == 3


@pytest.mark.parametrize(
    ("total_frames", "failed_frame", "expected_reads", "expected_samples"),
    [
        pytest.param(0, None, [], 0, id="no-reported-frames"),
        pytest.param(7, 0, [0], 0, id="first-selected-read-fails"),
        pytest.param(7, 2, [0, 2], 1, id="later-selected-read-fails"),
    ],
)
def test_detect_worker_preserves_empty_or_partial_results_when_reads_fail(
    monkeypatch: pytest.MonkeyPatch,
    cancellation_pipe: tuple[Connection, Connection],
    total_frames: int,
    failed_frame: int | None,
    expected_reads: list[int],
    expected_samples: int,
) -> None:
    # Given: A zero-length or partially unreadable clip and one detectable class
    reader = _FakeReader(total_frames=total_frames, failed_frame=failed_frame)
    model = _FakeModel([_FakeBox(cls_id=0, conf=0.5, xyxy=[0, 0, 10, 25])])
    _patch_env(monkeypatch, model, reader)

    # When: The worker samples until it hits an unreadable frame or reaches the end
    result = yolo_module._detect_worker(
        cancellation_pipe[0],
        video_path="video.mp4",
        model_path="model.pt",
        target_class_ids=[0, 16],
        min_confidence=0.5,
        sample_fps=2,
        min_box_h_ratio=0.25,
        min_hits=2,
    )

    # Then: It closes the decoder and returns only detections from successful reads
    assert reader.requested_frames == expected_reads
    assert reader.close_calls == ["close"]
    assert result.sampled_frames == expected_samples
    assert result.detected_classes == (["person"] if expected_samples else [])
    assert result.confidence == (0.5 if expected_samples else 0.0)


def test_detect_worker_preserves_empty_result_for_unopenable_clip(
    cancellation_pipe: tuple[Connection, Connection],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: A clip path the real native reader cannot open.
    def fail_for_missing_clip(_frame: object, **_kwargs: object) -> list[_FakeResult]:
        pytest.fail("An unopenable clip must not invoke the model")

    monkeypatch.setattr(yolo_module, "_get_model", lambda *_args: fail_for_missing_clip)

    # When: The worker is asked to detect objects in the missing clip.
    result = yolo_module._detect_worker(
        cancellation_pipe[0], str(tmp_path / "missing.mp4"), "model.pt", [0], 0.5, 1, 0.1, 1
    )

    # Then: It preserves the old empty result semantics.
    assert result == FilterResult(
        detected_classes=[], confidence=0.0, model="model.pt", sampled_frames=0
    )


def test_detect_worker_rejects_result_if_cancelled_during_inference(
    monkeypatch: pytest.MonkeyPatch, cancellation_pipe: tuple[Connection, Connection]
) -> None:
    # Given: Inference that completes a detection after its job was cancelled.
    cancellation, cancel = cancellation_pipe
    reader = _FakeReader(total_frames=2)

    def model(*_args: object, **_kwargs: object) -> list[_FakeResult]:
        cancel.send_bytes(b"")
        return [_FakeResult([_FakeBox(cls_id=0, conf=0.9, xyxy=[0, 0, 100, 100])])]

    _patch_env(monkeypatch, model, reader)

    # When: The worker reaches the cancellation boundary after inference.
    with pytest.raises(ClipJobCancelled):
        yolo_module._detect_worker(cancellation, "clip.mp4", "model.pt", [0], 0.5, 1, 0.1, 1)

    # Then: It discards the result and closes the reader without another decode.
    assert reader.requested_frames == [0]
    assert reader.close_calls == ["close"]


@pytest.mark.parametrize(
    ("mps", "cuda", "expected_device"),
    [(False, False, "cpu"), (False, True, "cuda"), (True, True, "mps")],
)
def test_detect_worker_reuses_the_model_on_the_selected_device(
    monkeypatch: pytest.MonkeyPatch,
    cancellation_pipe: tuple[Connection, Connection],
    mps: bool,
    cuda: bool,
    expected_device: str,
) -> None:
    # Given: A model factory and a worker processing two clips on the same device.
    loads: list[str] = []
    placements: list[str] = []

    class Model(_FakeModel):
        def __init__(self, path: str) -> None:
            super().__init__([])
            loads.append(path)

        def to(self, device: str) -> Model:
            placements.append(device)
            return self

    monkeypatch.setattr(yolo_module, "YOLO_CLASS", Model)
    monkeypatch.setattr(yolo_module, "_MODEL_CACHE", {})
    monkeypatch.setattr(yolo_module.torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(yolo_module.torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(_native_media, "ClipReader", lambda _path: _FakeReader(total_frames=1))

    # When: The same worker handles each clip with the same weights.
    for clip in ("first.mp4", "second.mp4"):
        result = yolo_module._detect_worker(
            cancellation_pipe[0], clip, "model.pt", [0], 0.5, 1, 0.1, 1
        )
        assert result.sampled_frames == 1

    # Then: A single Python model is loaded and moved to the preferred device.
    assert loads == ["model.pt"]
    assert placements == [expected_device]


@pytest.mark.asyncio
async def test_filter_applies_camera_overrides_at_the_model_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancellation_pipe: tuple[Connection, Connection],
) -> None:
    # Given: A filter with defaults and a camera that requests different detection settings.
    weights = tmp_path / "model.pt"
    weights.touch()
    plugin = load_filter(FilterConfig(backend="yolo", config={"model_path": str(weights)}))
    overrides = FilterOverrides(
        classes=["dog"], min_confidence=0.75, sample_fps=3, min_box_h_ratio=0.5, min_hits=2
    )
    calls: list[tuple[int, float, list[int]]] = []

    def model(
        frame: NDArray[np.uint8], *, verbose: bool, conf: float, classes: list[int]
    ) -> list[_FakeResult]:
        calls.append((int(frame[0, 0, 0]), conf, classes))
        cls = classes[0]
        return [_FakeResult([_FakeBox(cls_id=cls, conf=0.9, xyxy=[0, 0, 10, 50])])]

    _patch_env(monkeypatch, model, _FakeReader(total_frames=7))

    async def run_inline(
        _pool: ClipWorkerPool,
        worker: Callable[[Connection, str, str, list[int], float, int, float, int], FilterResult],
        video_path: str,
        model_path: str,
        classes: list[int],
        conf: float,
        stride: int,
        box_ratio: float,
        min_hits: int,
    ) -> FilterResult:
        return worker(
            cancellation_pipe[0], video_path, model_path, classes, conf, stride, box_ratio, min_hits
        )

    monkeypatch.setattr(ClipWorkerPool, "run", run_inline)

    # When: The filter analyzes the camera's clip and then a clip with the standard settings.
    try:
        camera = await plugin.detect(tmp_path / "camera.mp4", overrides)
        standard = await plugin.detect(tmp_path / "standard.mp4")
    finally:
        await plugin.shutdown()

    # Then: Settings reach Python inference and subsequent calls use the original defaults.
    assert calls == [(0, 0.75, [16]), (3, 0.75, [16]), (6, 0.75, [16]), (0, 0.5, [0])]
    assert camera.detected_classes == ["dog"] and camera.sampled_frames == 3
    assert standard.detected_classes == ["person"] and standard.sampled_frames == 1
