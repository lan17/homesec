"""YOLO object detection filter plugin."""

from __future__ import annotations

import logging
import shutil
import threading
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from homesec.interfaces import ObjectFilter
from homesec.models.filter import FilterOverrides, FilterResult
from homesec.plugins._clip_workers import ClipWorkerPool, check_cancelled
from homesec.plugins.registry import PluginType, plugin

torch: Any
YOLO_CLASS: Any

try:
    import torch as _torch
    from ultralytics import YOLO as _YOLO  # type: ignore[attr-defined]
except Exception:
    torch = None
    YOLO_CLASS = None
else:
    torch = _torch
    YOLO_CLASS = _YOLO

logger = logging.getLogger(__name__)


class YoloFilterConfig(BaseModel):
    """YOLO filter settings.

    model_path accepts a filename; bare names resolve under ./yolo_cache.
    """

    model_config = {"extra": "forbid"}

    model_path: str = "yolo11n.pt"
    classes: list[str] = Field(default_factory=lambda: ["person"], min_length=1)
    min_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    sample_fps: int = Field(default=2, ge=1)
    min_box_h_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    min_hits: int = Field(default=1, ge=1)
    max_workers: int = Field(default=4, ge=1)


# COCO classes for humans and animals
HUMAN_ANIMAL_CLASSES = {
    0: "person",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
}

_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_MODEL_CACHE_LOCK = threading.Lock()
_YOLO_CACHE_DIR = Path.cwd() / "yolo_cache"


def _ensure_yolo_dependencies() -> None:
    """Fail fast with a clear error if YOLO dependencies are missing."""
    if torch is None or YOLO_CLASS is None:
        raise RuntimeError(
            "Missing dependency for YOLO filter. Install with: uv pip install ultralytics"
        )


def _resolve_requested_path(model_path: str) -> Path:
    requested = Path(model_path)
    if not requested.is_absolute() and requested.parent == Path("."):
        return _YOLO_CACHE_DIR / requested.name
    return requested


def _check_file_safe(key: str) -> str | None:
    """Call ultralytics check_file with type-safe result handling.

    Returns the resolved path string if found, None otherwise.
    """
    try:
        from ultralytics.utils.checks import check_file

        result = check_file(key)  # type: ignore[no-untyped-call]
        # Validate result is string (ultralytics may return various types)
        if isinstance(result, str):
            return result
        return None
    except Exception:
        return None


def _resolve_weights_path(model_path: str) -> Path:
    requested_path = _resolve_requested_path(model_path)
    if requested_path.exists():
        return requested_path

    resolved: Path | None = None
    try:
        for key in (str(requested_path), requested_path.name):
            candidate = _check_file_safe(key)
            if candidate and Path(candidate).exists():
                resolved = Path(candidate)
                break

        if resolved is None and requested_path.suffix.lower() == ".pt":
            try:
                if YOLO_CLASS is None:
                    raise RuntimeError("YOLO dependencies are not available")
                _ = YOLO_CLASS(requested_path.name)
                candidate = _check_file_safe(requested_path.name)
                if candidate and Path(candidate).exists():
                    resolved = Path(candidate)
            except Exception:
                resolved = None
    except Exception:
        resolved = None

    if resolved is None:
        return requested_path

    if requested_path.suffix.lower() == ".pt" and resolved != requested_path:
        try:
            requested_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(resolved, requested_path)
            return requested_path
        except Exception:
            return resolved

    return resolved


def _get_model(model_path: str, device: str) -> Any:
    """Get or create a cached YOLO model instance.

    Thread-safe: uses a lock to prevent duplicate model loading when
    multiple threads access the cache simultaneously.
    """
    key = (model_path, device)
    # Fast path: check without lock (safe for reads)
    model = _MODEL_CACHE.get(key)
    if model is not None:
        return model

    # Slow path: acquire lock for potential write
    with _MODEL_CACHE_LOCK:
        # Double-check after acquiring lock
        model = _MODEL_CACHE.get(key)
        if model is None:
            if YOLO_CLASS is None:
                raise RuntimeError("YOLO dependencies are not available")
            model = YOLO_CLASS(model_path).to(device)
            _MODEL_CACHE[key] = model
        return model


@plugin(plugin_type=PluginType.FILTER, name="yolo")
class YOLOFilter(ObjectFilter):
    """YOLO-based object detection filter.

    Uses spawned processes for CPU/GPU-bound inference.
    Supports frame sampling and early exit on detection.
    Bare model filenames resolve under ./yolo_cache and auto-download if missing.
    """

    config_cls = YoloFilterConfig

    @classmethod
    def create(cls, config: YoloFilterConfig) -> ObjectFilter:
        return cls(config)

    def __init__(self, settings: YoloFilterConfig) -> None:
        """Initialize YOLO filter with validated settings.

        Args:
            settings: YOLO-specific configuration (model_path, classes, thresholds)
                      Also assumes settings.max_workers is populated.
        """
        _ensure_yolo_dependencies()
        self._settings = settings
        self.model_path = _resolve_weights_path(str(settings.model_path))
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        self._class_id_cache: dict[tuple[str, ...], list[int]] = {}

        self._workers = ClipWorkerPool(settings.max_workers)

        logger.info(
            "YOLOv8Filter initialized: model=%s, classes=%s, confidence=%.2f",
            self.model_path,
            self._settings.classes,
            self._settings.min_confidence,
        )

    async def detect(
        self,
        video_path: Path,
        overrides: FilterOverrides | None = None,
    ) -> FilterResult:
        """Detect objects in video clip.

        Samples frames at the configured stride until enough distinct classes are detected.
        """
        if self._workers.closed:
            raise RuntimeError("Filter has been shut down")

        effective = self._apply_overrides(overrides)
        target_class_ids = self._class_ids_for(effective.classes)

        return await self._workers.run(
            _detect_worker,
            str(video_path),
            str(self.model_path),
            target_class_ids,
            effective.min_confidence,
            effective.sample_fps,
            effective.min_box_h_ratio,
            effective.min_hits,
        )

    async def shutdown(self, timeout: float | None = None) -> None:
        """Stop admission and drain workers within the supplied time budget."""
        logger.info("Shutting down YOLOv8Filter...")
        await self._workers.shutdown(timeout)
        logger.info("YOLOv8Filter shutdown complete")

    async def ping(self) -> bool:
        """Check that the filter accepts work and its weights exist."""
        return not self._workers.closed and self.model_path.exists()

    def _apply_overrides(self, overrides: FilterOverrides | None) -> YoloFilterConfig:
        if overrides is None:
            return self._settings
        update = overrides.model_dump(exclude_none=True)
        return self._settings.model_copy(update=update)

    def _class_ids_for(self, classes: list[str]) -> list[int]:
        key = tuple(classes)
        cached = self._class_id_cache.get(key)
        if cached is not None:
            return cached
        target_class_ids = [cid for cid, name in HUMAN_ANIMAL_CLASSES.items() if name in classes]
        if not target_class_ids:
            raise ValueError(f"No valid classes found in config: {classes}")
        self._class_id_cache[key] = target_class_ids
        return target_class_ids


def _detect_worker(
    cancellation: Connection,
    video_path: str,
    model_path: str,
    target_class_ids: list[int],
    min_confidence: float,
    sample_fps: int,
    min_box_h_ratio: float,
    min_hits: int,
) -> FilterResult:
    """Decode and classify frames in the process that owns the cached model."""
    # Load native media only in the worker, when a clip requires decoding.
    from homesec import _native_media

    check_cancelled(cancellation)
    _ensure_yolo_dependencies()

    # Determine device
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = _get_model(model_path, device)
    model_name = Path(model_path).name
    check_cancelled(cancellation)
    try:
        reader = _native_media.ClipReader(video_path)
    except _native_media.ClipOpenError:
        check_cancelled(cancellation)
        return FilterResult(detected_classes=[], confidence=0.0, model=model_name, sampled_frames=0)

    detected_classes: list[str] = []
    max_confidence = 0.0
    sampled_frames = 0

    with reader:
        metadata = reader.metadata()
        min_box_h = metadata.height * min_box_h_ratio
        for frame_idx in range(0, metadata.frame_count, sample_fps):
            check_cancelled(cancellation)
            sample = reader.read_bgr(frame_idx)
            check_cancelled(cancellation)
            if sample is None:
                break

            # Reshaping checks the packed byte count. Copy for writable YOLO input.
            frame = (
                np.frombuffer(sample.data, dtype=np.uint8)
                .reshape(sample.height, sample.width, 3)
                .copy()
            )
            sampled_frames += 1
            results = model(frame, verbose=False, conf=min_confidence, classes=target_class_ids)
            check_cancelled(cancellation)

            for result in results:
                for box in result.boxes:
                    cls = int(box.cls[0])
                    class_name = HUMAN_ANIMAL_CLASSES.get(cls)
                    if not class_name:
                        continue

                    xyxy = box.xyxy[0].tolist()
                    box_h = xyxy[3] - xyxy[1]
                    if box_h < min_box_h:
                        continue

                    confidence = float(box.conf[0])
                    if class_name not in detected_classes:
                        detected_classes.append(class_name)
                    max_confidence = max(max_confidence, confidence)

                    if len(detected_classes) >= min_hits:
                        return FilterResult(
                            detected_classes=detected_classes,
                            confidence=max_confidence,
                            model=model_name,
                            sampled_frames=sampled_frames,
                        )

    return FilterResult(
        detected_classes=detected_classes,
        confidence=max_confidence,
        model=model_name,
        sampled_frames=sampled_frames,
    )
