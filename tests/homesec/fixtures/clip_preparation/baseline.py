"""Test-only reference for the original OpenCV analysis reader and Pillow JPEG path."""

from __future__ import annotations

import hashlib
import io
import platform
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

FIXTURE_DIR = Path(__file__).parent
MANIFEST_PATH = FIXTURE_DIR / "manifest.json"


def reference_identity() -> dict[str, str | list[str]]:
    ffmpeg_build = [
        line.strip()
        for line in cv2.getBuildInformation().splitlines()
        if line.strip().startswith(("FFMPEG:", "avcodec:", "avformat:", "avutil:", "swscale:"))
    ]
    return {
        "platform": platform.system(),
        "machine": platform.machine(),
        "opencv": cv2.__version__,
        "pillow": Image.__version__,
        "decoder": ffmpeg_build,
    }


def _metadata(capture: cv2.VideoCapture) -> dict[str, bool | int | float]:
    return {
        "opened": capture.isOpened(),
        "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": capture.get(cv2.CAP_PROP_FPS),
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "orientation_deg": int(capture.get(cv2.CAP_PROP_ORIENTATION_META)),
    }


def timestamp_label(timestamp_ms: float) -> str:
    """Freeze the original analyzer's presentation label independently of production."""
    total_seconds = max(0.0, timestamp_ms / 1000.0)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{int(hours):02d}:{int(minutes):02d}:{seconds:05.2f}"


def synthetic_frame_identity(frame: np.ndarray, orientation_deg: int) -> dict[str, Any]:
    """Read the authored frame number and displayed corner colors even after lossy decoding."""
    height, width = frame.shape[:2]
    corners = (
        frame[height // 8, width // 8],
        frame[height // 8, width * 7 // 8],
        frame[height * 7 // 8, width // 8],
        frame[height * 7 // 8, width * 7 // 8],
    )
    # OpenCV's metadata is the applied clockwise rotation. Recover the authored tile order.
    original = np.rot90(frame, orientation_deg // 90)
    marker_left = (original.shape[1] - 60) // 2
    return {
        "frame_number": sum(
            1 << bit if original[27, marker_left + 4 + 10 * bit].mean() >= 128 else 0
            for bit in range(6)
        ),
        "corner_colors": [
            sum(1 << channel if component >= 128 else 0 for channel, component in enumerate(pixel))
            for pixel in corners
        ],
    }


def _sample(
    index: int, frame: np.ndarray, timestamp_ms: float, orientation_deg: int | None
) -> dict[str, Any]:
    height, width = frame.shape[:2]
    coordinates = (
        (width // 8, height // 8),
        (width * 7 // 8, height // 8),
        (width // 8, height * 7 // 8),
        (width * 7 // 8, height * 7 // 8),
        (width // 2, height // 2),
    )
    sample = {
        "index": index,
        "ok": True,
        "timestamp_s": timestamp_ms / 1000.0,
        "label": timestamp_label(timestamp_ms),
        "width": width,
        "height": height,
        "pixel_probes": [[x, y, *frame[y, x].tolist()] for x, y in coordinates],
        "bgr_sha256": hashlib.sha256(frame.tobytes()).hexdigest(),
    }
    if orientation_deg is not None:
        sample["synthetic_identity"] = synthetic_frame_identity(frame, orientation_deg)
    return sample


def reference_jpeg(frame: np.ndarray, max_size: int, quality: int) -> tuple[bytes, int, int]:
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    width, height = image.size
    if max(width, height) > max_size:
        if width > height:
            size = (max_size, int(height * (max_size / width)))
        else:
            size = (int(width * (max_size / height)), max_size)
        image = image.resize(size, Image.Resampling.LANCZOS)
    with io.BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=quality)
        contents = buffer.getvalue()
    return contents, image.width, image.height


def _jpeg(frame: np.ndarray, max_size: int, quality: int) -> dict[str, Any]:
    contents, width, height = reference_jpeg(frame, max_size, quality)
    return {
        "width": width,
        "height": height,
        "bytes": len(contents),
        "sha256": hashlib.sha256(contents).hexdigest(),
    }


def capture_fixture(
    path: Path, *, stride: int, max_frames: int, max_size: int = 59, quality: int = 80
) -> dict[str, Any]:
    """Observe two independent readers with the original consumer loops.

    The YOLO reference runs without any class hits, so its only early exit is a
    selected read failing. The VLM reference continues past a failed read. Reading
    a timestamp for evidence does not change the YOLO worker's inputs.
    """
    yolo: list[dict[str, Any]] = []
    capture = cv2.VideoCapture(str(path))
    try:
        metadata = _metadata(capture)
        count = int(metadata["frame_count"])
        orientation = (
            None if path.name == "astronaut-person.mp4" else int(metadata["orientation_deg"])
        )
        for index in range(0, count, stride):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                yolo.append({"index": index, "ok": False})
                break
            yolo.append(_sample(index, frame, capture.get(cv2.CAP_PROP_POS_MSEC), orientation))
    finally:
        capture.release()

    vlm: list[dict[str, Any]] = []
    capture = cv2.VideoCapture(str(path))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= max_frames:
            indices = range(count)
        else:
            # Match the original floating-point step, including its rounding.
            step = count / max_frames
            indices = [int(i * step) for i in range(max_frames)]
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                vlm.append({"index": index, "ok": False})
                continue
            sample = _sample(index, frame, capture.get(cv2.CAP_PROP_POS_MSEC), orientation)
            sample["jpeg"] = _jpeg(frame, max_size, quality)
            vlm.append(sample)
    finally:
        capture.release()

    return {
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "metadata": metadata,
        "yolo": {"stride": stride, "samples": yolo},
        "vlm": {
            "max_frames": max_frames,
            "max_size": max_size,
            "quality": quality,
            "samples": vlm,
        },
    }
