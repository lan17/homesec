"""Spawned frame preparation for the OpenAI analyzer."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path

from homesec.plugins._clip_workers import check_cancelled


@dataclass(frozen=True)
class _PreparedFrame:
    jpeg: bytes
    timestamp_ms: float


def _prepare_frames(
    cancellation: Connection, video_path: Path, max_frames: int, max_size: int, quality: int
) -> list[_PreparedFrame]:
    """Read only the selected frames, returning compressed bytes to the parent."""
    # Initialize FFmpeg in the spawned preparation process.
    from homesec._native_media import ClipOpenError, ClipReader

    try:
        reader = ClipReader(str(video_path))
    except ClipOpenError:
        return []

    with reader:
        count = reader.metadata().frame_count
        if count == 0:
            return []
        indices: Iterable[int]
        if count <= max_frames:
            indices = range(count)
        else:
            step = count / max_frames
            indices = (int(i * step) for i in range(max_frames))
        frames = []
        for index in indices:
            check_cancelled(cancellation)
            sample = reader.read_jpeg(index, max_size, quality)
            if sample is not None:
                frames.append(_PreparedFrame(sample.data, sample.timestamp_ms))
        return frames
