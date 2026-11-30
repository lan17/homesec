from __future__ import annotations

from typing import Protocol


class FramePipeline(Protocol):
    """Decode RTSP frames for motion detection.

    Implementations should assume `start()` is called only after `stop()`,
    and `stop()` must be safe to call when already stopped.
    """

    frame_width: int | None
    frame_height: int | None

    def start(self, rtsp_url: str) -> None: ...

    def stop(self) -> None: ...

    def read_frame(self, timeout_s: float) -> bytes | None: ...

    def is_running(self) -> bool: ...

    def exit_code(self) -> int | None: ...
