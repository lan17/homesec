from __future__ import annotations

from pathlib import Path
from typing import Protocol


class RecordingHandle(Protocol):
    """Opaque recorder-owned lifetime with process information for operational logs."""

    @property
    def pid(self) -> int: ...

    @property
    def returncode(self) -> int | None: ...


class Recorder(Protocol):
    def start(self, output_file: Path, stderr_log: Path) -> RecordingHandle | None: ...

    def stop(self, proc: RecordingHandle, output_file: Path | None) -> bool | None:
        """Finalize the clip; False refuses handoff, None retains legacy behavior."""
        ...

    def is_alive(self, proc: RecordingHandle) -> bool: ...
