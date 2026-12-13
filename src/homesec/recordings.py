"""Validate local recording identities for recovery and retention."""

from __future__ import annotations

import logging
import os
import stat
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from homesec.models.clip import Clip

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecordingRoot:
    """A source's published camera identity and its local metadata reader."""

    path: Path
    camera_name: str
    inspect: Callable[[Path], Clip | None]
    publishing: Callable[[str], bool] | None = None


@dataclass(frozen=True)
class FileIdentity:
    device: int
    inode: int
    size: int
    modified_ns: int

    @classmethod
    def read(cls, path: Path) -> FileIdentity:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            raise ValueError("Expected a nonempty regular recording")
        return cls(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)

    def matches(self, path: Path) -> bool:
        try:
            return self == self.read(path)
        except (OSError, ValueError):
            return False


@dataclass(frozen=True)
class Recording:
    clip: Clip
    identity: FileIdentity


class RecordingRoots:
    """Group cameras sharing a flat output directory, preserving source ownership."""

    def __init__(self, roots: Iterable[RecordingRoot]) -> None:
        self._roots: dict[Path, list[RecordingRoot]] = {}
        self._directories: dict[Path, Path] = {}
        for root in roots:
            # Anchor configured parents once (e.g. macOS /tmp -> /private/tmp).
            # Neither the recording directory itself nor a candidate may be a link.
            configured = root.path.absolute()
            directory = configured.parent.resolve() / configured.name
            self._directories[configured] = directory
            sources = self._roots.setdefault(directory, [])
            if any(source.camera_name == root.camera_name for source in sources):
                logger.error(
                    "Ambiguous recording owner %s in %s. Use distinct camera names or output directories.",
                    root.camera_name,
                    directory,
                )
            sources.append(root)

    def canonical_path(self, path: Path) -> Path:
        path = path.absolute()
        return self._directories.get(path.parent, path.parent) / path.name

    def __contains__(self, path: Path) -> bool:
        return self.canonical_path(path).parent in self._roots

    def inspect(self, path: Path) -> Recording | None:
        """Return None only for a positively identified unmarked file."""
        path = self.canonical_path(path)
        root = path.parent
        sources = self._roots[root]
        if path.suffix != ".mp4" or root.resolve(strict=True) != root:
            raise ValueError("Recording outside its configured directory")
        identity = FileIdentity.read(path)
        clip = sources[0].inspect(path)
        if not identity.matches(path):
            raise ValueError("Recording changed during inspection")
        if clip is None:
            return None
        if (
            clip.completion_id is None
            or clip.clip_id != path.stem
            or self.canonical_path(clip.local_path) != path
            or sum(source.camera_name == clip.camera_name for source in sources) != 1
        ):
            raise ValueError("Recording identity does not match one configured source")
        return Recording(clip.model_copy(update={"local_path": path}), identity)

    def batches(self) -> Iterator[list[Path]]:
        """Advance each directory a bounded number of entries per turn."""
        pending = [self._scan(root) for root in self._roots]
        while pending:
            for scan in pending.copy():
                paths = next(scan, None)
                if paths is None:
                    pending.remove(scan)
                else:
                    yield paths

    def _scan(self, root: Path) -> Iterator[list[Path]]:
        try:
            if root.resolve(strict=True) != root:
                raise ValueError("Symlinked recording directory")
            with os.scandir(root) as entries:
                while batch := list(islice(entries, 16)):
                    # Publication precedes the callback. Let the originating writer
                    # hand off first even when many older receipts are being scanned.
                    yield [
                        Path(entry.path)
                        for entry in batch
                        if entry.name.endswith(".mp4")
                        and not any(
                            source.publishing and source.publishing(entry.name)
                            for source in self._roots[root]
                        )
                    ]
        except (OSError, ValueError, RuntimeError):
            # Path.resolve raises RuntimeError for symlink loops before Python 3.13.
            logger.warning("Recording directory unavailable for recovery: %s", root)
