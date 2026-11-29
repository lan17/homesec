"""Prepare the private clip libraries before Maturin invokes Cargo."""

from __future__ import annotations

import gzip
import os
import tarfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import maturin
from build_native import preparation_environment, preparation_source_archives

ConfigSettings = dict[str, str | list[str]]

# Metadata and source archives do not compile FFmpeg. The wheel hooks below do.
prepare_metadata_for_build_wheel = maturin.prepare_metadata_for_build_wheel
prepare_metadata_for_build_editable = maturin.prepare_metadata_for_build_editable


def build_sdist(sdist_directory: str, config_settings: ConfigSettings | None = None) -> str:
    sources = preparation_source_archives()
    with TemporaryDirectory(dir=sdist_directory) as scratch:
        name = maturin.build_sdist(scratch, config_settings)
        root = name.removesuffix(".tar.gz")
        folder = f"{root}/native/clip_preparation/source"
        entries = {f"{folder}/{source.name}": source for source in sources}
        result = Path(scratch) / "complete.tar.gz"
        with (
            tarfile.open(Path(scratch) / name, "r:gz") as original,
            result.open("wb") as raw,
            gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as compressed,
            tarfile.open(fileobj=compressed, mode="w") as bundled,
        ):
            for member in original:
                if member.name not in entries:
                    bundled.addfile(
                        member, original.extractfile(member) if member.isfile() else None
                    )
            for path, source in entries.items():
                member = tarfile.TarInfo(path)
                member.mode = 0o644
                member.size = source.stat().st_size
                with source.open("rb") as archive:
                    bundled.addfile(member, archive)
        result.replace(Path(sdist_directory) / name)
    return name


@contextmanager
def _private_media_environment() -> Iterator[None]:
    original = os.environ.copy()
    private = preparation_environment()
    os.environ.clear()
    os.environ.update(private)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(original)


def build_wheel(
    wheel_directory: str,
    config_settings: ConfigSettings | None = None,
    metadata_directory: str | None = None,
) -> str:
    with _private_media_environment():
        return maturin.build_wheel(wheel_directory, config_settings, metadata_directory)


def build_editable(
    wheel_directory: str,
    config_settings: ConfigSettings | None = None,
    metadata_directory: str | None = None,
) -> str:
    with _private_media_environment():
        return maturin.build_editable(wheel_directory, config_settings, metadata_directory)
