"""Prepare the private clip libraries before Maturin invokes Cargo."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

import maturin
from build_native import preparation_environment

ConfigSettings = dict[str, str | list[str]]

# Metadata and source archives do not compile FFmpeg. The wheel hooks below do.
build_sdist = maturin.build_sdist
prepare_metadata_for_build_wheel = maturin.prepare_metadata_for_build_wheel
prepare_metadata_for_build_editable = maturin.prepare_metadata_for_build_editable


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
