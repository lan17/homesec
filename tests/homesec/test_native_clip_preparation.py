"""Behavioral tests for the private native clip preparation boundary."""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import platform
import shutil
from pathlib import Path

import numpy as np
import psutil
import pytest
from PIL import Image

from homesec import _native_media
from tests.homesec.fixtures.clip_preparation.baseline import (
    FIXTURE_DIR,
    MANIFEST_PATH,
    synthetic_frame_identity,
    timestamp_label,
)

FROZEN = json.loads(MANIFEST_PATH.read_text())["fixtures"]


def test_native_preparation_reports_the_pinned_local_profile() -> None:
    # Given: The packaged extension and the supported fixture format families.
    required_decoders = {"h264", "hevc", "mpeg4", "libdav1d"}
    required_demuxers = {"h264", "matroska", "avi", "mov"}

    # When: Reading metadata from the live linked media implementation.
    identity = _native_media.build_info()
    demuxers = {alias for names in _native_media.available_demuxers() for alias in names.split(",")}

    # Then: The actual image reader has the correct capabilities and private profile.
    assert identity["ffmpeg_version"] == "8.1.3"
    assert identity["build_id"].startswith("ffmpeg-8.1.3-")
    for flag in ("--disable-network", "--disable-muxers", "--disable-programs", "--disable-gpl"):
        assert flag in identity["ffmpeg_configuration"]
    if platform.machine().lower() in {"aarch64", "arm64"}:
        assert "--disable-asm" in identity["ffmpeg_configuration"]
    assert required_decoders <= set(_native_media.available_video_decoders())
    assert required_demuxers <= demuxers


def test_hevc_seek_after_delayed_output_returns_the_requested_final_frame() -> None:
    # Given: An HEVC clip whose penultimate read drains the decoder.
    path = FIXTURE_DIR / "hevc-uncounted.mkv"
    with _native_media.ClipReader(str(path)) as fresh:
        expected = fresh.read_bgr(15)
    assert expected is not None and expected.timestamp_ms == 1500.0

    # When: Seeking from the penultimate frame to the last frame in one reader.
    with _native_media.ClipReader(str(path)) as reader:
        previous = reader.read_jpeg(14, 60, 85)
        actual = reader.read_bgr(15)

    # Then: Buffered output from the prior decoder position does not affect the seek.
    assert previous is not None and previous.timestamp_ms == pytest.approx(1400.0)
    assert actual is not None
    assert (actual.timestamp_ms, actual.data) == (expected.timestamp_ms, expected.data)


def test_av1_mp4_decodes_with_the_installed_software_decoder() -> None:
    # Given: A generated AV1 MP4 at 15 fps with distinct content across frames.
    path = FIXTURE_DIR / "av1-software.mp4"

    # When: Reading indexed BGR and JPEG samples through the installed package.
    with _native_media.ClipReader(str(path)) as reader:
        first = reader.read_bgr(0)
        fourth = reader.read_bgr(3)
        jpeg = reader.read_jpeg(6, 48, 85)

    # Then: Both preparation modes decode real frames with the correct time and size.
    assert first is not None and fourth is not None and jpeg is not None
    assert (first.width, first.height, first.timestamp_ms) == (96, 64, 0.0)
    assert fourth.timestamp_ms == pytest.approx(200.0)
    assert fourth.data != first.data
    with Image.open(io.BytesIO(jpeg.data)) as decoded:
        assert decoded.size == (48, 32)
    assert jpeg.timestamp_ms == pytest.approx(400.0)


@pytest.mark.parametrize("name", sorted(FROZEN))
@pytest.mark.parametrize("consumer", ("yolo", "vlm"))
def test_native_indexed_samples_retain_frozen_metadata_identity_and_labels(
    name: str, consumer: str
) -> None:
    # Given: The original reader's media metadata and consumer-specific sample sequence.
    baseline = FROZEN[name]
    expected_metadata = baseline["metadata"]

    # When: A fresh native reader processes exactly those indexed requests.
    with _native_media.ClipReader(str(FIXTURE_DIR / name)) as reader:
        metadata = reader.metadata()
        actual = [reader.read_bgr(sample["index"]) for sample in baseline[consumer]["samples"]]

    # Then: Media identity, oriented dimensions, labels and failed reads match the baseline,
    # and returned buffers are still readable after the media handle closes.
    assert (metadata.frame_count, metadata.width, metadata.height) == (
        expected_metadata["frame_count"],
        expected_metadata["width"],
        expected_metadata["height"],
    )
    assert metadata.fps == pytest.approx(expected_metadata["fps"])
    for native, expected in zip(actual, baseline[consumer]["samples"], strict=True):
        if not expected["ok"]:
            assert native is None
            continue
        assert native is not None
        assert (native.width, native.height) == (expected["width"], expected["height"])
        assert timestamp_label(native.timestamp_ms) == expected["label"]
        assert len(native.data) == native.width * native.height * 3
        if "synthetic_identity" in expected:
            frame = np.frombuffer(native.data, np.uint8).reshape(native.height, native.width, 3)
            assert (
                synthetic_frame_identity(frame, expected_metadata["orientation_deg"])
                == expected["synthetic_identity"]
            )


@pytest.mark.parametrize("name", sorted(FROZEN))
def test_native_jpeg_returns_the_frozen_successes_labels_and_dimensions(name: str) -> None:
    # Given: The VLM sample schedule and settings from the original analyzer.
    baseline = FROZEN[name]["vlm"]

    # When: The native implementation prepares JPEGs for that schedule.
    with _native_media.ClipReader(str(FIXTURE_DIR / name)) as reader:
        actual = [
            reader.read_jpeg(sample["index"], baseline["max_size"], baseline["quality"])
            for sample in baseline["samples"]
        ]

    # Then: Individual skips, labels and decoded dimensions preserve the consumer contract.
    for native, expected in zip(actual, baseline["samples"], strict=True):
        if not expected["ok"]:
            assert native is None
            continue
        assert native is not None
        assert timestamp_label(native.timestamp_ms) == expected["label"]
        assert (native.width, native.height) == (
            expected["jpeg"]["width"],
            expected["jpeg"]["height"],
        )
        with Image.open(io.BytesIO(native.data)) as image:
            image.load()
            assert image.format == "JPEG"
            assert image.size == (native.width, native.height)


def test_native_owns_sample_bytes_and_releases_the_clip_descriptor(tmp_path: Path) -> None:
    # Given: A local clip with multiple distinct frames.
    clip = tmp_path / "owned.mp4"
    shutil.copyfile(FIXTURE_DIR / "h264-bframes.mp4", clip)

    # When: Reading the first sample, seeking again, and closing explicitly.
    reader = _native_media.ClipReader(str(clip))
    try:
        first = reader.read_bgr(0)
        assert first is not None
        first_digest = hashlib.sha256(first.data).digest()
        later = reader.read_bgr(3)
        assert later is not None
    finally:
        reader.close()

    # Then: Earlier bytes remain owned independently of later reads and decoder lifetime.
    assert str(clip.resolve()) not in {entry.path for entry in psutil.Process().open_files()}
    assert hashlib.sha256(first.data).digest() == first_digest
    assert later.data != first.data
    with pytest.raises(RuntimeError, match="closed"):
        reader.read_bgr(0)
    reader.close()


def test_native_rejects_directory_fifo_url_and_secondary_clip_input(tmp_path: Path) -> None:
    # Given: Nonregular paths and a playlist pointing to a valid local video.
    fifo = tmp_path / "not-a-clip.mp4"
    os.mkfifo(fifo)
    clip = tmp_path / "secondary.mp4"
    shutil.copyfile(FIXTURE_DIR / "h264-bframes.mp4", clip)
    playlist = tmp_path / "external.ffconcat"
    playlist.write_text("ffconcat version 1.0\nfile 'secondary.mp4'\n")
    # Confirm a readable target exists so the denial does not rely on a missing file.
    with _native_media.ClipReader(str(clip)) as reader:
        assert reader.read_bgr(0) is not None

    # When: Opening each input as a standalone local clip.
    # Then: The extension never opens any secondary input, including a local one.
    for path in (tmp_path, fifo, playlist, "http://127.0.0.1:9/clip.mp4"):
        with pytest.raises(_native_media.ClipOpenError):
            _native_media.ClipReader(str(path))


def test_native_failed_open_leaves_no_descriptor_for_invalid_clip(tmp_path: Path) -> None:
    # Given: A regular file whose bytes do not identify a video.
    invalid = tmp_path / "unsupported.mp4"
    invalid.write_bytes(b"not a video")

    # When: Opening it fails repeatedly after acquiring a descriptor.
    for _ in range(4):
        with pytest.raises(_native_media.ClipOpenError):
            _native_media.ClipReader(str(invalid))

    # Then: Failure leaves no open file handle and can cross a spawned worker boundary.
    assert str(invalid.resolve()) not in {entry.path for entry in psutil.Process().open_files()}
    error = _native_media.ClipOpenError("Local clip format could not be read")
    assert isinstance(pickle.loads(pickle.dumps(error)), _native_media.ClipOpenError)


def test_native_jpeg_preserves_pillow_size_and_effective_quality() -> None:
    # Given: A non-square video and the integer qualities accepted by current configuration.
    clip = FIXTURE_DIR / "h264-bframes.mp4"
    qualities = (-2, -1, 0, 1, 75, 100, 101, 2**31, 2**32 - 1)
    reference = Image.new("RGB", (40, 20))
    expected = {}
    for quality in qualities:
        encoded = io.BytesIO()
        reference.save(encoded, format="JPEG", quality=quality)
        with Image.open(encoded) as image:
            expected[quality] = image.quantization

    # When: Preparing the first sample without requesting any downscale.
    with _native_media.ClipReader(str(clip)) as reader:
        samples = [reader.read_jpeg(0, 2**130, quality) for quality in qualities]

    # Then: Dimensions stay original and both luma and chroma quality tables match Pillow.
    metadata = FROZEN[clip.name]["metadata"]
    for quality, sample in zip(qualities, samples, strict=True):
        assert sample is not None
        assert (sample.width, sample.height) == (metadata["width"], metadata["height"])
        with Image.open(io.BytesIO(sample.data)) as image:
            assert image.quantization == expected[quality]


def test_native_jpeg_defers_invalid_settings_until_a_frame_is_decoded() -> None:
    # Given: A clip with valid samples and settings the old extractor rejected during encoding.
    clip = FIXTURE_DIR / "h264-bframes.mp4"

    # When: A sample is unavailable, and when a real sample would use the same settings.
    with _native_media.ClipReader(str(clip)) as reader:
        # Then: Missing samples skip settings entirely and valid samples get the expected errors.
        assert reader.read_jpeg(reader.metadata().frame_count, 0, 2**63) is None
        for size in (-(2**31), -1, 0, 1):
            with pytest.raises(ValueError, match="height and width"):
                reader.read_jpeg(0, size, 75)
        for size in (-(2**130), -(2**31) - 1):
            with pytest.raises(OverflowError):
                reader.read_jpeg(0, size, 75)
        for quality in (-(2**63) - 1, 2**63):
            with pytest.raises(OverflowError, match="too large"):
                reader.read_jpeg(0, 1024, quality)
