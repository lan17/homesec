"""Check the frozen OpenCV reference corpus and its analysis-consumer boundaries."""

from __future__ import annotations

import base64
import io
import json
import multiprocessing
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from PIL import Image

from homesec.models.filter import FilterResult
from homesec.models.vlm import VLMConfig, VLMPreprocessConfig
from homesec.plugins.analyzers import openai as openai_module
from homesec.plugins.filters import yolo as yolo_module
from tests.homesec.fixtures.clip_preparation.baseline import (
    FIXTURE_DIR,
    MANIFEST_PATH,
    capture_fixture,
    reference_identity,
    synthetic_frame_identity,
)

MANIFEST = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
FIXTURES: dict[str, Any] = MANIFEST["fixtures"]


def _structure(sample: dict[str, Any]) -> dict[str, Any]:
    fields = ("index", "ok", "label", "width", "height", "synthetic_identity")
    structure = {key: sample[key] for key in fields if key in sample}
    if "jpeg" in sample:
        structure["jpeg_dimensions"] = (sample["jpeg"]["width"], sample["jpeg"]["height"])
    return structure


@pytest.mark.parametrize("name", FIXTURES)
def test_frozen_opencv_corpus_samples(name: str) -> None:
    # Given: A hashed clip and frozen observations from both analysis read loops.
    frozen = FIXTURES[name]
    yolo = frozen["yolo"]
    vlm = frozen["vlm"]

    # When: Taking the same indexed reads through the reference OpenCV implementation.
    actual = capture_fixture(
        FIXTURE_DIR / name,
        stride=yolo["stride"],
        max_frames=vlm["max_frames"],
        max_size=vlm["max_size"],
        quality=vlm["quality"],
    )

    # Then: Container identity, selected images, labels, dimensions and failures match.
    assert actual["file_sha256"] == frozen["file_sha256"]
    same_reference = reference_identity() == MANIFEST["baseline"]
    if name == "untimed.h264" and not same_reference:
        # An unknown-duration stream has no usable count. Bundled FFmpeg versions
        # may report different nominal rates and, consequently, different sentinels.
        assert actual["metadata"]["frame_count"] <= 0
        for field in ("opened", "width", "height", "orientation_deg"):
            assert actual["metadata"][field] == frozen["metadata"][field]
    else:
        assert actual["metadata"] == frozen["metadata"]
    for consumer in ("yolo", "vlm"):
        actual_samples = actual[consumer]["samples"]
        frozen_samples = frozen[consumer]["samples"]
        assert [_structure(sample) for sample in actual_samples] == [
            _structure(sample) for sample in frozen_samples
        ]
        if same_reference:
            assert actual_samples == frozen_samples


def test_corpus_exercises_container_metadata_edges() -> None:
    # Given: Stream and packet properties for the fixed source bitstreams.
    h264 = FIXTURES["h264-bframes.mp4"]
    mpeg4 = FIXTURES["mpeg4-part2.avi"]
    hevc = FIXTURES["hevc-uncounted.mkv"]
    vfr = FIXTURES["variable-rate.mov"]
    offset = FIXTURES["nonzero-start.mp4"]
    untimed = FIXTURES["untimed.h264"]
    multi = FIXTURES["two-video-streams.mp4"]

    # When: Inspecting the checked-in container properties and observed OpenCV metadata.
    codecs = [clip["container"]["streams"][0]["codec_name"] for clip in (h264, mpeg4, hevc)]
    first, second = multi["container"]["streams"]
    uncounted = hevc["container"]["streams"][0]

    # Then: Each fixture actually has the source properties that define its scenario.
    assert codecs == ["h264", "mpeg4", "hevc"]
    assert h264["container"]["streams"][0]["has_b_frames"] > 0
    assert "nb_frames" not in uncounted and hevc["metadata"]["frame_count"] > 0
    assert len(vfr["container"]["distinct_pts_steps"]) > 1
    assert any(
        sample["index"] != sample["synthetic_identity"]["frame_number"]
        for sample in vfr["vlm"]["samples"]
        if sample["ok"]
    )
    assert float(offset["container"]["streams"][0]["start_time"]) > 0
    assert offset["vlm"]["samples"][0]["label"] == "00:00:00.00"
    assert "duration" not in untimed["container"]["format"]
    assert untimed["container"]["packets_without_pts"] == untimed["container"]["packet_count"] > 0
    assert untimed["yolo"]["samples"] == untimed["vlm"]["samples"] == []
    assert (first["disposition"]["default"], second["disposition"]["default"]) == (0, 1)
    assert multi["metadata"]["width"] == first["width"] != second["width"]


@pytest.mark.parametrize("name", ["rotate-90.mp4", "truncated.mp4"])
def test_yolo_worker_sees_oriented_corpus_samples_until_failed_read(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A real clip and a recording model boundary that never produces a hit.
    frozen = FIXTURES[name]
    orientation = frozen["metadata"]["orientation_deg"]
    frames = []

    def model(frame: np.ndarray, **_kwargs: Any) -> list[object]:
        frames.append((frame.shape, synthetic_frame_identity(frame, orientation)))
        return []

    monkeypatch.setattr(yolo_module, "_get_model", lambda *_args: model)

    # When: The detector worker samples BGR frames from the same clip.
    receiver, sender = multiprocessing.get_context("spawn").Pipe(duplex=False)
    with receiver, sender:
        result = yolo_module._detect_worker(
            receiver,
            video_path=str(FIXTURE_DIR / name),
            model_path="fixture-model.pt",
            target_class_ids=[0],
            min_confidence=0.5,
            sample_fps=frozen["yolo"]["stride"],
            min_box_h_ratio=0.1,
            min_hits=1,
        )

    # Then: It passes exact authored sample identities and oriented BGR dimensions to the model.
    expected = [
        ((sample["height"], sample["width"], 3), sample["synthetic_identity"])
        for sample in frozen["yolo"]["samples"]
        if sample["ok"]
    ]
    assert frames == expected
    assert result.sampled_frames == len(expected)
    assert result.detected_classes == []


@pytest.mark.asyncio
async def test_vlm_worker_skips_failed_sample_and_posts_later_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Truncated media and a stub HTTP boundary that captures its attempted request.
    frozen = FIXTURES["truncated.mp4"]["vlm"]
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    settings = openai_module.OpenAIConfig(api_key_env="OPENAI_API_KEY", model="gpt-4o")
    analyzer = openai_module.OpenAIVLM(settings)
    config = VLMConfig(
        backend="openai",
        config=settings,
        preprocessing=VLMPreprocessConfig(
            max_frames=frozen["max_frames"], max_size=frozen["max_size"], quality=frozen["quality"]
        ),
    )
    outbound: list[dict[str, Any]] = []
    response = AsyncMock(status=503)
    response.text.return_value = "Fixture response"
    context = AsyncMock()
    context.__aenter__.return_value = response
    session = MagicMock(closed=False)
    session.close = AsyncMock()

    def post(_url: str, *, json: dict[str, Any], headers: dict[str, str]) -> AsyncMock:
        outbound.append(json)
        return context

    session.post = post
    monkeypatch.setattr(openai_module.aiohttp, "ClientSession", lambda **_kwargs: session)

    # When: The analyzer builds its normal provider request from the same clip.
    try:
        with pytest.raises(RuntimeError, match="HTTP 503"):
            await analyzer.analyze(
                FIXTURE_DIR / "truncated.mp4",
                FilterResult(
                    detected_classes=[], confidence=0.0, model="fixture", sampled_frames=0
                ),
                config,
            )
    finally:
        await analyzer.shutdown()

    # Then: A failed middle read is absent, while later returned images and labels remain.
    (payload,) = outbound
    content = payload["messages"][1]["content"]
    labels = [
        part["text"]
        for part in content
        if part["type"] == "text" and part["text"].startswith("Frame at ")
    ]
    expected = [sample for sample in frozen["samples"] if sample["ok"]]
    assert labels == [
        f"Frame at {sample['label']} ({index} of {len(expected)}):"
        for index, sample in enumerate(expected, 1)
    ]

    images = (part for part in content if part["type"] == "image_url")
    for part, sample in zip(images, expected, strict=True):
        data = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
        with Image.open(io.BytesIO(data)) as image:
            assert image.format == "JPEG"
            assert image.size == (sample["jpeg"]["width"], sample["jpeg"]["height"])
            # Expanding the decoded JPEG locates the same authored markers in input coordinates.
            full_size = image.resize((sample["width"], sample["height"]), Image.Resampling.NEAREST)
            assert (
                synthetic_frame_identity(np.asarray(full_size)[..., ::-1], 0)
                == sample["synthetic_identity"]
            )
