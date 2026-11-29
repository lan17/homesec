"""Measure clip image parity, preparation, and full YOLO worker round trips."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import math
import multiprocessing
import platform
import resource
import statistics
import sys
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Event, Thread
from time import perf_counter, process_time
from typing import Any, Literal, TypedDict, TypeVar

import cv2
import numpy as np
import psutil
from PIL import Image
from PIL import __version__ as pillow_version

from homesec.models.filter import FilterResult
from tests.homesec.fixtures.clip_preparation.baseline import reference_jpeg, timestamp_label

FIXTURES = Path(__file__).parent / "fixtures" / "clip_preparation"
MAX_FRAMES = 4
MAX_SIZE = 59
QUALITY = 85
STRIDE = 2
MODEL_CLIP = "astronaut-person.mp4"
T = TypeVar("T")
Operation = Literal["vlm", "yolo"]


@dataclass(frozen=True)
class Usage:
    wall_ms: float
    cpu_ms: float
    peak_rss_bytes: int
    observed_threads: int


class ImageDistance(TypedDict):
    mae: float
    p95_absolute_error: float
    ssim: float


class ImageSample(TypedDict):
    label: str
    jpeg_bytes: int
    jpeg_sha256: str
    baseline_repeat: ImageDistance
    jpeg_variants: dict[str, ImageDistance]
    bgr_variants: dict[str, ImageDistance]


def measure(operation: Callable[[], T]) -> tuple[T, Usage]:
    process = psutil.Process()
    peak_threads = process.num_threads()
    done = Event()

    def sample_threads() -> None:
        nonlocal peak_threads
        while not done.wait(0.005):
            peak_threads = max(peak_threads, process.num_threads() - 1)

    observer = Thread(target=sample_threads, daemon=True)
    observer.start()
    wall_start = perf_counter()
    cpu_start = process_time()
    try:
        result = operation()
        wall_ms = (perf_counter() - wall_start) * 1_000
        cpu_ms = (process_time() - cpu_start) * 1_000
    finally:
        done.set()
        observer.join()

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        rss *= 1_024
    return result, Usage(wall_ms, cpu_ms, rss, max(peak_threads, process.num_threads()))


def prepare(clip: Path) -> list[tuple[str, str]]:
    return [
        (base64.b64encode(reference_jpeg(frame, MAX_SIZE, QUALITY)[0]).decode("ascii"), label)
        for frame, label in cv_samples_labeled(clip)
    ]


def run_worker(operation: Operation, clip: Path, weights: Path) -> tuple[object, Usage]:
    if operation == "vlm":
        # Return frames through the benchmark's process pipe to measure serialization.
        return measure(lambda: prepare(clip))
    from homesec.plugins.filters import yolo

    return measure(lambda: yolo._detect_worker(str(clip), str(weights), [0], 0.5, STRIDE, 0.1, 1))


def run_native_worker(
    cancellation: Connection, operation: Operation, clip: Path, weights: Path
) -> tuple[object, Usage]:
    if operation == "vlm":
        from homesec.plugins.analyzers._openai_preparation import _prepare_frames

        return measure(lambda: _prepare_frames(cancellation, clip, MAX_FRAMES, MAX_SIZE, QUALITY))
    from homesec.plugins.filters import yolo

    return measure(
        lambda: yolo._detect_worker(cancellation, str(clip), str(weights), [0], 0.5, STRIDE, 0.1, 1)
    )


def distribution(values: Sequence[float]) -> dict[str, float]:
    sorted_values = sorted(values)
    return {
        "median": statistics.median(sorted_values),
        "p95": sorted_values[math.ceil(len(sorted_values) * 0.95) - 1],
    }


def benchmark(
    clip: Path, weights: Path, operation: Operation, *, batches: int, repeats: int, native: bool
) -> dict[str, Any]:
    samples: dict[str, list[dict[str, float]]] = {"cold": [], "warm": []}
    results: list[object] = []
    if native:
        from homesec.plugins._clip_workers import ClipWorkerPool
        from homesec.plugins.analyzers._openai_preparation import _PreparedFrame

    def record(result: object, usage: Usage, start: float, repetition: int) -> None:
        metrics = asdict(usage)
        metrics["roundtrip_ms"] = (perf_counter() - start) * 1_000
        if isinstance(result, list):
            if native:
                frames = result
                assert all(isinstance(frame, _PreparedFrame) for frame in frames)
                metrics["output_bytes"] = sum(len(frame.jpeg) for frame in frames)
                results.append([timestamp_label(frame.timestamp_ms) for frame in frames])
            else:
                metrics["output_bytes"] = sum(len(base64.b64decode(frame)) for frame, _ in result)
                results.append([label for _, label in result])
        else:
            assert isinstance(result, FilterResult)
            results.append(result.model_dump())
        samples["warm" if repetition else "cold"].append(metrics)

    async def native_batch() -> None:
        pool = ClipWorkerPool(max_workers=1)
        try:
            for repetition in range(repeats):
                start = perf_counter()
                result, usage = await pool.run(run_native_worker, operation, clip, weights)
                record(result, usage, start, repetition)
        finally:
            await pool.shutdown()

    for _ in range(batches):
        if native:
            asyncio.run(native_batch())
        else:
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
                for repetition in range(repeats):
                    start = perf_counter()
                    result, usage = pool.submit(run_worker, operation, clip, weights).result()
                    record(result, usage, start, repetition)
    return {
        "samples": samples,
        "summary": {
            state: {key: distribution([row[key] for row in rows]) for key in rows[0]}
            for state, rows in samples.items()
        },
        "outputs": results,
    }


def thread_roundtrips(clip: Path, *, batches: int, repeats: int) -> dict[str, object]:
    """Measure the current VLM executor boundary without a provider request."""

    async def batch() -> list[float]:
        times = []
        for _ in range(repeats):
            start = perf_counter()
            await asyncio.to_thread(prepare, clip)
            times.append((perf_counter() - start) * 1_000)
        return times

    runs = [asyncio.run(batch()) for _ in range(batches)]
    return {
        "samples_ms": runs,
        "cold_roundtrip_ms": distribution([run[0] for run in runs]),
        "warm_roundtrip_ms": distribution([sample for run in runs for sample in run[1:]]),
    }


def cv_samples(clip: Path) -> list[np.ndarray]:
    """Read the same selected sample identities for image-error characterization."""
    return [frame for frame, _ in cv_samples_labeled(clip)]


def cv_samples_labeled(clip: Path) -> Iterator[tuple[np.ndarray, str]]:
    capture = cv2.VideoCapture(str(clip))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = (
            range(count)
            if count <= MAX_FRAMES
            else [int(i * (count / MAX_FRAMES)) for i in range(MAX_FRAMES)]
        )
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if ok:
                yield frame, timestamp_label(capture.get(cv2.CAP_PROP_POS_MSEC))
    finally:
        capture.release()


def rgb_from_jpeg(jpeg: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(jpeg)) as image:
        return np.asarray(image.convert("RGB"))


def image_distance(reference: np.ndarray, sample: np.ndarray) -> ImageDistance:
    if np.array_equal(reference, sample):
        return {"mae": 0.0, "p95_absolute_error": 0.0, "ssim": 1.0}
    reference = reference.astype(np.float64)
    sample = sample.astype(np.float64)
    absolute_error = np.abs(reference - sample)
    # A local structural-similarity measure on each channel of the same sample.
    average = cv2.GaussianBlur(reference, (11, 11), 1.5)
    sample_average = cv2.GaussianBlur(sample, (11, 11), 1.5)
    variance = cv2.GaussianBlur(reference**2, (11, 11), 1.5) - average**2
    sample_variance = cv2.GaussianBlur(sample**2, (11, 11), 1.5) - sample_average**2
    covariance = cv2.GaussianBlur(reference * sample, (11, 11), 1.5) - average * sample_average
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    similarity = ((2 * average * sample_average + c1) * (2 * covariance + c2)) / (
        (average**2 + sample_average**2 + c1) * (variance + sample_variance + c2)
    )
    return {
        "mae": float(absolute_error.mean()),
        "p95_absolute_error": float(np.percentile(absolute_error, 95)),
        "ssim": float(similarity.mean()),
    }


def shift_pixels(image: np.ndarray, delta: int) -> np.ndarray:
    return np.clip(image.astype(np.int16) + delta, 0, 255).astype(np.uint8)


def image_characterization(clip: Path) -> list[ImageSample]:
    # Working with the baseline on both sides estimates observed variation before any candidate exists.
    frames = prepare(clip)
    repeated = prepare(clip)
    results: list[ImageSample] = []
    for source, (encoded, label), (repeat, _) in zip(
        cv_samples(clip), frames, repeated, strict=True
    ):
        jpeg = base64.b64decode(encoded)
        reference = rgb_from_jpeg(jpeg)
        rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
        size = (reference.shape[1], reference.shape[0])
        baseline_image = Image.fromarray(rgb)
        variants: dict[str, ImageDistance] = {}
        for resampling in (Image.Resampling.LANCZOS, Image.Resampling.BICUBIC):
            pixels = baseline_image.resize(size, resampling)
            for delta in (-1, 0, 1):
                buffer = io.BytesIO()
                pixels.save(buffer, format="JPEG", quality=QUALITY + delta)
                name = f"{resampling.name.lower()}_quality_{QUALITY + delta}"
                variants[name] = image_distance(reference, rgb_from_jpeg(buffer.getvalue()))
        results.append(
            {
                "label": label,
                "jpeg_bytes": len(jpeg),
                "jpeg_sha256": hashlib.sha256(jpeg).hexdigest(),
                "baseline_repeat": image_distance(
                    reference, rgb_from_jpeg(base64.b64decode(repeat))
                ),
                "jpeg_variants": variants,
                "bgr_variants": {
                    "level_lower": image_distance(source, shift_pixels(source, -1)),
                    "level_higher": image_distance(source, shift_pixels(source, 1)),
                },
            }
        )
    return results


def confidence_characterization(clip: Path, weights: Path, *, device: str) -> dict[str, object]:
    """Measure fixed-model sensitivity to a one-level decoded pixel change."""
    from homesec.plugins.filters import yolo

    frames = cv_samples(clip)
    if not frames:
        raise ValueError("The fixed-model clip has no usable samples")
    model = yolo._get_model(str(weights), device)
    reference = frames[0]
    variants = {
        "baseline": reference,
        "baseline_repeat": reference.copy(),
        "one_bgr_level_lower": shift_pixels(reference, -1),
        "one_bgr_level_higher": shift_pixels(reference, 1),
    }
    observations = {}
    for name, frame in variants.items():
        observations[name] = [
            float(box.conf[0])
            for result in model(frame, verbose=False, conf=0.5, classes=[0])
            for box in result.boxes
            if float(box.xyxy[0][3] - box.xyxy[0][1]) >= frame.shape[0] * 0.1
        ]
    if not observations["baseline"]:
        raise ValueError("No accepted person detection in the fixed-model baseline")
    reference_confidence = max(observations["baseline"])
    if any(len(values) != len(observations["baseline"]) for values in observations.values()):
        raise ValueError("The baseline model changed its decision under pixel characterization")
    max_delta = max(abs(max(values) - reference_confidence) for values in observations.values())
    return {
        "confidences": observations,
        "maximum_absolute_confidence_error": math.ceil(max_delta * 10_000) / 10_000,
    }


def image_limits(distances: list[ImageDistance]) -> dict[str, float] | None:
    if not distances:
        return None
    return {
        "maximum_mae": math.ceil(max(d["mae"] for d in distances) * 100) / 100,
        "maximum_p95_absolute_error": math.ceil(max(d["p95_absolute_error"] for d in distances)),
        "minimum_ssim": math.floor(min(d["ssim"] for d in distances) * 100_000) / 100_000,
    }


def compare_native_images(clips: Sequence[str], output: Path) -> bool:
    """Compare the same sample identities using the previously frozen image limits."""
    from homesec import _native_media

    frozen = json.loads((FIXTURES / "performance-macos-arm64.json").read_text())
    settings = frozen["settings"]
    assert (
        settings["max_frames"],
        settings["max_size"],
        settings["quality"],
    ) == (MAX_FRAMES, MAX_SIZE, QUALITY)
    fixtures = {}
    all_passed = True
    differences = output.parent / f"{output.stem}-differences"
    differences.mkdir(exist_ok=True)
    for name in clips:
        path = FIXTURES / name
        limits = frozen["vlm"][name]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == limits["fixture_sha256"]
        baseline_jpegs = prepare(path)
        baseline_bgr = cv_samples(path)
        native_bgr = []
        native_jpegs = []
        with _native_media.ClipReader(str(path)) as reader:
            count = reader.metadata().frame_count
            indices = (
                range(count)
                if count <= MAX_FRAMES
                else (int(i * (count / MAX_FRAMES)) for i in range(MAX_FRAMES))
            )
            sample_indices = list(indices)
            for index in sample_indices:
                sample = reader.read_bgr(index)
                if sample is not None:
                    raw = np.frombuffer(sample.data, dtype=np.uint8)
                    native_bgr.append((index, raw.reshape(sample.height, sample.width, 3)))
        with _native_media.ClipReader(str(path)) as reader:
            for index in sample_indices:
                sample = reader.read_jpeg(index, MAX_SIZE, QUALITY)
                if sample is not None:
                    native_jpegs.append((index, timestamp_label(sample.timestamp_ms), sample.data))
        observations = []
        assert len(baseline_jpegs) == len(baseline_bgr) == len(native_bgr) == len(native_jpegs), (
            name
        )
        for reference_bgr, (encoded, label), (raw_index, raw), (
            jpeg_index,
            native_label,
            jpeg,
        ) in zip(baseline_bgr, baseline_jpegs, native_bgr, native_jpegs, strict=True):
            assert raw_index == jpeg_index and label == native_label, (name, jpeg_index)
            scenes = {
                "bgr": (reference_bgr[:, :, ::-1], raw[:, :, ::-1]),
                "jpeg": (rgb_from_jpeg(base64.b64decode(encoded)), rgb_from_jpeg(jpeg)),
            }
            samples = {}
            for kind, (reference, candidate) in scenes.items():
                assert reference.shape == candidate.shape, (name, jpeg_index, kind)
                distance = image_distance(reference, candidate)
                gate = limits[f"{kind}_limits"]
                passed = (
                    distance["mae"] <= gate["maximum_mae"]
                    and distance["p95_absolute_error"] <= gate["maximum_p95_absolute_error"]
                    and distance["ssim"] >= gate["minimum_ssim"]
                )
                all_passed &= passed
                samples[kind] = {**distance, "passed": passed}
                difference = np.abs(reference.astype(np.int16) - candidate.astype(np.int16))
                # Amplify differences for visual inspection. Metrics use original pixels.
                Image.fromarray(np.minimum(255, 8 * difference).astype(np.uint8)).save(
                    differences / f"{name}-{jpeg_index}-{kind}.png"
                )
            observations.append({"index": jpeg_index, "label": label, **samples})
        fixtures[name] = observations
    output.write_text(
        json.dumps(
            {"native": _native_media.build_info(), "passed": all_passed, "clips": fixtures},
            indent=2,
        )
        + "\n"
    )
    return all_passed


def fixed_model_corpus(clips: Sequence[str], weights: Path, *, native: bool) -> dict[str, object]:
    """Run the real detector with a per-process cache under the matched settings."""
    from homesec.plugins.filters import yolo

    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    results = {}
    with receiver, sender:
        for name in clips:
            arguments = (str(FIXTURES / name), str(weights), [0], 0.5, STRIDE, 0.1, 1)
            if native:
                result = yolo._detect_worker(receiver, *arguments)
            else:
                result = yolo._detect_worker(*arguments)
            results[name] = result.model_dump()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Path to existing local YOLO weights")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--clip", action="append", help="Select a fixture by filename (repeatable)")
    parser.add_argument("--native-images", action="store_true", help="Check frozen image limits")
    parser.add_argument(
        "--native-worker", action="store_true", help="Time the actual native worker paths"
    )
    parser.add_argument(
        "--fixed-model-corpus", action="store_true", help="Run detection on each selected clip"
    )
    args = parser.parse_args()
    manifest = json.loads((FIXTURES / "manifest.json").read_text())
    clips = args.clip or sorted(manifest["fixtures"])
    if any(clip not in manifest["fixtures"] for clip in clips):
        parser.error("All selected clips must be in the frozen corpus manifest")
    if args.native_images:
        if not compare_native_images(clips, args.output):
            parser.exit(1, f"Native image comparison exceeded the frozen limits: {args.output}\n")
        return
    if args.weights is None or not args.weights.is_file() or args.batches < 1 or args.repeats < 2:
        parser.error("Provide existing weights, at least one batch, and at least two repetitions")
    weights = args.weights.resolve()
    if args.fixed_model_corpus:
        results = fixed_model_corpus(clips, weights, native=args.native_worker)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        return
    # Image-only checks can run in a minimal wheel verification environment.
    import torch
    from ultralytics import __version__ as ultralytics_version

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    settings = {"batches": args.batches, "repeats": args.repeats, "native": args.native_worker}
    vlm = {}
    for clip in clips:
        path = FIXTURES / clip
        characterization = image_characterization(path)
        vlm[clip] = {
            "fixture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "process_roundtrips": benchmark(path, weights, "vlm", **settings),
            "baseline_thread_roundtrips": thread_roundtrips(
                path, batches=args.batches, repeats=args.repeats
            ),
            "image_characterization": characterization,
            "jpeg_limits": image_limits(
                [
                    distance
                    for sample in characterization
                    for distance in sample["jpeg_variants"].values()
                ]
            ),
            "bgr_limits": image_limits(
                [
                    distance
                    for sample in characterization
                    for distance in sample["bgr_variants"].values()
                ]
            ),
        }
    report = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "opencv": cv2.__version__,
            "opencv_media": [
                line.strip()
                for line in cv2.getBuildInformation().splitlines()
                if line.strip().startswith(("avcodec:", "avformat:", "avutil:", "swscale:"))
            ],
            "pillow": pillow_version,
            "torch": torch.__version__,
            "ultralytics": ultralytics_version,
            "model": weights.name,
            "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            "device": device,
        },
        "settings": {
            **settings,
            "max_frames": MAX_FRAMES,
            "max_size": MAX_SIZE,
            "quality": QUALITY,
        },
        "vlm": vlm,
        "fixed_model": benchmark(FIXTURES / MODEL_CLIP, weights, "yolo", **settings),
        "confidence_characterization": confidence_characterization(
            FIXTURES / MODEL_CLIP, weights, device=device
        ),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
