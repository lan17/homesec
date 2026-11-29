"""Regenerate the synthetic files and freeze the Python reference observations."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from tests.homesec.fixtures.clip_preparation.baseline import (
    FIXTURE_DIR,
    MANIFEST_PATH,
    capture_fixture,
    reference_identity,
)

SCENARIOS = {
    "h264-bframes.mp4": "CFR H.264 with B-frames and a known MP4 frame count",
    "mpeg4-part2.avi": "MPEG-4 Part 2 in AVI for configured FTP imports",
    "hevc-uncounted.mkv": "HEVC in Matroska without nb_frames, with FPS and duration estimates",
    "variable-rate.mov": "Uneven frame timestamps and time-based indexed seeking",
    "nonzero-start.mp4": "MP4 with a nonzero stream start and clip-relative labels",
    "untimed.h264": "Elementary stream packets without timestamps or container duration",
    "two-video-streams.mp4": "Two video streams, with default disposition on the second",
    "truncated.mp4": "Fast-start MP4 whose advertised samples extend beyond the available payload",
    "rotate-90.mp4": "Non-square source with a 90 degree display matrix",
    "rotate-180.mp4": "Non-square source with a 180 degree display matrix",
    "rotate-270.mp4": "Non-square source with a 270 degree display matrix",
    "astronaut-person.mp4": "Public domain portrait with a positive fixed-model person detection",
}
YOLO_STRIDE = 3
VLM_FRAME_LIMIT = 5
VLM_SIZE = 59
VLM_QUALITY = 80


def _write_pattern(
    path: Path, width: int, height: int, *, frames: int = 16, palette: int = 0
) -> None:
    """Write asymmetric, independently identifiable RGB frames without source media."""
    y, x = np.indices((height, width))
    with path.open("wb") as target:
        for frame in range(frames):
            rgb = np.stack(
                (
                    24 + (2 * x + y + 11 * frame + palette) % 198,
                    26 + (x + 3 * y + 7 * frame + 2 * palette) % 194,
                    28 + (3 * x + 2 * y + 13 * frame + 3 * palette) % 190,
                ),
                axis=2,
            ).astype(np.uint8)

            # Inset corners make flips/rotations visible. Six luminance tiles encode the frame ID.
            rgb[4:16, 4:16] = (212, 32, 32)
            rgb[4:16, -16:-4] = (32, 212, 32)
            rgb[-16:-4, 4:16] = (32, 32, 212)
            rgb[-16:-4, -16:-4] = (222, 215, 44)
            for bit in range(6):
                left = (width - 60) // 2 + 10 * bit
                rgb[22:34, left : left + 8] = 220 if frame & (1 << bit) else 32
            target.write(rgb.tobytes())


def _input_args(path: Path, width: int, height: int) -> list[str]:
    return [
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        "10",
        "-i",
        str(path),
    ]


def _synthetic_fixtures(ffmpeg: str) -> None:
    def run(*args: str) -> None:
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-filter_threads",
                "1",
                "-y",
                *args[:-1],
                "-fflags",
                "+bitexact",
                args[-1],
            ],
            check=True,
        )

    h264 = [
        "-an",
        "-map_metadata",
        "-1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "8",
        "-bf",
        "2",
        "-x264-params",
        "scenecut=0:b-adapt=0",
        "-threads:v",
        "1",
    ]
    primary_path = FIXTURE_DIR / "h264-bframes.mp4"
    with tempfile.TemporaryDirectory(prefix="homesec-clip-fixtures-") as temporary:
        primary = Path(temporary) / "primary.rgb"
        alternate = Path(temporary) / "alternate.rgb"
        variable = Path(temporary) / "variable.rgb"
        _write_pattern(primary, 96, 64)
        _write_pattern(alternate, 80, 48, palette=102)
        _write_pattern(variable, 96, 64, frames=48)
        inputs = _input_args(primary, 96, 64)
        run(*inputs, *h264, "-movflags", "+faststart", str(primary_path))
        run(
            *inputs,
            "-an",
            "-map_metadata",
            "-1",
            "-c:v",
            "mpeg4",
            "-q:v",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-threads:v",
            "1",
            str(FIXTURE_DIR / "mpeg4-part2.avi"),
        )
        run(
            *inputs,
            "-an",
            "-map_metadata",
            "-1",
            "-c:v",
            "libx265",
            "-pix_fmt",
            "yuv420p",
            "-x265-params",
            "pools=none:frame-threads=1:wpp=0:log-level=error:keyint=8:bframes=2",
            str(FIXTURE_DIR / "hevc-uncounted.mkv"),
        )
        run(
            *_input_args(variable, 96, 64),
            "-vf",
            r"settb=1/1000,setpts=40*N+120*max(0\,N-24)+40*gte(N\,24)",
            "-enc_time_base",
            "1/1000",
            "-fps_mode",
            "vfr",
            *h264,
            str(FIXTURE_DIR / "variable-rate.mov"),
        )
        run(*inputs, *h264, "-output_ts_offset", "2.5", str(FIXTURE_DIR / "nonzero-start.mp4"))
        run(*inputs, *h264, "-f", "h264", str(FIXTURE_DIR / "untimed.h264"))
        run(
            *inputs,
            *_input_args(alternate, 80, 48),
            "-map",
            "0:v:0",
            "-map",
            "1:v:0",
            *h264,
            "-disposition:v:0",
            "0",
            "-disposition:v:1",
            "default",
            str(FIXTURE_DIR / "two-video-streams.mp4"),
        )

    for rotation in (90, 180, 270):
        run(
            "-display_rotation",
            str(rotation),
            "-i",
            str(primary_path),
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-map_metadata",
            "-1",
            str(FIXTURE_DIR / f"rotate-{rotation}.mp4"),
        )

    contents = primary_path.read_bytes()
    # The fast-start index is still present. Cut into media data so reads near the end fail.
    offset = 0
    while offset < len(contents):
        size = int.from_bytes(contents[offset : offset + 4], "big")
        if size < 8:
            break
        if contents[offset + 4 : offset + 8] == b"mdat":
            payload_start = offset + 8
            retained = (size - 8) * 3 // 5
            (FIXTURE_DIR / "truncated.mp4").write_bytes(contents[: payload_start + retained])
            return
        offset += size
    raise ValueError("Fast-start sample did not contain the expected MP4 media atom")


def _container_metadata(path: Path, ffprobe: str) -> dict[str, Any]:
    completed = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v",
            "-show_entries",
            (
                "format=format_name,start_time,duration:"
                "stream=codec_name,width,height,nb_frames,has_b_frames,start_time,duration,"
                "avg_frame_rate,r_frame_rate:stream_disposition=default:stream_side_data=rotation:"
                "packet=pts,dts"
            ),
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    metadata: dict[str, Any] = json.loads(completed.stdout)
    packets = metadata.pop("packets", [])
    metadata["packet_count"] = len(packets)
    metadata["packets_without_pts"] = sum(packet.get("pts") is None for packet in packets)
    points = sorted({packet["pts"] for packet in packets if "pts" in packet})
    metadata["distinct_pts_steps"] = sorted(
        {second - first for first, second in zip(points, points[1:], strict=False)}
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-only", action="store_true", help="keep the encoded files")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()
    if args.manifest_only and MANIFEST_PATH.is_file():
        generator = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["generator"]
    else:
        generator = subprocess.check_output([args.ffmpeg, "-version"], text=True).splitlines()[0]

    if not args.manifest_only:
        _synthetic_fixtures(args.ffmpeg)

    fixtures = {}
    for name, scenario in SCENARIOS.items():
        path = FIXTURE_DIR / name
        fixtures[name] = {
            "scenario": scenario,
            "container": _container_metadata(path, args.ffprobe),
            **capture_fixture(
                path,
                stride=YOLO_STRIDE,
                max_frames=VLM_FRAME_LIMIT,
                max_size=VLM_SIZE,
                quality=VLM_QUALITY,
            ),
        }

    manifest = {"generator": generator, "baseline": reference_identity(), "fixtures": fixtures}
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
