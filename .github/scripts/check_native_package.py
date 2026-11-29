"""Check the release wheel and its installed extension in a fresh interpreter."""

import hashlib
import importlib
import os
import platform
import re
import runpy
import shlex
import subprocess
import sys
import tarfile
import tempfile
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

PROJECT = Path(__file__).resolve().parents[2]
NATIVE_MODULE = "homesec._native_media"
IMPORT_ORDERS = ((NATIVE_MODULE, "cv2", "torch"), ("cv2", "torch", NATIVE_MODULE))
MEDIA_LIBRARY = re.compile(
    r"lib(?:avcodec|avformat|avutil|avdevice|avfilter|swscale|swresample|opencv|x264|x265|opus|dav1d)",
    re.IGNORECASE,
)


def check_source(sdist: Path) -> None:
    recipe = runpy.run_path(str(PROJECT / "native/webrtc/build_native.py"))
    root = sdist.name.removesuffix(".tar.gz")
    prefix = f"{root}/native/clip_preparation"
    with tarfile.open(sdist) as bundle:
        for key, license_name in (
            ("FFMPEG_PREPARATION", "FFmpeg-LGPL-2.1"),
            ("DAV1D", "dav1d-COPYING"),
        ):
            dependency = recipe[key]
            member = bundle.extractfile(f"{prefix}/source/{dependency.archive}")
            assert member is not None
            with member:
                assert hashlib.sha256(member.read()).hexdigest() == dependency.sha256
            assert bundle.getmember(f"{prefix}/licenses/{license_name}").isfile()
        for path in (
            "build_backend.py",
            "rust-toolchain.toml",
            "native/webrtc/build_native.py",
            "native/clip_preparation/Cargo.lock",
            "native/clip_preparation/src/reader.rs",
        ):
            assert bundle.getmember(f"{root}/{path}").isfile()


def check_wheel(wheel: Path, identifier: str) -> None:
    abi, target = identifier.split("-", 1)
    os_tag, arch = target.split("_", 1)
    with ZipFile(wheel) as archive:
        (metadata_name,) = (
            name for name in archive.namelist() if name.endswith(".dist-info/WHEEL")
        )
        metadata = BytesParser().parsebytes(archive.read(metadata_name))
        assert metadata["Root-Is-Purelib"] == "false", metadata_name
        tags = metadata.get_all("Tag", [])
        assert tags and all(
            re.fullmatch(rf"{abi}-abi3-{os_tag}_[\d_]+{arch}", tag) for tag in tags
        ), tags
        for name in (
            "NOTICE.md",
            "licenses/FFmpeg-LGPL-2.1",
            "licenses/dav1d-COPYING",
            "licenses/PyO3-MIT",
            "licenses/jpeg-encoder-MIT",
            "licenses/jpeg-encoder-IJG",
        ):
            assert f"native/clip_preparation/{name}" in archive.namelist(), wheel


def check_decode(modules: tuple[str, ...]) -> None:
    # Given: The installed library is loaded in a fresh process, without the FFmpeg CLI in PATH.
    for module in modules:
        importlib.import_module(module)
    native = sys.modules[NATIVE_MODULE]
    cv2 = sys.modules["cv2"]
    numpy = sys.modules["numpy"]
    assert native.__file__ is not None
    assert Path(native.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())

    recipe = runpy.run_path(str(PROJECT / "native/webrtc/build_native.py"))
    expected_version = recipe["FFMPEG"].version
    info = native.build_info()
    configuration = shlex.split(info["ffmpeg_configuration"])
    assert info["ffmpeg_version"] == expected_version, info
    assert re.fullmatch(
        rf"ffmpeg-{re.escape(expected_version)}-[0-9a-f]{{20}}", info["build_id"]
    ), info
    assert set(recipe["FFMPEG_PREPARATION_CONFIGURE"]).issubset(configuration), info
    assert ("--disable-asm" in configuration) == (
        platform.machine().lower() in {"aarch64", "arm64"}
    ), info

    fixtures = PROJECT / "native/webrtc/tests/fixtures"
    for name in ("recording/h264-aac-bframes.mp4", "inspection/hevc-aac.mp4"):
        # When: The package opens a local recording and selects a frame in both formats.
        with native.ClipReader(str(fixtures / name)) as reader:
            metadata = reader.metadata()
            bgr = reader.read_bgr(0)
            jpeg = reader.read_jpeg(0, 96, 85)

        # Then: The returned data remains usable after closing the reader.
        assert metadata.frame_count > 0, name
        assert (metadata.width, metadata.height) == (160, 120), name
        assert isinstance(bgr.data, bytes) and len(bgr.data) == 160 * 120 * 3, name
        assert isinstance(jpeg.data, bytes), name
        decoded = cv2.imdecode(numpy.frombuffer(jpeg.data, dtype=numpy.uint8), cv2.IMREAD_COLOR)
        assert decoded.shape == (72, 96, 3), name

    av1 = PROJECT / "tests/homesec/fixtures/clip_preparation/av1-software.mp4"
    with native.ClipReader(str(av1)) as reader:
        sample = reader.read_bgr(3)
        assert (sample.width, sample.height, sample.timestamp_ms) == (96, 64, 200.0)


def main() -> None:
    if sys.argv[1] == "--source":
        check_source(Path(sys.argv[2]))
        return
    if sys.argv[1] == "--decode":
        check_decode(tuple(sys.argv[2:]))
        return

    _, identifier, wheel = sys.argv
    check_wheel(Path(wheel), identifier)
    extension = importlib.import_module(NATIVE_MODULE)
    assert extension.__file__ is not None
    command = ["otool", "-L"] if sys.platform == "darwin" else ["ldd"]
    dependencies = subprocess.check_output([*command, extension.__file__], text=True)
    assert not MEDIA_LIBRARY.search(dependencies) and "not found" not in dependencies, dependencies
    with tempfile.TemporaryDirectory() as empty_dir:
        for modules in IMPORT_ORDERS:
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--decode", *modules],
                check=True,
                cwd=empty_dir,
                env={**os.environ, "PATH": empty_dir},
            )
    print(f"Verified installed {Path(wheel).name} on CPython {platform.python_version()}")


if __name__ == "__main__":
    main()
