# Native clip preparation build

HomeSec's Python package builds the private `homesec._native_media` extension
with Maturin. The build backend prepares the pinned FFmpeg libraries before
Cargo starts. The preparation profile links `libavformat`, `libavcodec`,
`libavutil`, and `libswscale` statically from the verified FFmpeg 8.1.3 source.
The profile accepts file input and disables network protocols, encoders, and
muxers. The native reader works with a regular-file descriptor and rejects
demuxer attempts to open secondary resources. JPEG encoding is private to the
preparation crate. [Artifact notice](../native/clip_preparation/NOTICE.md)

For a source or editable install, use standard CPython 3.10–3.14 on Linux or
macOS. Install the pinned Rust toolchain from `rust-toolchain.toml`, Make, a C
compiler and linker, Clang/libclang, and `pkg-config`. macOS needs the Xcode
Command Line Tools. On Debian or Ubuntu, the corresponding build packages are
`build-essential`, `clang`, `libclang-dev`, and `pkg-config`. NASM is optional
for x86 assembly optimizations. The camera helper and full `make dev-setup`
have additional requirements. [Camera and UI prerequisites](webrtc-preview.md#local-development-and-python-installations)

```bash
uv sync --locked
uv run --locked python -c 'from homesec import _native_media; print(_native_media.build_info())'
make rust-clip-check
uv build
```

The builder stores verified downloads and compiled libraries in the existing
per-user private temporary cache. Clip preparation and the camera helper use
distinct cache entries. Use the pinned toolchain and compiler tools on `PATH`
when rebuilding from source. System FFmpeg installations do not participate in
the extension build.

The private reader holds one local file and one decoder context per clip. It
supports explicit close and returns bytes that remain valid after close. It
uses the first video stream, applies cardinal rotation metadata, and seeks by
the reported frame count and timestamps. Unknown counts can yield no samples.
The corpus covers H.264, HEVC, and MPEG-4 through MP4/MOV, Matroska, AVI, and
raw H.264, plus software AV1 in MP4 through pinned dav1d. The ARM64 preparation profile uses scalar FFmpeg to preserve the
reviewed BGR conversion and YOLO inputs. [Reference corpus](../tests/homesec/fixtures/clip_preparation/README.md) · [Performance and image gates](../tests/homesec/fixtures/clip_preparation/PERFORMANCE.md)

Analysis plugins own their spawned workers. YOLO inference stays in Python and
passes only the detection result back. The VLM preparation worker returns JPEG
bytes and timestamps for the Python provider request. Cancellation takes effect
between samples and after a model call. A call that does not return can outlive
the component's shutdown budget. Runtime process-group signals can interrupt
cooperative cleanup, and abrupt parent exit can leave descendants running.


## Recover a partial package release

The release workflow keeps the audited wheel and sdist files as artifacts.
If an upload stops after only some files reach PyPI, use the artifact files
from that exact workflow run. Compare the SHA-256 of each existing PyPI file
to its archived copy and upload only the missing files. Stop on a hash
mismatch or an unexpected filename. Once PyPI has the full audited set, use
the existing GitHub tag to finish publishing the release notes and attach the
same wheel and sdist bytes. A fresh version dispatch cannot recreate that
already-tagged candidate.
