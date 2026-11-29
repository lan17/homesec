# HomeSec clip preparation native components

The `homesec._native_media` extension uses the private `preparation` profile in
[`native/webrtc/build_native.py`](../webrtc/build_native.py). That profile
statically links FFmpeg's `libavformat`, `libavcodec`, `libavutil`, and `libswscale`
from the verified upstream archive. It disables GPL, version 3, nonfree,
networking, and command-line programs. The camera helper has a separate build
profile and [component notice](../webrtc/FFMPEG-NOTICE.md).

- FFmpeg 8.1.3. The preparation build includes the upstream `COPYING.LGPLv2.1`.
  The SHA-256 pin is `7138d28c96d9d3e3af4ee3d8cad72741f8ffb40da90c1112235dea3ecd3178a3`.
  The Docker image includes the verified archive at
  `/usr/share/homesec-native/source/ffmpeg-8.1.3.tar.xz`.
  [Upstream source archive](https://ffmpeg.org/releases/ffmpeg-8.1.3.tar.xz)
- PyO3 0.28.2. Copyright (c) 2023-present PyO3 Project and Contributors.
  The crate declares `MIT OR Apache-2.0`.
  [Pinned crate source](https://crates.io/crates/pyo3/0.28.2)
- `jpeg-encoder` 0.7.1. Copyright (c) 2021 Volker Ströbel.
  The crate declares `(MIT OR Apache-2.0) AND IJG`.
  This software is based in part on the work of the Independent JPEG Group.
  [Pinned crate source](https://crates.io/crates/jpeg-encoder/0.7.1)

Docker installs the FFmpeg, PyO3, and `jpeg-encoder` license texts alongside this
notice under `/usr/share/licenses/homesec-clip-preparation/`. The crate manifests
and `Cargo.lock` identify the Rust dependency graph. Before public wheel and
image release, verify the corresponding-source and dependency license inventory
for the exact linked artifact and demonstrate the relink procedure for its
static FFmpeg linkage.
