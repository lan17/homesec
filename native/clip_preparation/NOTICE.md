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
- dav1d 1.5.5 provides software AV1 decoding. The verified VideoLAN archive
  is included in the sdist and its BSD license is included with the wheel.
  [Upstream source archive](https://download.videolan.org/pub/videolan/dav1d/1.5.5/dav1d-1.5.5.tar.xz)
- PyO3 0.28.2. Copyright (c) 2023-present PyO3 Project and Contributors.
  The crate declares `MIT OR Apache-2.0`.
  [Pinned crate source](https://crates.io/crates/pyo3/0.28.2)
- `jpeg-encoder` 0.7.1. Copyright (c) 2021 Volker Ströbel.
  The crate declares `(MIT OR Apache-2.0) AND IJG`.
  This software is based in part on the work of the Independent JPEG Group.
  [Pinned crate source](https://crates.io/crates/jpeg-encoder/0.7.1)

Docker installs the FFmpeg, PyO3, and `jpeg-encoder` license texts alongside this
notice under `/usr/share/licenses/homesec-clip-preparation/`. The corresponding HomeSec source distribution accompanies the wheels on the
package index and is installed under `/usr/share/homesec-native/source/` in
Docker. The sdist includes the pinned FFmpeg and dav1d source archives, the
private build recipe, the locked crate manifests and the extension source.
Extract the sdist and run `uv build --wheel` from its root. Configure flags
are chosen by `native/webrtc/build_native.py`; the loaded extension reports
the actual flags through `homesec._native_media.build_info()`.

For a modified-library rebuild, replace the appropriate archive in
`native/clip_preparation/source/` with one containing the same top-level
source directory and only regular files and directories. On macOS, set
`COPYFILE_DISABLE=1` when creating the tar archive to omit AppleDouble
metadata. Update its SHA-256 pin in the extracted
`native/webrtc/build_native.py`, then build a replacement wheel from that
source tree. This leaves normal builds using the verified pins.
