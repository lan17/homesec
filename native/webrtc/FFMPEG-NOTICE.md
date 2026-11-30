# Bundled FFmpeg notice

The HomeSec native helper statically links FFmpeg 8.1.3, x264, libopus, and dav1d 1.5.5 for
camera demuxing, decoding, motion preparation, recording and preview encoding.
The pinned software build enables FFmpeg's built-in decoders and parsers, AAC encoding,
MP4-compatible audio copy inputs, G.711/Opus decoding, audio resampling, and
MPEG-TS/HLS muxing. Software AV1 decoding uses dav1d. Linux hardware adapters and their source/license obligations
are described in [`HARDWARE-NOTICE.md`](HARDWARE-NOTICE.md); macOS uses the
system VideoToolbox framework. Compiled support is separate from available
devices and successful decode evidence.
Enabling built-in decoders preserves the existing RTSP compatibility path's
absence of a camera-video allowlist. It increases build time and binary size;
optional external libraries remain disabled unless explicitly pinned/enabled,
and encoders remain restricted to the required implementations. This does not
claim every camera codec/device combination has been tested.
The FFmpeg build enables `--enable-gpl --enable-version3 --enable-libx264`, so the
combined helper binary is distributed under the GNU General Public License,
version 3 or later (SPDX: `GPL-3.0-or-later`). The HomeSec source files retain
their Apache-2.0 license; this notice does not change the Python application's
or other source files' license.

The full FFmpeg license texts are provided in `COPYING.GPLv3` and
`COPYING.LGPLv2.1` beside this notice in the Docker image. Copyright notices for
the FFmpeg authors are included in the corresponding source. x264 and Opus
have their own source pins and notices in `native/webrtc/X264-NOTICE.md` and
`native/webrtc/OPUS-NOTICE.md`.

Source archive: [ffmpeg-8.1.3.tar.xz](https://ffmpeg.org/releases/ffmpeg-8.1.3.tar.xz)

SHA-256: `7138d28c96d9d3e3af4ee3d8cad72741f8ffb40da90c1112235dea3ecd3178a3`

`native/webrtc/build_native.py` in the corresponding
[HomeSec source revision](https://github.com/lan17/homesec) contains the complete
configure/build recipe and the narrow HomeSec changes to
`libavformat/rtsp.c`, `libavformat/rtsp.h`, `libavformat/rtspdec.c`,
`libavformat/rtspcodes.h`, `libavformat/rtpdec_qt.c`, and
`libavcodec/h264_parser.c`. The patches bound RTSP control messages and incomplete
H.264 access units, map explicit RTSP session limits to a private error tag, and
preserve ALAC codec metadata from QuickTime RTP during stream probing. The
RTSP demuxer also supports separate TCP handshake and media I/O deadlines.

From that checkout, run `make rust-build` to verify the source archives,
reapply the source changes, build the private static libraries and rebuild the
helper. Downloads and build workspaces use an owned temporary cache; immutable
installations retain the license texts. Docker installs this notice and the
FFmpeg license texts under `/usr/share/licenses/homesec-ffmpeg/`. The dav1d BSD
license is installed at `/usr/share/licenses/homesec-dav1d/COPYING`. The camera
and clip-preparation builds share the same pinned dav1d source archive and
SHA-256 in `native/webrtc/build_native.py`.
The Docker image contains the verified FFmpeg/x264/Opus/OpenCV/dav1d/hardware-adapter source
archives and the corresponding HomeSec native source/build recipe under
`/usr/share/homesec-native/source/`. Extract `homesec-native-source.tar.gz`
to obtain the helper's source, Cargo manifest/lockfile, vendored Retina changes,
the locked registry dependency sources, a portable `.cargo/config.toml`,
Makefile and pinned Rust toolchain. The FFmpeg changes are applied by the
included build script to the verified upstream archive. The OpenCV archive
also includes the zlib source compiled into the helper.

To reuse the supplied native archives while rebuilding, place them in the
owned temporary cache printed by `build_native.py`, using their original
archive names from that script and `Cargo.toml`. The bootstrap verifies
their checksums before building. Run `make rust-build` from the extracted
source root so Cargo loads the included registry source configuration.
