# HomeSec Dockerfile
# Multi-stage build for minimal image size
#
# Build: docker build -t homesec .
# Run:   docker run \
#          -v ./config.yaml:/config/config.yaml \
#          -v ./.env:/config/.env \
#          -v ./recordings:/data/recordings \
#          -v ./storage:/data/storage \
#          -v ./yolo_cache:/app/yolo_cache \
#          -p 8081:8081 homesec

# =============================================================================
# Stage 1: WebRTC Helper Builder
# =============================================================================
FROM rust:1.99.0-slim-bookworm AS rust-tools
FROM rust-tools AS webrtc-builder

# Build pinned FFmpeg and OpenCV libraries privately and link them into the helper.
# Both native binding generators need libclang during the build.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    python3 \
    cmake \
    meson \
    ninja-build \
    clang \
    libclang-dev \
    pkg-config \
    nasm \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY Makefile ./
COPY rust-toolchain.toml ./
COPY LICENSE ./
COPY native/webrtc/ ./native/webrtc/
RUN make rust-build \
    && install -D -m 0644 /tmp/homesec-native-0/ffmpeg-*/COPYING.LGPLv2.1 \
        /app/ffmpeg-license/COPYING.LGPLv2.1 \
    && install -D -m 0644 /tmp/homesec-native-0/ffmpeg-*/COPYING.GPLv3 \
        /app/ffmpeg-license/COPYING.GPLv3 \
    && install -D -m 0644 /tmp/homesec-native-0/x264-*/COPYING \
        /app/x264-license/COPYING \
    && install -D -m 0644 /tmp/homesec-native-0/opus-*/COPYING \
        /app/opus-license/COPYING \
    && install -D -m 0644 /tmp/homesec-native-0/dav1d-*/COPYING \
        /app/dav1d-license/COPYING \
    && install -D -m 0644 /tmp/homesec-native-0/opencv-*/LICENSE \
        /app/opencv-license/LICENSE \
    && install -D -m 0644 /tmp/homesec-native-0/opencv-*/ZLIB-LICENSE \
        /app/opencv-license/ZLIB-LICENSE \
    && install -D -m 0644 /tmp/homesec-native-0/libva-*/COPYING \
        /app/hardware-license/libva/COPYING \
    && install -D -m 0644 /tmp/homesec-native-0/libvpl-*/LICENSE \
        /app/hardware-license/libvpl/LICENSE \
    && install -D -m 0644 /tmp/homesec-native-0/libvpl-*/share/vpl/licensing/third-party-programs.txt \
        /app/hardware-license/libvpl/third-party-programs.txt \
    && install -D -m 0644 /tmp/homesec-native-0/libdrm-*/include/xf86drm.h \
        /app/hardware-license/libdrm/xf86drm.h \
    && mkdir -p /app/hardware-license/nv-codec-headers \
    && cp /tmp/homesec-native-0/nv-codec-headers-*/include/ffnvcodec/*.h \
        /app/hardware-license/nv-codec-headers/ \
    && install -D -m 0644 /tmp/homesec-native-0/ffmpeg-8.1.3.tar.xz \
        /app/native-source/ffmpeg-8.1.3.tar.xz \
    && install -D -m 0644 /tmp/homesec-native-0/x264-*.tar.gz \
        /app/native-source/x264.tar.gz \
    && install -D -m 0644 /tmp/homesec-native-0/opus-*.tar.gz \
        /app/native-source/opus.tar.gz \
    && cp /tmp/homesec-native-0/dav1d-*.tar.xz /app/native-source/ \
    && install -D -m 0644 /tmp/homesec-native-0/opencv-*.tar.gz \
        /app/native-source/opencv.tar.gz \
    && cp /tmp/homesec-native-0/libdrm-*.tar.xz \
        /tmp/homesec-native-0/libva-*.tar.gz /tmp/homesec-native-0/libvpl-*.tar.gz \
        /tmp/homesec-native-0/nv-codec-headers-*.tar.gz /app/native-source/ \
    && mkdir -p .cargo \
    && cargo vendor --manifest-path native/webrtc/Cargo.toml --locked --versioned-dirs \
        native/webrtc/vendor/registry > .cargo/config.toml \
    && tar --exclude=native/webrtc/target -czf /app/native-source/homesec-native-source.tar.gz \
        Makefile rust-toolchain.toml LICENSE .cargo/config.toml native/webrtc

# =============================================================================
# Stage 2: Python Builder
# =============================================================================
FROM python:3.14-slim-bookworm AS builder

# Build the clip preparation extension with this stage's CPython headers and
# the same pinned Rust toolchain as the camera helper.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    libclang-dev \
    pkg-config \
    nasm \
    && rm -rf /var/lib/apt/lists/*

COPY --from=rust-tools /usr/local/cargo/bin/ /usr/local/cargo/bin/
COPY --from=rust-tools /usr/local/rustup/ /usr/local/rustup/
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV CARGO_HOME=/usr/local/cargo
ENV RUSTUP_HOME=/usr/local/rustup

WORKDIR /app

# Copy dependency files first for better caching
COPY pyproject.toml uv.lock* LICENSE README.md ./

# Install dependencies into a virtual environment
RUN uv venv --python /usr/local/bin/python /app/.venv
ENV VIRTUAL_ENV=/app/.venv
ENV PATH="/app/.venv/bin:/usr/local/cargo/bin:$PATH"

RUN uv sync --frozen --no-dev --no-install-project

# The PEP 517 backend prepares the private library prefix before Maturin runs
# Cargo. Keep the camera helper sources out of the Python build context.
COPY build_backend.py rust-toolchain.toml ./
COPY native/webrtc/build_native.py native/webrtc/Cargo.toml ./native/webrtc/
COPY native/clip_preparation/ ./native/clip_preparation/
COPY src/ ./src/
COPY alembic/ ./alembic/
COPY alembic.ini ./

# Install the mixed distribution and collect the clip extension's own licenses.
RUN uv build --sdist --out-dir /app/clip-source \
    && uv pip install --no-deps /app/clip-source/*.tar.gz \
    && install -D -m 0644 /tmp/homesec-native-0/ffmpeg-*/COPYING.LGPLv2.1 \
        /app/clip-preparation-license/ffmpeg/COPYING.LGPLv2.1 \
    && mkdir -p /app/clip-preparation-license/pyo3 /app/clip-preparation-license/jpeg-encoder \
    && cp /usr/local/cargo/registry/src/*/pyo3-0.28.2/LICENSE-* /app/clip-preparation-license/pyo3/ \
    && cp /usr/local/cargo/registry/src/*/jpeg-encoder-0.7.1/LICENSE-* \
        /app/clip-preparation-license/jpeg-encoder/

# =============================================================================
# Stage 3: UI Builder
# =============================================================================
FROM node:22-bookworm-slim AS ui-builder

WORKDIR /app/ui

# Use pinned package manager from ui/package.json via corepack.
RUN corepack enable

# Copy lockfile first for better build caching.
COPY ui/package.json ui/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile

# Copy UI sources and build static assets.
COPY ui/ ./
RUN pnpm build

# =============================================================================
# Stage 4: Runtime
# =============================================================================
FROM python:3.14-slim-bookworm AS runtime

# Install runtime dependencies
# - libgl1: required by OpenCV
# - libglib2.0-0: required by OpenCV
# - postgresql-client-16: pg_dump/pg_restore version compatible with docker-compose postgres:16
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    gnupg \
    && install -d -m 0755 /usr/share/postgresql-common/pgdg \
    && curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc \
        | gpg --dearmor -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.gpg \
    && echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.gpg] https://apt.postgresql.org/pub/repos/apt bookworm-pgdg main" \
        > /etc/apt/sources.list.d/pgdg.list \
    && apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libstdc++6 \
    postgresql-client-16 \
    && apt-get purge -y --auto-remove curl gnupg \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash homesec

WORKDIR /app

# Copy virtual environment from builder
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/alembic /app/alembic
COPY --from=builder /app/alembic.ini /app/alembic.ini
COPY --from=ui-builder /app/ui/dist /app/ui/dist
COPY --from=webrtc-builder /app/native/webrtc/target/release/homesec-webrtc /usr/local/bin/homesec-webrtc
COPY --from=webrtc-builder /app/ffmpeg-license/ /usr/share/licenses/homesec-ffmpeg/
COPY native/webrtc/FFMPEG-NOTICE.md /usr/share/licenses/homesec-ffmpeg/NOTICE.md
COPY --from=webrtc-builder /app/x264-license/ /usr/share/licenses/homesec-x264/
COPY native/webrtc/X264-NOTICE.md /usr/share/licenses/homesec-x264/NOTICE.md
COPY --from=webrtc-builder /app/opus-license/ /usr/share/licenses/homesec-opus/
COPY native/webrtc/OPUS-NOTICE.md /usr/share/licenses/homesec-opus/NOTICE.md
COPY --from=webrtc-builder /app/dav1d-license/ /usr/share/licenses/homesec-dav1d/
COPY --from=webrtc-builder /app/native-source/ /usr/share/homesec-native/source/
COPY --from=webrtc-builder /app/opencv-license/ /usr/share/licenses/homesec-opencv/
COPY native/webrtc/OPENCV-NOTICE.md /usr/share/licenses/homesec-opencv/NOTICE.md
COPY native/webrtc/OPENCV-BINDINGS-LICENSE /usr/share/licenses/homesec-opencv/OPENCV-BINDINGS-LICENSE
COPY --from=webrtc-builder /app/hardware-license/ /usr/share/licenses/homesec-hardware/
COPY native/webrtc/HARDWARE-NOTICE.md /usr/share/licenses/homesec-hardware/NOTICE.md
COPY --from=builder /app/clip-source/ /usr/share/homesec-native/source/
COPY --from=builder /app/clip-preparation-license/ /usr/share/licenses/homesec-clip-preparation/
COPY native/clip_preparation/NOTICE.md /usr/share/licenses/homesec-clip-preparation/NOTICE.md

# Check both artifacts for dynamic media dependencies without importing cv2
# first. Then load the separate OpenCV and Torch wheels in either order.
RUN homesec-webrtc --help > /dev/null \
    && test -s /usr/share/licenses/homesec-dav1d/COPYING \
    && test -s /usr/share/homesec-native/source/dav1d-1.5.5.tar.xz \
    && preparation_path="$(/app/.venv/bin/python -c 'from homesec import _native_media; print(_native_media.__file__)')" \
    && dependencies="$(ldd /usr/local/bin/homesec-webrtc "$preparation_path")" \
    && ! printf '%s\n' "$dependencies" \
        | grep -E 'lib(opencv_[^[:space:]]*|avcodec|avformat|avfilter|avutil|avdevice|swscale|swresample|x264|opus|drm|va|va-drm|vpl|dav1d)\.so' \
    && expected='from pathlib import Path; info = media.build_info(); source = Path("/usr/share/homesec-native/source"); assert (source / ("ffmpeg-{}.tar.xz".format(info["ffmpeg_version"]))).is_file(); assert {"--disable-network", "--disable-programs", "--disable-gpl"}.issubset(info["ffmpeg_configuration"].split())' \
    && /app/.venv/bin/python -c "from homesec import _native_media as media; import cv2, torch; $expected" \
    && /app/.venv/bin/python -c "import cv2, torch; from homesec import _native_media as media; $expected"

# Copy entrypoint script
COPY docker-entrypoint.sh /app/docker-entrypoint.sh

# Set up environment
ENV VIRTUAL_ENV=/app/.venv
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1
ENV HOMESEC_SERVER_UI_DIST_DIR=/app/ui/dist

# Create directories for volume mounts and make entrypoint executable
RUN chmod +x /app/docker-entrypoint.sh \
    && mkdir -p /config /data/recordings /data/storage /app/yolo_cache \
    && chown -R homesec:homesec /config /data /app

# Check all image paths in addition to the service user's PATH.
RUN test -z "$(find / -xdev ! -type d \( -name ffmpeg -o -name ffprobe \) -print -quit)"

# Verify the installed camera helper and clip extension as the service user.
USER homesec
RUN python - <<'PY'
import shutil
from homesec import _native_media
from homesec.sources.rtsp.inspection import CapabilityEvidence, InspectionGroup

assert not any(shutil.which(tool) for tool in ("ffmpeg", "ffprobe"))
with InspectionGroup(total_timeout_s=10) as inspector:
    proof = inspector.request("inspect_capabilities", timeout_s=5)
assert isinstance(proof, CapabilityEvidence) and proof.baseline_ready()
assert proof.library_version == _native_media.build_info()["ffmpeg_version"]
PY

# Health check endpoint
EXPOSE 8081
# Direct WebRTC media; signaling uses the existing HTTP port.
EXPOSE 8189-8199/udp
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8081/health')" || exit 1

# Entrypoint runs migrations then starts app
# Config and env are expected to be mounted at /config/
ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["run", "--config", "/config/config.yaml", "--log_level", "INFO"]

# Test tools and synthetic media stay out of the shipped image.
FROM webrtc-builder AS test-camera
RUN python3 native/webrtc/build_native.py -- cargo build --release --locked \
    --manifest-path native/webrtc/Cargo.toml --example rtsp_fixture

FROM runtime AS test-media
USER root
RUN apt-get update && apt-get install -y --no-install-recommends strace
USER homesec
RUN --network=none \
    --mount=type=bind,from=test-camera,source=/app/native/webrtc/target/release/examples/rtsp_fixture,target=/tmp/rtsp_fixture \
    --mount=type=bind,source=native/webrtc/tests/fixtures/recording/h264-aac-bframes.mp4,target=/app/native/webrtc/tests/fixtures/recording/h264-aac-bframes.mp4 \
    --mount=type=bind,source=.github/scripts/check_media_runtime.py,target=/tmp/check_media_runtime.py \
    timeout 150 strace -f -qq -s 4096 -e trace=execve,execveat -o /tmp/exec.trace \
        python /tmp/check_media_runtime.py /tmp/rtsp_fixture \
    && grep -q '/homesec-webrtc"' /tmp/exec.trace \
    && ! grep -E 'execve(at)?\(.*"([^"]*/)?(ffmpeg|ffprobe)"' /tmp/exec.trace

FROM runtime AS production
