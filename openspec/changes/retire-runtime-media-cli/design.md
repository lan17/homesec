# Design

## Context

The source already owns a bounded, camera-free capability exchange. The camera helper and Python clip reader use different static profiles built from the same FFmpeg release.

## Goals / Non-Goals

Keep setup and startup consistent. Preserve existing profile selection, hardware fallback and Python model inference.

## Decisions

Reuse the helper exchange to check the reported version, build ID and software baseline. A successful executable lookup cannot establish these properties. Compare the installed extension and helper versions in the image.

Run synthetic RTSP cameras in a separate Docker stage with external networking disabled. Trace process creation through native descendants because restricting `PATH` misses absolute launches. Check both installed clip consumers against the bundled reader.

## Runtime coverage

| Entry point | Production owner | Acceptance evidence |
| --- | --- | --- |
| Readiness, Test Connection, discovery, startup and substream restoration | RTSP source and the helper's inspection worker | Camera-free capability proof, good and audio-only candidates, recording trial, offline detection input, main-stream fallback and switch back |
| Motion, recording and rotation | Shared or independent Rust camera workers | Motion-triggered H.264 and AAC MP4, completion identity round trip and native recording fixtures |
| Live preview | Rust WebRTC publisher and HLS worker | Publisher startup and non-empty HLS segments in the installed image. Protocol and media fixtures run separately in the Rust suite |
| Restart inspection | RTSP source and the helper's local MOV reader | Same identity and capture clock from the live hint and the published file, with no camera access by the local reader |
| YOLO and analyzer frame preparation | PyO3 clip reader, Python model and provider plugins | The image test observes native reader calls, refuses OpenCV VideoCapture and checks writable BGR frames and JPEG samples. Model inference is mocked |
| Lifecycle control | Python source and runtime | Start, recovery, stop and helper cleanup are exercised here. Moving the lifecycle itself remains separate work |

## Platform and process checks

- The production image checks the full filesystem and the service user's
  executable search path. It verifies the installed helper and clip extension
  report the packaged FFmpeg release. The helper also reports its build ID and
  registered components, including MOV and RTSP demuxers and AAC conversion filters.
- The separate Linux test stage mounts a loopback RTSP fixture and runs
  `.github/scripts/check_media_runtime.py` with no external network. The trace
  follows child processes and checks `execve` and `execveat` including failed
  and absolute-path attempts. A positive helper match verifies the tracer was
  active. Publication via GitHub Actions or `make docker-push` requires this stage.
- Local Linux ARM64 Docker verification saw one Python process, the fixture
  and 13 native helper launches. There were zero FFmpeg or ffprobe launches.
  macOS ARM64 ran the same synthetic workload with the helper alone on the
  executable search path, plus the two optional VideoToolbox checks. The
  image check targets the builder's platform. This evidence does not establish
  Linux GPU, browser-viewer, physical camera or other architecture parity.
- Reference decoding and synthetic camera production in developer fixtures
  may use system media tools. Product code uses the pinned library builds.

## Risks / Trade-offs

A stale helper override blocks RTSP capture. Upgrade or roll back Python and the helper together. Software checks leave physical GPU and browser compatibility to their dedicated tests.
