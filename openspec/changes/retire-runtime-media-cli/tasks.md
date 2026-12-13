# Tasks

## 1. Setup and native prerequisites

- [x] 1.1 Check helper compatibility before camera access. Verify valid, mismatched and incomplete builds in `test_rtsp_setup_inspection.py`.
- [x] 1.2 Remove executable prerequisites from developer setup and document the separate test dependencies in `docs/webrtc-preview.md`.

## 2. Deployment

- [x] 2.1 Remove media executables from the application image. Verify the filesystem, linkage, installed reader and native helper at build time.
- [x] 2.2 Gate publication on `make docker-test-media` coverage of discovery, recording, both preview backends, outage recovery and clip consumers. Trace child launches, including unsuccessful attempts.
- [x] 2.3 Pass strict OpenSpec validation and `make check` on the combined branch.
