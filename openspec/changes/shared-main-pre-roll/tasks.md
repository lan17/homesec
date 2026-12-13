## 1. Camera selection and recording

- [x] 1.1 Implement and document the default and opt-out. Verify setup, main-stream decode fallback and camera reader limits in RTSP tests.
- [x] 1.2 Buffer compressed media in the shared worker. Verify time, payload and packet limits, keyframe selection, repeated triggers and damaged history in native tests.
- [x] 1.3 Request history only for new events. Verify rotation, retries, helper compatibility and ownership changes through the RTSP source and helper protocol tests.
- [x] 1.4 Verify live handoff, timestamps and stalled startup with the native H.264, AAC and AC-3 camera fixtures. Map those checks in the behavior evidence register.

## 2. Integration

- [x] 2.1 Pass strict OpenSpec validation and `make check` before publication.
