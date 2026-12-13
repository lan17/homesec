# Proposal

## Why

The helper caches only 32 completions in memory and Python previously scheduled processing exclusively through callbacks. A lost reply or process death can therefore leave a valid recording without automatic delivery to the pipeline.

## What Changes

- Make each newly finalized native MP4 carry bounded, versioned completion identity and capture metadata. The finalized file is the durable local spool; recording does not wait for Postgres.
- Reconcile those files at startup and after database recovery, independently of camera connectivity. Use the existing Postgres database through `ClipRepository` for duplicate-safe logical admission, attempt ownership, terminal receipts, and deletion suppression.
- Keep live upload/processing best-effort during database outages. Recovery waits for readable authoritative ledger state; uncertain external outcomes can repeat.
- Preserve existing stage retry limits. Replay interrupted/unknown attempts; do not turn handled retry exhaustion into retry-until-upload-success.
- Bound discovery and admitted work, protect unacknowledged media from ordinary retention, and preserve successful deletion across later scans.
- Keep Python's provider SDKs, YOLO inference, policy, repository ownership, and existing compatible recording paths.

## Capabilities

### New Capabilities

None. Extend the existing capture, processing, and storage contracts.

### Modified Capabilities

- `capture-recording`: Self-describing native completion publication and filesystem recovery scope, including database-independent capture.
- `analysis-alerts`: Duplicate-safe native admission, bounded reconciliation, interrupted-run replay, and terminal acknowledgement under the existing retry policy.
- `storage-retention`: Protect unreconciled/active native clips and make deletion suppress future native replay without claiming cancellation of external effects.

## Impact

- Native muxing/publication and a bounded local-file inspection mode in the existing pinned FFmpeg helper; no `ffmpeg`/`ffprobe` subprocess or Rust database client.
- Python RTSP delivery, runtime assembly/lifecycle, pipeline admission/child-task ownership, typed clip identity, repository persistence, retention, and deletion.
- A narrow Postgres handoff table/migration, separate from overwrite-prone product snapshots; no new database, broker, filesystem job journal, or generalized scheduler.
- Meaningful native filesystem/process fault tests, repository concurrency tests, pipeline/restart tests, and operator/reference evidence updates during implementation.
- The same release ships native inspection without media executables. This change does not move model inference or camera lifecycle into Rust.

Tracking: [ticket 191](https://app.notion.com/p/3fdd8336c59f8191bf5ce1c2948b13bf), under the [Rust migration epic](https://app.notion.com/p/3efd8336c59f8195b6b5c50c71c1d5e7).
