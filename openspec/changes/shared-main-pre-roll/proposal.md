## Why

Motion detection takes time, and a new stream-copy writer can miss the start of an event while waiting for a keyframe. The shared camera input already receives the compressed media needed to include that lead-in.

## What Changes

- Default to five seconds of in-memory history on eligible shared main streams.
- Start the first clip at the preceding keyframe and keep the live rotation timer.
- Allow a camera to opt out with `recording.pre_roll_s: 0`.

## Capabilities

### Modified Capabilities

- `capture-recording` gains pre-event footage for motion-triggered RTSP recordings.

## Impact

The RTSP source and its Rust helper reuse one input. Motion on a higher-resolution stream can increase CPU use and change sensitivity. No database, upload, or viewer changes are required.
