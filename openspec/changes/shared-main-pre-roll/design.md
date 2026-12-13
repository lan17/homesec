## Context

The source already selects a recording profile, owns event boundaries and admits camera sessions. Its native helper distributes compressed packets on the selected input. A substream cannot supply the missing main-stream footage.

## Goals / Non-Goals

Preserve stream-copy recording, audio timing and camera capacity. Keep the existing separate hardware, conversion and wall-clock paths live-only. Leave preview policy and durable handoff unchanged.

## Decisions

For eligible profiles the shared main stream takes precedence over the low-resolution motion preference in `native-camera-preflight`. Validate that motion can decode it. Keep the verified recording profile if motion needs the substream.

Retain packet references grouped by keyframe. Decoded frames would require another encode and substantially more memory. Snapshot history and attach the writer queue under one lock, then validate and write the prefix on the recording thread. Take the capture timestamp from the initial keyframe. Require fresh video before acknowledging startup so a stalled camera cannot complete an event from old footage.

## Risks / Trade-offs

Higher-resolution motion can use more CPU. Long keyframe intervals, high bitrates and reconnects can shorten coverage. The [operator guide](../../../docs/shared-rust-media.md#motion-pre-roll) describes the bounds and failed-start behavior.

## Migration Plan

Deploy the matching helper with the source. A compatible older helper without this capability records live. Set `recording.pre_roll_s` to zero to restore the prior motion preference and disable history.
