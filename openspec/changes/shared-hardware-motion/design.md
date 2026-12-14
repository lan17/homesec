## Context

The shared worker stores compressed packets before fan-out. Hardware selection previously bypassed that worker even though only the motion consumer needs decoded pixels.

## Goals / Non-Goals

Keep the established shared recording, preview, session budget and opt-out rules. Leave clip formats, camera protocols and configuration unchanged.

## Decisions

Let setup and runtime compute sharing independently of the decoder. Pass the existing backend and device to a capable shared worker. Require actual decoded frames on the selected stream and report the active decoder through the existing frame notification. Reuse the standalone hardware decoder and the shared software decoder. Recover decoder errors within the motion subscription so the writer and history can keep ingesting packets.

## Risks / Trade-offs

Main-stream decoding can cost more than substream decoding. A decoder replacement may need a fresh keyframe. Keep bounded readiness and the existing source recovery when the shared input itself fails. Exercise single-reader recording, actual media lead-in, software fallback and compatibility at the helper boundary.
