## Context

The RTSP startup trial already compares stream time with wall-clock time and validates AAC conversion. The motion reader owns the packet history. Changing only the writer's clock would leave the history on the faulty camera timeline.

## Goals / Non-Goals

Keep one main input for eligible cameras and preserve the established live-only fallback. Leave recording rotation, the opt-out and independent preview unchanged.

## Decisions

Select the clock during RTSP open, before the demuxer buffers packets. Give motion, recording and shared preview the same URL and clock even if a viewer attaches first. Only request the extended profile from helpers advertising support. Earlier helpers cannot interpret the clock on motion startup.

For a burst of packets with equal wall-clock timestamps, advance subsequent packets by one tick on their own track before adding them to history. Keep an actual clock reversal visible so the existing continuity check can reject the affected history. On disconnect the writer drains accepted packets before closing, as it does for the standalone recorder.

Retain references to compressed G.711 packets under the same time, packet and byte limits as copied audio. A single AAC encoder per clip processes the history and live queue in order. This avoids continuous encoding while idle and a second encoder delay at the join.

## Risks / Trade-offs

Software motion on the main stream may use more CPU and change sensitivity. Validate decoding before committing to one input. Keep live recording available when history is missing or the source needs separate inputs.

## Migration Plan

Rebuild the helper with the Python package. Where hardware decoding is active, set `stream.disable_hwaccel: true` for the target camera to use software motion. Setting `recording.pre_roll_s` to zero restores the earlier selection policy.
