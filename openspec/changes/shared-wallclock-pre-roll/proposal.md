## Why

Cameras with unstable packet timestamps or G.711 audio currently miss the start of motion events. Even identical stream URLs lead to separate camera connections when the recorder needs a different clock.

## What Changes

- Allow a validated H.264 input to supply software motion, buffered recording and shared preview using the recording clock.
- Include G.711 A-law and μ-law audio in the lead-in and convert it to AAC with the live audio.
- Keep the negotiated live recording profile when sharing is unavailable.

## Capabilities

### Modified Capabilities

- `capture-recording` extends shared motion pre-roll to corrected timestamps and G.711 conversion.

## Impact

This changes RTSP setup, the source and its native helper. The MP4 handoff, API and storage schema stay unchanged.
