## Why

Automatic hardware selection can force a second camera connection and leave the recorder without the configured lead-in. The motion decoder can consume the same compressed packets the recorder already buffers.

## What Changes

- Allow hardware motion on the shared RTSP input with the existing recording clock and pre-roll settings.
- Fall back to software on that input when the decoder fails. Keep opt-out, independent inputs and older helpers usable.

## Capabilities

### Modified Capabilities

- `capture-recording` extends shared motion pre-roll to hardware decoding.

## Impact

RTSP setup, source selection and the native media helper change together. Configuration, recorded formats, public APIs and storage stay unchanged.
