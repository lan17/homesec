## Why

Startup currently opens one camera connection per consumer. A camera can reject that test even when its selected motion detector, recorder, and WebRTC publisher could use one upstream stream together.

## What Changes

Use the selected native input and recording profile when checking camera capacity. Track camera connections during attachment, fallback and cleanup. Keep recording priority and the operator's existing preview policy.

## Capabilities

- `capture-recording` covers startup, recording and recovery on cameras with limited connections.
- `preview-talk` covers admitting shared preview and refusing an extra camera input when capture needs the capacity.

## Impact

The Python RTSP source and the private native helper own this behavior. Existing preview refusal reasons and configuration remain the operator interface. [Ticket #192](https://app.notion.com/p/3fdd8336c59f819086d9d01b878ba882)
