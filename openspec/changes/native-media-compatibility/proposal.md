# Replace remaining media executable paths

## Why

Native inspection can select profiles that still require a system `ffmpeg` executable at runtime. Incompatible executables or missing runtime components can prevent recording, detection, or preview even after preflight succeeds.

## What changes

- Extend the pinned native recorder to cover the negotiated copy, AAC conversion, silent, and wall-clock profiles. Keep completed-file publication and record-first pipeline policy at the existing boundaries.
- Move compatible motion, WebRTC conversion, and HLS output to the native helper. Retain supported codecs, hardware profiles, and preview behavior.
- Remove production media executable launches after verifying each retained profile and failure transition. Ticket 196 covers removal of the binaries from the shipped image and deployment qualification.

## Capabilities

- `capture-recording` gains executable-independent motion and clip recording, including separate RTSP input for wall-clock recording.
- `preview-talk` gains executable-independent WebRTC conversion and HLS publication. Existing talk behavior continues through its own source interface.

## Impact

This work updates the private helper protocol, linked native media adapters, the RTSP source, boundary fixtures, and operator documentation. [Ticket 195](https://app.notion.com/p/3fdd8336c59f81478631cfb93bd53339)
