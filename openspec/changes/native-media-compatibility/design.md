# Design

The source continues to negotiate media profiles and supervise lifetimes. Rust opens RTSP, decodes or copies packets, and muxes the selected output using pinned libraries. Typed protocol fields carry negotiated media options. Camera URLs travel in the private helper channel.

## Ownership

- Shared media keeps its per-consumer queues. A recording that already uses a separate input retains separate ownership where the profile or configuration requires it. Wall-clock recording has its own RTSP connection because libav applies that clock during demux open. Nonempty deprecated `stream.ffmpeg_flags` retain separate-input selection and remain ignored as media arguments.
- Native recording keeps keyframe startup and writes only to its owned `.partial` file until the trailer is written and durable publication succeeds. A lost control reply keeps ownership until writer stop or process exit is confirmed. Rotation continues to wait for the new writer before ending the prior clip.
- Standalone motion uses the same grayscale preparation and detector as shared motion. Hardware startup failures detach before one bounded native software retry. Motion and preview fallbacks use their own camera connections under existing recording and session policy.
- WebRTC feeds its existing peer engine with native conversion outputs. HLS keeps its standalone publisher lifetime and uses pinned HLS/MPEG-TS muxing in a private helper. The Python publishers own viewer policy, authorization, and cleanup.

## Evidence

Use the negotiated profiles and device capabilities as the test inventory. Verify readable media, timestamps, track selection, bounded ownership and failure recovery in real helper tests. Include executable-free process tests and representative device validation. Record synthetic and physical evidence explicitly.
