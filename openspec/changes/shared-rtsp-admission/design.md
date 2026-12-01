## Design

The RTSP source knows whether motion has a shared native worker. The negotiated profile determines whether a writer can attach to it. The Rust worker already fans packets out by exact stream URL and input mode. Python can therefore group an overlap test by the same eligibility rules. A distinct motion substream, HLS, a wall-clock writer, and a configuration selecting separate workers retain their own connections. Input validation still requires media evidence. A session-limit response and an inconclusive camera failure carry different information.

At runtime the source owns admission across helper processes. Each consumer claims its upstream connection before opening it and releases that claim after teardown. Consumers on a common native input share one claim against camera capacity. Independent consumers have distinct owners, including during fallback or recording rotation. The native helper retains an input that is still closing so an acknowledgment cannot release its slot prematurely. Python continues to own recording priority and each publisher's existing stop policy.

## Verification

Exercise one- and two-session cameras through the RTSP protocol, including a separate motion substream, WebRTC playback and a playable finalized recording. Use boundary fixtures for configuration exclusions, capacity refusals, unconfirmed teardown and repeated admission.
