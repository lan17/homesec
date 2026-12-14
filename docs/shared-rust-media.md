# Shared Rust camera media engine

Ticket: https://app.notion.com/p/3efd8336c59f8195b6b5c50c71c1d5e7

This document describes the shipped native architecture and preserves dated
implementation/validation history. For public behavior, see the maintained
[capture contract](../openspec/specs/capture-recording/spec.md) and
[preview/talk contract](../openspec/specs/preview-talk/spec.md). Deployment steps
are in [WebRTC preview](webrtc-preview.md); current qualifications are in the
[reference limitations](reference.md#known-limitations-and-evidence-limits).

## Context
HomeSec shares one Rust RTSP input per selected stream across eligible H.264 motion with hardware or software decoding, compressed H.264 recording with optional AAC-LC or AC-3 audio, and H.264 preview with optional Opus audio. The source-owned helper calls pinned FFmpeg 8.1.3 libraries for RTSP/TCP demuxing, decoding, frame preparation, encoding, and MP4 muxing. Pinned, statically linked OpenCV 4.12.0 performs the existing detector's pixel operations. Preview uses pinned static x264 and libopus encoders. Software AV1 decoding uses pinned dav1d. Python retains recording policy and clip delivery. Separate native inputs handle recording or preview profiles that cannot share the selected stream. A helper without the required capability refuses that operation.
Leonidas approved a shared Rust media pipeline after discussing compressed-packet sharing, Rust motion detection, optional Python frame delivery, and preserving recording reliability. Established codec libraries remain acceptable initially; an entirely pure-Rust codec stack is a separate evaluation.
The WebRTC foundation is merged in https://github.com/lan17/homesec/pull/109, and the native motion runtime is merged in https://github.com/lan17/homesec/pull/113. Completed HLS/session-ownership tickets remain historical context.

## Architecture
The existing RTSP source/runtime boundary remains the application-facing owner. A supervised camera-local Rust media component owns ingestion and bounded media consumers. Python keeps authorization, application policy, repository writes, upload, and analysis orchestration.
```mermaid
flowchart TD
    C["Camera main or substream"] --> I["Pinned FFmpeg RTSP demux in Rust"]
    I --> B["Bounded main stream history in RAM"]
    B -->|New motion event| R["H.264 with AAC-LC or AC-3 to MP4"]
    I -->|Live recording queue| R
    I --> P["Independent preview worker: H.264 copy or x264; camera audio to Opus"]
    P --> W["Bounded video/audio queues to WebRTC viewers"]
    I --> D["Independent queue: decode for motion"]
    D --> M["Rust-owned motion detection using static OpenCV"]
    M --> O["Typed motion events to Python"]
    R --> F["Finalized clip handoff to existing pipeline"]
```
- Share one ingestion session per selected camera stream. Prefer the recording stream for motion when pre-roll is enabled and the two consumers can share it.
- Preserve compressed-video copying for recording. Do not force recording through decoded frames or preview transcoding.
- The Rust-owned OpenCV detector preserves current blur, threshold, percentage, reset, and recording-sensitivity semantics. Preview copies compressed video or decodes it in its own worker; motion preparation remains independent. Delivering sampled Python frames remains later work.
- Python normally receives motion events, health, and completed clip references. Add bounded binary sampled-frame delivery only for a concrete analysis consumer; keep it separate from JSON control. Do not introduce C FFI between Python and Rust.
- Slow preview, motion, or Python consumers must not block recording. Each compressed-packet consumer has its own bounded queue; overflow fails that consumer rather than silently corrupting a recording or blocking other consumers. Motion's prepared-frame queue retains its existing drop-oldest behavior.
- Recording overload or storage failure must be explicit. Correct GOP boundaries, SPS/PPS changes, timestamps, audio synchronization, MP4 finalization/rotation, reconnects, cancellation, and process death are required for recording correctness.
- A shared worker introduces failure coupling. Keep preview encoding failures isolated from the recording path and retain per-camera supervision. Recording/upload must continue independently of Postgres.
- Credentials, SDP, media frames, and tokens are not logged or persisted as diagnostics. Expose stable bounded refusal/error codes and sanitized operational metadata.
- Codec implementations and packaging are distinct from orchestration. The shipped helper uses pinned FFmpeg, OpenCV, x264, and libopus libraries. Hardware acceleration requires the appropriate platform driver. The motion decoder can consume the shared compressed packets.

## Delivery status

- Native video-only H.264 RTSP ingestion, Rust motion, shared MP4 recording,
  and native H.264/Opus preview conversion are implemented. Their current
  selectors, compatibility fallbacks, and ownership are described below.
- Sampled raw-frame delivery to Python remains unimplemented; there is no current
  consumer or additional operator configuration for it.
- Reproducible native builds and synthetic camera coverage are present. Dated
  local IPyCam trials are recorded under Validation. Production camera rollout,
  physical-device playback, and deployment-specific latency/resource comparisons
  still require their own validation; the local results do not establish them.

## Rust motion parity checkpoint
The private `native/webrtc/src/motion.rs` implementation preserves the existing grayscale detector's contract. The initial offline port used a custom Rust blur; runtime pixel operations now use pinned OpenCV 4.12.0. It takes explicit values for `pixel_threshold`, `min_changed_pct`, `blur_kernel`, and `recording_sensitivity_factor`; it introduces no operator settings or Rust defaults. Positive even kernels normalize to the next odd size, as in the RTSP source. The recording percentage override uses the existing division and zero-clamping behavior.

The detector calls OpenCV's accurate Gaussian blur with sigma zero and `BORDER_REFLECT_101`, followed by absolute difference, strict pixel thresholding, and changed-pixel counting. Borrowed input views last for one call; owned output buffers are reused and swapped only after successful processing. Arbitrary smaller kernel limits are not introduced; the implementation retains OpenCV's signed-32-bit kernel-size representation. Frame dimensions and total pixel count are bounded by OpenCV's signed-32-bit interfaces before allocation or counting.

`native/webrtc/tests/motion_parity.rs` compiles the private module directly and replays the committed corpus without regenerating expectations. It compares every blurred byte, changed count, percentage, motion decision, threshold override, and reset. Additional behavioral checks cover configuration constraints, even-kernel normalization, recording sensitivity, malformed frames, and shape changes. Malformed input preserves the previous baseline and observations; a stream shape change requires an explicit reset.

This checkpoint, merged in https://github.com/lan17/homesec/pull/112, validated the algorithm offline before runtime activation. It established the parity contract for input preparation and source lifecycle in the next stage.

## Native decoding and motion runtime
The motion helper uses pinned `ffmpeg-next` bindings to bundled FFmpeg 8.1.3 decode and filter libraries, plus exact `opencv` 0.101.0 bindings to OpenCV 4.12.0. The shared native build recipe verifies both source archives and statically links private FFmpeg, OpenCV `core`/`imgproc`, and bundled zlib libraries into the helper. Native OpenCV version/checksum metadata lives in Cargo.toml; header checks and the linked-version parity test enforce the pin. It prepares the same 320x240 grayscale frames at 10 fps, then feeds the Rust-owned detector with Python's validated motion configuration. It uses the existing motion settings rather than adding another user configuration or Rust defaults. Rust reports typed observations over the private control pipe; raw frames are not included in JSON.

The existing RTSP source owns and supervises the helper for its selected main/substream. Motion does not depend on preview viewers. Compatible H.264 inputs share the demuxer. A hardware decoder failure switches motion to software on the same subscription. If the shared input itself fails, motion detaches before opening the standalone worker. Once a frame has been consumed or discarded for readiness, missing input retains the existing stall/reconnect policy. Prepared frames use the existing drop-oldest queue before detection; only Python-consumed frames advance the baseline, and reconnect readiness discards remain separate from detection. Each read carries the source-selected idle or recording threshold. Control output has a bounded write deadline so an abandoned parent cannot retain the camera session. Python continues to own recording lifecycle, sensitivity selection, reconnect/stall policy, and clip delivery to the existing pipeline.

The motion-only stage merged in https://github.com/lan17/homesec/pull/113 used independent inputs. Shared recording now uses the same pinned FFmpeg libraries for demuxing and muxing, as described below. Inspection uses the separate bounded native mode described below. The compatibility executors use the same pinned libraries for recording, motion, WebRTC conversion, and HLS output. Build and platform prerequisites are documented in [the operator notes](webrtc-preview.md#local-development-and-python-installations).

## Shared input and recording

`SharedMediaSession` lives behind the existing RTSP source boundary and lazily supervises one `homesec-webrtc --shared` process. Python and Rust exchange typed control requests, motion observations, and recording status over private pipes; compressed packets and decoded pixels stay in Rust. Source cleanup owns helper shutdown. Stopping motion or preview detaches that consumer; the input remains open while recording or another consumer still needs it. The final consumer releases the RTSP session.

The helper supports at most two selected stream URLs and two simultaneous recording IDs, allowing the existing policy to overlap the old and new clips during rotation. Matching URLs share one RTSP PLAY; choosing a separate detection substream preserves two inputs. Each recording, motion, and preview consumer receives an independent bounded queue. The normal shared queue holds 16 compressed packets. Recording and cold inputs allocate room for the bounded probe burst, and preview's separate video and audio queues accommodate that burst before paced delivery. Audio is queued only for consumers that request it. Queue overflow records a stable failure for that consumer, without waiting for it or stopping healthy recording consumers. An actual camera/input failure necessarily affects all consumers of that URL.

Shared ingestion uses the pinned FFmpeg RTSP/TCP demuxer. Setup and reads use the existing source's configured connect and I/O deadlines. Metadata becomes available at the first complete timestamped IDR; actual in-band SPS/PPS replace stale initial SDP values when present. Preview and live-only recordings wait for a complete keyframe. Native recordings preserve copied H.264 packets, distinct PTS/DTS, positive packet durations, and the demuxer's audio/video clock offset using one clip epoch. B-frames can be copied into MP4, although copy preview still requires a browser-compatible stream without B-frames.

The recorder can share H.264 video with no audio or copied AAC-LC or AC-3.
With motion pre-roll enabled it can also share wall-clock capture and convert
G.711 A-law or μ-law to AAC. Preflight chooses the audio mode and clock.
For a shared input, the first consumer opens the camera with that clock,
even if WebRTC preview starts first. Wall-clock mode uses packet arrival
time and advances tied timestamps by one tick per track. A clock reset
still breaks continuity.

Separate native recorders handle HEVC, other audio profiles and configurations
that cannot share the input. A shared writer failure selects the separate
native input after ownership is resolved. Separate stream-clock recorders and
shared G.711 conversion can repair an isolated backward DTS step up to 50 ms
while preserving the PTS–DTS offset. Larger or consecutive clock reversals still
fail the clip. On EOF or read timeout these recorders and wall-clock recorders
drain and finalize the validated media. During a motion outage, the source
checks for that completion between reconnect attempts and hands off the confirmed
clip. Deprecated stream flags still select separate input ownership and have
no effect on media arguments.

The muxer creates `<final-name>.partial` without replacing an existing file, waits for a real IDR, and rejects invalid timing, changed SPS/PPS, oversized packets, or write errors. Stop drains the accepted packets, embeds the completion document, writes the MP4 trailer, flushes, and syncs the file. The helper then publishes the final name without overwriting it and syncs the containing directory. Normal stop, health checks and rotation require a matching completion reply before Python emits the live callback. A lost startup or stop reply keeps the uncertain writer under supervision until its closure or the helper's death is confirmed. Retiring an unresponsive shared helper also interrupts its other consumers, which then follow the existing source recovery policy.

The recording directory needs filesystem support for either an atomic no-replace
rename or a hard link. macOS ExFAT supports neither operation. When the
filesystem cannot publish safely, the helper keeps the unpublished partial.

### Motion pre-roll

`recording.pre_roll_s` defaults to 5 seconds per camera and accepts values from 0 to 5.
On eligible cameras, preflight first tries one main stream for both motion and recording.
This can increase CPU use and change motion sensitivity on cameras that previously
used a smaller substream. Set the value to 0 to restore the earlier stream preference
and disable history. Separate inputs and incompatible recording profiles keep
their live-only path.

Upgrade Python and the native helper together. Reload the source and check the
preflight log for `session_mode=single_stream`. The selected recording profile
can include `mp4:v=copy:a=aac:ts=wallclock`. If the main stream fails motion
validation, preflight can retry motion on the substream.

Hardware selection runs on the selected motion stream after preflight checks
camera concurrency. Both hardware and software motion can keep the recording
input warm. Remove a previous `stream.disable_hwaccel: true` override to allow
automatic selection again, or leave it set to force software decoding.
A compatible shared helper without `motion_hardware_decode` uses software.
Older helpers without clock or audio conversion support still record those
profiles live.

While motion owns that shared input, Rust retains compressed video and source
audio in RAM. For G.711, a single AAC encoder per clip processes buffered and
live packets in order. Encoding starts only when recording starts.
Each new motion event snapshots packet references and attaches a
live queue under the same lock. Closely spaced events can reuse the same history.
The writer starts at the keyframe at or just before the target
when available. Each history holds up to 16 MiB of payload and 2,048 packets,
with at most five extra seconds to reach a keyframe. Eviction drops entire groups
of pictures. After startup, a reconnect, or an eviction, the clip can have less
history. With no usable history the recorder waits for a live keyframe. Detaching motion
discards its buffer. No additional RTSP connection or continuous disk write is needed.

The embedded capture time includes the buffered lead-in. The recorder waits for
fresh video before writing history. It checks backwards from the first live
picture and the first live audio timestamp. A clock reset, a timestamp gap
longer than the ten-second history limit, or a damaged picture discards the
affected group and earlier history. With stream-clock G.711 conversion the writer
can repair one repeated video timestamp by moving it forward one tick, provided
the next picture leaves room. To confirm a tie or wait for live audio, the
writer allows one packet interval plus 50% for jitter on the slower outstanding
track. The normal minimum is 200 ms, capped at half the remaining startup time.
If audio is late, the writer keeps the video lead-in and skips unverified
buffered audio. G.711 conversion still requires audio before the clip ends.
If no AAC packet is produced, finalization fails with `recording_audio_unavailable`.
Headers alone cannot confirm live video. If the first
live packet is unusable, the writer can still start from a fresh keyframe on the
same connection. A stalled camera cannot publish a clip from history alone.
The first writer attempt for each event can use history, even if an earlier
event's retry delay postponed it. Retries and rotations skip history. The
configured rotation interval counts live time from recorder readiness, so the
first clip may be longer by the buffered lead-in and the wait for the next
keyframe. The old writer stays active while its successor starts.

### Native completion and recovery

For each new native RTSP writer, Python allocates one UUIDv4 before requesting
capture. The pinned muxer stores up to 4 KiB of JSON under the MP4 metadata key
`org.homesec.completion`. Version 1 carries `source_backend=rtsp`, an `identity`
object containing `completion_id`, the original filename stem (`clip_id`) and
sanitized `camera_name`, plus three integer microsecond fields. `start_us` is UTC
Unix time at the first accepted video keyframe. `duration_us` measures monotonic elapsed
time until finalization begins. `end_us` is their sum. Changes to the system
clock during capture cannot alter this interval. The live reply and inspection
both return this document, independent of media timestamps or discovery time.

If the helper or Python dies after publication, a surviving final MP4 can still
be identified even if the reply was lost. If directory sync fails, the helper
reports `recording_publish_uncertain` and leaves the visible file for recovery.
After a power loss, durability depends on successful file and directory sync
and on filesystem and hardware guarantees. Interrupted or failed writes can
leave `.partial` files. Preserve these for manual inspection if needed. They may
be unplayable and never enter automatic recovery.

Recovery considers top-level regular MP4s in configured recording directories.
Local inspection uses a directory-relative, no-follow open and forces the MOV
demuxer to read only that descriptor. Nested file and network opens are denied.
Reads are capped at 64 MiB in aggregate and the supervisor allows three seconds
per inspection including cleanup. These checks validate the container and
completion document without decoding every frame. Recovery ignores unmarked
legacy and foreign MP4s. A `recording_file_invalid` or
`recording_completion_invalid` result warrants checking the file and the
installed helper version. FTP and local-folder ingestion retain their own
delivery behavior.

## Native preview conversion

Eligible H.264 sources share the selected native input for both existing preview settings: `video_codec: copy` preserves compatible compressed video, while `video_codec: h264` decodes and encodes baseline YUV420p H.264 with the existing veryfast/zerolatency settings, no B-frames, and periodic IDRs. The private x264 and Opus adapters in `native/webrtc/src/preview.rs` contain encoder selection and options. Replacing an encoder requires changing those adapters and the native build recipe; ingestion, recording, motion, Python IPC, and WebRTC ownership do not depend on x264-specific options. No new operator setting or plugin interface is introduced.

Requested camera AAC, G.711 A-law/mu-law, or Opus audio becomes 48 kHz stereo Opus at 64 kbps with 20 ms frames. A video-only camera remains usable when audio is enabled. Source presentation timestamps are retained through both codecs, including Opus lookahead, and mapped to one wallclock before encoding. WebRTC sender reports therefore preserve the camera's audio/video offset rather than deriving synchronization from packet completion times.

The preview worker owns its decoder, filters, and encoders independently of motion and recording. Its output queues hold 72 complete video units and 128 Opus packets, including room for the bounded discovery burst. The runtime holds at most one additional pending unit per track when media arrives ahead of its source presentation time; the existing event loop wakes at the earliest deadline and lets the other track progress independently. This preserves source offsets while keeping future timestamps out of WebRTC sender reports. Overflow fails preview instead of blocking recording. After a shared preview failure, the helper acknowledges worker retirement before a successor opens a separate native input. The publisher remembers that selection for future viewers.

Existing authorization leases, viewer budgets, recording-priority policy, and camera preflight refusal behavior apply. Startup verifies the selected shared or independent camera inputs before applying preview admission.

Static x264 changes the combined distributed helper's license to GPLv3. HomeSec source remains Apache-2.0. Exact source pins, notices, licenses, and corresponding-source packaging are documented in [the operator notes](webrtc-preview.md#docker).

## Native inspection and preflight

[PR 124](https://github.com/lan17/homesec/pull/124) implements the approved
[native-camera-preflight plan](../openspec/changes/native-camera-preflight/design.md)
for [ticket 194](https://app.notion.com/p/3fdd8336c59f813eac7effebd396fb79).
Its acceptance evidence is tracked below and in the [scenario register](behavior-evidence.md#native-camera-inspection).
The private `homesec-webrtc --inspect` mode is mutually exclusive with motion,
shared, and preview modes. It uses the existing bounded stdin/stdout transport;
camera URLs travel only in the private control pipe. It is short-lived and owns
no clip callback or repository connection.

| Command | Inputs and evidence |
| --- | --- |
| `inspect_capabilities` | Camera-free linked library/build identity, compiled codecs/parsers/muxers/filters, optional backend/device availability |
| `inspect_metadata` | URL and connect/I/O/operation limits; first video/audio codecs, dimensions, optional numeric and rational FPS |
| `inspect_decode` | Selected backend/device and bounded sample; actual frame count and requested backend, with no hidden software success |
| `inspect_recording` | MP4 video copy, copy/AAC/no audio, stream/wallclock timing, private target and duration; finalized media packet/byte counts and timing signals |
| `inspect_completion` | Local root, MP4 basename and deadline. Returns the frozen native completion or an unmarked result without opening a camera |
| `inspect_overlap` | At most three independent roles, including equal URLs; per-role media/completion evidence and supported/session-limit/failed classification |
| `stop` | Cooperative cancellation followed by parent process-group termination/kill and reap when required |

Startup and Test Connection check capture protocol version 1 and recording completion version 1 before opening a camera, including hardware decode probes. A `capture_protocol_mismatch` means the selected `homesec-webrtc` helper needs updating. Run `make dev-setup` in the current checkout or replace the executable at the configured helper path. Update Python and the helper together. The camera-free check uses an opt-in `inspect_capabilities` request and preserves the inspection version 1 greeting.

Python validates replies
with private Pydantic models and a 128,000-byte control limit. A missing or
incompatible helper, missing linked component, malformed reply, or failed cleanup
is a local dependency failure. It cannot silently select a CLI inspector.

`InspectionGroup` owns one monotonic lifetime and its private trial directory.
Each operation receives the smaller of its cap and the remaining group budget.
Startup retains the eight-second **per-operation** cap and derives its finite
total from candidate metadata attempts, up to six profile/timestamp trials,
and role-aware overlap checks, plus startup/cleanup allowance. Setup retains
its ten-second total and eleven-second registry budget, reserving cleanup time.
Cancellation stops new operations, stops/reaps the helper, and then removes
trial output. Setup waits for its worker's cleanup instead of abandoning a
`to_thread` task. A local deadline cannot guarantee remote camera lease expiry
after a connection is lost; protocol teardown is best-effort within that bound.

Metadata is independent of shared recording eligibility and the first-IDR gate.
Python retains low/high selection, profile IDs and copy → AAC → silent ordering,
timestamp retry thresholds/weighting, startup retry/exhaustion, and recording
priority. Native packet/mux timing measurements populate non-monotonic DTS,
backward audio queue, DTS discontinuity, and truncated-SEI counters. Arbitrary
`stream.ffmpeg_flags` remain outside startup validation. Trial files never enter
production clip handoff. The shared recorder accepts a narrower set of codecs
and profiles than inspection.

Startup groups eligible motion, recording and WebRTC consumers by the shared
worker's exact input URL. It tests selected main and detection streams separately.
HLS and separate-worker configurations still require their own opens.
Successful media reads establish the number of inputs that worked.
An explicit RTSP capacity refusal bounds additional opens. Authentication,
decode and timeout failures do not establish a camera's connection limit.
The source counts a connection until its last owner detaches or the owning
process exits. If a separate motion reader would leave no verified room for the
recorder, motion waits for the shared input's first frame within the camera's
connect and I/O timeouts. When motion shares a wall-clock or G.711 recording
input, it uses the recorder's first-keyframe budget even if a spare connection
is available. That budget is the larger of ten seconds and the sum of the
connect and I/O timeouts. A stalled input still expires on its I/O deadline.

Runtime, readiness and Test Connection use the same source-owned helper selection:
the existing WebRTC helper override is honored even when preview is disabled;
HLS and defaults use `homesec-webrtc`. Setup passes existing `PreviewConfig`
through its existing probe registry, using active configuration first, then saved
configuration, then defaults. An invalid override fails rather than using another
helper. The public `ffmpeg` check key is retained. Setup and RTSP startup verify
capture and completion protocols, the linked FFmpeg version, build ID and
baseline codecs, parsers, muxers and filters before camera access. Camera and
hardware validation still require media trials.

Hardware reporting separates compiled features, usable device creation, actual
decode through the requested backend, and requested encoder availability.
Shared motion reports the decoder producing frames. If hardware fails, the
worker switches to software once and keeps compressed history and the writer
running. Motion may pause until the next keyframe. A
`motion_backend_fallback` event records the change. Standalone motion still
stops its worker before a software retry on startup failure. The source
remembers software fallback across reconnects. A process that
cannot be reaped remains owned and blocks another input; cleanup failure is
reported and a later stop can retry. Hardware readiness observes a complete-frame
event without consuming or reordering the bounded frame queue. HLS retains its native software fallback. The [deployment check](webrtc-preview.md#docker) exercises the installed media stack without system media executables.

### Inspection compatibility evidence

Evidence for this branch is deliberately separated by boundary. Protocol peers
exercise Python policy/ownership, library fixtures exercise linked codecs, fake
RTSP cameras exercise protocol/helper behavior, and IPyCam supplies synthetic
video or webcam input as specified below. Device and production evidence must
be recorded separately.

| Combination | Required evidence / current qualification |
| --- | --- |
| H.264, HEVC, and AV1 MP4 video copy | Actual RTSP helper trials produced playable MP4s, including H.264/AAC, video-only HEVC, and AV1. Native software AV1 also passed motion, HLS, and encrypted WebRTC fixture tests. Shared recorder eligibility remains narrower |
| AAC, AC3, ALAC, EAC3, MP2, MP3 copy | All have linked-library media trials. Actual RTSP helper copy passed for AAC, RFC 4184 AC3, MPA payload-14 MP2/MP3, MP2T payload-33 EAC3, and QuickTime RTP ALAC. ALAC preserved compressed packet bytes and variable frame durations. MP2 layer-II headers and packet byte identity establish copy when MP4 labels it MPEG/MP3 |
| G.711 A-law/mu-law and Opus to AAC | Linked-library fixtures and actual RTSP helper AAC conversion passed for static payloads 8/0 and Opus at 48 kHz; missing components cannot select silence |
| Silent/no-audio and invalid audio | Actual broken-audio → silent helper trial, header-only refusal, active writer cancellation, real write and trailer seek failure tests plus Python ordered-fallback checks |
| Timestamp retry | Actual fake-RTSP packet-clock reset validates a successful baseline and lower-score wallclock retry; failed/no-improvement outcomes have typed-peer Python policy coverage, with real packet-fixture coverage still pending |
| Independent overlap | Actual equal-URL three-session, successful media, late failure and empty-input checks passed. Empty input reaches PLAY, returns failed with role timeout, and disconnects before cleanup completion |
| Reader-limited H.264/AAC cameras | Chromium received H.264 and Opus while motion recording continued on a one-session camera and on a two-session camera with a distinct detection substream. Opening and closing the viewer reused the original camera sockets in both cases. The finalized H.264/AAC clips decoded. A separate two-session HLS test started preview first, then observed its connection close before recording opened its input. These tests used synthetic media on loopback with automatic talk discovery disabled. |
| macOS ARM64 software and VideoToolbox | Native VideoToolbox motion and HLS passed with synthetic RTSP. An earlier checkpoint decoded five webcam frames |
| Linux software | 30 native tests passed on each of ARM64 and emulated x86-64 with both media executables absent. Coverage included motion, HLS, AV1 recording, separate RTSP deadlines, and video-only preview |
| Linux VAAPI, CUDA/NVENC, QSV | ARM64 and emulated x86-64 builds report three compiled adapters and their H.264 encoders. Without GPU devices they return a stable unavailable result. The shared-motion test also passed on a physical Linux VAAPI device using synthetic H.264. CUDA and QSV still need device validation |
| Live IPyCam | Earlier checkpoint: startup, single-candidate setup, motion, rotation, preview publisher coexistence, recovery/HLS and shutdown passed. Final source-freeze runs retained native recording/preview but used compatible motion after the existing three-second native first-observation deadline; seven children reaped per run and inspection launched no CLI. Eight final MP4s independently decoded and four stored copies matched. The final single-candidate setup attempt timed out in 9.283 s with cleanup, under its unchanged ten-second budget. No browser-viewer/audio/Linux-GPU parity claim |
| Other camera codecs/custom execution flags | No universal codec claim; unsupported combinations remain explicit acceptance gaps |

The ticket 191 macOS smoke test used a loopback IPyCam server with synthetic
320×240 H.264 at 15 fps and a known video-only recording profile. A closed
local Postgres port simulated an outage. Two rotations and a stop produced
three clips with no partials. The recovery worker uploaded two byte-identical
copies to temporary local storage while the third callback was withheld.
After a Python restart with the camera off and an isolated Postgres schema,
inspection recovered all three original identities and capture intervals
(1.978779, 2.013395 and 0.821025 seconds). Independent decoding produced
31, 31 and 13 frames. All three uploaded, repeating the two effects which
had no durable acknowledgement. After one repository deletion, a third
process observed two settled receipts and one deleted receipt and issued
zero uploads despite all three MP4s remaining present. The run exercised
capture, local inspection, repository claims and a local storage callback.
Analysis, notifications and production cameras were outside this smoke test.

Ticket 195 exercised a full application run on macOS with only the native
helper on the application PATH. A synthetic H.264/G.711 camera triggered motion,
produced H.264/AAC recordings during rotation and shutdown, and served rolling
HLS concurrently. All three recordings decoded and matched their local-storage
copies byte for byte. HLS output and camera sockets were cleaned up on shutdown.
Chromium also decoded H.264 and received Opus over WebRTC while motion recording
continued. Repeating the WebRTC run with a nonempty deprecated flag verified
three separate RTSP connections for motion, recording, and preview. These runs
completed with Postgres unavailable.

## Implementation Log
- 2026-10-03: Leonidas authorized this architecture and staged implementation in a new PR. Inspected existing source, motion, recording, WebRTC, build, tests, and prior Notion tickets. Created branch codex/shared-rust-media from current main after verifying the WebRTC PR is merged. First milestone is native H.264 video-only preview ingestion; later milestones remain planned.
- 2026-10-03: Implemented native RTSP/TCP ingest behind the existing copy/video-only selector, shared with WebRTC viewers through bounded media assembly and queues. Reviewed startup/cancellation and source-profile negotiation; a mixed receiver-level regression now verifies selection of the compatible offered codec. Added real fake-camera delivery, stall, cleanup, and media-loss coverage.
- 2026-10-04: Native preview ingest and motion characterization merged into main in https://github.com/lan17/homesec/pull/110 and https://github.com/lan17/homesec/pull/111. Leonidas confirmed that Rust motion must preserve the existing algorithm and configuration. Implemented the private grayscale port and frozen-corpus replay on `codex/rust-motion-parity`; decoder/runtime integration and shared recording remain subsequent deliveries.
- 2026-10-05: Following the motion parity merge, Leonidas approved FFmpeg native libraries from Rust and native motion by default with compatibility fallback. The runtime stage on `codex/rust-motion-runtime` adds a source-owned motion helper and bundled FFmpeg decoding/filtering; Python recording policy and FFmpeg recording remain in place. Local development, CI, and Docker use one private static FFmpeg 8.1.3 build recipe; developer setup checks the compiler tools and libclang prerequisites before preparing the project.
- 2026-10-05: Leonidas selected the tested OpenCV candidate with reusable Rust buffers and required an exact native pin and static linking. The motion worker now calls OpenCV 4.12.0 through pinned 0.101.0 Rust bindings; one shared native build wrapper compiles both verified dependencies in temporary storage. Existing motion configuration, source/runtime boundaries, recording policy, and compatibility fallback are preserved.
- 2026-10-06: After merging https://github.com/lan17/homesec/pull/113, Leonidas approved pinned FFmpeg library demuxing for shared recording. The shared helper now fans compressed packets out to native motion, copied MP4 recording with AAC-LC support, and compatible video-only copy preview. Python retains policy, profile fallback, and finalized clip handoff. Local IPyCam validation exercised motion, two encrypted viewers, overlapping rotation, and independent consumer stops; production Lenovo was not accessed for this stage.
- 2026-10-09: Leonidas selected H.264 with replaceable private encoder adapters. CPU preview transcoding and camera audio conversion now use pinned static x264/libopus in the source-owned shared helper. Codec tests cover reordered video, AAC, G.711, and Opus; encrypted-media tests verify audio/video clocks, two viewers, overlapping recordings, and independent preview restart.

## Validation
`make check` covers Python tests, UI tests, Rust unit and encrypted-media integration tests, strict typing, formatting, lint, lockfile validation, and the UI build. Tests use synthetic camera media and an isolated disposable local Postgres instance. Real-camera rollout remains a separate milestone; production Lenovo and its database were not changed for shared recording validation.

The motion-runtime checkpoint merged in https://github.com/lan17/homesec/pull/113 passed all 62 native tests on macOS ARM64 and Debian Bookworm ARM64, including same-build CLI preparation parity, the 24-case frozen motion corpus, reusable-input ownership, native size limits, and camera/process lifecycle checks. Its full `make check` also passed 1,550 Python and 325 UI tests, application/bootstrap strict typing, lint/formatting, lockfile validation, generated API checks, and the UI build. Seventeen bootstrap tests covered both archive pins, Cargo metadata validation, safe extraction, private discovery, parallelism, concurrent cache publication, incomplete/shared-library cache repair, failure cleanup, and license copying.

The same motion-runtime checkpoint validated the exact Docker helper-builder downloading and verifying both pinned sources without system OpenCV or FFmpeg development packages. macOS/Linux loader inspection confirmed there were no dynamic OpenCV, libav, or zlib dependencies; standard platform runtime libraries remained dynamic. The macOS helper and frozen detector suite executed with all `DYLD_*` overrides removed. Both executables also ran in the pristine Python 3.14 Bookworm runtime base with only the standard C++ runtime added: all 11 detector tests passed without OpenCV, FFmpeg, libav, libclang, or private native build libraries installed. The full application image and production camera trial remain separate validation steps.

The shared runtime tests exercise one RTSP PLAY with motion, overlapping recordings, and two encrypted receivers. They also cover decoding completed clips, input lifetime after consumer stops, configured preview timeouts, publication collisions, partial files after forced termination, and orderly EOF cleanup. The recording oracle checks copied H.264/AAC payloads, distinct B-frame timestamps, packet durations, deliberate audio/video offsets, and independently decoded video/audio. The AC-3 rotation test runs the helper without media tools on its `PATH` and verifies two playable MP4s, byte-identical compressed audio, and the original audio frame duration. Source tests cover stale SDP parameter sets and bounded RTSP response reads. Python boundary tests verify fallback profiles and clip handoff only after successful finalization.

The owned local IPyCam trial used 1280x720 CPU H.264 at 15 fps. Two overlapping MP4 clips and samples from both encrypted preview viewers decoded successfully. Motion and preview could be stopped independently while the remaining recording stayed active, and successful rotation left no `.partial` files. A subsequent real source-factory trial delivered three rotated clips of 121 frames each plus a short shutdown clip to temporary storage. Adjacent clips shared their boundary IDR, proving continuous recording; every stored copy matched and decoded. These local results do not establish production camera behavior, physical iOS playback, or a universal latency/CPU improvement.

The native preview conversion trial repeated the live webcam test at 1280x720/15 fps with `video_codec: h264` and audio enabled on a video-only IPyCam. Each encrypted receiver delivered 180 frames and 12 keyframes; both received streams decoded strictly. Overlapping 225-frame and 76-frame MP4 clips decoded, and stopping preview and motion left the second recording healthy. Synthetic AAC-camera tests separately decode received Opus, check sender-report audio/video clock offsets within 10 ms in both copy and transcode modes, and verify copied AAC recordings and preview restart on the same RTSP PLAY.

## Library and resource limits

The earlier Retina adapter limitation is now hardened in the pinned builds. The private Retina 0.4.20 patch caps aggregate RTSP headers/body at 256 KiB during incremental reads. The verified FFmpeg source recipe applies the same 256 KiB RTSP response limit before body allocation, and caps accumulated H.264 parser access units at 2 MiB before combining fragments. Consumer packets are capped at 2 MiB, codec extradata at 64 KiB, and each native clip is capped below one million accepted packets to limit MP4 sample-table growth. A recording with unsupported packets or exceeded recording limits fails explicitly and does not publish a clip.

These limits bound specific buffers and queues; they do not provide a hard bound on the entire process, codec allocations, or total recording size. Cameras remain operator-configured LAN/VPN sources. Native library patches, verified source pins, and static linkage are part of the shared build recipe; using an arbitrary system FFmpeg library would bypass those guarantees.

## Links
- WebRTC foundation: https://github.com/lan17/homesec/pull/109
- Related completed RTSP ownership work: https://app.notion.com/p/340d8336c59f8166ad71ff93ce78517d
- Related completed RTSP fanout epic: https://app.notion.com/p/341d8336c59f812595cbdc184c4092ac
- RTSP library: https://github.com/scottlamb/retina
