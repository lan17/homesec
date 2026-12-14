## ADDED Requirements

### Requirement: Shared hardware motion decoding

For eligible RTSP capture, selecting hardware motion decoding SHALL preserve shared input selection and compressed pre-roll. A decoder failure SHALL allow software motion on that input without interrupting the writer.

#### Scenario: Hardware motion shares the main input

- **GIVEN** a camera with a shareable H.264 recording profile, a working hardware decoder and enough buffered media
- **WHEN** a motion event starts a recording
- **THEN** motion and recording use one camera connection and the configured lead-in
- **AND** the motion worker reports the decoder that produced frames

#### Scenario: The hardware decoder fails

- **GIVEN** the selected hardware decoder cannot open or decode on the shared input
- **WHEN** the software decoder can process that input
- **THEN** motion falls back to software while retaining packet history and any active recording
- **AND** stopping motion releases its subscription independently of the writer

#### Scenario: Hardware decoding is disabled or unsupported by the helper

- **GIVEN** a compatible shared helper without hardware motion support or a camera configured with hardware acceleration disabled
- **WHEN** monitoring starts
- **THEN** the source can share using software motion without sending hardware options
