## ADDED Requirements

### Requirement: Shared main stream motion pre-roll

Eligible RTSP cameras SHALL use the recording stream for motion and retain a bounded in-memory history without opening another camera connection. The per-camera `recording.pre_roll_s` setting SHALL default to five seconds and accept values from zero through five. Only the first recording attempt for a new event SHALL request history. The rotation interval SHALL count live time from recorder readiness.

#### Scenario: Motion and recording can share the main stream

- **GIVEN** a validated shared recording input and a lower-resolution substream
- **WHEN** monitoring starts with the default recording settings
- **THEN** motion uses the main stream and a recording can join that same connection

#### Scenario: A new event has enough history

- **GIVEN** a decodable keyframe at or before the requested start and continuous media since then
- **WHEN** a new motion event starts a clip
- **THEN** the clip and its capture metadata start at the closest such keyframe
- **AND** video and any selected audio continue into live recording without replaying or skipping packets at the join
- **AND** retries and rotations do not repeat the buffered lead-in

#### Scenario: A new event begins during a previous retry delay

- **GIVEN** a failed recording attempt followed by a quiet interval longer than the stop delay
- **WHEN** a new event begins before recording can start again
- **THEN** the first actual attempt for the new event can still use the available history

#### Scenario: The camera clock resets at a keyframe

- **GIVEN** buffered media before a backwards timestamp jump
- **WHEN** the camera supplies a decodable keyframe on the new timeline
- **THEN** the recorder can start at that keyframe without replaying the incompatible earlier media

#### Scenario: Usable history is short or unavailable

- **GIVEN** the camera recently connected, lost its input, or exceeded its history limit
- **WHEN** motion triggers recording
- **THEN** the recorder uses the available decodable history from the current input or starts at a live keyframe
- **AND** an input that delivers no live video cannot publish a recording from history alone

#### Scenario: Motion uses a separate input

- **GIVEN** a usable motion substream and a working recording profile
- **WHEN** pre-roll is disabled, sharing is unavailable, or main-stream motion decoding fails
- **THEN** preflight can select the substream for motion and preserve live recording on the recording stream

#### Scenario: Motion stops or changes inputs

- **GIVEN** an input with buffered media
- **WHEN** motion detaches or the input ends
- **THEN** a subsequent motion session cannot include the previous session's history
