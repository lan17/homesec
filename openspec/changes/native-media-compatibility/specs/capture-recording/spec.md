## ADDED Requirements

### Requirement: RTSP motion and recording use pinned media libraries

Supported RTSP motion and recording profiles SHALL use the native helper and its pinned libraries without launching a media executable. Selected hardware motion SHALL use the requested device and SHALL retain the existing one-time software recovery after an early hardware failure.

#### Scenario: Media executables are unavailable

- **GIVEN** a supported camera and profile and no media executable on `PATH`
- **WHEN** the source detects motion and records a clip
- **THEN** the detector evaluates the configured frames and the recorder publishes a playable clip

#### Scenario: Recording selects wall-clock timing

- **GIVEN** the negotiated profile uses wall-clock timestamps while motion or preview already owns the camera input
- **WHEN** recording starts
- **THEN** the recorder uses a separate RTSP connection and the other consumers retain their input clock

#### Scenario: Deprecated flags select separate inputs

- **GIVEN** a camera configuration sets nonempty deprecated stream flags
- **WHEN** it starts motion and recording
- **THEN** the media workers use separate native inputs and the flags have no effect on their media arguments

## MODIFIED Requirements

### Requirement: Native recording publication and compatibility

Recordings SHALL remain outside completed `.mp4` paths until successful finalization publishes them. An unfinished recording SHALL NOT be handed off as complete. The recorder SHALL preserve the negotiated copy or AAC conversion profile and SHALL use an independent native writer when the profile cannot run on the shared input. If a valid writer cannot start, the source SHALL report failure under its existing retry policy.

#### Scenario: Native writer dies before publication

- **GIVEN** a native recording has only an unfinished `.partial` output
- **WHEN** its owning media process dies before finalization
- **THEN** no completed `.mp4` is published for that recording
- **AND** the unfinished output is not handed off as a clip

#### Scenario: Unsupported profile uses compatible recording

- **GIVEN** preflight selects a supported profile outside shared recording eligibility
- **WHEN** recording starts
- **THEN** a separate native writer records the video and selected audio without launching a media executable
