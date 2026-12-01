## ADDED Requirements

### Requirement: Validate physical RTSP inputs for the selected capture profile

HomeSec SHALL validate camera session demand for the selected motion and recording inputs with native inspection. Compatible consumers of the same native input SHALL count as one upstream session. Consumers with independent input ownership SHALL count separately even when their URLs match.

#### Scenario: One-session camera supports shared recording

- **GIVEN** motion and the negotiated recording profile can use one input and the camera permits one session
- **WHEN** HomeSec validates and starts capture
- **THEN** the source retains the negotiated recording profile and its discovered codecs
- **AND** motion and recording can operate together within one camera session

#### Scenario: Selected media requires distinct inputs

- **GIVEN** the selected motion stream is distinct from the recording stream, or recording needs an independent input
- **WHEN** HomeSec validates the selected configuration
- **THEN** it accounts for each independently opened input
- **AND** it retains the existing option to retry motion on the recording stream when that configuration is eligible

#### Scenario: Input teardown is incomplete

- **GIVEN** a consumer is the final owner of an input and its teardown is still pending
- **WHEN** HomeSec considers a replacement that needs that session capacity
- **THEN** the old input remains accounted for until detach or helper exit confirms release
