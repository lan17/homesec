## ADDED Requirements

### Requirement: Motion pre-roll with corrected timestamps and audio conversion

When the main H.264 input can supply software motion and the helper supports the selected recording profile, HomeSec SHALL support motion pre-roll with wall-clock timestamps, G.711 to AAC conversion, or both. Consumers sharing that input SHALL use one camera connection and the selected recording clock.

#### Scenario: The camera sends backward timestamps and G.711 audio

- **GIVEN** a verified wall-clock recording profile and enough buffered H.264 and G.711 media
- **WHEN** a new motion event starts a recording
- **THEN** the first clip contains decodable pre-event video and AAC audio continuing into live capture
- **AND** rotation starts at a fresh keyframe without repeating the lead-in

#### Scenario: Preview attaches to the shared input

- **GIVEN** motion and WebRTC preview use the same main stream as wall-clock recording
- **WHEN** a viewer joins before or during motion monitoring
- **THEN** the consumers use the same clock and camera connection
- **AND** stopping preview leaves motion and recording active

#### Scenario: The helper lacks support or sharing fails

- **GIVEN** the recorder needs audio conversion or wall-clock timestamps
- **WHEN** the helper cannot share that profile, pre-roll is disabled or main-stream motion fails validation
- **THEN** the source can record live with the verified audio and clock settings
- **AND** it does not replay history from another input or a previous motion session
