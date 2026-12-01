## ADDED Requirements

### Requirement: Admit preview according to its upstream RTSP demand

HomeSec SHALL allow an eligible WebRTC publisher to reuse a selected native input under the allow-during-recording policy. It SHALL account for extra camera capacity required by an independent publisher, optional probe, or fallback and preserve recording priority and explicit operator policy.

#### Scenario: Open and close preview while recording

- **GIVEN** a camera allows one session, recording and WebRTC can share it, and concurrent preview is enabled
- **WHEN** a viewer opens and closes preview during recording
- **THEN** the viewer receives media through the shared camera input
- **AND** recording continues on the same camera connection

#### Scenario: Preview consumes another connection

- **GIVEN** the selected capture inputs use the camera's available capacity
- **WHEN** an independent preview or replacement would exceed that capacity
- **THEN** HomeSec refuses or sheds preview using its existing refusal reasons
- **AND** the capture inputs continue operating

#### Scenario: Operator selects stop-on-recording

- **GIVEN** the operator selected stop-on-recording and preview could use a shared input
- **WHEN** recording starts
- **THEN** HomeSec still applies stop-on-recording
