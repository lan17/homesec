# Spec Delta

## ADDED Requirements

### Requirement: Native media prerequisites for RTSP setup and startup

HomeSec SHALL check the selected helper’s control protocols, pinned FFmpeg version, build identity and baseline media capabilities before opening an RTSP camera. The production image SHALL exclude `ffmpeg` and `ffprobe`. Supported media workflows SHALL operate without launching either executable.

#### Scenario: A matching helper is installed

- **GIVEN** the packaged helper and clip reader with no host media tools
- **WHEN** setup checks media readiness
- **THEN** the existing `ffmpeg` check reports the native version and build identity without connecting to a camera

#### Scenario: The configured helper is stale or incomplete

- **GIVEN** an incompatible protocol, a mismatched build or a missing baseline component
- **WHEN** RTSP startup or Test Connection checks that helper
- **THEN** the attempt reports a local dependency failure before camera access, even with preview disabled

#### Scenario: A detection stream drops and returns

- **GIVEN** a supported RTSP camera with separate recording and detection streams in the production image
- **WHEN** the detection stream fails and later recovers
- **THEN** motion can fall back to the main stream and return to the restored detection stream without host executables
