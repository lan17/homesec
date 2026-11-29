## ADDED Requirements

### Requirement: WebRTC and HLS preview use pinned media libraries

Supported WebRTC and HLS preview profiles SHALL ingest and prepare media with the pinned native libraries without launching a media executable. A preview recovery attempt SHALL confirm teardown before opening a successor input and preserve the active recorder according to the recording priority and session policy.

#### Scenario: WebRTC needs video or audio conversion

- **GIVEN** a camera whose supported preview profile requires conversion
- **WHEN** a viewer starts WebRTC preview with media executables unavailable
- **THEN** the viewer receives browser-compatible media through the existing WebRTC transport

#### Scenario: HLS advances its live window

- **GIVEN** an active HLS camera with a configured segment duration and window length
- **WHEN** the native publisher finishes enough segments to advance the live window
- **THEN** its playlist references present, playable segments and expired segments are cleaned up
- **AND** recording priority, preview authorization, and stop behavior continue to apply
