## ADDED Requirements

### Requirement: Self-describing native clip completion

New native recordings SHALL publish stable completion identity, clip identity, camera, source, capture start/end times, and duration together with the finalized media. Replay SHALL preserve those values rather than reconstructing them from discovery time, filenames, or current camera settings. Publication SHALL retain no-overwrite behavior and SHALL NOT require Postgres availability.

#### Scenario: Capture completes during a database outage

- **GIVEN** a supported native recording and unavailable Postgres
- **WHEN** successful finalization publishes its MP4
- **THEN** the file contains the identity and capture metadata required for later recovery
- **AND** recording and subsequent recording rotation do not wait for a database write

#### Scenario: Completion reply is lost

- **GIVEN** native finalization publishes a self-describing MP4 but its completion reply is lost before Python accepts it
- **WHEN** recovery later inspects that file
- **THEN** it obtains the original completion identity, clip identity, camera, source, start/end times, and duration
- **AND** it does not substitute restart time for capture time

#### Scenario: A final path is already occupied

- **GIVEN** another file already occupies a native recording's intended completed path
- **WHEN** that recording attempts publication
- **THEN** the existing file is not overwritten
- **AND** the failed recording cannot assign its identity or metadata to that existing file

### Requirement: Native recovery eligibility

Automatic recovery SHALL accept only nonempty regular finalized files with supported, valid native completion metadata within configured recording roots. It SHALL exclude unfinished, failed-finalization, absent, unmarked legacy/foreign, corrupt, and unsupported-version output, refuse symlink/path escapes, and report invalid native records without stopping other recovery. Container inspection SHALL NOT imply complete media-integrity verification.

#### Scenario: An unfinished recording survives helper death

- **GIVEN** a native writer dies leaving only a `.partial` file, even one containing readable container metadata
- **WHEN** recovery scans the recording root
- **THEN** the unfinished file is not admitted as a clip

#### Scenario: An invalid file is isolated

- **GIVEN** a recording root includes empty, corrupt, oversized-metadata, unsupported-version, unmarked, and valid native final files
- **WHEN** recovery inspects the files
- **THEN** only valid supported native completions become eligible
- **AND** invalid native records are reported without preventing recovery of the valid files

#### Scenario: A path escapes the recording root

- **GIVEN** a candidate is a symlink or its inspection would follow a path outside the configured recording root
- **WHEN** recovery validates the candidate
- **THEN** it refuses that candidate rather than reading or admitting the external file

### Requirement: Recording-root reconciliation

HomeSec SHALL reconcile eligible native files at startup, periodically, and after database recovery using bounded incremental discovery. Recovery SHALL progress beyond the first batch and SHALL NOT depend on a new recording or a successful connection to the camera. Files outside currently configured recording roots SHALL NOT be promised automatic discovery. Recording SHALL continue when reconciliation is delayed or unavailable.

#### Scenario: An offline camera has pending footage

- **GIVEN** the processing runtime is available, an enabled camera's configured recording root contains pending native completions, and that camera cannot connect
- **WHEN** reconciliation runs
- **THEN** eligible existing completions can reach processing without waiting for a new camera recording or successful camera connection

#### Scenario: The database returns after recordings accumulated

- **GIVEN** multiple valid native clips finalized while Postgres was unavailable
- **WHEN** Postgres becomes readable and reconciliation progresses
- **THEN** the files can be registered and considered for processing under their original identities
- **AND** recording does not pause to drain that backlog

#### Scenario: A backlog exceeds one discovery batch

- **GIVEN** a configured recording root has more files than one reconciliation batch
- **WHEN** successive bounded batches run without continual directory replacement
- **THEN** later candidates are eventually considered rather than repeatedly scanning only the first batch
- **AND** discovery does not create one waiting processing task per file

#### Scenario: A recording root is no longer configured

- **GIVEN** old native files remain outside all currently configured recording roots
- **WHEN** the deployment restarts
- **THEN** it does not claim those files were automatically discovered or recovered
- **AND** restoring the appropriate root configuration is required for automatic reconciliation
