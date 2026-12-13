## MODIFIED Requirements

### Requirement: Best-effort workflow persistence during processing

Workflow-state and lifecycle-history write failures SHALL be reported and contained so in-process upload, filtering, analysis, and permitted notification can proceed. Those writes alone SHALL NOT imply complete state/history, concurrency-safe snapshots, terminal deletion, or restart replay; see the [concurrent-write limitations](../../../../../docs/reference.md#analysis-alerts). Native completion replay SHALL use its separate admission and acknowledgement rules.

#### Scenario: Workflow-state write failure does not stop delivery

- **GIVEN** a clip is accepted, its dependencies can process it, and workflow-state writes fail
- **WHEN** filtering and alert policy permit notification
- **THEN** in-process work and notification can proceed despite those state-write failures
- **AND** durable clip state is not guaranteed to contain those outcomes

## ADDED Requirements

### Requirement: Native completion admission identity

With authoritative database access, repeated observations of a native completion SHALL resolve to one logical admission. Admission SHALL preserve immutable capture metadata, existing results, and the canonical path. Identity conflicts SHALL be refused without overwriting another clip. Missing state SHALL be distinguished from an unavailable or uncertain database operation; callback delivery or task creation SHALL NOT acknowledge durable processing.

#### Scenario: Callback and scan discover one completion

- **GIVEN** Postgres is available and a completion callback, repeated filesystem observations, and concurrent database-backed admissions refer to the same valid completion
- **WHEN** they race to admit it
- **THEN** they resolve to one logical admission with its original capture metadata
- **AND** repeated delivery does not reset existing processing results or create another logical job

#### Scenario: A copied file has the same identity

- **GIVEN** an already admitted native completion is observed at another path with matching immutable metadata
- **WHEN** reconciliation considers the copy
- **THEN** it remains the same logical completion
- **AND** reconciliation does not replace the canonical path or recorded provider outcomes merely because it found the copy

#### Scenario: Completion identity conflicts

- **GIVEN** an observation reuses a completion identity with conflicting immutable metadata or a clip identity owned by another completion
- **WHEN** admission validates the observation
- **THEN** it refuses the conflict and reports it
- **AND** it does not overwrite the established clip or claim the conflicting file was processed

#### Scenario: A database reply has an unknown outcome

- **GIVEN** an admission write may have committed but its reply is lost
- **WHEN** reconciliation retries after database access returns
- **THEN** it retries using the same completion identity and validates the existing record
- **AND** it does not treat the lost reply as proof of absence or allocate another identity
- **AND** it does not bypass an uncertain ownership result by starting an unclaimed outage attempt

### Requirement: Native processing ownership and interruption

Database-backed native processing SHALL have one current logical attempt owner. Reassignment or deletion SHALL fence stale attempts from changing authoritative handoff or native workflow state. Interruption or an unknown terminal outcome SHALL remain replayable. Ownership loss SHALL stop initiation of further stages, but SHALL NOT imply cancellation or exactly-once execution of already submitted external operations.

#### Scenario: Interrupted processing is recovered

- **GIVEN** a native completion has no durable terminal receipt and its processing owner dies
- **WHEN** ownership can be reclaimed and the original local media remains available
- **THEN** processing can run again under the same completion and clip identities
- **AND** a previously completed upload or notification whose outcome was lost can repeat

#### Scenario: An old attempt finishes after reassignment

- **GIVEN** an old attempt's ownership was replaced and one of its previously submitted operations later finishes
- **WHEN** the old attempt tries to record workflow state or terminal acknowledgement
- **THEN** the stale mutation is rejected
- **AND** the current owner's state and any deletion suppression remain authoritative

#### Scenario: Cancellation leaves child work unsettled

- **GIVEN** a native processing attempt is cancelled while an upload thread or other invoked stage is still running
- **WHEN** cancellation cleanup proceeds
- **THEN** cancellation of its parent future is not recorded as normal terminal completion
- **AND** local ownership tracks surviving work until it settles or the owning process exits
- **AND** uncertain external outcomes remain eligible for replay rather than being certified absent

### Requirement: Native terminal acknowledgement preserves retry policy

A native processing run that settles all invoked operations through existing handled outcomes SHALL receive a durable terminal receipt, including handled retry exhaustion. It SHALL NOT automatically retry until upload succeeds. A crash, unexpected exception, cancellation, or unknown acknowledgement outcome SHALL leave replay possible. A terminal handoff receipt SHALL NOT certify upload success, analysis success, notification delivery, or product status `DONE`.

#### Scenario: Upload exhaustion is terminal for automatic replay

- **GIVEN** upload exhausts its existing permitted attempts and the processing run otherwise settles through handled outcomes
- **WHEN** its terminal receipt commits
- **THEN** later scans do not run the clip again solely to retry that upload
- **AND** existing retention rules still protect media without confirmed upload

#### Scenario: Filter exhaustion is a handled terminal run

- **GIVEN** filtering exhausts its permitted attempts and its outstanding upload settles
- **WHEN** the native run's terminal receipt commits
- **THEN** subsequent reconciliation does not rerun that handled failed run
- **AND** the receipt does not change the filter failure into a successful processing result

#### Scenario: A settled run loses its receipt

- **GIVEN** stage operations finish but the terminal receipt cannot be confirmed durably
- **WHEN** the process dies before acknowledgement is reconciled
- **THEN** the same native completion can replay after recovery
- **AND** external effects from the earlier run may repeat

### Requirement: Bounded native recovery and database degradation

Native reconciliation SHALL bound inspection, database batches, and admitted processing work, leaving excess pending media on disk. It SHALL preserve existing processing concurrency and stage retries. New live completions SHALL retain best-effort processing during database outages; historical replay SHALL wait for authoritative database access. Database failure or slow downstream work SHALL NOT block native recording.

#### Scenario: Processing capacity is full

- **GIVEN** active native attempts use the available processing capacity and more files await reconciliation
- **WHEN** additional native completions are discovered
- **THEN** they remain pending on disk without an unbounded queue of waiting processing tasks
- **AND** recording continues independently

#### Scenario: Live work continues while historical replay waits

- **GIVEN** Postgres is unavailable before any ownership mutation is submitted and this runtime's newly published native completion is eligible for live processing
- **WHEN** bounded live capacity is available
- **THEN** live upload and processing can proceed best-effort using the stable completion identity
- **AND** historical filesystem replay waits for database access rather than assuming that old files lack terminal or deletion records
- **AND** no durable acknowledgement is claimed for unavailable persistence

#### Scenario: Recovery meets a live degraded attempt

- **GIVEN** Postgres returns while the current runtime is still processing a completion admitted best-effort during the outage
- **WHEN** reconciliation observes that same completion
- **THEN** that runtime coalesces the observation with its owned attempt instead of starting a second local attempt
- **AND** an interrupted or unacknowledged attempt can still replay after ownership is reconciled
