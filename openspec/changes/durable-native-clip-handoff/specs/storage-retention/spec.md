## MODIFIED Requirements

### Requirement: Local retention deletion eligibility

Local retention SHALL select only discovered files whose selection-time snapshot has a matching recorded local path, storage URI, status `DONE`, and readable scanned size. It SHALL NOT delete through storage backends or mutate state/events. Managed native files SHALL additionally satisfy native handoff protection and stored-copy checks at deletion. Other files retain pathname/captured-size unlink without revalidation; see the [selection limits](../../../../../docs/reference.md#storage-retention).

#### Scenario: Uploaded completed clip is eligible

- **GIVEN** a discovered local clip has matching recorded path, storage URI, status `DONE`, a readable size, and a physically separate stored copy, with no replacement or competing mutation
- **WHEN** retention selects it for deletion and unlink succeeds
- **THEN** its local file is removed
- **AND** its storage copy and clip state remain available

#### Scenario: Unconfirmed local files are preserved

- **GIVEN** discovered clips include a local-only clip, an unfinished clip, a clip without state, and a clip whose recorded local path differs
- **WHEN** retention evaluates deletion candidates
- **THEN** those files are excluded from deletion even if local storage is over its configured limit

#### Scenario: Selected pathname is replaced before unlink

- **GIVEN** retention selected a three-byte uploaded completed file outside native handoff management and a different file then replaces it at the same pathname
- **WHEN** the deletion worker unlinks that selected pathname successfully
- **THEN** the replacement is removed without rechecking its identity or current workflow status
- **AND** the pass uses the captured three-byte size for its accounting

### Requirement: API clip deletion reports partial failures

The API SHALL mark a known clip deleted before deleting its available storage object and return the clip response on success. Readable lookups establishing absence SHALL return 404; unexpected marking or storage-deletion failures SHALL return distinct 500 errors, without rolling back an earlier mark. Native deletion SHALL also suppress future replay. Other clips retain competing-write/ID-reuse limitations; see the [deletion limits](../../../../../docs/reference.md#storage-retention).

#### Scenario: Delete a known uploaded clip

- **GIVEN** a known clip with a stored object, successful persistence and storage operations, and no concurrent state mutation or re-ingestion of its ID
- **WHEN** a client deletes that clip through the API
- **THEN** the clip is marked deleted and the stored object is deleted
- **AND** the response returns the clip data with HTTP 200

#### Scenario: Delete a clip without a stored object

- **GIVEN** a known clip has no storage URI and its deletion mark succeeds
- **WHEN** a client deletes it through the API
- **THEN** the API returns the deleted clip response without requesting storage deletion

#### Scenario: Delete a missing clip

- **GIVEN** a readable state lookup establishes that the requested clip does not exist
- **WHEN** a client deletes it through the API
- **THEN** the response is HTTP 404 with `CLIP_NOT_FOUND`

#### Scenario: Marking deletion fails

- **GIVEN** a known clip whose deletion mark raises an unexpected failure
- **WHEN** a client deletes it through the API
- **THEN** the response is HTTP 500 with `CLIP_DELETE_MARK_FAILED`
- **AND** storage deletion is not attempted

#### Scenario: Storage deletion fails after marking

- **GIVEN** a known uploaded clip is marked deleted but storage deletion fails
- **WHEN** the API returns the operation result
- **THEN** the response is HTTP 500 with `CLIP_STORAGE_DELETE_FAILED`
- **AND** the API does not roll back the earlier deletion mark
- **AND** native replay remains suppressed; other clips retain their documented competing-write and ID-reuse limitations

## ADDED Requirements

### Requirement: Native handoff retention protection

Ordinary retention SHALL preserve native media without confirmed terminal handoff acknowledgement, with an active attempt, or with unavailable/uncertain protection state. A native candidate SHALL be revalidated against current handoff ownership before unlink, and SHALL NOT be removed when it is the sole local stored object. Protection SHALL take priority over the soft disk cap; inability to reclaim space SHALL be reported rather than silently discarding pending footage.

#### Scenario: Stale product state says a pending clip is done

- **GIVEN** a managed native clip's product snapshot says `DONE` with a storage URI but its handoff is pending or actively owned
- **WHEN** retention evaluates or revalidates that clip
- **THEN** it preserves the file despite the stale snapshot

#### Scenario: The ledger cannot confirm protection state

- **GIVEN** a valid native completion has not been reconciled or Postgres cannot confirm its handoff protection state
- **WHEN** local retention runs above the configured size cap
- **THEN** retention preserves that file and reports any remaining over-limit usage

#### Scenario: The local storage object aliases capture media

- **GIVEN** a managed native clip's storage pointer resolves to its capture file or the same underlying local object
- **WHEN** retention considers deleting the capture copy
- **THEN** it refuses to remove the sole stored object or report it as safely reclaimed footage

### Requirement: Native replay deletion suppression

A successful native deletion mark SHALL durably suppress future replay of that completion and fence stale attempt mutations. Reconciliation SHALL preserve terminal and deletion receipts while the clip identity is retained, including after storage deletion fails. Deletion SHALL NOT imply cancellation, rollback, or exactly-once behavior of already submitted external operations. Receipt removal or restoration of an older database SHALL be outside that suppression guarantee.

#### Scenario: A deleted file remains discoverable

- **GIVEN** a native deletion mark committed but its capture file or another matching copy remains in a configured recording root
- **WHEN** reconciliation runs after restart
- **THEN** it does not admit that completion again or reset its deletion state

#### Scenario: A delayed attempt writes after deletion

- **GIVEN** native deletion committed while an upload or analysis operation was already submitted
- **WHEN** that operation finishes and its stale attempt tries to update workflow or handoff state
- **THEN** the authoritative deletion suppression is preserved
- **AND** the external operation may still have completed; deletion is not represented as cancellation of that effect

#### Scenario: Deletion suppression cannot commit

- **GIVEN** a known managed native clip and an unavailable or failed database deletion transaction
- **WHEN** the API attempts to mark the clip deleted
- **THEN** it reports `CLIP_DELETE_MARK_FAILED` rather than successful deletion
- **AND** it does not proceed to storage deletion through that failed-mark path
