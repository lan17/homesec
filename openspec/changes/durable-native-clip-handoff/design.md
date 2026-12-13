# Design

## Context

See [proposal.md](proposal.md) for motivation and the three [spec deltas](specs/).
The helper retains 32 recent recording replies. A callback can disappear
after the file becomes visible, and a scheduled task can die before any
stage completes. The finalized MP4 and a Postgres receipt cover those
separate failure windows. Capture has no dependency on the database.
The [operator guide](../../../docs/reference.md#capture-recording) describes
the recovery boundary and the [test register](../../../docs/behavior-evidence.md)
records the exercised fault cases.

## Goals / Non-Goals

**Goals:** bind completion metadata to the same publication point as the video; keep capture independent of database health; provide one logical database admission per native completion; recover unacknowledged work; bound work and protect pending footage.

**Non-Goals:** unfinished-MP4 salvage, legacy/foreign MP4 backfill, durable retry-until-upload-success, stage-level resume, exactly-once provider effects, universal snapshot-concurrency repair, independent P0/P1 scheduling, new media codecs, camera-session admission, camera lifecycle takeover, new UI/API endpoints, or a generalized queue service.

## Decisions

### 1. The finalized MP4 is the durable completion envelope

Use one bounded namespaced MP4 metadata document, initially version 1, containing:

| Field | Meaning |
| --- | --- |
| Type/version | Recognizable HomeSec native completion schema; unknown versions are not auto-adopted. |
| Completion UUID | Allocated once before requesting the writer; independent of the helper's RAM history. |
| Clip ID | Existing public filename-stem identity, frozen at allocation. Keep filenames/storage destinations compatible; reject collisions rather than overwrite existing identities. |
| Camera/source | The existing RTSP source's public camera identity (currently sanitized) and `rtsp`; no camera URL, credentials, provider settings, or tokens. |
| Start/end/duration | UTC capture wall times and finite nonnegative monotonic elapsed duration, frozen once by the native writer. |

For new native recordings, start is UTC wall time at the first accepted video keyframe. Duration measures the monotonic interval until finalization begins after accepted packets stop; end is start plus that elapsed interval, so a wall-clock adjustment cannot create a negative capture interval. These values are not reconstructed from MP4 media duration, discovery time, or Python restart time. Legacy compatible recordings retain their present timing behavior. The normal completion reply and later inspection return the same frozen metadata.

The typed recording request carries the writer and camera identities. The
pinned MP4 muxer writes the namespaced document with `use_metadata_tags` at
trailer time. The live reply and the local MOV demuxer return the same fields.

Use a 4 KiB metadata budget, strict typed string/time/UUID validation, and stable refusal reasons. Bound the native read operation as well as JSON decoding; a small returned document does not bound malicious container parsing. These are private protocol limits, not new user configuration.

Publication remains: write `.partial` → freeze metadata → successful trailer/flush/file sync and existing failure/keyframe checks → atomic no-replace publication → sync final directory → completion hint. On directory-sync failure, report an uncertain publication; never remove a possibly published final file to simulate rollback. Process-restart recovery can inspect a surviving valid final; a power-loss durability acknowledgement requires the directory sync too. Unpublished `.partial` remains excluded even if parseable. A failed collision cannot attach a different writer's metadata to an existing file because metadata and media are one object.

**Alternatives:** a database intent before capture would block or weaken outage capture; a separate descriptor/receipt journal adds two-object publication and cleanup rules; filename inference loses identity/timing; hashing every video adds work without solving admission. Embedding the small envelope in the already finalized MP4 is simpler for this scope.

### 2. Discover files through the source boundary, independently of new capture

The RTSP source exposes its configured recording roots through a narrow optional typed source capability wired by `RuntimeAssembler`; pipeline/core does not parse RTSP configuration or import protocol modules. The pipeline accepts live hints as sources start. It begins historical discovery only after source startup checks pass, without waiting for camera connections. Live hints wake the same bounded path and carry no durable acknowledgement.

Deduplicate configured roots and enumerate top-level completed MP4s, matching the current flat native layout. Keep an incremental directory iterator/cursor between batches and eventually restart the pass to see new files; do not repeatedly take the first N entries or build a list of all paths. Yield between bounded inspection/database batches. A single root's error must not abort others. Use an off-loop, short-lived mode of the existing helper for local MP4 metadata inspection with fixed concurrency, deadline, cancellation/kill cleanup, no network opening, and no external media CLI. Current bundled FFmpeg already enables the `mov` demuxer and `file` protocol.

Inspect regular files without following symlinks, use directory-relative safe opening and bounded reads, and revalidate file identity before admission/processing. Embedded metadata supplies identity, never an arbitrary path to open. Validate the expected clip filename and frozen public camera identity against the enabled source owning the root; preserve existing sanitization and do not relabel footage using current camera settings. Duplicate roots/copies remain one completion; conflicting metadata, clip IDs, or ambiguous camera ownership are reported and preserved for operator action. Ignore unmarked legacy/foreign files. Do not recursively ingest storage copies.

Recovery requires a running processing runtime and retained, configured roots. Existing global startup rejection, missing plugin credentials, disabled/removed cameras, or roots removed from configuration remain availability limits. Startup preflight still applies. Once the runtime is available, a disconnected camera or stopped ingest thread must not own or gate the recovery pump.

### 3. Postgres owns admission and terminal receipts

Add a narrow `clip_handoffs` companion table in the existing database, accessed only through `ClipRepository` and its persistence interfaces. Keep product snapshots in `clip_states`; storing claims inside its overwrite-prone JSON or exposing unfinished intents as public queued clips would require a broader rewrite.

The operational row contains completion UUID (primary key), unique public clip ID, immutable validated envelope, canonical local path, phase (`pending`, `running`, `settled`, `deleted`), current attempt UUID/lease deadline, next eligible retry time, and timestamps. No separate pre-capture row is required. Register a finalized observation idempotently, compare immutable fields on conflict, and never replace a canonical path because a copy was discovered.

Add an optional source-neutral completion UUID to the existing internal clip/state models so native-owned snapshots can be distinguished from unrelated legacy clips. Omitted values preserve old payload compatibility; no response field or API shape change is required. A preexisting product row can be associated only when its completion UUID matches; otherwise refuse the conflict. Registration/initialization must preserve existing results and deletion, replacing the current unconditional initialization for managed completions.

New repository operations have strict typed outcomes: success, already known/terminal/deleted, identity conflict, unavailable, or uncertain commit. Do not reuse a swallowed `_safe_upsert` result or a `None` read as proof of durability/absence. Admission and matching product initialization occur in a short transaction; event history stays best-effort and does not acknowledge a job.

Keep terminal/deletion identities as long as existing clip identities are retained. No automatic receipt TTL or generic garbage collector is added. Removing ledger history or restoring an older database can permit old files to replay; document that operational boundary.

### 4. One current logical attempt, with honest unknown-outcome semantics

Claim bounded ready work using short conditional transactions (`FOR UPDATE NOWAIT` on admission). A running attempt has an unpredictable ownership token and renewable lease; no database transaction or pooled connection is held throughout an upload or analysis. Use private lease/poll intervals with bounded backoff; they do not add a universal provider-operation timeout.

All native attempt state/event mutations and terminal acknowledgements carry typed ownership context through the existing pipeline/repository boundary. Persistence checks the current token in the same transaction as the mutation. Deletion and reassignment invalidate old tokens. Best-effort public snapshot writes cannot bypass this guard for an owned native attempt. This scoped guard is necessary for stale-attempt safety; it does not fix every unrelated concurrent JSON update.

On renewal/ownership failure, stop starting further stages and do not acknowledge an unknown run. Already submitted remote calls, upload threads, or model workers may still finish. A lease is one current logical owner, not proof that the previous process or external request physically stopped. Reclaiming can overlap unknown external effects; upload/notification exactly-once is explicitly excluded. Session advisory locks do not remove this limitation and would reserve a connection.

Reuse the existing pipeline runner behind one owned-attempt wrapper, rather than a second implementation of stage ordering. The wrapper tracks/join-shields all invoked children. Normal settlement—including handled filter/upload/VLM/notifier retry exhaustion—commits `settled`. Cancellation or an unexpected exception leaves the attempt recoverable after bounded retry backoff. Do not use product `DONE`/`ERROR` alone as the handoff receipt. Release defers another claim for ten seconds. The next discovery pass can retry it.

After a normal run, terminal-receipt write retries do not rerun providers. If acknowledgement remains unknown and the process dies, replay may repeat the whole run with current pipeline configuration. This preserves current stage retry limits; it is not durable retries until successful upload.

```mermaid
sequenceDiagram
    participant Rust as Rust recorder
    participant Disk as Finalized MP4 spool
    participant Runtime as Python runtime
    participant Repo as ClipRepository / Postgres
    participant Pipeline as Existing pipeline stages
    Rust->>Disk: Finalize metadata + media, publish without overwrite
    Rust-->>Runtime: Completion hint (may be lost)
    Runtime->>Disk: Bounded scan + native local-file inspection
    Runtime->>Repo: Register same UUID, validate metadata, claim token
    Repo-->>Runtime: Current attempt or terminal/deleted/conflict
    Runtime->>Pipeline: Run owned attempt outside DB transaction
    Pipeline->>Repo: Token-checked workflow updates
    Runtime->>Repo: Settle after all invoked operations return
    Note over Disk,Repo: Unacknowledged files recover after restart; settled/deleted rows suppress replay
```

### 5. Preserve P0 behavior during database outages

Capture/finalization never calls the database. A new completion produced by this runtime's own writer can enter the existing bounded live path best-effort when database unavailability is established before any ownership mutation was submitted. Only that fresh-publication path gets this fallback: historical scans wait for readable ledger state so unavailable Postgres cannot turn a deleted file into apparently new work. A possibly committed registration/claim, or an already owned attempt that loses renewal, must reconcile the same identity/token; it cannot downgrade to an unclaimed outage attempt. Leave the file pending when the outcome cannot be established, while recording continues.

Maintain one bounded local active-attempt registry keyed by completion UUID, shared by live hints and reconciliation. When Postgres returns, coalesce an active degraded attempt and attach/validate its durable ownership before accepting further native persistence. If another owner/deletion already won, stop initiating stages and reject stale writes. A settled local attempt first retries its receipt, without resending providers; memory is bounded and the MP4 remains the durable fallback. If that knowledge is lost through eviction/process death or its receipt cannot be confirmed, the eventual scan treats the outcome as unknown and may replay. Duplicate external effects during this window are accepted, not hidden as a success guarantee.

At most `max_clips_in_flight` native attempts, including capacity reservations, may wait/run in this path. Leave excess work on disk; do not create a task per file. Preserve existing stage semaphores and retry configuration. The existing global semaphore still spans slow P1 work, so later upload can wait behind analysis; separate P0 upload admission is not delivered here. Recording remains independent of both that limit and database/replay progress.

### 6. Retention and deletion use the same authority

Ordinary retention preserves a native completion unless the ledger confirms settled/no active owner and existing uploaded/`DONE`/matching-path checks also pass. Missing/uncertain ledger state protects it even if a stale product snapshot says `DONE`. Recheck identity and protection through the repository immediately before deletion, coordinating the short deletion critical section with admission. Do not hold a database transaction around a media scan or provider request. External filesystem replacement outside HomeSec's coordination remains an operator race; do not claim an atomic conditional filesystem unlink.

For local storage, refuse retention deletion when the recorded storage object is the same path/inode as capture media. A successful unlink is not evidence of a separate stored copy. Preserve existing `SameFileError` handling rather than silently treating a same-file upload as success. Protected footage can exceed the existing soft cap; report capacity pressure and recording write failures, never silently discard pending footage.

Extend repository deletion for managed native clips to atomically mark product state deleted and set the ledger's permanent suppression before the existing storage-delete call. It also invalidates an attempt token. A failed/uncertain transaction reports the existing mark-failure outcome; storage deletion does not proceed through that failed-mark path. Storage-delete failure preserves suppression. A successful cleanup deletion record goes through the same repository rule; existing cleanup recheck/partial-file-removal semantics otherwise remain intact. API routes do not import source/native modules and no new endpoint is needed.

This suppresses future replay and stale state writes. It does not cancel an in-flight upload or prevent a previously submitted request from recreating external bytes after deletion. Those external outcomes remain explicit limitations.

## Failure boundaries and verification

| Window | Expected recovery / boundary test |
| --- | --- |
| Before trailer, during write/sync, or unpublished `.partial` | No eligible final; inject write/finalization errors using real muxer fixtures. |
| Final link succeeds, before reply or process death | Inspect original envelope and admit once after restart; test lost reply and more than 32 completions. |
| DB down across capture and Python restart | Final files survive; historical replay waits, then registers when DB returns. |
| Registration/claim response lost | Retry same UUID; distinguish unknown from absence and preserve prior state. |
| Ownership write may have committed before connection loss | No unclaimed fallback; reconcile the same identity/token, preserving any settled/deleted/other-owner result. |
| Duplicate callback/scan/copy/concurrent worker | One logical row/current token; conflicting UUID or clip ID is refused. |
| Crash before/after provider effect, before receipt | Same identity can replay; fake provider records the allowed duplicate window. |
| Normal handled exhaustion, receipt committed | No automatic rerun, including filter failure and missing storage URI. |
| Lease lost while thread finishes | Stop new stages, reject stale writes/receipt, retain explicit external uncertainty. |
| Delete committed, storage failure, later scan | Suppression survives and no state resurrection from old token. |
| Prune sees stale DONE, active owner, DB outage, or local-store alias | Preserve file; test unlink-time coordination and honest space accounting. |

See [the evidence register](../../../docs/behavior-evidence.md) for the native fixtures, isolated Postgres tests and restart smoke run.

## Risks / Trade-offs

- Embedded completion metadata expands the private media format → version/bound it, roundtrip it through the pinned muxer/demuxer, and ignore unmarked legacy media.
- Repeated full passes are proportional to retained files → incremental bounded work and durable receipt lookups; defer indexing/catalog services until measured need.
- Disk loss, manual file removal, removed roots, DB history loss, and unavailable processing dependencies can defeat recovery → document the precise local-disk/runtime/ledger boundary.
- Provider requests cannot be rolled back or fenced by Postgres → stable clip/destination identities reduce duplicate impact; do not promise exactly-once effects.
- The existing shared P0/P1 semaphore and broader snapshot races remain → state these limitations and keep their separate fixes out of 191.

## Migration Plan

1. Apply the additive migration. Keep old product rows and unmarked files unchanged.
2. Deploy matching Python and native helper builds. Allow the normal runtime to scan enabled roots. An absent migration leaves historical recovery disabled, with an actionable error. Fresh publication remains eligible for best-effort processing.
3. For rollback, stop the worker before switching to an older matched release. Preserve MP4s and the additive ledger rows. Older builds ignore the metadata and do not enforce receipts or native retention guards. Restoring an old database can allow repeated delivery.
