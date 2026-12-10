# Replay recovery and storage guarantees

The [README](../README.md#3-pipeline) describes the design. Durable replay uses Python's built-in SQLite support; no database service is required. The CLI defaults to `outputs/replay.sqlite3`. The Python `run_replay` API enables durability when `state_path` is supplied and otherwise uses direct-file mode.

## Identity and startup

Each database belongs to one input/model pair, identified by SHA-256 hashes of their bytes and recovery-contract version 2. Paths may change if the bytes remain identical. An identity or schema mismatch fails before exports are modified. Keep both files immutable during replay; hashes are checked again before marking the run complete.

Startup validates checkpoint consistency and streams through account snapshots one at a time to check their accepted-session total. It begins with an empty LRU cache, scans past committed physical lines without parsing/scoring them, rebuilds both exports, and resumes at the next line. Hashing and prefix scanning make restart proportional to file size rather than constant-time.

Use a different `--state` path or virtualenv Make `STATE` value for a different input/model or an intentional fresh run. Incompatible states are refused rather than migrated. The database and reserved export/journal paths must be distinct from inputs, model, outputs, and optional metrics.

## Transactions and account history

The ordered consumer stores each score or rejection and its source-line checkpoint in one transaction. Accepted sessions also store their updated account-history snapshot in that transaction. A unique `(run_id, line_number)` key deduplicates identical retries; conflicting retries and gaps fail.

History is prepared before scoring. With micro-batching, candidate snapshots include earlier valid telemetry from the batch while preserving strictly earlier timestamps. The consumer commits each result in source order and changes the LRU only after that commit succeeds. A failed inference stores none of that batch; a later storage failure preserves the committed prefix and discards the remaining candidates.

Rejected sessions never advance history. Late events are those earlier than their account's last accepted timestamp; globally interleaved accounts are allowed. Equal-timestamp observations remain pending and never influence one another. Snapshots retain all-time finite-reading sums/counts, the pending equal-time batch, and timestamps needed for 24-hour frequency windows.

Cache misses load individual snapshots from SQLite. Eviction requires no write because the snapshot is already committed. Capacity and batch size may change on resume without changing the scoring contract. Offline training and direct-file replay retain unlimited account history. Cache count limits do not bound individual windows, temporary candidate copies, or SQLite growth; there is no TTL.

SQLite uses exclusive process ownership, a rollback journal, and `synchronous=FULL`. Keep the database and its journal together on local storage supporting SQLite locking and synchronization. Do not remove a journal during recovery. SQLite recovers pending transactions when the database is opened. [SQLite atomic commits](https://www.sqlite.org/atomiccommit.html) describe the filesystem assumptions behind these guarantees.

## Export publication and repair

SQLite is authoritative. CSV/JSONL files are inspectable derivatives, not the processing checkpoint.

Startup rebuilds both files from committed results into reserved sibling `.replay-tmp` files. Each is flushed and synchronized, then individually replaced. The next startup overwrites incomplete temporary files left by a crash.

During normal processing, incremental mode appends the newly committed suffix every 100 new records by default. Both files sync before the in-memory export watermark advances. EOF publishes any remaining suffix and skips an already published interval. `--export-every 1` publishes each result; `--export-mode full` keeps repeated full rebuilds for comparison.

An interrupted append may leave a partial line or inconsistent output pair. Restart always rebuilds both exports from SQLite; it never infers recovery progress from file lengths or trusts an existing suffix. A completed-run restart repairs exports without scoring sessions or advancing history again.

Neither append publication nor replacement of the pair is atomic. Consume exports after successful replay/verification when a consistent completed result is required. Only one replay should own a given output pair, including when different state files are used. Deleting or corrupting outputs during an active run is unsupported; storage/export failures stop processing.

## Failure and delivery semantics

Malformed records become durable rejections. Input-read, inference, database, and export failures are fatal and never become dead letters. Committed SQLite results survive; rerunning the same command repairs exports and resumes uncommitted work. The queue remains bounded and drains at normal EOF.

Prefetched or prepared work not committed before a crash may run again. This is at-least-once processing with deduplicated stored results, not a guarantee that inference executes exactly once. Recovery also does not provide automatic process supervision or idempotent delivery to an external downstream service.

`--no-state` retains direct-file behavior: restart replaces outputs and begins at the start. It has no durable recovery or persistent history backing store.

## Verification evidence

The current 104-test suite includes actual process exits before/after commits, interrupted full replacement and incremental append, speculative history failures, transaction/fsync/export failures, duplicate/conflicting delivery, identity mismatches, checkpoint corruption, exclusive ownership, completed-state restart, and history restoration after LRU eviction. Resumed results are checked for complete accounting and prediction parity.

The [performance report](../reports/performance/benchmark.md) covers batch-size parity and repeated full-stream trials with 4,422 scores and eight rejections per run; the [cache report](../reports/cache/benchmark.md) covers eviction parity. Reviewer-supplied data, SQLite files, and per-session outputs remain local.
