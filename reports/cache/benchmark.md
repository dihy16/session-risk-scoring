# SQLite-backed account cache

All tested cache capacities preserve the deployed E3 model's predictions. Even a single cached account is sufficient for correctness because evicted histories remain in SQLite and reload on demand. The cache bounds resident account count; it does not bound total memory in bytes.

## Full-stream results

Measured on 2026-12-10 using all 4,430 supplied stream records from 40 accounts. Every run produced 4,422 scores and eight rejections, passed independent streaming/batch verification, and matched the unlimited-cache scores (`rtol=1e-7`, `atol=1e-10`), session order, and complete rejection records.

| Capacity | Prediction parity | Peak cached accounts | Cache hits | Cache misses | Evictions | Hit rate | Records/s |
|---|---|---|---|---|---|---|---|
| Unlimited | Reference, passed batch check | 40 | 4,382 | 40 | 0 | 99.10% | 52.8 |
| 40 | Passed | 40 | 4,382 | 40 | 0 | 99.10% | 53.6 |
| 10 | Passed | 10 | 2,163 | 2,259 | 2,249 | 48.91% | 41.4 |
| 5 | Passed | 5 | 1,442 | 2,980 | 2,975 | 32.61% | 41.6 |
| 1 | Passed | 1 | 385 | 4,037 | 4,036 | 8.71% | 44.6 |

Unrounded results and input/model hashes are in [metrics.csv](metrics.csv) and [metrics.json](metrics.json). No model refitting or feature changes were involved; the E3 artifact SHA-256 remains `128eecac2b3adc859a0aa290817ee2900afcb1a5a908ec1e4434a62409585383`.

## Method and limits

The benchmark ran in the digest-pinned Debian bookworm Docker image, with Python 3.11.18, SQLite 3.40.1, and one OpenBLAS/OMP thread. Input was copied to the container's local `/tmp` storage, and each capacity used a fresh temporary SQLite database there. Only aggregate reports were mounted back to the host. This avoids per-record durable writes across a Windows bind mount.

Timing includes startup, scoring, transactions, and exports, excluding subsequent verification. The default queue size was 256 and export interval 100. Each capacity ran once in the fixed order shown; separate test runs overlapped parts of the benchmark on the shared host. These throughput observations are descriptive, not a controlled comparison or a capacity recommendation. Smaller caches require more SQLite lookups, but the timing differences cannot be attributed solely to that effect.

Hit rate is hits divided by history requests. The eight supplied malformed records are rejected before history preparation, so each run has 4,422 requests. Cold accounts count as misses. Other inputs can also have late events that request history and are then rejected.

## Recovery and correctness checks

The 93-test suite passes on Windows and in Linux Docker with pinned evaluation dependencies. Targeted checks cover actual LRU ordering, features across eviction and equal timestamps, late/malformed rejection isolation, failed reloaded-account transactions, and hard crashes before and after commit after eviction. Resuming restores committed history and produces the same complete outputs. Completed-run restart leaves the cache empty; offline training and direct-file replay remain unbounded and preserve their predictions.

SQLite is authoritative: result, history, and checkpoint commit before cache insertion or recency changes. Eviction performs no persistence work. Startup validates stored snapshots one at a time without preloading the cache. Existing recovery-contract-2 states can resume at a different capacity.

The default cache holds at most 1,000 accounts; `--max-cached-accounts 0` disables the limit. Busy accounts can still accumulate large 24-hour timestamp windows, and preparing a candidate temporarily copies that state. SQLite retains every account without a TTL. Batch training and verification retain their existing memory use. Byte-level memory budgets, timestamp compaction, and retention remain future work.

## Reproduce

From the repository root, using the virtual environment's interpreter:

```sh
.venv/bin/python -m session_risk.analysis.cache --input stream_sessions.csv --output reports/cache --capacities 0 40 10 5 1
```

On Windows use `.\.venv\Scripts\python.exe`. The command writes aggregate CSV/JSON only after every parity/capacity check passes; temporary databases and session-level outputs are discarded. This Markdown report is maintained manually.
