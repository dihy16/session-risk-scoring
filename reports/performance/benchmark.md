# Replay performance

## Controlled baseline

The instrumented E3 baseline (`f4b8049`, before export and batching changes) processed the full 4,430-record stream in a median **158.8 seconds**, or **27.9 records/s**. Three measured runs ranged from 139.3 to 159.1 seconds. Every run produced 4,422 scores and eight rejections and passed streaming/batch prediction verification. One full-stream warmup was excluded.

| Baseline stage | Median cumulative seconds per full stream |
|---|---|
| Validation | 0.91 |
| Account history | 0.90 |
| Feature extraction and preprocessing | 92.62 |
| Logistic regression inference | 4.02 |
| Result/history/checkpoint persistence | 54.36 |
| Exports | 2.06 |

Model calls took 97.10 seconds including preprocessing, inference, and call overhead. Preprocessing is the largest measured cost, making micro-batching worth testing. Persistence is also substantial; transactions remain per record in this change. Export optimization removes repeated work, but its baseline share is small, so a large overall speed gain should not be assumed.

Full exports visited 103,430 stored result rows over the fresh run, although the input contains only 4,430 records. Incremental publication visits each new result once: 4,430 rows, a 95.7% reduction in export row visits. Startup still rebuilds the committed prefix to repair interrupted output.

The baseline's approximate read-to-result p50/p95/p99 were 9,975.8 / 11,082.9 / 11,082.9 ms. These include queueing under an unthrottled producer with a 256-record queue. They describe a saturated replay, not latency under a paced production arrival rate. Percentiles are histogram upper estimates; equal p95/p99 values can result from bucket rounding and clamping to the observed maximum.

## Incremental exports and micro-batching

The optimized implementation (`217babc`) passed all 20 full-stream trials: five excluded warmups and 15 measured runs. Every configuration produced 4,422 scores and eight rejections, with complete ordered accounting and prediction parity. The deployed E3 artifact and feature semantics are preserved.

| Batch size | Median seconds | Median records/s | Observed records/s range | Model calls | Export row visits |
|---|---|---|---|---|---|
| 1 | 124.47 | 35.6 | 27.2–36.9 | 4,422 | 4,430 |
| 8 | 62.60 | 70.8 | 66.2–101.1 | 554 | 4,430 |
| 16 | 46.01 | 96.3 | 86.2–114.5 | 277 | 4,430 |
| 32 | 41.38 | 107.1 | 77.0–146.8 | 139 | 4,430 |
| 64 | 33.04 | 134.1 | 107.0–135.3 | 70 | 4,430 |

Approximate latency percentiles below are the median of each run's percentile estimate, not percentiles pooled across runs. The queue is saturated; these include waiting behind earlier records.

| Batch size | p50 ms | p95 ms | p99 ms |
|---|---|---|---|
| 1 | 9,788 | 9,788 | 9,788 |
| 8 | 4,194 | 4,685 | 4,685 |
| 16 | 2,966 | 3,912 | 3,912 |
| 32 | 2,966 | 2,966 | 2,966 |
| 64 | 2,097 | 2,966 | 2,966 |

Within the shuffled optimized trials, the ratio of median throughput for batch 64 versus batch 1 is **3.77×**. Median model-call time falls from 76.99 to 0.90 seconds. At batch 64, persistence takes 30.86 of 33.04 seconds; transaction boundaries and fsync durability were not relaxed. Larger batches substantially reduce pipeline overhead, while storage becomes the main constraint.

Shared-host variability is substantial and the ranges for larger batches overlap. Batch 64 has the highest median here, but these trials do not establish a universal optimum. For bulk replay, `make replay BATCH_SIZE=64` exercises that configuration; rerun on the intended storage and workload. The default remains 1 to avoid intentional collection delay at low arrival rates. All sizes use the same maximum 10 ms collection wait, with EOF/error flushing of partial batches.

Single-row runtime also changes between the earlier baseline and optimized phase. Preprocessing and persistence changed by much more than the export stage alone, so the entire cross-phase elapsed-time difference must not be attributed to export optimization. The direct structural result is the reduction from 103,430 to 4,430 export row visits; export stage medians fall from 2.06 to 0.45 seconds across these phases.

Raw aggregate evidence is in [baseline metrics](baseline/metrics.json), [baseline summary](baseline/summary.csv), [optimized metrics](optimized/metrics.json), and [optimized summary](optimized/summary.csv). The optimized JSON records effective cgroup CPU/memory limits and confirms one thread in each loaded BLAS/OpenMP pool.

## Correctness and trade-offs

All 104 tests pass in Linux Docker with pinned evaluation dependencies. Windows passes the 103-test suite plus the final added benchmark and strengthened queue/deduplication checks. Tests cover causal history, equal timestamps, interleaved/evicted accounts, late and malformed records, inference failure before any batch commit, transaction failure after a committed prefix, real process crashes before/after commit and during append, restart repair, deduplication, and deadline/EOF flushing.

Startup rebuilds exports once, then incremental mode appends only committed suffixes. It advances an in-memory watermark only after both files sync. EOF skips an already published suffix. Interrupted appends are repaired from SQLite on restart; live exports are not atomic snapshots or guaranteed downstream delivery. The full-rebuild comparison mode remains available as `--export-mode full`.

Batch preparation stages earlier valid raw telemetry without changing the committed cache. Inference runs jointly, then each result/history/checkpoint commits in source order before its LRU update. A failed inference discards the uncommitted batch; a storage failure preserves only the committed prefix. Changing batch size on resume preserves the scoring contract. The extra buffer and candidate snapshots scale with configured batch size; account timestamp-window memory still has no byte bound.

Further throughput work should start with storage profiling and an explicit decision about transaction batching/durability. Increasing inference batch size alone cannot remove the current per-record persistence cost.

## Measurement conditions

Both phases use the digest-pinned Debian bookworm image, Python 3.11.18, SQLite 3.40.1, and the pinned runtime dependencies. Each container is limited to two CPUs and 2 GiB RAM; OpenBLAS and OpenMP each use one thread. No test or image-build workloads overlap timed trials. The host is shared, so container quotas do not eliminate host scheduling or disk variability.

Input is copied into the container's local `/tmp` filesystem before timing. Each trial has a fresh temporary SQLite database there; only aggregate reports are mounted to the host. SQLite uses exclusive ownership, a rollback journal, synchronous FULL, and one transaction per record. Queue capacity is 256, account-cache capacity 1,000, export interval 100, and ingestion is unthrottled. Model and input hashes are checked before and after the benchmark.

Each configuration gets one excluded full-stream warmup followed by three measured full-stream trials. Optimized case order is shuffled per round with seed 42. Wall time includes replay startup, scoring, commits, and exports; imports and subsequent independent verification are outside timing. Medians and observed ranges describe these runs, not confidence intervals or production guarantees.

Every trial checks finite probabilities, complete ordered input accounting, rejection reasons, independent batch prediction parity, and parity against the benchmark's reference outputs (`rtol=1e-7`, `atol=1e-10`). The artifact is unchanged: SHA-256 `128eecac2b3adc859a0aa290817ee2900afcb1a5a908ec1e4434a62409585383`. No model-quality claim is made from this unlabeled stream.

Stage times overlap: `model` contains preprocessing and classifier inference, startup contains its initial export, and producer blocking overlaps consumer work. Queue and end-to-end totals sum time over records, not wall time. Fixed-size histograms bound instrumentation memory; percentile rounding is at most 18.93% within the one-microsecond to 72-minute range, with maximum-based estimates outside the upper range. The instrumentation itself is included in every trial.

## Reproduce

With the supplied stream in the repository root:

```sh
make docker-build
mkdir -p reports/performance
docker run --rm --cpus 2 --memory 2g --user "$(id -u):$(id -g)" \
  --env OPENBLAS_NUM_THREADS=1 --env OMP_NUM_THREADS=1 \
  --mount "type=bind,source=$PWD/stream_sessions.csv,target=/data/stream.csv,readonly" \
  --mount "type=bind,source=$PWD/reports/performance,target=/app/reports/performance" \
  session-risk:local sh -c 'cp /data/stream.csv /tmp/stream.csv && python -m session_risk.analysis.performance --input /tmp/stream.csv --phase optimized --output reports/performance/optimized --repeats 3 --warmups 1 --batch-sizes 1 8 16 32 64'
```

Use `--phase baseline --output reports/performance/baseline` for the current code's full-export, single-row reference. The recorded pre-optimization baseline uses `f4b8049`; replay-source fingerprints distinguish implementations. A virtualenv can run the same module, or `make benchmark`, with host resource limits configured separately. On Windows use `.\.venv\Scripts\python.exe`, or adapt the [PowerShell Docker mounts](../../docs/running.md#docker-in-native-powershell). Benchmark commands generate aggregate CSV/JSON, never report prose or published per-session predictions.
