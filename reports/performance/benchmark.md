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
docker run --rm --cpus 2 --memory 2g \
  --env OPENBLAS_NUM_THREADS=1 --env OMP_NUM_THREADS=1 \
  --mount "type=bind,source=$PWD/stream_sessions.csv,target=/data/stream.csv,readonly" \
  --mount "type=bind,source=$PWD/reports/performance,target=/app/reports/performance" \
  session-risk:local sh -c 'cp /data/stream.csv /tmp/stream.csv && python -m session_risk.analysis.performance --input /tmp/stream.csv --phase optimized --output reports/performance/optimized --repeats 3 --warmups 1 --batch-sizes 1 8 16 32 64'
```

Use `--phase baseline --output reports/performance/baseline` for the current code's full-export, single-row reference. The recorded pre-optimization baseline uses `f4b8049`; replay-source fingerprints distinguish implementations. A virtualenv can run the same module, or `make benchmark`, with host resource limits configured separately. On Windows use `.\.venv\Scripts\python.exe`, or adapt the documented PowerShell Docker mounts. Benchmark commands generate aggregate CSV/JSON, never report prose or published per-session predictions.
