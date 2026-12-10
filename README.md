# Session risk scoring

[![Submission checks](https://github.com/dihy16/session-risk-scoring/actions/workflows/ci.yml/badge.svg)](https://github.com/dihy16/session-risk-scoring/actions/workflows/ci.yml)

A session risk scoring pipeline that uses sensor readings, app permissions, connection timings, and historical account behavior to identify suspicious mobile app sessions. A logistic regression model scores sessions as they arrive, while a persistent checkpoint allows interrupted processing to resume without losing committed results.

## 1. How to run

### Runtime and prerequisites

The virtualenv workflow requires Git, GNU Make, Python 3.11 with `venv` and `pip`, and internet access for setup. Development used Python 3.11.16 on Windows; the verified container uses Python 3.11.18 on Debian bookworm. Runtime dependencies are pinned in [requirements.txt](requirements.txt); the [Dockerfile](Dockerfile) also pins its base-image digest.

#### Ubuntu 24.04 setup

Ubuntu 24.04 defaults to Python 3.12. Install a separate Python 3.11 interpreter with [uv](https://docs.astral.sh/uv/guides/install-python/):

```sh
sudo apt-get update
sudo apt-get install -y git make curl ca-certificates
curl -LsSf https://astral.sh/uv/install.sh | sh
"$HOME/.local/bin/uv" python install 3.11
export PATH="$HOME/.local/bin:$PATH"
python3.11 --version
```

### Setup and replay

```sh
git clone https://github.com/dihy16/session-risk-scoring.git
cd session-risk-scoring
```

Place the supplied `stream_sessions.csv` in the repository root, then run:

```sh
make setup
make test
make replay
make verify
```

Setup creates `.venv` and installs the package. Replay uses the committed model; retraining is optional. Override the setup interpreter with `make setup PYTHON=python3.11` if needed. Reporting tests additionally require `requirements-evaluation.txt` (otherwise skipped); [extended running instructions](docs/running.md) cover installation and Windows commands.

To keep the input outside the checkout:

```sh
make replay INPUT="../review-data/stream_sessions.csv" STATE="outputs/external.sqlite3"
make verify INPUT="../review-data/stream_sessions.csv"
```

### Expected outputs

| Output | Expected contents for the supplied stream |
|---|---|
| `outputs/scores.csv` | 4,422 rows containing `session_id` and `risk_score` |
| `outputs/rejected.jsonl` | Eight rejected records with source lines, reasons, and raw content |
| `outputs/replay.sqlite3` | Durable results, account history, and checkpoint |

Scores are class-1 probabilities in `[0, 1]`; larger values indicate greater suspicion. Choosing an alert threshold depends on how many alerts reviewers can handle and the cost of false positives. Successful replay reports `processed=4430 scored=4422 rejected=8`; verification ends with `All acceptance checks passed.`

Rerun the same command after interruption to resume. A different input/model or an intentional fresh run needs a new `STATE` filename. Both supplied CSVs are local, Git-ignored inputs.

### Docker alternative

First clone the repository, enter its directory, and place `stream_sessions.csv` there, as shown above. Then follow the Docker commands instead of the virtualenv setup.

Docker supplies Python and dependencies. Install [Docker Engine or Desktop](https://docs.docker.com/get-started/get-docker/) with Linux containers, then start it using `sudo systemctl start docker` on Linux or `docker desktop start` for Desktop. With GNU Make and `realpath` available on Linux/macOS/WSL:

```sh
docker info
make docker-build
make docker-run
make docker-verify
```

Input, outputs, and recovery state remain on the host. `INPUT` overrides the CSV path. [Native PowerShell commands and configuration options](docs/running.md#docker-in-native-powershell) are documented separately.

### Verification evidence

All 104 tests passed in a clean Linux container and Ubuntu CI, including reporting and crash-injection tests. Full-data replay accounted for all 4,430 records, preserved order, and matched offline predictions within `rtol=1e-7`, `atol=1e-10`. Recovery checks cover resuming after the last committed record and repairing exports after hard crashes; all five benchmarked batch sizes preserve predictions. CI uses a committed synthetic fixture; full-data verification uses the reviewer-supplied CSV.

## 2. Model

### Model choice

The labeled data contains 15,368 sessions from 140 accounts, including 646 suspicious sessions (4.2%). I chose L2-regularized logistic regression to keep the classifier easy to inspect and focus effort on features and reliable inference. The deployed model extends the session-level baseline with ten features derived from earlier account activity.

### Feature engineering

| Raw input | Features and rationale |
|---|---|
| `event_ts` | Parse into UTC; encode hour with sine/cosine and weekday categorically to represent temporal behavior. |
| `sensor_payload` | Parse JSON into sensor count plus presence, mean, variance, and reading count for eight sensors to capture device behavior. Per-sensor detail outperformed count alone in the grouped feature-ablation experiment. |
| `granted_permissions` | Normalize case/whitespace, split, and deduplicate. Total count describes how much access the app holds; ten presence flags distinguish permission types. |
| `client_ua` | Parse inconsistent formats; retain matching structured OS/channel fields. App version is constant within each training account, making full versions account proxies. Removing major version improved grouped validation. |

Structured timings, counts, ratios, connection type, OS, and build channel are retained. IDs and `noise_*` are excluded from model inputs. The supplied `hour_of_day` has unclear semantics, so temporal features come from the timestamp.

Account history contributes previous session count, time since the last session, one-hour/24-hour counts, and historical averages and deviations from those averages for handshake time, retries, and sensor consistency. Only strictly earlier accepted telemetry contributes; labels and past predictions are never inputs. Equal timestamps do not influence each other.

Numeric features use training-fold median imputation followed by scaling; categories use one-hot encoding with unknown-category handling. Absent sensors retain zero presence flags and missing statistics until imputation. Blank battery/consistency readings are allowed. Unfamiliar sensor/permission names still contribute to totals. New accounts start with zero counts and missing history statistics.

### Evaluation methodology and results

Since replay contains 40 accounts absent from training, I used five-fold stratified group cross-validation (`StratifiedGroupKFold`), grouped by `account_id`. No validation account appears in that fold's training data, and every row is held out once. Preprocessing is fitted independently within each training fold to avoid leakage. Average precision (AP) measures how well suspicious sessions rank when positives are rare; predicting everything normal would already give 95.8% accuracy.

| Model | Mean fold AP | Pooled AP | Remaining-account AP |
|---|---|---|---|
| Stateless baseline | 0.9055 | 0.9095 | 0.1237 |
| Telemetry-history model | 0.9415 | 0.9442 | 0.1260 |

Remaining-account AP excludes the six dominant suspicious accounts from evaluation. I retained the telemetry-history model for its overall improvement, while recognizing the small gain outside those accounts. Historical risk-score smoothing worsened the ranking of suspicious sessions outside those six accounts and was rejected; see the [history experiment](reports/history/history_analysis.md).

### Expected performance on unseen data

For unseen accounts from a similar synthetic population and time period, I would expect overall AP around 0.94, provided prevalence, account mix, and available chronological history remain comparable. Account-grouped cross-validation supports this expectation with mean fold AP of 0.9415.

Performance depends heavily on the type of suspicious activity. Excluding the six accounts with concentrated suspicious activity leaves pooled AP of 0.1260 at 0.43% positive prevalence. AP also depends on prevalence, so these subgroup scores are not directly comparable to overall AP. If unseen traffic contains fewer persistently suspicious accounts and more isolated suspicious sessions, overall performance could be substantially lower.

Since the same folds informed model selection, these estimates may be optimistic and require confirmation on independently collected accounts. The unlabeled replay verifies execution correctness rather than predictive accuracy.

### Limitations and least confident aspect

I am least confident about detecting isolated suspicious sessions in otherwise normal accounts. Six accounts contribute 583 of the 646 positive training sessions, leaving only 63 positives across the remaining 134 accounts. Although historical telemetry improves overall AP, its improvement on these remaining accounts is marginal: 0.1237 to 0.1260.

I am also less confident about predictions during an account's first sessions, when little history is available. Observed cold-start AP and probability errors worsened after introducing telemetry history, although the comparison contains only six positive first sessions. Generalization to later periods and real-world traffic, along with probability calibration, remains unverified.

The [evaluation report](reports/evaluation.md) contains fold results and figures. Supporting evidence covers [telemetry-history versus stateless models](reports/telemetry/history_analysis.md), [feature ablations](reports/experiments/evaluation.md), [sensor subgroups](reports/subgroups/sensor_analysis.md), and the [structured-only baseline](reports/string_ablation/comparison.md). The [EDA notebook](notebooks/eda.ipynb) records the initial data investigation.

## 3. Pipeline

### Architecture and design rationale

```mermaid
flowchart TD
    CSV[Session CSV] --> P[Producer thread]
    P --> Q[Bounded FIFO queue]
    Q --> V[Validation]
    V -->|Valid| H[Causal history and LRU cache]
    H --> M[Preprocessing and optional batch inference]
    A[Committed model artifact] --> M
    V -->|Rejected| D[(SQLite results, history, checkpoint)]
    M --> D
    D -->|History on cache miss| H
    D -->|Resume checkpoint| P
    D --> E[Incremental score and rejection exports]
```

I chose an in-process producer–consumer queue because the CSV is a finite, pausable source; an external broker would add deployment complexity without being necessary here. One ordered consumer simplifies account history and committing each prediction, history update, and checkpoint together. The queue defaults to 256 records and blocks ingestion when full. Replay preserves file order and runs unthrottled unless `--rate` caps ingestion. I assume one CSV record per physical line, matching the supplied data, so malformed lines can be isolated.

SQLite provides durable recovery without an external service. An LRU caches up to 1,000 account histories, reloading evicted accounts from SQLite. This limits resident account count, not total bytes: busy accounts' timestamp windows and batch snapshots can still grow. The trade-off is a single consumer and local storage rather than independent horizontal scaling.

Optional micro-batching reduces preprocessing overhead while staging causal telemetry in order; results still commit individually. `make replay BATCH_SIZE=64` enables larger calls with a maximum collection wait of 10 ms by default. Single-record inference remains the default to avoid collection delays at low arrival rates. Incremental exports publish newly committed rows without repeatedly rewriting previous results.

### Model artifact delivery

Training refits the selected pipeline on all labeled sessions and saves preprocessing plus classifier in `artifacts/session_risk.joblib`. Replay loads and validates it once before modifying outputs. `make report` regenerates evaluation and refits this artifact; [retraining instructions](docs/running.md#retraining-and-reports) explain the supplied training input and configuration.

### Failure handling and recovery

Each result, history update, and checkpoint commits together. Restart resumes after the committed prefix, reloads history as needed, and rebuilds exports to repair partial writes. Uncommitted work may run again; stored results are deduplicated by source line. This gives at-least-once processing with deduplicated durable output. [Recovery details](docs/recovery.md) explain storage ownership and export guarantees.

| Failure | Behavior |
|---|---|
| Malformed record | Reject with its raw content and reason; continue. |
| Missing or corrupt model | Fail before modifying outputs. |
| Slow consumer | Block the producer through queue backpressure. |
| Process crash | Resume from the committed checkpoint when rerun. |
| Storage or inference failure | Stop; preserve committed results and repair exports on restart. |
| Late session | Reject without advancing account history. |

### Performance and architectural trade-offs

| Performance measure | Reference | Optimized |
|---|---|---|
| Median throughput: batch 1 versus 64 | 35.6 records/s | 134.1 records/s |
| Export row visits | 103,430 | 4,430 |
| Prediction parity | Reference | Preserved |

In these trials, micro-batching increased median throughput 3.77× while preserving predictions. At batch 64, persistence took approximately 31 of the 33 seconds of median runtime, making transaction batching the next experiment. Shared-host variability limits precise batch-size rankings. [Performance measurements](reports/performance/benchmark.md) include stage timings, latency percentiles, settings, and reproduction commands; the [cache benchmark](reports/cache/benchmark.md) checks prediction parity under eviction.

## 4. Production considerations

### Scaling to 100× volume

At 100× the arrival rate, I would first benchmark batched SQLite transactions against recovery requirements, since persistence is the measured bottleneck. If one process could no longer meet throughput requirements, I would use a durable broker such as Kafka, partitioned by account ID, so consumers could process different accounts independently while preserving each account's order. I would replace the local SQLite sink with storage supporting concurrent, idempotent writes.

### Remaining production requirements

Production also needs resilient storage, idempotent downstream delivery, automated restart supervision, artifact integrity/versioning and rollback, history retention and memory budgets, operational alert thresholds, and monitoring for latency, queue pressure, rejection rates, drift, and labeled performance. Independent accounts and later-period labels are needed to validate generalization before relying on these scores operationally.
