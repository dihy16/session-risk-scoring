# Session risk scoring

A fault-tolerant machine learning pipeline for detecting suspicious mobile application sessions in a streaming environment.

The system uses a logistic regression model trained on features derived from sensor readings, application permissions, client metadata, connection timings, and temporal behavior.

At inference time, sessions are processed continuously through a producer–consumer architecture. A bounded queue provides backpressure when processing falls behind, while malformed records are isolated in a dead-letter log without interrupting the stream. Risk scores are emitted incrementally for downstream inspection and analysis.

## How to run

Prerequisites are Git, Python 3.11 with `venv` and `pip`, GNU Make, and internet access for setup. The environment was verified with Python 3.11.16 on Windows. Setup installs the pinned runtime dependencies from `requirements.txt` and uses the build dependency pinned in `pyproject.toml`.

Start by cloning the repository into a new directory.

```sh
git clone https://github.com/dihy16/session-risk-scoring.git
cd session-risk-scoring
```

Place your supplied `stream_sessions.csv` in the repository root and run the setup, tests, and replay in order.

```sh
make setup
make test
make replay
make verify
```

`make setup` creates `.venv` and installs the package. `make test` runs the unit and integration tests. `make replay` loads the committed model and processes the supplied stream. `make verify` checks the completed output files against the input and saved model. The CSVs are provided by the reviewer and are Git-ignored.

Setup uses `python3.11` on macOS and Linux and `python` on Windows. If Python 3.11 has a different executable name, use `make setup PYTHON=python3`, replacing `python3` as needed. Run all commands from the repository root. Make invokes the virtual environment's interpreter directly.

An input path override lets you keep the CSV elsewhere.

```sh
make replay INPUT="../review-data/stream_sessions.csv"
make verify INPUT="../review-data/stream_sessions.csv"
```

The supplied 4,430 sessions produce the following outputs.

| Output | Contents |
|---|---|
| `outputs/scores.csv` | 4,422 rows with `session_id` and `risk_score` |
| `outputs/rejected.jsonl` | Eight JSON records with `line_number`, `session_id` when available, `reason`, and `raw_record` |

The risk score is the model's class-1 probability in `[0, 1]`, with larger values indicating greater suspicion. Replay emits scores directly without applying a classification threshold. Logs go to standard error, including warnings for rejected rows and a final count of `processed=4430 scored=4422 rejected=8`.

Verification checks complete record accounting, unique session IDs, score range and order, the raw rejected records and their reasons, and agreement with batch predictions from the saved model (`rtol=1e-7`, `atol=1e-10`). It exits with a nonzero status when a check fails. Counts are derived from the input so the command also works with other stream files. Verification uses the same record validation rules as replay and loads the valid sessions into memory for the batch comparison.

Each successful run closes both output files before reporting completion. A rerun replaces them. The setup and full replay were verified in a fresh local clone with an isolated virtual environment and an input CSV outside the checkout. All ten tests passed, score order matched input order, and every score was finite and in range. A missing model preserved existing output files.

## Assumptions and decisions

The brief leaves the evaluation objective, replay timing, and malformed-record policy open. The implementation makes the following choices.

| Open question | Decision and rationale |
|---|---|
| What should validation represent? | Generalization to unseen accounts, matching the disjoint replay accounts. Keep accounts together in cross-validation. |
| When should a score trigger an alert? | Emit the class-1 probability. Choosing an alert threshold needs a review budget or false-positive cost that the brief leaves unspecified. |
| How quickly should events arrive? | Preserve file order and replay as fast as the consumer allows by default. `--rate` caps ingestion independently of event timestamps. |
| Which missing values are acceptable? | Treat blank battery level and sensor consistency as expected missing data. Reject malformed required fields so an invalid session gets an explicit rejection reason. |
| What constitutes a record? | One physical CSV line, as in the supplied file. This allows recovery at the next line after malformed CSV syntax. |

## Model

The labeled dataset contains 15,368 sessions from 140 accounts, including 646 suspicious sessions (4.2%). The unlabeled replay dataset contains 4,430 sessions from 40 different accounts. The [EDA notebook](notebooks/eda.ipynb) profiles missing values, class balance, account timelines, identifier overlap, raw-field relationships, and the eight malformed replay cases.

L2-regularized logistic regression provides a compact, reproducible baseline. It uses `C=1.0`, the `lbfgs` solver, `max_iter=1000`, and default class weights.

| Input | Transformation and reason |
|---|---|
| `event_ts` | Parse timezone-aware timestamps into UTC. Sine and cosine of UTC hour preserve the daily cycle, and weekday is categorical. |
| `sensor_payload` | Parse JSON into a sensor count and presence, mean, variance, and sample-count features for eight supported sensors. These capture sensor availability and reading patterns. |
| `granted_permissions` | Normalize case and whitespace, split on semicolons, and deduplicate. Keep the total count and presence flags for ten supported permissions to describe access available to the app. |
| `client_ua` | Parse the app major version across formatting variants. Use the existing structured OS and build-channel columns, which matched their parsed client values in the EDA. Full app versions are strongly associated with accounts and are excluded. |
| Structured fields | Keep eleven numeric timing, count, and ratio fields, plus connection type, OS family, and build channel. Normalize categorical case and whitespace. |

Both IDs and the `noise_*` columns are excluded from model features. The supplied `hour_of_day` differs from the timestamp's UTC hour, and its semantics remain unclear, so the model uses timestamp-derived time features. The EDA's implied hour offsets describe a discrepancy whose cause is uncertain.

Supported sensor and permission names form a fixed feature schema. Unfamiliar names still contribute to their total counts. Unseen categorical values are accepted by the one-hot encoder. When a sensor did not report, its statistics stay missing until imputation and its presence flag stays zero.

Numeric features use median imputation followed by standard scaling. Unknown presence flags use the most frequent training value. Entirely missing numeric or flag columns use zero. The complete preprocessing and classifier pipeline is fitted independently on each fold's training rows, and validation reuses those learned values. The final artifact keeps all of these fitted transformations together.

### Evaluation and uncertainty

Five-fold `StratifiedGroupKFold` with shuffling disabled keeps each account entirely within a fold. Every account appears in validation once, and each fit uses roughly 80% of the labeled rows. Grouping matches the replay setting, where accounts differ from those used for training. Stratification aims to distribute positive sessions while respecting those account boundaries.

Average precision measures how well the scores rank suspicious sessions under the observed imbalance. An all-normal prediction would already yield 95.8% accuracy, which would conceal failure to detect the positive class.

| Validation fold | Sessions | Positive sessions | Average precision |
|---|---|---|---|
| 1 | 3,151 | 173 | 0.8595 |
| 2 | 3,083 | 134 | 0.9603 |
| 3 | 3,070 | 117 | 0.8475 |
| 4 | 3,066 | 101 | 0.8622 |
| 5 | 2,998 | 121 | 0.9366 |
| Mean | | | **0.8932** |

The [evaluation report](reports/evaluation.md) includes precision–recall curves, fold performance figures, probability diagnostics, methodology, and limitations. Summary metrics are saved alongside it under `reports/`. Per-session held-out predictions are generated locally and Git-ignored.

![Average precision across validation folds](reports/figures/fold_average_precision.png)

These results estimate ranking performance for unseen accounts drawn from the same synthetic data distribution. Performance on the unlabeled replay set awaits the reviewers' labels. The part I am least confident about is generalization across suspicious accounts. Six accounts contribute 583 of the 646 positives, and major version is constant within each account, so the result may depend on which account behaviors and versions appear in validation. Score calibration and an operational alert threshold would also require validation.

### Retraining

Place `sessions_train.csv` in the repository root. Use these commands on macOS or Linux to inspect the folds and retrain.

```sh
.venv/bin/python -m session_risk.split
.venv/bin/python -m session_risk.train
```

The equivalent commands in Windows PowerShell use the interpreter under `Scripts`.

```powershell
.\.venv\Scripts\python.exe -m session_risk.split
.\.venv\Scripts\python.exe -m session_risk.train
```

The shared CSV loader validates IDs, duplicate sessions, and binary labels. The splitter reports the fold allocation counts. Training reports each fold's average precision, refits on all 15,368 labeled sessions, and saves `artifacts/session_risk.joblib`. It reloads a temporary artifact to verify matching probabilities before replacing the final model. Replay loads that pipeline once at startup and performs a scoring check before opening either output.

Run `make report` to regenerate the evaluation report and figures. This installs the additional pinned dependencies in `requirements-evaluation.txt`, reruns validation, and refits the final model. Override the labeled input using `make report TRAIN_INPUT="../review-data/sessions_train.csv"`. The replay environment uses `requirements.txt`.

## Architecture

Training and replay are separate CLI entry points connected by the saved model artifact. Training fits feature preprocessing and logistic regression together. Replay loads that fitted pipeline and reuses its transformations for inference.

### Offline training

```mermaid
flowchart LR
    T[sessions_train.csv] --> CV[Five-fold account-grouped validation]
    CV --> E[Evaluation metrics and figures]
    CV --> F[Refit pipeline on all labeled rows]
    F --> M[session_risk.joblib]
```

### Streaming inference

```mermaid
flowchart TD
    CSV[stream_sessions.csv] --> P[CSV producer thread]
    P --> Q[Bounded FIFO queue]
    Q --> V[Record validation]
    V -->|Valid row| C[Saved preprocessing and model inference]
    V -->|Malformed row| R[rejected.jsonl]
    M[session_risk.joblib] -->|Load once at startup| C
    C --> S[scores.csv]
```

The producer thread and consumer run in one Python process using the standard library's CSV reader, queue, and logging facilities. This keeps installation small and makes backpressure, ordering, and failure handling easy to exercise through a local replay. The model runs in the main thread, and the producer waits for capacity when the bounded FIFO queue fills. Scoring throughput is limited by one consumer.

Replay assumes one CSV record per physical line, matching the supplied file. The header must include the supplied stream columns, and file order defines arrival order. This lets the parser reject a broken CSV line and still read the following record. Multiline CSV fields would require a different framing strategy.

The following macOS or Linux command caps ingestion at 50 records per second with a one-record buffer.

```sh
.venv/bin/python -m session_risk.replay --queue-size 1 --rate 50
```

On Windows, use `.\.venv\Scripts\python.exe` as the interpreter. `--rate` caps ingestion in records per second and defaults to `0` for unthrottled replay. `--queue-size` defaults to `256`. The CLI also exposes `--input`, `--model`, `--output`, and `--dead-letter` for paths relative to the working directory. Run `python -m session_risk.replay --help` using the virtual environment's interpreter for all options.

Progress logs every 1,000 processed records and at completion report scored and rejected counts, throughput, mean and maximum latency from reading a row to writing it, and peak observed queue depth. Writes use normal file buffering, and both outputs are flushed on close.

| Situation | Behavior |
|---|---|
| Malformed CSV or wrong field count | Record the line and reason in the dead-letter file, then continue. |
| Missing ID, missing or invalid timestamp, malformed sensor JSON, or missing or invalid required number | Reject the row with its raw content and reason. Continue with the next row. |
| Blank battery level or sensor consistency | Use the trained imputer. A nonblank invalid or nonfinite value causes rejection. |
| Unfamiliar category, sensor, or permission name | Apply the fitted encoder or fixed feature schema and continue scoring. Sensor readings still need valid numeric statistics. |
| Missing or corrupt model | Exit with a clear error before opening either output. |
| Missing input or invalid CSV header | Exit before opening either output. |
| Consumer falls behind | Wait for queue capacity before reading another row. |
| Input, inference, or output failure | Stop the run with a nonzero exit status. A failed run can leave partial files. |
| End of file | Drain the queue and close both output files before reporting success. |
| Process crash | Recovery requires rerunning from the beginning. Queued work is lost, and a rerun replaces both output files. |

The eight supplied rejections comprise two missing timestamps, two truncated sensor payloads, and four invalid timing or retry values. Replay validates all supplied numeric columns, including fields excluded from modeling. Tests cover imputation reuse, malformed-row isolation, valid rows after failures, producer blocking at capacity, queue draining, startup model failures, and shutdown after a write failure with a full queue.

## Next steps

At 100× the volume, first measure arrival rate and inference throughput, then benchmark small scoring batches. If throughput or recovery needs exceed one process, use a durable broker with consumers that can scale independently. Preserve ordering where required and use session IDs to support idempotent writes.

Production would require input checkpoints, durable scored output, retry policies, model version tracking and rollback, and alerts for queue depth, latency, rejection rate, feature drift, and labeled performance.

Follow-up experiments include balanced class weights, sensor count versus per-sensor details, app major version, missing-value indicators, and log transforms. These comparisons are pending. Docker packaging is also a follow-up after the verified virtual environment setup.
