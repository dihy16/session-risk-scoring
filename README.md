# Session risk scoring

Replay mobile sessions from a CSV and score their risk with a fitted scikit-learn pipeline. Replay preserves input order and records malformed sessions separately so the following sessions still get scored.

## How to run

Install Python 3.11 and GNU Make. The setup was tested with Python 3.11.16 and needs internet access to install the pinned dependencies.

In a fresh clone, place your supplied `stream_sessions.csv` in the repository root, then run:

```sh
make setup
make test
make replay
```

`make setup` creates `.venv` and installs the package with the versions in `requirements.txt`. It uses `python3.11` on macOS and Linux and `python` on Windows. Set `PYTHON` to your Python 3.11 executable if you use another name, for example `make setup PYTHON=python3`.

To keep the CSV elsewhere, run `make replay INPUT="/path/to/stream_sessions.csv"` with your file path. Replay loads the committed artifact from `artifacts/session_risk.joblib`.

For the supplied 4,430 sessions, expect 4,422 risk scores in `outputs/scores.csv` and eight rejected records in `outputs/rejected.jsonl`. The completion log reports the counts, throughput, latency from read to write, and peak observed queue depth. Each rerun replaces the output files.

## Model

The baseline uses L2-regularized logistic regression. It encodes the timestamp as cyclical UTC hour features and a weekday category. The sensor payload contributes a sensor count, presence flags, and each known sensor's mean, variance, and sample count. The permission list contributes a count and presence flags. The client string contributes the app's major version, while OS and release channel come from the corresponding structured fields. The preprocessing pipeline fills missing numeric values with training medians before scaling and one-hot encodes categorical values.

Five-fold stratified cross-validation kept each account entirely in one fold. This evaluates how well scores rank sessions from unseen accounts. With only 4.2% positive sessions, we measured average precision. The mean was **0.8932**, with fold scores of 0.8595, 0.9603, 0.8475, 0.8622, and 0.9366. This is our estimate on held-out training accounts. The main uncertainty is that six accounts contribute 583 of the 646 positives, so performance may change if suspicious behavior or app versions differ on new accounts.

The training command, `python -m session_risk.train` from inside the virtual environment with `sessions_train.csv` at the repository root, evaluates the folds and then refits the pipeline on all 15,368 labeled sessions. It saves the fitted preprocessing and classifier together in the Joblib artifact.

## Replay pipeline

```mermaid
flowchart LR
    CSV[stream_sessions.csv] --> P[CSV producer thread]
    P --> Q[Bounded FIFO queue]
    Q --> C[Validation and scoring consumer]
    M[Saved model] --> C
    C -->|Scoreable row| S[scores.csv]
    C -->|Malformed row| R[rejected.jsonl]
```

The producer reads one physical CSV line per session. The queue holds up to 256 records by default. When the consumer falls behind, the producer waits for a free slot before reading another line. A single consumer preserves file order and keeps model loading and failure handling in one process. The trade-off is that scoring throughput is limited by one consumer, and a process crash loses progress. A rerun starts at the beginning of the file.

| Situation | Behavior |
|---|---|
| Malformed row | Record the CSV line, session ID when available, rejection reason, and raw row. Continue processing. |
| Blank battery level or sensor consistency | Use the trained imputer. |
| Missing or corrupt model | Exit with a clear error before opening either output. |
| Input, inference, or output failure | Stop the run with a nonzero exit status. A failed run can leave partial files. |
| End of file | Drain the queue and close both output files before reporting success. |

At 100× the volume, benchmark single-row inference and try scoring small batches while preserving order. A production deployment would also need durable input with checkpoints, idempotent output for retries, versioned model artifacts, and alerts for queue depth, latency, rejection rate, and drift.
