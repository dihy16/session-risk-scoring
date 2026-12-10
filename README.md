# Session risk scoring

A fault-tolerant machine learning pipeline for detecting suspicious mobile application sessions in a streaming environment.

The system uses a logistic regression model trained on features derived from sensor readings, application permissions, client metadata, connection timings, and temporal behavior.

At inference time, sessions are processed continuously through a producer–consumer architecture. A bounded queue provides backpressure when processing falls behind, while malformed records are isolated in a dead-letter log without interrupting the stream. Risk scores are emitted incrementally for downstream inspection and analysis.

## How to run

Prerequisites are Git, Python 3.11 with `venv` and `pip`, GNU Make, and internet access for setup. The environment was verified with Python 3.11.16 on Windows and Python 3.11.15 on Ubuntu 24.04.3 under WSL. Setup installs the pinned runtime dependencies from `requirements.txt` and uses the build dependency pinned in `pyproject.toml`.

### Ubuntu 24.04 prerequisites

Ubuntu 24.04 ships Python 3.12 by default. If Python 3.11 is missing, install the prerequisites and a separate Python 3.11 interpreter using the following commands. The package installation requires sudo access. [Ubuntu Python package](https://packages.ubuntu.com/noble/python3), [uv installation](https://docs.astral.sh/uv/getting-started/installation/), [uv Python installation](https://docs.astral.sh/uv/guides/install-python/)

```sh
sudo apt-get update
sudo apt-get install -y git make curl ca-certificates
curl -LsSf https://astral.sh/uv/install.sh | sh
"$HOME/.local/bin/uv" python install 3.11
"$HOME/.local/bin/python3.11" --version
```

### Setup and replay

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

Replay saves progress in `outputs/replay.sqlite3` using Python's built-in SQLite support. If interrupted, rerun `make replay` with the same input, model, and state file to resume. For a different input/model or an intentional fresh run, choose a new state file with `make replay STATE="outputs/another-run.sqlite3"`. No database service is required.

Reporting tests run when the optional plotting dependencies are installed. To include them, run `python -m pip install -r requirements-evaluation.txt` using the virtual environment's interpreter, then `make test`. The test runner marks them as skipped when those dependencies are absent.

### Optional Docker execution

Docker packages the application, pinned dependencies, and fitted model. Input data, SQLite recovery state, and outputs stay on the host. This path requires Docker Engine or Docker Desktop running Linux containers, but does not require a host Python installation. Install Docker using the [official instructions](https://docs.docker.com/get-started/get-docker/). On Linux with Docker Engine installed, start its service with `sudo systemctl start docker`; Docker Desktop users can run `docker desktop start`. Confirm the engine is available with `docker info`.

On Linux/macOS/Ubuntu WSL, use GNU Make and `realpath` (GNU coreutils where needed), then run from the repository root:

```sh
make docker-build
make docker-run
make docker-verify
```

Use `INPUT="../review-data/stream_sessions.csv"` to override the input and `IMAGE=session-risk:review` to override the image tag. The Make commands run with the host UID/GID so output ownership is preserved on Linux. The input mount is read-only; verification also mounts outputs read-only. The Docker build context excludes datasets, reports, notebooks, local notes, and Git metadata. The base-image digest is pinned in Dockerfile; the resolved runtime is Python 3.11.18 on Debian bookworm.

Native Windows PowerShell can run the same image directly without the POSIX Make targets:

```powershell
docker desktop start
docker build -t session-risk:local .
$dockerInput = (Resolve-Path .\stream_sessions.csv).Path
$dockerOutputs = (New-Item -ItemType Directory -Force -Path outputs).FullName
docker run --rm --mount "type=bind,source=$dockerInput,target=/app/stream_sessions.csv,readonly" --mount "type=bind,source=$dockerOutputs,target=/app/outputs" session-risk:local
docker run --rm --mount "type=bind,source=$dockerInput,target=/app/stream_sessions.csv,readonly" --mount "type=bind,source=$dockerOutputs,target=/app/outputs,readonly" session-risk:local python -m session_risk.verify
```

Both methods produce the same score/dead-letter schemas and persist `outputs/replay.sqlite3` on the host. Reusing that state resumes the same input/model; a different run needs a new state filename, supplied by overriding the container command with `python -m session_risk.replay --state outputs/another-run.sqlite3`. The virtualenv workflow remains available. Docker Compose and external services are unnecessary.

### Automated checks

The `Submission checks` GitHub Actions workflow has independent Ubuntu 24.04 jobs for Python tests/replay and Docker replay/verification. It runs on pushes to `main`, pull requests, and manual dispatch. Python checks install the optional evaluation dependencies so reporting tests also run. Both jobs use `tests/fixtures/stream_smoke.csv`, assert three scored and two rejected records, and check saved-model batch parity. The fixture is synthetic; reviewer datasets and per-session outputs are never published. Full supplied-data acceptance remains a local check.

Setup uses `python3.11` on macOS and Linux and `python` on Windows. If Python 3.11 has a different executable name, use `make setup PYTHON=python3`, replacing `python3` as needed. Run all commands from the repository root. Make invokes the virtual environment's interpreter directly.

For the Ubuntu installation above, use `make setup PYTHON="$HOME/.local/bin/python3.11"` for the setup step. That interpreter includes virtual environment and pip support. If an existing system Python reports `ensurepip is not available`, install the matching `python3.11-venv` package from the repository that provided that interpreter, or use the installation above. Use separate checkouts and virtual environments for Windows and Ubuntu WSL, since their `.venv` interpreter paths differ.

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
| `outputs/replay.sqlite3` | Authoritative committed results, input/model identities, and the processing checkpoint |

The risk score is the model's class-1 probability in `[0, 1]`, with larger values indicating greater suspicion. Replay emits scores directly without applying a classification threshold. Logs go to standard error, including warnings for rejected rows and a final count of `processed=4430 scored=4422 rejected=8`.

Verification checks complete record accounting, unique session IDs, score range and order, the raw rejected records and their reasons, and agreement with batch predictions from the saved model (`rtol=1e-7`, `atol=1e-10`). It exits with a nonzero status when a check fails. Counts are derived from the input so the command also works with other stream files. Verification uses the same record validation rules as replay and loads the valid sessions into memory for the batch comparison.

### Successful run example

The earlier clean Ubuntu verification run produced the following messages for the supplied stream. That run used the earlier 15-test revision. Throughput and latency vary by machine.

```text
INFO Complete processed=4430 scored=4422 rejected=8 throughput=226.4 rows/s mean_latency=1103.76 ms max_latency=1317.58 ms peak_queue_depth=256
Input records accounted for: 4430
Scored sessions: 4422
Rejected sessions: 8
All risk scores finite and within [0, 1]
Input ordering preserved, with unique session IDs and complete record accounting
Dead-letter records and reasons match input validation
Streaming and batch predictions match (rtol=1e-7, atol=1e-10)
All acceptance checks passed.
```

Each successful run closes both output files before reporting completion. With recovery enabled, reruns rebuild these exports from committed SQLite results and process only uncommitted records. Setup and full replay were previously verified in fresh local clones on Windows and Ubuntu WSL with isolated virtual environments and the input CSV outside the checkout. The earlier Windows verification also confirmed that a missing model preserved existing output files.

### Latest verification results

The latest Windows regression run on 2026-12-10 used the Docker/CI implementation based on revision `d6fac0c`, Python 3.11.16, the existing project virtual environment, and the optional evaluation dependencies. All **78 tests passed**, with no skips. The preceding dependency check reported no broken requirements. Tests cover data validation, account-disjoint folds, feature extraction and imputation, causal account history, experiment configurations, report consistency, cached-prediction provenance, preservation of maintained Markdown, replay failure handling, output acceptance checks, and SQLite crash recovery. Recovery tests use hard subprocess exits before/after commits and between export replacements, plus storage/export failures, changed input/model identities, deduplication, and completed-run resume.

Full replay on the same revision processed **4,430 records**, producing **4,422 scores and eight rejections**. Output verification passed complete record accounting, unique session IDs, input order, finite scores in `[0, 1]`, matching dead-letter records and reasons, and agreement with saved-model batch predictions (`rtol=1e-7`, `atol=1e-10`). This confirms pipeline execution and output correctness; the unlabeled stream cannot establish model accuracy.

Full-data recovery verification forced a hard process exit after 1,000 committed records. Restart resumed at CSV line 1,002 and finished with 4,430 unique stored source lines, 4,422 scores, and eight rejections. Export verification and batch parity passed. A further completed-run restart reported `resumed=4430` and rebuilt exports without processing its sessions again. The model artifact was unchanged.

The analysis refactor was also checked by rerunning all 40 cross-validation fits across configuration selection, sensor ablation, telemetry history, and string-feature ablation, plus the score-history calculation. Numerical results matched the published summaries; maintained Markdown, published reports, and the deployed model artifact were preserved. Validation outputs were written separately under the local `outputs/` directory.

The earlier clean Ubuntu 24.04.3 WSL verification used Python 3.11.15 and a revision with 15 tests. Current clean-container verification uses Python 3.11.18 on Debian bookworm: all 78 tests passed with optional evaluation dependencies, and full Docker replay produced 4,422 scores and eight rejections. Native PowerShell Docker commands and WSL Make targets also passed the synthetic fixture, including a path with spaces, an input outside the checkout, host output ownership, and missing-input failure. The GitHub Actions workflow provides ongoing Ubuntu Python and Docker checks; hosted-run results are separate from these local checks.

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
| `client_ua` | Parse app major version across formatting variants for the controlled comparison. Validation favored removing it. Keep the structured OS and build-channel fields, which matched their parsed client values in the EDA. Full versions are strongly associated with accounts and are excluded. |
| Structured fields | Keep eleven numeric timing, count, and ratio fields, plus connection type, OS family, and build channel. Normalize categorical case and whitespace. |

Both IDs and the `noise_*` columns are excluded from model features. The supplied `hour_of_day` differs from the timestamp's UTC hour, and its semantics remain unclear, so the model uses timestamp-derived time features. The EDA's implied hour offsets describe a discrepancy whose cause is uncertain.

Supported sensor and permission names form a fixed feature schema. Unfamiliar names still contribute to their total counts. Unseen categorical values are accepted by the one-hot encoder. When a sensor did not report, its statistics stay missing until imputation and its presence flag stays zero.

Numeric features use median imputation followed by standard scaling. Unknown presence flags use the most frequent training value. Entirely missing numeric or flag columns use zero. The complete preprocessing and classifier pipeline is fitted independently on each fold's training rows, and validation reuses those learned values. The final artifact keeps all of these fitted transformations together.

### Evaluation and uncertainty

Five-fold `StratifiedGroupKFold` with shuffling disabled keeps each account entirely within a fold. Every account appears in validation once, and each fit uses roughly 80% of the labeled rows. Grouping matches the replay setting, where accounts differ from those used for training. Stratification aims to distribute positive sessions while respecting those account boundaries.

Average precision measures how well the scores rank suspicious sessions under the observed imbalance. An all-normal prediction would already yield 95.8% accuracy, which would conceal failure to detect the positive class.

| Validation fold | Sessions | Positive sessions | Average precision |
|---|---|---|---|
| 1 | 3,151 | 173 | 0.8978 |
| 2 | 3,083 | 134 | 0.9619 |
| 3 | 3,070 | 117 | 0.8715 |
| 4 | 3,066 | 101 | 0.8592 |
| 5 | 2,998 | 121 | 0.9373 |
| Mean | | | **0.9055** |

The table describes the selected configuration. Controlled comparisons used a predeclared rule requiring an AP gain of at least 0.005 and improvements on at least three folds. Removing app major version met that rule, improving mean AP from 0.8932 to 0.9055 across four folds. The selected model keeps per-sensor details and default class weights.

| Experiment | Mean AP | AP difference from baseline | Improved folds |
|---|---|---|---|
| Original baseline | 0.8932 | 0.0000 | 0 |
| Remove app major version | **0.9055** | **+0.0123** | **4** |
| Sensor count alone | 0.8594 | -0.0338 | 0 |
| Balanced class weights | 0.8878 | -0.0054 | 1 |
| Missing-value indicators | 0.8967 | +0.0035 | 5 |

Missing-value indicators improved every fold but fell below the predeclared mean-gain tolerance. One individual change qualified, so the rule selected it directly. The [experiment report](reports/experiments/evaluation.md) records all 25 fits, paired fold differences, probability diagnostics, configurations, and comparison figures.

The [evaluation report](reports/evaluation.md) includes precision–recall curves, fold performance figures, probability diagnostics, methodology, and limitations. Summary metrics are saved alongside it under `reports/`. Per-session held-out predictions are generated locally and Git-ignored.

![Average precision across validation folds](reports/figures/fold_average_precision.png)

**Expected performance on unseen data.** For new accounts from the same synthetic population and time period, with a similar positive prevalence and mix of account behavior, my working expectation for the deployed stateless model is **average precision around 0.90**. The supporting grouped-validation results are mean fold AP 0.9055, pooled AP 0.9095, and individual fold AP from 0.8592 to 0.9619. The fold range describes observed variation; it is not a prediction interval for future performance. The configuration was selected using these same folds, so the expectation may be optimistic and requires confirmation on independent accounts.

This overall expectation does not describe isolated suspicious activity equally well. Outside the six dominant positive accounts, pooled AP is 0.1237 at 0.43% positive prevalence. Performance will depend on how frequently those isolated positives occur in unseen data. Six accounts contribute 583 of the 646 training positives, making generalization across suspicious accounts the least certain part of the result. Later time periods and real-world populations have not been evaluated. The unlabeled replay data verifies inference behavior but cannot establish predictive performance without labels. Score calibration and precision/recall at an operational alert threshold also require further validation.

The [sensor subgroup analysis](reports/subgroups/sensor_analysis.md) separates the dominant six accounts from the remaining 134. On the remaining accounts, the selected model has pooled AP of 0.1237 at 0.43% positive prevalence. The one-sensor positive examples all belong to the dominant accounts, although the broader sensor-count relationship persists outside them. Removing the explicit count while retaining per-sensor flags and statistics changes remaining-account pooled AP to 0.1220. This measures the count's added value within the existing representation. The EDA notebook includes the subgroup rate plots and sample sizes.

Run `make sensor-analysis` after `make experiments` to reproduce this diagnostic. It checks the reference predictions against input identity and fold assignments, fits five count-ablation models, and saves aggregate reports under `reports/subgroups/`. Per-session predictions stay local under `outputs/sensor_analysis/`.

The [account history experiment](reports/history/history_analysis.md) tests fixed 30% blends of the current score with the account's previous mean or exponentially weighted score. History uses strictly earlier timestamps and saved account-disjoint predictions. Mean history raises overall pooled AP from 0.9095 to 0.9272, but lowers remaining-account AP from 0.1237 to 0.1033; exponential history lowers it to 0.0903. Both variants reduce remaining-account AP in all five folds. The deployed pipeline retains stateless scoring because the aggregate improvement comes with worse detection ranking for isolated suspicious sessions. These are exploratory results from the existing evaluation folds.

Run `make history-analysis` after `make experiments` to reproduce the comparison. Aggregate metrics, first-five-session and cold-start results, and a fold figure are saved under `reports/history/`. Per-session outputs remain local under `outputs/history_analysis/`.

The [raw telemetry history experiment (E3)](reports/telemetry/history_analysis.md) adds ten causal numeric features covering prior session count, time since last session, one-hour/24-hour frequency, and historical means and deviations for handshake time, retries, and sensor consistency. Five fresh pipelines use the same folds and model settings, with fold-fitted imputation and scaling. Overall pooled AP rises to 0.9442; remaining-account AP rises slightly to 0.1260, improving in three of five folds. Cold-start AP drops from 1.0000 to 0.9583 across just six positives, and cold-start probability errors worsen. Overall Brier score improves from 0.0097 to 0.0067. These exploratory gains warrant further validation before adding state to deployment.

Reproduce E0–E3 together with `make telemetry-analysis` after `make experiments`. Aggregate reports and figures are saved under `reports/telemetry/`; per-session outputs remain local under `outputs/telemetry_analysis/`. The deployed model retains stateless scoring. Recovery persists processing progress and results; it does not add account-history features to inference. This completes the planned substantial modeling experiments; remaining work focuses on reproducibility and engineering quality, with account-history inference and account-level alerts deferred.

The [structured-only baseline](reports/string_ablation/comparison.md) tests the combined value of the retained string-derived features. Removing all features derived from the four string columns lowers pooled AP from 0.9095 to 0.8693 overall and from 0.1237 to 0.0533 on remaining accounts. The selected model wins in all five folds within each of the three account subgroups; Brier score and log loss also improve. This supports retaining the current feature engineering. App version is already excluded from the selected model, so the comparison adds no evidence for retaining it. Reproduce with `make string-ablation` after `make experiments`; aggregate reports are under `reports/string_ablation/` and per-session predictions stay local under `outputs/string_ablation/`.

### Retraining

Place `sessions_train.csv` in the repository root. Use these commands on macOS or Linux to inspect the folds and retrain.

```sh
.venv/bin/python -m session_risk.split
.venv/bin/python -m session_risk.train --config artifacts/model_config.json
```

The equivalent commands in Windows PowerShell use the interpreter under `Scripts`.

```powershell
.\.venv\Scripts\python.exe -m session_risk.split
.\.venv\Scripts\python.exe -m session_risk.train --config artifacts/model_config.json
```

The shared CSV loader validates IDs, duplicate sessions, and binary labels. The splitter reports the fold allocation counts. Training reports each fold's average precision, refits on all 15,368 labeled sessions, and saves `artifacts/session_risk.joblib`. It reloads a temporary artifact to verify matching probabilities before replacing the final model. Replay loads that pipeline once at startup and performs a scoring check before opening either output.

Run `make report` to regenerate evaluation metrics and figures. This installs the additional pinned dependencies in `requirements-evaluation.txt`, reruns validation, and refits the final model. Override the labeled input using `make report TRAIN_INPUT="../review-data/sessions_train.csv"`. The replay environment uses `requirements.txt`.

Run `make experiments` to repeat all controlled comparisons and configuration selection. The input override is `TRAIN_INPUT`, as for reporting. `artifacts/model_config.json` records the selected feature and class-weight settings. The training CLI uses the original baseline when `--config` is omitted. Experiment predictions remain local under `outputs/experiments/`, and published experiment folders contain summaries and figures.

Markdown files under `reports/` contain maintained explanations of the recorded experiments. Analysis commands regenerate CSV/JSON evidence and figures, and preserve those documents. Review the interpretations manually when changing data or settings; rerunning an experiment does not update its written conclusions. The individual sensor, history, and string-analysis CLIs also accept `--local-dir` to redirect per-session predictions for isolated runs.

## Architecture

Training and replay are separate CLI entry points connected by the saved model artifact. Training fits feature preprocessing and logistic regression together. Replay loads that fitted pipeline and reuses its transformations for inference.

The package root contains data loading, feature extraction, splitting, training, replay, recovery, and verification. Offline experiments live under `session_risk.analysis`: `evaluation` supplies shared metrics, reference validation, and numerical exports; `experiments` compares model settings; `history` contains both causal history methods and their runner; `sensors` and `strings` handle their respective ablations. Existing Make targets invoke these modules. Replay uses the core package without importing plotting code.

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
    V -->|Malformed row| D[SQLite result and checkpoint transaction]
    M[session_risk.joblib] -->|Load once at startup| C
    C --> D
    D --> E[Rebuild committed snapshots]
    E --> S[scores.csv]
    E --> R[rejected.jsonl]
    D -->|Resume next uncommitted line| P
```

The producer thread and consumer run in one Python process using the standard library's CSV reader, queue, and logging facilities. This keeps installation small and makes backpressure, ordering, and failure handling easy to exercise through a local replay. The model runs in the main thread, and the producer waits for capacity when the bounded FIFO queue fills. Scoring throughput is limited by one consumer.

Replay assumes one CSV record per physical line, matching the supplied file. The header must include the supplied stream columns, and file order defines arrival order. This lets the parser reject a broken CSV line and still read the following record. Multiline CSV fields would require a different framing strategy.

The following macOS or Linux command caps ingestion at 50 records per second with a one-record buffer.

```sh
.venv/bin/python -m session_risk.replay --queue-size 1 --rate 50
```

On Windows, use `.\.venv\Scripts\python.exe` as the interpreter. `--rate` caps ingestion in records per second and defaults to `0` for unthrottled replay. `--queue-size` defaults to `256`. The CLI also exposes `--input`, `--model`, `--output`, `--dead-letter`, `--state`, and `--export-every` for paths and export frequency. Run `python -m session_risk.replay --help` using the virtual environment's interpreter for all options.

Progress logs every 1,000 processed records and at completion report total scored/rejected counts, resumed record count, throughput, latency, and peak queue depth. Throughput and latency describe newly processed records; durable-mode latency runs from reading a row through committing its result.

### Crash recovery and exports

The CLI defaults to SQLite state at `outputs/replay.sqlite3`. The database is bound to SHA-256 hashes of the full input and model artifact, plus a recovery-contract version. A mismatch stops replay before modifying exports. Filenames can change if the bytes are identical. Keep input and model files immutable during replay; their hashes are checked again before marking processing complete.

The ordered consumer commits one score or rejection and its source-line checkpoint in the same transaction. A unique `(run_id, line_number)` key prevents duplicate stored results. Only a consecutive completed line advances the checkpoint. Repeating an identical stored result is harmless; a conflicting retry is an error. SQLite uses a rollback journal and synchronous writes, with one replay owning the state database exclusively until it closes. Store it on a local filesystem supporting SQLite locking and synchronization, and keep its journal with it after a crash. [SQLite atomic commits](https://www.sqlite.org/atomiccommit.html)

On restart, replay validates state identities and checkpoint consistency, scans past committed physical lines without parsing or scoring them, and resumes ingestion at the next line. Hashing and prefix scanning still read the file, so restart is not constant-time. Prefetched work that was not committed may be processed again. This provides **at-least-once processing with deduplicated durable results**, rather than a guarantee that inference executes only once.

CSV and JSONL are derived snapshots. Both refresh at startup, after every 100 newly committed records by default, and at normal EOF. `--export-every 1` refreshes after each record. Exports are built in reserved sibling `.replay-tmp` files, flushed and synchronized, then individually replaced. A crash can leave snapshots behind the database or interrupt replacement between the two files. Restart rebuilds both from SQLite and overwrites incomplete temporary files. The pair is not atomically published together; use exports after successful replay/verification for a consistent completed result. Only one replay should write a given output pair, even when using different state files.

A database or export failure stops processing with a nonzero exit; it never becomes a dead-letter record. Retrying with the same state retains all committed results and repairs exports. An already completed run rebuilds outputs without processing its sessions again. A new run uses a new `--state` filename. Changes to scoring/validation semantics require a recovery-contract version change before reusing this mechanism.

For the original direct-file mode, use `python -m session_risk.replay --no-state` with the virtual environment's interpreter. That mode replaces outputs and restarts from the beginning. The Python `run_replay` API preserves this behavior when `state_path` is omitted; pass a path to enable recovery. Queue backpressure, validation, output schemas, and verification rules are shared by both modes.

| Situation | Behavior |
|---|---|
| Malformed CSV or wrong field count | Record the line and reason in the dead-letter file, then continue. |
| Missing ID, missing or invalid timestamp, malformed sensor JSON, or missing or invalid required number | Reject the row with its raw content and reason. Continue with the next row. |
| Blank battery level or sensor consistency | Use the trained imputer. A nonblank invalid or nonfinite value causes rejection. |
| Unfamiliar category, sensor, or permission name | Apply the fitted encoder or fixed feature schema and continue scoring. Sensor readings still need valid numeric statistics. |
| Missing or corrupt model | Exit with a clear error before opening either output. |
| Missing input or invalid CSV header | Exit before opening either output. |
| Consumer falls behind | Wait for queue capacity before reading another row. |
| Input, inference, database, or export failure | Stop with a nonzero exit. Durable results survive; rerunning repairs snapshots and resumes uncommitted work. |
| End of file | Drain the queue, mark processing complete, rebuild and close both exports before reporting success. |
| Process crash | Rerun with the same input, model, and SQLite state. Resume after the committed checkpoint; queued/uncommitted work may be retried. |
| Changed input/model, incompatible or corrupt state, or another writer using that state | Fail before modifying exports. Use a separate state file for a different run. |

The eight supplied rejections comprise two missing timestamps, two truncated sensor payloads, and four invalid timing or retry values. Replay validates all supplied numeric columns, including fields excluded from modeling. Tests cover imputation reuse, malformed-row isolation, valid rows after failures, producer blocking at capacity, queue draining, startup model failures, and shutdown after a write failure with a full queue.

## Next steps

At 100× the volume, first measure arrival rate and inference throughput, then benchmark small scoring batches. If throughput or recovery needs exceed one process, use a durable broker with consumers that can scale independently. Preserve ordering where required and use session IDs to support idempotent writes.

Local checkpoints and durable results are implemented for immutable CSV replay. Production would additionally require resilient shared storage, idempotent downstream delivery, retry policies, model version tracking and rollback, and alerts for queue depth, latency, rejection rate, feature drift, and labeled performance.

The initial comparisons of balanced class weights, sensor detail, app major version, and missing-value indicators are complete. Log transforms and validation on additional accounts remain follow-up work. Docker packaging is available as an optional execution method.
