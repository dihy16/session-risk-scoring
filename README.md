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

Upgrading from the earlier stateless model requires a fresh recovery database, for example `make replay STATE="outputs/e3-replay.sqlite3"`. E3 and recovery contract 2 preserve per-account telemetry alongside each score; old states and predictions are intentionally not migrated into the new model.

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

The E3 implementation at `6385138` passed all 84 tests on Windows (Python 3.11.16) and in the clean Debian bookworm container (Python 3.11.18), with optional evaluation dependencies and no skips. Checks include shared-engine parity, explicit-history input validation, late-event rejection, transactional history recovery, and history-count integrity. Both hosted Ubuntu jobs passed for that revision; the workflow reruns the complete suite for subsequent pushes.

The SQLite-backed LRU extension at `192acaa` passed all 93 tests on Windows and in the Debian container, including reporting tests with the pinned evaluation dependencies and no skips. Additional checks cover LRU ordering, reloading evicted histories, rejected/uncommitted candidates, failed reload transactions, hard crashes before and after commit following eviction, prediction parity, cache bounds, and unchanged offline/direct-file behavior. The capacity benchmark publishes measured full-stream results under [reports/cache](reports/cache/benchmark.md).

The performance extension passes **all 104 tests** in Linux Docker with pinned evaluation dependencies and no skips. Windows passed the 103-test suite plus the final added benchmark and strengthened queue/deduplication checks. Full-stream checks include four baseline trials and 20 optimized trials (five warmups, 15 measured runs): every run produced 4,422 scores/eight rejections with prediction parity. New tests cover speculative batch history, batch failures, crash recovery within a batch, interrupted append repair, bounded collection waits, and aggregate metrics.

Full E3 replay on Windows and in Docker processed **4,430 records**, producing **4,422 scores and eight rejections**. Verification passed complete accounting, unique IDs, input order, finite probabilities, matching rejections, and agreement with chronologically constructed batch predictions (`rtol=1e-7`, `atol=1e-10`). This verifies execution and output correctness; the unlabeled stream cannot establish predictive accuracy.

Full-data E3 recovery verification forced a hard exit after 1,000 committed records. Restart resumed at line 1,002 and ultimately stored 4,430 unique source lines, 4,422 scores, and eight rejections. Account snapshots accounted for exactly 4,422 accepted observations. Export verification and batch parity passed; a completed-run restart reported `resumed=4430` without processing sessions or advancing history again. The E3 artifact remained unchanged during these checks.

Before E3 promotion, the analysis refactor reproduced all 40 cross-validation fits across configuration selection, sensor ablation, telemetry history, and string-feature ablation, plus risk aggregation. E3 promotion then independently reproduced its five-fold results and refitted the deployment artifact. Per-session validation outputs remain local under `outputs/`.

The earlier clean Ubuntu 24.04.3 WSL verification used Python 3.11.15 and a 15-test revision; the current clean-container check covers all 104 tests. Docker packaging checks exercised native PowerShell commands and WSL Make targets, including a path with spaces, an input outside the checkout, host output ownership, and missing-input failure. Hosted Ubuntu checks remain separate from these local results.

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

The deployed E3 model is L2-regularized logistic regression with session features and ten causal account-history features. It uses `C=1.0`, the `lbfgs` solver, `max_iter=1000`, and default class weights. App major version remains excluded.

| Input | Transformation and reason |
|---|---|
| `event_ts` | Parse timezone-aware timestamps into UTC. Sine and cosine of UTC hour preserve the daily cycle, and weekday is categorical. |
| `sensor_payload` | Parse JSON into a sensor count and presence, mean, variance, and sample-count features for eight supported sensors. These capture sensor availability and reading patterns. |
| `granted_permissions` | Normalize case and whitespace, split on semicolons, and deduplicate. Keep the total count and presence flags for ten supported permissions to describe access available to the app. |
| `client_ua` | Parse app major version across formatting variants for the controlled comparison. Validation favored removing it. Keep the structured OS and build-channel fields, which matched their parsed client values in the EDA. Full versions are strongly associated with accounts and are excluded. |
| Structured fields | Keep eleven numeric timing, count, and ratio fields, plus connection type, OS family, and build channel. Normalize categorical case and whitespace. |
| Earlier account telemetry | Previous session count, time since the last session, counts in the previous hour/24 hours, and historical means/current deviations for handshake time, retries, and sensor consistency. Only strictly earlier accepted sessions contribute; neither labels nor past risk scores are used. |

Both IDs and the `noise_*` columns are excluded from model features. The supplied `hour_of_day` differs from the timestamp's UTC hour, and its semantics remain unclear, so the model uses timestamp-derived time features. The EDA's implied hour offsets describe a discrepancy whose cause is uncertain.

Supported sensor and permission names form a fixed feature schema. Unfamiliar names still contribute to their total counts. Unseen categorical values are accepted by the one-hot encoder. When a sensor did not report, its statistics stay missing until imputation and its presence flag stays zero.

Numeric features use median imputation followed by standard scaling. Unknown presence flags use the most frequent training value. Entirely missing numeric or flag columns use zero. The complete preprocessing and classifier pipeline is fitted independently on each fold's training rows, and validation reuses those learned values. The final artifact keeps all of these fitted transformations together.

Training and replay use the same telemetry engine. New accounts have zero prior counts and missing historical means/deviations/elapsed time, filled by the trained imputer. Equal-timestamp sessions share the same strictly prior history; their observations remain pending until time advances. Means skip missing readings, and frequency windows include their lower boundary and exclude the current timestamp. SQLite commits the accepted session's account state with its score and checkpoint; rejected records never advance history.

### Evaluation and uncertainty

Five-fold `StratifiedGroupKFold` with shuffling disabled keeps each account entirely within a fold. Every account appears in validation once, and each fit uses roughly 80% of the labeled rows. Grouping matches the replay setting, where accounts differ from those used for training. Stratification aims to distribute positive sessions while respecting those account boundaries.

Average precision measures how well the scores rank suspicious sessions under the observed imbalance. An all-normal prediction would already yield 95.8% accuracy, which would conceal failure to detect the positive class.

| Validation fold | Sessions | Positive sessions | Average precision |
|---|---|---|---|
| 1 | 3,151 | 173 | 0.9559 |
| 2 | 3,083 | 134 | 0.9706 |
| 3 | 3,070 | 117 | 0.9274 |
| 4 | 3,066 | 101 | 0.8937 |
| 5 | 2,998 | 121 | 0.9597 |
| Mean | | | **0.9415** |

The fold table describes deployed E3. The earlier stateless comparisons below used a predeclared rule requiring an AP gain of at least 0.005 and improvements on at least three folds. Removing app major version met that rule, improving mean AP from 0.8932 to 0.9055 across four folds. E3 then added telemetry history to that reference, improving mean AP to 0.9415 across all five folds. Per-sensor details and default class weights are retained.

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

**Expected performance on unseen data.** For new accounts from the same synthetic population and time period, with a similar positive prevalence, account mix, and complete chronological history, the working expectation for E3 is **average precision around 0.94**. Supporting results are mean fold AP 0.9415, pooled AP 0.9442, and individual fold AP from 0.8937 to 0.9706. The fold range is observed variation, not a future-performance interval. The same folds informed model selection, so this expectation may be optimistic and needs confirmation on independent accounts.

This overall expectation does not describe isolated suspicious activity equally well. Outside the six dominant accounts, pooled AP is 0.1260 at 0.43% positive prevalence, only slightly above the stateless reference's 0.1237. Those folds improve in three of five cases. Cold-start AP drops from 1.0000 to 0.9583 across six positives in 140 first sessions, with worse cold-start probability errors. E3 is deployed for its larger overall gain while accepting these limitations. Six accounts contribute 583 of 646 training positives, so generalization to other suspicious accounts remains the least certain result. Later periods, real-world populations, operational thresholds, and independent calibration have not been evaluated. Unlabeled replay verifies execution rather than predictive accuracy.

The historical [sensor subgroup analysis](reports/subgroups/sensor_analysis.md) separates the dominant six accounts from the remaining 134. Its stateless reference has remaining-account pooled AP 0.1237 at 0.43% prevalence. The one-sensor positives all belong to the dominant accounts, although the broader sensor-count relationship persists outside them. Removing only the explicit count changes that reference AP to 0.1220. This diagnostic predates E3; the EDA notebook includes its rate plots and sample sizes.

Run `make sensor-analysis` after `make experiments` to reproduce this diagnostic. It checks the reference predictions against input identity and fold assignments, fits five count-ablation models, and saves aggregate reports under `reports/subgroups/`. Per-session predictions stay local under `outputs/sensor_analysis/`.

The [risk-aggregation experiment](reports/history/history_analysis.md) tests fixed 30% blends of stateless scores with previous mean or exponentially weighted scores. Mean history raises overall pooled AP from 0.9095 to 0.9272 but lowers remaining-account AP to 0.1033; exponential history lowers it to 0.0903. Both hurt remaining-account AP in all five folds and remain excluded. Deployed E3 instead learns from raw telemetry history, without blending previous risk scores.

Run `make history-analysis` after `make experiments` to reproduce the comparison. Aggregate metrics, first-five-session and cold-start results, and a fold figure are saved under `reports/history/`. Per-session outputs remain local under `outputs/history_analysis/`.

The [E3 comparison](reports/telemetry/history_analysis.md) records the evidence for the deployed telemetry model. Overall pooled AP rises to 0.9442 and Brier improves from 0.0097 to 0.0067, alongside the subgroup and cold-start trade-offs above. The deployed artifact is refitted on all labeled sessions; held-out evaluation reproduced the original E3 experiment.

Reproduce E0–E3 with `make telemetry-analysis` after `make experiments`. Aggregate reports and figures are under `reports/telemetry/`; per-session outputs remain local under `outputs/telemetry_analysis/`. The historical reference is read from the experiment manifest independently of the deployment configuration, so rerunning a diagnostic does not replace E3. Further modeling and account-level alerting remain deferred.

The historical [structured-only baseline](reports/string_ablation/comparison.md) isolates the string-derived features before adding E3 history. Removing them lowers stateless pooled AP from 0.9095 to 0.8693 overall and from 0.1237 to 0.0533 on remaining accounts. The richer stateless reference wins in every fold/subgroup, supporting retention of those features. App version is excluded from both. Reproduce with `make string-ablation` after `make experiments`; aggregate reports are under `reports/string_ablation/` and predictions stay local under `outputs/string_ablation/`.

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

Run `make experiments` to repeat the historical stateless comparisons. Its selected reference artifact/configuration now stay under `outputs/experiments/`; the command preserves E3's deployed artifact and primary metrics. `artifacts/model_config.json` records the deployed settings, including `include_telemetry_history: true`, and is the training CLI default. `make report` refits E3. The input override remains `TRAIN_INPUT`; experiment predictions stay local under `outputs/experiments/`.

Markdown files under `reports/` contain maintained explanations of the recorded experiments. Analysis commands regenerate CSV/JSON evidence and figures, and preserve those documents. Review the interpretations manually when changing data or settings; rerunning an experiment does not update its written conclusions. The individual sensor, history, and string-analysis CLIs also accept `--local-dir` to redirect per-session predictions for isolated runs.

## Architecture

Training and replay are separate CLI entry points connected by the saved model artifact. Training fits feature preprocessing and logistic regression together. Replay loads that fitted pipeline and reuses its transformations for inference.

The package root contains data loading, features, shared telemetry history, splitting, training, replay, recovery, and verification. Offline experiments live under `session_risk.analysis`; its history runner imports the same telemetry engine used by deployment. Existing Make targets invoke those analysis modules. Replay does not import plotting code.

### Offline training

```mermaid
flowchart LR
    T[sessions_train.csv] --> H[Causal per-account telemetry history]
    H --> CV[Five-fold account-grouped validation]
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
    V -->|Valid row| H[Prepare prior telemetry through bounded LRU cache]
    H --> C[Saved preprocessing and optional micro-batch inference]
    V -->|Malformed row| D[SQLite result, optional account state and checkpoint transaction]
    M[session_risk.joblib] -->|Load once at startup| C
    C --> D
    D --> E[Rebuild committed snapshots]
    E --> S[scores.csv]
    E --> R[rejected.jsonl]
    D -->|Resume next uncommitted line| P
    D -->|Load individual history on cache miss| H
    D -->|After commit, update cache| H
```

The producer thread and consumer run in one Python process using the standard library's CSV reader, queue, and logging facilities. This keeps installation small and makes backpressure, ordering, and failure handling easy to exercise through a local replay. The model runs in the main thread, and the producer waits for capacity when the bounded FIFO queue fills. Scoring throughput is limited by one consumer.

Replay assumes one CSV record per physical line, matching the supplied file. The header must include the supplied stream columns, and file order defines arrival order. This lets the parser reject a broken CSV line and still read the following record. Multiline CSV fields would require a different framing strategy.

The following macOS or Linux command caps ingestion at 50 records per second with a one-record buffer.

```sh
.venv/bin/python -m session_risk.replay --queue-size 1 --rate 50
```

On Windows, use `.\.venv\Scripts\python.exe` as the interpreter. `--rate` caps ingestion in records per second and defaults to `0` for unthrottled replay. `--queue-size` defaults to `256`. The CLI also exposes `--input`, `--model`, `--output`, `--dead-letter`, `--state`, `--export-every`, and `--max-cached-accounts`. Run `python -m session_risk.replay --help` using the virtual environment's interpreter for all options.

Progress logs every 1,000 processed records and at completion report total scored/rejected counts, resumed record count, throughput, latency, peak queue depth, and account-cache hits, misses, evictions, and peak cached account count. Throughput and latency describe newly processed records; durable-mode latency runs from reading a row through committing its result. Cache counters describe this process only. A hit or miss is counted when history is requested, including a subsequently rejected late event; malformed rows rejected before history preparation do not access the cache.

### SQLite-backed account cache

Durable E3 replay keeps at most **1,000 accounts** in an LRU cache by default. SQLite remains the authoritative history store. On a cache miss, replay reads just that account's snapshot, or starts empty for a new account. Scoring prepares a candidate update; the result, history, and checkpoint commit together before the cache changes. Eviction needs no database write because the evicted history is already durable. Recency advances only after a successful accepted-session commit, so rejected records and failed transactions do not advance history or displace cached accounts.

Set a smaller capacity or use `0` for unlimited caching:

```sh
.venv/bin/python -m session_risk.replay --max-cached-accounts 10
```

Restart begins with an empty cache. Startup still validates persisted histories one at a time and checks their accepted-session total against committed scores; it does not preload all accounts. The capacity can change when resuming the same database, without changing the model or recovery contract. Offline training and `--no-state` replay retain unlimited history because they have no backing store from which to recover evicted accounts. The cache limit is ignored in that mode.

The limit bounds **cached account count, not total memory in bytes**. One busy account's 24-hour timestamp window can still grow, and preparing its next state temporarily copies that history. Optional inference batching also holds candidate snapshots for up to the configured batch size. SQLite retains all account snapshots with no TTL. Batch training and verification also retain their existing memory behavior. Timestamp compaction, retention policy, and byte-level memory budgets remain follow-up work.

The [capacity benchmark](reports/cache/benchmark.md) compares unlimited, 40, 10, 5, and one cached account against the supplied stream, with prediction parity, observed peaks, throughput, and hit rates. To reproduce aggregate results with the virtual environment's interpreter:

```sh
.venv/bin/python -m session_risk.analysis.cache --input stream_sessions.csv --output reports/cache --capacities 0 40 10 5 1
```

Each capacity uses a fresh temporary SQLite database on local storage. Verification and comparison against unlimited caching must pass before aggregate CSV/JSON reports are published. Per-session results and temporary databases are discarded; the maintained Markdown explanation is not generated by code.

### Crash recovery and exports

The CLI defaults to SQLite state at `outputs/replay.sqlite3`. The database is bound to SHA-256 hashes of the full input and model artifact, plus a recovery-contract version. A mismatch stops replay before modifying exports. Filenames can change if the bytes are identical. Keep input and model files immutable during replay; their hashes are checked again before marking processing complete.

The ordered consumer commits each score, updated account-history snapshot, and source-line checkpoint together. Rejections commit without advancing account history. A unique `(run_id, line_number)` key prevents duplicate stored results. Only a consecutive completed line advances the checkpoint; conflicting retries fail. Startup streams through stored histories to check that they account for every committed score. SQLite uses a rollback journal and synchronous writes, with one replay owning the database exclusively until close. Use local storage supporting SQLite locking/synchronization and keep its journal after a crash. Recovery contract 2 is incompatible with earlier states. [SQLite atomic commits](https://www.sqlite.org/atomiccommit.html)

On restart, replay validates state identities and checkpoint consistency, scans past committed physical lines without parsing or scoring them, and resumes ingestion at the next line. Hashing and prefix scanning still read the file, so restart is not constant-time. Prefetched work that was not committed may be processed again. This provides **at-least-once processing with deduplicated durable results**, rather than a guarantee that inference executes only once.

Only accepted sessions enter account history. Sessions earlier than that account's last accepted timestamp are rejected explicitly; globally interleaved accounts are allowed. Equal timestamps do not influence one another. Account state includes pending equal-timestamp observations, all-time finite-reading sums/counts, and timestamps needed for the 24-hour frequency window. Individual snapshots reload from SQLite on demand without replaying prior updates. Accounts currently have no TTL; state retention/expiry is a production follow-up.

CSV and JSONL are derived exports. Startup rebuilds both from SQLite through synchronized sibling `.replay-tmp` files and individually replaces them. During processing, the default incremental mode appends only the newly committed suffix after every 100 new records and at EOF if needed. Both files are flushed and synchronized before the process advances its in-memory export watermark. An exact interval boundary does not trigger another identical EOF export. `--export-every 1` publishes after each record; `--export-mode full` retains repeated full rebuilds for comparison.

A crash can leave exports behind the database, interrupt an append, or interrupt replacement between the two files. Restart always rebuilds both from SQLite, overwriting partial temporary files and repairing partial or duplicated suffixes. It never resumes an append based on the existing files' contents. The pair is not atomically published together; use exports after successful replay/verification for a consistent completed result. Only one replay should write a given output pair, even when using different state files.

A database or export failure stops processing with a nonzero exit; it never becomes a dead-letter record. Retrying with the same state retains all committed results and repairs exports. An already completed run rebuilds outputs without processing its sessions again. A new run uses a new `--state` filename. Changes to scoring/validation semantics require a recovery-contract version change before reusing this mechanism.

For the original direct-file mode, use `python -m session_risk.replay --no-state` with the virtual environment's interpreter. That mode replaces outputs and restarts from the beginning. The Python `run_replay` API preserves this behavior when `state_path` is omitted; pass a path to enable recovery. Queue backpressure, validation, output schemas, and verification rules are shared by both modes.

| Situation | Behavior |
|---|---|
| Malformed CSV or wrong field count | Record the line and reason in the dead-letter file, then continue. |
| Missing ID, missing or invalid timestamp, malformed sensor JSON, or missing or invalid required number | Reject the row with its raw content and reason. Continue with the next row. |
| Blank battery level or sensor consistency | Use the trained imputer. A nonblank invalid or nonfinite value causes rejection. |
| Timestamp earlier than this account's last accepted session | Reject the late session and preserve account history. Equal timestamps share strictly earlier history. |
| Unfamiliar category, sensor, or permission name | Apply the fitted encoder or fixed feature schema and continue scoring. Sensor readings still need valid numeric statistics. |
| Missing or corrupt model | Exit with a clear error before opening either output. |
| Missing input or invalid CSV header | Exit before opening either output. |
| Consumer falls behind | Wait for queue capacity before reading another row. |
| Input, inference, database, or export failure | Stop with a nonzero exit. Durable results survive; rerunning repairs snapshots and resumes uncommitted work. |
| End of file | Drain the queue, mark processing complete, publish any remaining committed suffix and close both exports before reporting success. |
| Process crash | Rerun with the same input, model, and SQLite state. Resume after the committed checkpoint; queued/uncommitted work may be retried. |
| Changed input/model, incompatible or corrupt state, or another writer using that state | Fail before modifying exports. Use a separate state file for a different run. |

The eight supplied rejections comprise two missing timestamps, two truncated sensor payloads, and four invalid timing or retry values. Replay validates all supplied numeric columns, including fields excluded from modeling. Tests cover imputation reuse, malformed-row isolation, valid rows after failures, producer blocking at capacity, queue draining, startup model failures, and shutdown after a write failure with a full queue.

### Performance metrics

Replay reports p50, p95, and p99 read-to-result latency, producer blocking events, cache activity, and stage totals. Save the complete aggregate measurements using:

```sh
.venv/bin/python -m session_risk.replay --metrics outputs/replay_metrics.json
```

Fixed-size timing histograms retain no session-level samples. Percentiles are upper-bucket estimates with at most 18.93% rounding between one microsecond and roughly 72 minutes, clamped to the observed maximum. Overflow uses the maximum and has no relative-error bound. Means, totals, counts, and maxima are measured directly. Empty stages have null percentiles. Counters and timings describe this invocation, with committed/resumed counts reported separately.

Stages cover input reads, queue wait, validation, account history, feature extraction/imputation/scaling/encoding, classifier inference, persistence, exports, startup, and read-to-result latency. `model` includes preprocessing and classifier inference; startup includes the initial export repair. Queue waiting, backpressure, and consumer work overlap across threads, so these totals must not be added together as wall time. Input-read timing includes the EOF read. Read-to-result latency starts after a row is read and ends after its result commits (or a direct-file write); it excludes time blocked before ingestion and later export publication.

Backpressure measures only waits for an unavailable queue slot, excluding intentional `--rate` throttling. JSON includes blocking count, total/percentile wait duration, fraction of processing time blocked, queue capacity, and observed peak utilization. Scoring remains in the ordered consumer, while the producer alone owns input reading.

### Micro-batch inference and benchmarking

Replay defaults to one row per inference call. Opt into larger calls with `make replay BATCH_SIZE=16` or:

```sh
.venv/bin/python -m session_risk.replay --batch-size 16 --batch-wait-ms 10 --metrics outputs/replay_metrics.json
```

Collection stops at the requested size, the wait limit after the first row, EOF, or an input error. Partial batches are scored too; low arrival rates can produce smaller calls. The wait limit bounds collection time, not processing latency. `--batch-wait-ms 0` flushes each row immediately.

History preparation follows input order and stages earlier valid telemetry within the batch. It preserves strictly earlier timestamps, equal-timestamp isolation, late-event rejection, and missing readings. The fitted preprocessing and classifier run once for all valid rows. Results still commit individually in source order, together with their corresponding history and checkpoint. The LRU changes only after each successful commit. An inference failure discards the whole uncommitted batch; a storage failure preserves the committed prefix and discards remaining candidates. Restart can use a different batch size with the same model and state.

Metrics report inference call count, rows per largest call, and staged-history reuse separately from committed LRU hits/misses. Queue storage remains bounded independently of the additional batch buffer and candidate snapshots. Direct-file replay supports batching but retains unbounded account history.

The [performance report](reports/performance/benchmark.md) records the controlled baseline, export optimization, and batch-size comparison. In the shuffled incremental-export trials, median throughput was 35.6 records/s at batch 1 and 134.1 at batch 64, with prediction parity for every size. Export row visits fell from 103,430 to 4,430. These are measured shared-host results, with ranges and approximate latency percentiles documented in the report. Reproduce the full-export reference or the incremental-export trials using:

```sh
.venv/bin/python -m session_risk.analysis.performance --phase baseline --output reports/performance/baseline
make benchmark
```

Each case uses one excluded full-stream warmup and three measured runs, fresh temporary SQLite state, and verification outside timing. Optimized trials compare batch sizes 1, 8, 16, 32, and 64 in shuffled order per round. Run without other workloads, use local storage, and keep CPU/memory/thread settings fixed when comparing results. These commands publish aggregate CSV/JSON only and preserve the maintained report prose.

## Next steps

At 100× the volume, remeasure arrival rate, stage timings, queue latency, and storage throughput before increasing batch size or changing transaction boundaries. If throughput or recovery needs exceed one process, use a durable broker with consumers that can scale independently. Preserve per-account ordering and use session IDs to support idempotent writes.

Local checkpoints and durable results are implemented for immutable CSV replay. Production would additionally require resilient shared storage, idempotent downstream delivery, retry policies, model version tracking and rollback, and alerts for queue depth, latency, rejection rate, feature drift, and labeled performance.

The initial comparisons of balanced class weights, sensor detail, app major version, and missing-value indicators are complete. Log transforms and validation on additional accounts remain follow-up work. Docker packaging is available as an optional execution method.
