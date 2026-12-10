# Extended running instructions

Start with the [README](../README.md#1-how-to-run) for cloning, prerequisites, and the default replay workflow. Run commands from the repository root. The supplied datasets remain local and Git-ignored.

## Python setup and optional reporting tests

Make uses `python3.11` on Linux/macOS and `python` on Windows. Override that interpreter when necessary:

```sh
make setup PYTHON=python3.11
```

For the Ubuntu uv installation in the README, the interpreter can also be selected explicitly:

```sh
make setup PYTHON="$HOME/.local/bin/python3.11"
```

If a system interpreter reports `ensurepip is not available`, install its matching `python3.11-venv` package from the repository that supplied that interpreter, or use the README's uv installation. Keep separate virtual environments for Windows and WSL; their interpreter paths differ.

The runtime install is sufficient for replay. Install pinned plotting dependencies to include reporting tests, which are otherwise skipped:

```sh
.venv/bin/python -m pip install -r requirements-evaluation.txt
make test
```

On Windows:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-evaluation.txt
make test
```

## Docker in native PowerShell

Install Docker Desktop with Linux containers, start the engine, and place `stream_sessions.csv` in the repository root:

```powershell
docker desktop start
docker info
docker build -t session-risk:local .
$dockerInput = (Resolve-Path .\stream_sessions.csv).Path
$dockerOutputs = (New-Item -ItemType Directory -Force -Path outputs).FullName
docker run --rm --mount "type=bind,source=$dockerInput,target=/app/stream_sessions.csv,readonly" --mount "type=bind,source=$dockerOutputs,target=/app/outputs" session-risk:local
docker run --rm --mount "type=bind,source=$dockerInput,target=/app/stream_sessions.csv,readonly" --mount "type=bind,source=$dockerOutputs,target=/app/outputs,readonly" session-risk:local python -m session_risk.verify
```

Use a different `Resolve-Path` argument for an external input. To select a fresh state or batch size, override the image command after the mounts:

```powershell
docker run --rm --mount "type=bind,source=$dockerInput,target=/app/stream_sessions.csv,readonly" --mount "type=bind,source=$dockerOutputs,target=/app/outputs" session-risk:local python -m session_risk.replay --state outputs/batch64.sqlite3 --batch-size 64
```

SQLite state and exports persist in the host `outputs` directory. Reusing a state resumes the same input/model pair; a new input/model requires a separate state filename. Docker Compose and external services are unnecessary.

## Docker with Make

The Docker Make targets use a POSIX shell and `realpath`; install GNU coreutils if your platform lacks it. Start Docker Engine with `sudo systemctl start docker`, or Docker Desktop with `docker desktop start`. Confirm readiness using `docker info`.

```sh
make docker-build IMAGE=session-risk:review
make docker-run IMAGE=session-risk:review INPUT="../review-data/stream_sessions.csv" BATCH_SIZE=64
make docker-verify IMAGE=session-risk:review INPUT="../review-data/stream_sessions.csv"
```

Make preserves the host UID/GID for output ownership on Linux. The input mount is read-only, and verification mounts outputs read-only. The build context excludes datasets, notebooks, reports, local notes, and Git metadata. The image contains code, pinned dependencies, and the fitted artifact.

For a fresh Docker state, run the image directly with `python -m session_risk.replay --state ...`, as in the PowerShell example. Make's `STATE` variable applies to the virtualenv replay target.

## Replay configuration

Use the virtual environment's interpreter for CLI options:

```sh
.venv/bin/python -m session_risk.replay --help
.venv/bin/python -m session_risk.replay --queue-size 1 --rate 50 --batch-size 16 --batch-wait-ms 10 --max-cached-accounts 10 --state outputs/configured.sqlite3 --metrics outputs/replay_metrics.json
```

On Windows, substitute `.\.venv\Scripts\python.exe`. The default queue size is 256, ingestion is unthrottled, batch size is 1, and batch collection waits at most 10 ms after the first row. Zero batch wait flushes immediately. Account-cache capacity defaults to 1,000; zero means unlimited. Cache limits apply only to durable replay because direct-file mode has no backing history store.

`--input`, `--model`, `--output`, `--dead-letter`, and `--state` select paths. `--export-every` defaults to 100 new commits; `--export-mode full` enables repeated rebuilds for comparison. `--no-state` replaces exports and replays from the beginning. [Recovery semantics](recovery.md) explain restarts and ownership.

Metrics JSON contains aggregate stage durations, approximate latency percentiles, backpressure, cache activity, and inference-call counts. See [performance methodology](../reports/performance/benchmark.md) for timing definitions and histogram precision, and the [cache benchmark](../reports/cache/benchmark.md) for eviction tests. `make benchmark` runs the batch-size comparison and writes aggregate CSV/JSON under `reports/performance/optimized/`.

## Notebook publication

The EDA notebook is published with saved outputs and execution counts cleared because local exploration displays individual supplied records and account timelines. Its code remains available for local execution with the supplied CSVs; aggregate figures and results are published separately under `reports/`.

Clear outputs before committing a locally executed notebook. CI checks that saved outputs, widget state, and attachments are absent. This policy checks the current notebook; it does not remove content from earlier Git commits.

## Retraining and reports

Place `sessions_train.csv` in the repository root. Replay does not need this file. To inspect folds and refit the deployed configuration:

```sh
.venv/bin/python -m session_risk.split
.venv/bin/python -m session_risk.train --config artifacts/model_config.json
```

Windows uses `.\.venv\Scripts\python.exe` for both commands. The shared loader validates IDs, duplicate sessions, and binary labels. Training evaluates the selected configuration, refits all labeled rows, reloads a temporary artifact to check prediction parity, then replaces the final artifact. A changed artifact requires a fresh recovery state.

`make report TRAIN_INPUT="../review-data/sessions_train.csv"` installs pinned evaluation dependencies, regenerates metrics/figures, and refits E3. The remaining analysis targets reproduce historical comparisons:

| Target | Evidence |
|---|---|
| `make experiments` | Feature-group ablations and the stateless reference |
| `make sensor-analysis` | Sensor-count and account-subgroup analysis |
| `make history-analysis` | Prior-risk aggregation |
| `make telemetry-analysis` | E0–E3 raw-telemetry comparison |
| `make string-ablation` | Structured-only versus string-derived features |

Run `make experiments` before the other diagnostic targets to generate their checked reference predictions. Those diagnostics preserve the deployed E3 artifact; their local reference artifact and per-session predictions stay under `outputs/`. `TRAIN_INPUT` overrides the labeled input. Experiment, sensor, history, and string-analysis CLIs also accept `--local-dir` for isolated prediction output.

Reports contain aggregate metrics and figures. Markdown interpretations are maintained manually: rerunning analysis regenerates evidence but does not rewrite its explanation. Review conclusions when changing data or settings.
