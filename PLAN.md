# Session risk scoring implementation plan

Train a baseline on `sessions_train.csv` and replay `stream_sessions.csv` one session at a time. The pipeline should load a committed model artifact and emit a risk score for each scored session. The supplied assignment brief gives three days from receipt and prioritizes reliable stream handling and reproducibility.

**Start here.** Run `make setup`, `make test`, and `make replay` from a fresh checkout. See the [README](README.md) for prerequisites and the override for a CSV stored elsewhere.

## Handoff checkpoint

- The [EDA notebook](notebooks/eda.ipynb), training code, model artifact, and replay code are in the repository. The supplied assignment brief and both CSVs are local files. Reviewers can use their own copy of the stream CSV.
- `sessions_train.csv` has 15,368 labeled sessions from 140 accounts. There are 646 positives (4.20%), and six accounts contribute 583 of them. `stream_sessions.csv` has 4,430 unlabeled sessions from 40 disjoint accounts. It is the replay input and the reviewers' hidden test set.
- `split.py` exposes `iter_account_folds()` with deterministic 5-fold `StratifiedGroupKFold` and shuffling disabled. Every account appears in validation once. The five validation folds contain 173, 134, 117, 101, and 121 positive sessions. Each fit uses roughly 80% of the labeled rows.
- `features.py` exposes `build_preprocessor(include_major_version=False)`. It extracts UTC time, sensor counts and per-sensor flags and statistics, permission counts and flags, and optional app major version. The schema has eight sensor names and ten permission names. Unfamiliar names can still contribute to counts. Use the structured OS and build fields, which match the parsed client values. The supplied `hour_of_day` has unclear semantics, and 102 of the 120 full app versions occur in just one training account each. Leave out those two fields, `noise_*`, and both IDs from model inputs.
- Numeric imputation uses training medians before scaling. Unknown presence flags use their most frequent training value, while observed flags keep their zeros and ones. All-missing numeric or flag columns use zero. The categorical encoder handles unseen values. Five unit tests passed, and both preprocessing configurations produced finite features across all five folds and all 4,430 replay rows.

From the repository root, use `make setup` to install the pinned dependencies in a Python 3.11 virtual environment. Use `make test` for the checked-in tests. To inspect the folds, run `python -m session_risk.split` inside the virtual environment.

## Project structure

```text
session-risk-scoring/
├── README.md
├── PLAN.md
├── Makefile
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── eda.ipynb
├── src/
│   └── session_risk/
│       ├── __init__.py
│       ├── data.py
│       ├── features.py
│       ├── split.py
│       ├── train.py
│       └── replay.py
├── artifacts/
│   └── session_risk.joblib
└── tests/
    ├── test_features.py
    └── test_replay.py
```

The CSVs can stay in the repository root for the existing defaults. Reviewers can also supply a stream file with `make replay INPUT="/path/to/stream_sessions.csv"`. Both default CSV paths, `.venv/`, and `outputs/` are Git-ignored. The trained artifact is tracked under `artifacts/`.

## Day 1 — Train and evaluate the baseline

1. **Share the labeled CSV loader.** Move the existing validation for IDs, duplicate sessions, and binary labels into `data.py`. Have `split.py` and `train.py` use the same loader. Preserve raw fields for preprocessing and keep the split CLI behavior.
2. **Train one baseline configuration.** Combine the existing preprocessor with L2-regularized logistic regression using default class weights. Include app major version and keep the per-sensor statistics and flags. Fit preprocessing and the model on each fold's training accounts and evaluate on that fold's validation accounts.
3. **Report cross-validation performance.** Report average precision and positive rate for each validation fold and the mean average precision across all five folds.
4. **Refit and save.** Fit the same pipeline on all 15,368 labeled rows and save it to `artifacts/session_risk.joblib`. Reload the artifact and check that it reproduces the fitted pipeline's probabilities on a sample of raw rows.

Run the training step from the repository root with `python -m session_risk.train --input sessions_train.csv --output artifacts/session_risk.joblib`.

The baseline reached mean validation average precision of **0.8932**. Fold scores were 0.8595, 0.9603, 0.8475, 0.8622, and 0.9366. The final pipeline was refit on all 15,368 labeled sessions.

**Follow-up after the baseline.** Revisit app major version during feature selection. Compare the existing per-sensor feature set with sensor count alone on the same folds, holding the major-version setting fixed for that comparison. Missing-value flags for `sensor_consistency` and `battery_level` and log transforms are optional follow-up experiments. Prioritize getting replay working.

**Revisit class imbalance after replay.** Only 4.2% of labeled sessions are suspicious, and six accounts contribute 583 of the 646 positives. Compare the unweighted logistic regression baseline with `class_weight="balanced"` on the same five account-grouped folds, preserving the original class proportions in validation. Compare per-fold average precision and, once a review budget is defined, how many suspicious sessions each model catches at that budget.

## Day 2 — Build and verify the replay pipeline

5. **Run CSV replay.** From the repository root, run `python -m session_risk.replay`. The producer reads one physical CSV line at a time and waits when the FIFO queue fills. The default queue capacity is 256 and ingestion is unthrottled. Set `--queue-size 1 --rate 50` to try a one-record buffer and a maximum of 50 records per second. The consumer loads the saved pipeline once and writes `session_id,risk_score` to `outputs/scores.csv` in input order.
6. **Handle failures.** Reject malformed CSV, missing IDs, missing or invalid timestamps, invalid sensor payloads, and invalid numeric values. Blank `battery_level` and `sensor_consistency` use the trained imputer. The dead-letter file `outputs/rejected.jsonl` keeps the line, session ID when available, reason, and raw record. A model-load error stops startup before either output opens. Input, inference, and output errors stop the run with a nonzero exit status and may leave partial results.
7. **Verify and restart.** The full replay produced 4,422 scores and eight rejections in input order. EOF drains the queue and closes both outputs. Logs show counts, throughput, latency from read to write, and peak observed queue depth. Each rerun starts at the beginning and replaces both output files.

## Day 3 — Package, verify, and submit

8. **Make the project reproducible.** Use the `Makefile` and pinned `requirements.txt` to install and replay in a Python 3.11 virtual environment. Replay uses the committed model artifact and the reviewer's supplied CSV.
9. **Finish the README.** Include exact setup and replay commands from a fresh checkout, any manual steps, and the expected output. Explain feature choices, evaluation and uncertainty, architecture and trade-offs, artifact loading, malformed-record handling, model-load failures, and how slow consumption affects processing. Describe what would change at 100× volume and what production would require. Record assumptions where the brief leaves a choice open.
10. **Test a fresh clone and submit.** Follow the README in a clean environment, run the replay, inspect the output, and fix missing setup steps. Submit the public GitHub repository link with the code, model artifact, Makefile, and README.

**Revisit Docker after packaging.** Use a Python 3.11 virtual environment with pinned dependencies for the submission. Revisit Docker as an optional way to run replay after the virtual environment setup passes the fresh-clone test.
