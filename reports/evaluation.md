# Model evaluation

The deployed E3 logistic regression uses ten causal telemetry-history features in addition to the existing session features. Mean fold average precision is **0.9415** across five account-grouped folds, with sample standard deviation **0.0311**. Pooled AP is **0.9442**. This is model-selection evidence on reused folds, not an independent test estimate.

## Method

The labeled dataset has 15,368 sessions from 140 accounts, including 646 positives (4.20%). Every session receives one held-out prediction from a model trained on other accounts. All preprocessing, including imputation, scaling, and categorical encoding, is fitted on that fold's training sessions. StratifiedGroupKFold uses five folds with shuffling disabled and preserves the observed class balance as closely as account boundaries permit.

The metrics and figures use held-out predictions. The deployment artifact is fitted separately on all labeled sessions using the selected configuration. Replay labels are unavailable.

History contains previous session count, seconds since the last session, counts in the previous hour/24 hours, and historical means/current deviations for handshake time, retry count, and sensor consistency. Training computes these label-free features chronologically within each account using the same engine as replay. Ties use strictly earlier timestamps; missing historical readings remain missing until training-fold imputation. Held-out accounts start with empty history. No prior labels or predicted risk scores are used.

The recorded model settings are shown below.

```json
{
  "type": "LogisticRegression",
  "C": 1.0,
  "solver": "lbfgs",
  "max_iter": 1000,
  "include_major_version": false,
  "include_sensor_details": true,
  "add_missing_indicators": false,
  "class_weight": null,
  "include_sensor_count": true,
  "include_telemetry_history": true
}
```

## Results

| Fold | Sessions | Accounts | Positives | Positive rate | AP | ROC AUC | Brier score | Log loss |
|---|---|---|---|---|---|---|---|---|
| 1 | 3,151 | 29 | 173 | 5.49% | 0.9559 | 0.9948 | 0.0090 | 0.0345 |
| 2 | 3,083 | 28 | 134 | 4.35% | 0.9706 | 0.9961 | 0.0049 | 0.0204 |
| 3 | 3,070 | 28 | 117 | 3.81% | 0.9274 | 0.9740 | 0.0062 | 0.0346 |
| 4 | 3,066 | 28 | 101 | 3.29% | 0.8937 | 0.9882 | 0.0077 | 0.0333 |
| 5 | 2,998 | 27 | 121 | 4.04% | 0.9597 | 0.9938 | 0.0055 | 0.0232 |

Average precision is the primary metric because suspicious sessions are rare and ranking them for review matters. Higher AP and ROC AUC indicate better ranking. Lower Brier score and log loss indicate better probability predictions. These diagnostic scores alone do not establish calibration.

![Fold average precision](figures/fold_average_precision.png)

## Precision and recall

![Held-out precision and recall](figures/precision_recall.png)

Pooled held-out AP is **0.9442**, ROC AUC **0.9900**, Brier score **0.0067**, and log loss **0.0293**. Mean fold AP gives each fold equal weight. Pooling combines scores from five separately fitted models, so it also depends on their score scales. The two summaries answer different aggregation questions. The prevalence line describes expected precision for random selection at the dataset's class balance.

## Interpretation and limitations

This evaluation targets new accounts from the same synthetic data distribution. The 6 accounts with the most positive sessions contribute 583 of the 646 positives, making generalization to other suspicious accounts the largest uncertainty. In the supplied dataset, app major version is constant within an account and could capture account composition. Model choices informed by these folds should be interpreted as model-selection results. Future accounts would provide an independent evaluation.

Compared with the stateless reference, E3 improves pooled AP from 0.9095 to 0.9442 and overall fold AP in all five folds. On the remaining 134 accounts, pooled AP rises only from 0.1237 to 0.1260, with gains in three folds and a substantial decline in fold 2. Cold-start AP falls from 1.0000 to 0.9583 across six positives in 140 sessions; cold-start Brier worsens from 0.0012 to 0.0072. The [telemetry comparison](telemetry/history_analysis.md) records these trade-offs. E3 is deployed for its stronger overall performance, while sparse-positive and cold-start generalization remain explicit limitations.

For unseen accounts from a similar population, period, prevalence, and account mix, a working expectation is AP around 0.94. Observed fold AP ranges from 0.8937 to 0.9706; this is not a future-performance interval. Neither later periods nor real-world populations have been evaluated.

The report uses probability scores without choosing an alert threshold. A confusion matrix, precision at a chosen review budget, and calibration assessment need an operational decision rule and further validation. Fold dispersion also reflects different positive prevalences and account behaviors.

## Reproduce and inspect

Run `make report` to regenerate E3 metrics/figures and refit the deployed artifact. It accepts `TRAIN_INPUT="../review-data/sessions_train.csv"` and requires the supplied labeled CSV. `make experiments` repeats the historical stateless comparisons and writes its fitted artifact locally under `outputs/experiments/`; it does not overwrite the E3 artifact or primary evaluation. Markdown interpretations are maintained manually.

`fold_metrics.csv` stores the fold statistics, and `metrics.json` includes the summary, model settings, and runtime versions. Per-session held-out predictions are generated locally and excluded from publication. Experiment predictions are saved under the Git-ignored `outputs/experiments/` directory.
