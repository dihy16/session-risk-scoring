# Model evaluation

Historical stateless configuration run. The deployed E3 model is described in the [current evaluation](../../evaluation.md); these numerical results remain a record of the earlier controlled comparison.

L2-regularized logistic regression reached mean fold average precision of **0.8878** across 5 account-grouped folds. The sample standard deviation across folds was **0.0474**. This is a descriptive measure of fold variation, with folds sharing overlapping training data.

## Method

The labeled dataset has 15,368 sessions from 140 accounts, including 646 positives (4.20%). Every session receives one held-out prediction from a model trained on other accounts. All preprocessing, including imputation, scaling, and categorical encoding, is fitted on that fold's training sessions. StratifiedGroupKFold uses five folds with shuffling disabled and preserves the observed class balance as closely as account boundaries permit.

The metrics and figures use held-out predictions. The deployment artifact is fitted separately on all labeled sessions using the selected configuration. Replay labels are unavailable.

The recorded model settings are shown below.

```json
{
  "type": "LogisticRegression",
  "C": 1.0,
  "solver": "lbfgs",
  "max_iter": 1000,
  "include_major_version": true,
  "include_sensor_details": true,
  "add_missing_indicators": false,
  "class_weight": "balanced"
}
```

## Results

| Fold | Sessions | Accounts | Positives | Positive rate | AP | ROC AUC | Brier score | Log loss |
|---|---|---|---|---|---|---|---|---|
| 1 | 3,151 | 29 | 173 | 5.49% | 0.8753 | 0.9840 | 0.0367 | 0.1289 |
| 2 | 3,083 | 28 | 134 | 4.35% | 0.9563 | 0.9924 | 0.0221 | 0.0821 |
| 3 | 3,070 | 28 | 117 | 3.81% | 0.8376 | 0.9687 | 0.0480 | 0.1693 |
| 4 | 3,066 | 28 | 101 | 3.29% | 0.8565 | 0.9855 | 0.0317 | 0.1143 |
| 5 | 2,998 | 27 | 121 | 4.04% | 0.9133 | 0.9897 | 0.0243 | 0.0924 |

Average precision is the primary metric because suspicious sessions are rare and ranking them for review matters. Higher AP and ROC AUC indicate better ranking. Lower Brier score and log loss indicate better probability predictions. These diagnostic scores alone do not establish calibration.

![Fold average precision](figures/fold_average_precision.png)

## Precision and recall

![Held-out precision and recall](figures/precision_recall.png)

Pooled held-out AP is **0.8873**, calculated across all sessions' held-out scores. Mean fold AP gives each fold equal weight. Pooling combines scores from five separately fitted models, so it also depends on their score scales. The two summaries answer different aggregation questions. The prevalence line describes expected precision for random selection at the dataset's class balance.

## Interpretation and limitations

This evaluation targets new accounts from the same synthetic data distribution. The 6 accounts with the most positive sessions contribute 583 of the 646 positives, making generalization to other suspicious accounts the largest uncertainty. In the supplied dataset, app major version is constant within an account and could capture account composition. Model choices informed by these folds should be interpreted as model-selection results. Future accounts would provide an independent evaluation.

The report uses probability scores without choosing an alert threshold. A confusion matrix, precision at a chosen review budget, and calibration assessment need an operational decision rule and further validation. Fold dispersion also reflects different positive prevalences and account behaviors.

## Reproduce and inspect

Run `make experiments` to repeat the controlled comparisons and configuration selection. Run `make report` to regenerate the selected model's evaluation. Both commands accept `TRAIN_INPUT="../review-data/sessions_train.csv"` and require the supplied labeled CSV. They install the pinned evaluation dependencies and refit the final artifact.

`fold_metrics.csv` stores the fold statistics, and `metrics.json` includes the summary, model settings, and runtime versions. Per-session held-out predictions are generated locally and excluded from publication. Experiment predictions are saved under the Git-ignored `outputs/experiments/` directory.
