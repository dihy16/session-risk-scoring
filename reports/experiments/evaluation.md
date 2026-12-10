# Controlled modeling experiments

This is the historical stateless feature-selection experiment. Its selected configuration is the reference for later analyses, not the current E3 deployment. See the [current evaluation](../evaluation.md).

Selected configuration **without_major_version** using a rule declared before the runs. A candidate qualifies when its mean fold AP improves by at least 0.005 and its AP improves on at least 3 of five folds. Among qualifying candidates, choose the highest mean AP. Keep the baseline when all candidates fall below the rule. The rule is a practical selection tolerance.

All configurations used exactly the same five account-grouped folds, labeled input, logistic regression settings, and validation proportions. The four initial alternatives each changed one choice. Multiple qualifying changes trigger one combined run to check their interaction. Total cross-validation fits were 25.

1 individual change qualified, so the rule selected directly from the individual runs.

| Configuration | Mean AP | AP gain | Improved folds | Mean Brier | Mean log loss | Qualifies |
|---|---|---|---|---|---|---|
| baseline | 0.8932 | +0.0000 | 0 | 0.0107 | 0.0426 | False |
| without_major_version | 0.9055 | +0.0123 | 4 | 0.0097 | 0.0391 | True |
| sensor_count_only | 0.8594 | -0.0338 | 0 | 0.0124 | 0.0505 | False |
| balanced_class_weights | 0.8878 | -0.0054 | 1 | 0.0326 | 0.1174 | False |
| numeric_missing_indicators | 0.8967 | +0.0035 | 5 | 0.0104 | 0.0417 | False |

## Differences within each fold

| Configuration | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|
| without_major_version | +0.0382 | +0.0016 | +0.0239 | -0.0031 | +0.0007 |
| sensor_count_only | -0.0709 | -0.0133 | -0.0572 | -0.0003 | -0.0274 |
| balanced_class_weights | +0.0158 | -0.0040 | -0.0099 | -0.0058 | -0.0234 |
| numeric_missing_indicators | +0.0029 | +0.0013 | +0.0091 | +0.0039 | +0.0000 |

![Fold AP differences](figures/fold_ap_differences.png)

![Precision and recall comparison](figures/precision_recall_comparison.png)

## Interpretation

Mean fold AP is the primary ranking metric. Brier score and log loss provide probability diagnostics. Balanced class weighting changes the training objective and can change probability estimates as well as rankings. Inspect its diagnostics alongside AP.

For `without_major_version`, mean Brier score changed by -0.0010 and mean log loss by -0.0035 relative to the baseline.

For `sensor_count_only`, mean Brier score changed by +0.0017 and mean log loss by +0.0079 relative to the baseline.

For `balanced_class_weights`, mean Brier score changed by +0.0219 and mean log loss by +0.0748 relative to the baseline.

For `numeric_missing_indicators`, mean Brier score changed by -0.0003 and mean log loss by -0.0008 relative to the baseline.

The same folds informed configuration selection and measured the displayed scores. Treat these as model-selection results. The folds have overlapping training data, and their differences provide descriptive evidence. Six accounts contain most positive sessions, so future suspicious accounts remain the largest uncertainty. An operational threshold and review budget remain open decisions.

`comparison.json` records the selection rule, configurations, input hash, fold-allocation hash, and detailed differences. Per-configuration folders contain metrics and figures. Per-session predictions stay local under `outputs/experiments/`. Reruns fit the selected stateless reference to `outputs/experiments/stateless_model.joblib` with a local configuration file, preserving the deployed E3 artifact/configuration and primary metrics. Use `make report` to refit E3.

Run `make experiments` to repeat the comparisons. Use `TRAIN_INPUT` to override the labeled CSV location. The stream CSV supplies inference records and does not participate in configuration selection.
