# Sensor counts and account concentration

Historical stateless diagnostic. `selected_model` denotes the pre-E3 reference; see the [current evaluation](../evaluation.md) for deployed E3 results. Dataset counts and these controlled sensor comparisons remain unchanged.

## Descriptive EDA

The six accounts with the most positive sessions define a retrospective subgroup. Every session from those accounts is included. Labels define the analysis groups after the fact and are used only for evaluation.

![Sensor count rates and sample sizes](figures/sensor_count_rates.png)

The one-sensor group contains 7 positives in 30 sessions. All seven positives belong to the dominant six accounts. The other accounts have 0 positives in 23 one-sensor sessions. The broader low-sensor pattern also appears among remaining accounts, with 6/267 positives for two sensors and 11/1,230 for three sensors. Counts are small at the extremes, so zero observed positives does not establish zero underlying risk.

## Predictive comparison

Reuse the selected model's saved held-out predictions after checking the input hash, row identities, labels, account IDs, and fold allocation. Fit five new models on the identical training folds with only the explicit sensor_count feature removed. The per-sensor flags, reading statistics, imputation, logistic regression settings, and all other features stay fixed.

For the supplied eight-sensor vocabulary, the presence flags encode the same availability information as their sum. Removing the explicit count tests its incremental value within this representation and regularization. It cannot establish whether sensor availability itself is useful.

| Configuration | Subgroup | Sessions | Positives | Prevalence | Pooled AP | ROC AUC |
|---|---|---|---|---|---|---|
| selected_model | all_accounts | 15,368 | 646 | 4.20% | 0.9095 | 0.9868 |
| selected_model | dominant_six | 654 | 583 | 89.14% | 0.9892 | 0.9261 |
| selected_model | remaining_accounts | 14,714 | 63 | 0.43% | 0.1237 | 0.8940 |
| without_sensor_count | all_accounts | 15,368 | 646 | 4.20% | 0.9095 | 0.9868 |
| without_sensor_count | dominant_six | 654 | 583 | 89.14% | 0.9891 | 0.9255 |
| without_sensor_count | remaining_accounts | 14,714 | 63 | 0.43% | 0.1220 | 0.8946 |

![Fold AP with and without sensor count](figures/sensor_count_ablation.png)

The subgroups have very different positive prevalences. Compare configurations within a subgroup, and interpret AP alongside prevalence and sample size. These pooled AP values differ from the unweighted mean of fold AP values. Full Brier score and log loss diagnostics are saved in the CSV and JSON reports.

| Subgroup | Mean fold AP with count | Mean fold AP without count |
|---|---|---|
| all_accounts | 0.9055 | 0.9057 |
| dominant_six | 0.9893 | 0.9892 |
| remaining_accounts | 0.1463 | 0.1454 |

The current dataset shows very small differences between the two representations. The raw association with sensor count can coexist with limited incremental value from an explicit count when sensor flags and statistics already carry related information. This check supports retaining the existing artifact while further subgroup understanding is developed.

## Per-fold results

| Configuration | Subgroup | Fold | Sessions | Positives | AP |
|---|---|---|---|---|---|
| selected_model | all_accounts | 1 | 3,151 | 173 | 0.8978 |
| selected_model | all_accounts | 2 | 3,083 | 134 | 0.9619 |
| selected_model | all_accounts | 3 | 3,070 | 117 | 0.8715 |
| selected_model | all_accounts | 4 | 3,066 | 101 | 0.8592 |
| selected_model | all_accounts | 5 | 2,998 | 121 | 0.9373 |
| selected_model | dominant_six | 1 | 180 | 157 | 0.9829 |
| selected_model | dominant_six | 2 | 140 | 126 | 0.9959 |
| selected_model | dominant_six | 3 | 111 | 102 | 0.9853 |
| selected_model | dominant_six | 4 | 95 | 86 | 0.9926 |
| selected_model | dominant_six | 5 | 128 | 112 | 0.9900 |
| selected_model | remaining_accounts | 1 | 2,971 | 16 | 0.0615 |
| selected_model | remaining_accounts | 2 | 2,943 | 8 | 0.2679 |
| selected_model | remaining_accounts | 3 | 2,959 | 15 | 0.2229 |
| selected_model | remaining_accounts | 4 | 2,971 | 15 | 0.0835 |
| selected_model | remaining_accounts | 5 | 2,870 | 9 | 0.0958 |
| without_sensor_count | all_accounts | 1 | 3,151 | 173 | 0.8981 |
| without_sensor_count | all_accounts | 2 | 3,083 | 134 | 0.9621 |
| without_sensor_count | all_accounts | 3 | 3,070 | 117 | 0.8709 |
| without_sensor_count | all_accounts | 4 | 3,066 | 101 | 0.8591 |
| without_sensor_count | all_accounts | 5 | 2,998 | 121 | 0.9384 |
| without_sensor_count | dominant_six | 1 | 180 | 157 | 0.9828 |
| without_sensor_count | dominant_six | 2 | 140 | 126 | 0.9959 |
| without_sensor_count | dominant_six | 3 | 111 | 102 | 0.9854 |
| without_sensor_count | dominant_six | 4 | 95 | 86 | 0.9923 |
| without_sensor_count | dominant_six | 5 | 128 | 112 | 0.9900 |
| without_sensor_count | remaining_accounts | 1 | 2,971 | 16 | 0.0608 |
| without_sensor_count | remaining_accounts | 2 | 2,943 | 8 | 0.2681 |
| without_sensor_count | remaining_accounts | 3 | 2,959 | 15 | 0.2228 |
| without_sensor_count | remaining_accounts | 4 | 2,971 | 15 | 0.0789 |
| without_sensor_count | remaining_accounts | 5 | 2,870 | 9 | 0.0964 |

The remaining-account folds contain 8 to 16 positives each. Their metrics can vary substantially. The original model settings were selected using these same folds, and this analysis is exploratory. The existing trained artifact is preserved while assessing the finding.

## Reproduce

Run make sensor-analysis after make setup and make experiments. TRAIN_INPUT overrides the supplied training CSV path. Per-session predictions stay local under outputs/sensor_analysis. Aggregate sensor rates, subgroup metrics, and figures are stored in this folder.
