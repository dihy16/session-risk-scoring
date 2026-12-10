# String-feature ablation

Historical stateless diagnostic. `selected_model` denotes the pre-E3 reference; the [current deployment](../evaluation.md) additionally uses telemetry history. These results isolate string-derived features before that addition.

## Method

Compare the selected stateless model with a structured-only logistic regression using identical account-grouped folds, classifier settings, training-fold median imputation/scaling, and one-hot encoding. The reference is reused only after checking input hash, configuration, row identities, labels, accounts, and folds. Five additional models are fitted. The deployed artifact is preserved.

Structured-only retains the eleven numeric columns (handshake_ms, retry_count, sensor_consistency, session_duration_s, scan_duration_ms, visible_network_count, battery_level, storage_free_ratio, ram_used_ratio, process_count, step_ratio) and three existing categorical columns (connection_type, os_family, app_build_channel). It excludes all features derived from event_ts, sensor_payload, granted_permissions, and client_ua: UTC hour/weekday, sensor counts/flags/statistics, permission counts/flags, and app version. The selected model already excludes app major version, so client_ua adds no feature to either side. Existing OS and build-channel fields are retained as independently supplied structured columns.

IDs, noise columns, supplied hour_of_day, and account-history features remain excluded in both variants, matching the selected stateless model. This tests the added value of the currently retained string-derived features jointly; it does not isolate the value of each source or establish the best possible structured-only model.

## Results

| Configuration | Subgroup | Sessions | Positives | Pooled AP | Brier | Log loss |
|---|---|---|---|---|---|---|
| structured_only | all_accounts | 15368 | 646 | 0.8693 | 0.0118 | 0.0487 |
| structured_only | dominant_six | 654 | 583 | 0.9774 | 0.1218 | 0.3928 |
| structured_only | remaining_accounts | 14714 | 63 | 0.0533 | 0.0069 | 0.0334 |
| selected_model | all_accounts | 15368 | 646 | 0.9095 | 0.0097 | 0.0392 |
| selected_model | dominant_six | 654 | 583 | 0.9892 | 0.0898 | 0.2981 |
| selected_model | remaining_accounts | 14714 | 63 | 0.1237 | 0.0062 | 0.0277 |

| Subgroup | Structured-only mean fold AP | Selected mean fold AP | Folds favoring selected |
|---|---|---|---|
| all_accounts | 0.8673 | 0.9055 | 5/5 |
| dominant_six | 0.9767 | 0.9893 | 5/5 |
| remaining_accounts | 0.0897 | 0.1463 | 5/5 |

![Per-fold AP comparison](fold_ap.png)

AP depends on prevalence, so compare variants within each subgroup. Pooled AP and mean fold AP are different summaries. The CSV and JSON contain fold-level and pooled AP, ROC AUC, Brier score, and log loss. Retrospective subgroup labels are used only for evaluation. The selected configuration was chosen on these same folds; this final diagnostic is exploratory and is not an independent estimate of future performance. No further tuning or automatic model replacement is performed.

## Reproduce

Run `make string-ablation` after `make experiments`. Aggregate metrics and the figure are stored here; per-session predictions remain local under `outputs/string_ablation/`.
