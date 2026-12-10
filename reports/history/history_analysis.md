# Account history experiment

## Method

Reuse the selected model's account-disjoint OOF scores after checking source data, configuration, row identities, labels, accounts, and fold allocation. No model is refitted. Both history variants use a fixed blend weight of 0.3; the exponential update weight is also fixed at 0.3. These values were chosen before this run and were not tuned.

For each account, sort by timezone-aware event time and compute history from strictly earlier timestamps. Cold starts retain the current score. Only original stateless scores update history. Equal-timestamp sessions share pre-batch history; their mean updates the exponential state with retention (1 - 0.3) raised to the batch size. This makes scores invariant to input order within timestamp ties. Session ID breaks ties only for membership of the first-five evaluation subset.

Every account is held out in exactly one fold, so its prior predictions come from the same model trained without that account. Labels define retrospective subgroups and evaluation metrics only. This simulator assumes event-time ordered delivery with a complete history, empty state for every new account, and no TTL. Late events, rejected records, persistent state, restart semantics, and production latency need separate design before deployment.

## Pooled results

| Configuration | Subset | Sessions | Positives | AP | Brier | Log loss |
|---|---|---|---|---|---|---|
| stateless | all_accounts | 15368 | 646 | 0.9095 | 0.0097 | 0.0392 |
| stateless | dominant_six | 654 | 583 | 0.9892 | 0.0898 | 0.2981 |
| stateless | remaining_accounts | 14714 | 63 | 0.1237 | 0.0062 | 0.0277 |
| stateless | first_five_sessions | 700 | 32 | 0.9063 | 0.0090 | 0.0433 |
| stateless | later_sessions | 14668 | 614 | 0.9095 | 0.0098 | 0.0390 |
| stateless | cold_start | 140 | 6 | 1.0000 | 0.0012 | 0.0078 |
| historical_mean | all_accounts | 15368 | 646 | 0.9272 | 0.0082 | 0.0363 |
| historical_mean | dominant_six | 654 | 583 | 0.9885 | 0.0753 | 0.2631 |
| historical_mean | remaining_accounts | 14714 | 63 | 0.1033 | 0.0052 | 0.0262 |
| historical_mean | first_five_sessions | 700 | 32 | 0.9177 | 0.0081 | 0.0424 |
| historical_mean | later_sessions | 14668 | 614 | 0.9276 | 0.0082 | 0.0360 |
| historical_mean | cold_start | 140 | 6 | 1.0000 | 0.0012 | 0.0078 |
| historical_ew | all_accounts | 15368 | 646 | 0.9263 | 0.0083 | 0.0368 |
| historical_ew | dominant_six | 654 | 583 | 0.9889 | 0.0764 | 0.2630 |
| historical_ew | remaining_accounts | 14714 | 63 | 0.0903 | 0.0053 | 0.0267 |
| historical_ew | first_five_sessions | 700 | 32 | 0.9157 | 0.0083 | 0.0430 |
| historical_ew | later_sessions | 14668 | 614 | 0.9268 | 0.0083 | 0.0365 |
| historical_ew | cold_start | 140 | 6 | 1.0000 | 0.0012 | 0.0078 |

AP depends on subgroup prevalence. Compare variants within each subset. Brier score and log loss measure probability error; lower values are better. Blended scores are exploratory ranking signals and have not been independently calibrated.

![AP for each validation fold](fold_ap.png)

The CSV and JSON include each subset in each of five folds as well as pooled metrics. Fold variability matters, especially for isolated positives. The existing model was selected using these folds, so these results are exploratory rather than an independent generalization estimate. No automatic deployment decision is made from aggregate AP alone.

## Interpretation

- historical_mean changes overall pooled AP to 0.9272 and remaining-account AP to 0.1033; it improves remaining-account AP in 0/5 folds.
- historical_ew changes overall pooled AP to 0.9263 and remaining-account AP to 0.0903; it improves remaining-account AP in 0/5 folds.

The supplied-data run improves overall AP while reducing remaining-account AP in every fold for both history variants. Dominant-account AP also declines slightly. The overall ranking gain therefore should not be described as improved discrimination within either subgroup. Historical context can separate accounts globally while suppressing isolated suspicious sessions. Lower Brier scores coexist with worse remaining-account ranking, illustrating why probability error and subgroup AP must both be examined.

Retain the stateless deployment on this evidence. This result tests two fixed score-smoothing rules; it does not establish that raw telemetry history features cannot help. Those features remain a separate future experiment, with particular attention to isolated positives and independent validation. Account-level alerting is a different target and has not been evaluated here.

## Timing and deployment

Sorting and computing both variants took 0.1729 seconds on this run, excluding inference and IO. This is an offline measurement, not a streaming latency benchmark. Both variants require per-account count, sum, and exponential state. The deployed stateless artifact and replay path are preserved. Causal raw-telemetry features (E3) and stateful replay remain follow-up work requiring training-fold-safe transforms and shared training/replay semantics.

## Reproduce

Run `make history-analysis` after `make experiments`. Aggregate metrics and this figure are saved here. Per-session scores remain local under `outputs/history_analysis/`.
