# Account history experiment

## Method

Reuse the selected model's account-disjoint OOF scores after checking source data, configuration, row identities, labels, accounts, and fold allocation. The two score-aggregation variants require no refitting. Both use a fixed blend weight of 0.3; the exponential update weight is also fixed at 0.3. These values were chosen before this run and were not tuned.


E3 adds ten raw-telemetry history features to the selected logistic regression: previous session count, seconds since the last session, counts in the previous hour and 24 hours, and historical means and current-minus-mean deviations for handshake time, retry count, and sensor consistency. Means skip missing/nonfinite readings and use all earlier observations. Window lower boundaries are included; the current timestamp is excluded. First-session counts are zero; unavailable means, deviations, and elapsed time remain missing.

Features are computed independently within each account before splitting. This is safe here because accounts never span folds and extraction uses neither labels, scores, fitted population statistics, nor later sessions. All models start with empty account history. Median imputation and scaling, including the ten new features, are fitted on training folds only. All original model settings and folds are retained. The diagnostic fits five pipelines without replacing deployment; `make report` separately refits the deployed E3 artifact on all labeled sessions.


For E1/E2, sort each account by timezone-aware event time and aggregate only earlier stateless scores. Cold starts retain the current score. Equal-timestamp sessions share pre-batch history; their mean updates the exponential state with retention (1 - 0.3) raised to the batch size. E3 instead uses earlier raw telemetry, with no score blending. Session ID breaks ties only for membership of the first-five evaluation subset.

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
| telemetry_history | all_accounts | 15368 | 646 | 0.9442 | 0.0067 | 0.0293 |
| telemetry_history | dominant_six | 654 | 583 | 0.9927 | 0.0552 | 0.1850 |
| telemetry_history | remaining_accounts | 14714 | 63 | 0.1260 | 0.0045 | 0.0223 |
| telemetry_history | first_five_sessions | 700 | 32 | 0.9147 | 0.0084 | 0.0395 |
| telemetry_history | later_sessions | 14668 | 614 | 0.9456 | 0.0066 | 0.0288 |
| telemetry_history | cold_start | 140 | 6 | 0.9583 | 0.0072 | 0.0271 |

AP depends on subgroup prevalence. Compare variants within each subset. Brier score and log loss measure probability error; lower values are better. Blended scores are exploratory ranking signals and have not been independently calibrated.

![AP for each validation fold](fold_ap.png)

The CSV and JSON include each subset in each of five folds as well as pooled metrics. Fold variability matters, especially for isolated positives. The existing model was selected using these folds, so these results are exploratory rather than an independent generalization estimate. No automatic deployment decision is made from aggregate AP alone.

## Interpretation

- historical_mean changes overall pooled AP to 0.9272 and remaining-account AP to 0.1033; it improves remaining-account AP in 0/5 folds.
- historical_ew changes overall pooled AP to 0.9263 and remaining-account AP to 0.0903; it improves remaining-account AP in 0/5 folds.
- telemetry_history changes overall pooled AP to 0.9442 and remaining-account AP to 0.1260; it improves remaining-account AP in 3/5 folds.

For E1 and E2, the supplied-data run improves overall AP while reducing remaining-account AP in every fold. Dominant-account AP also declines slightly. Their overall ranking gain therefore should not be described as improved discrimination within either subgroup. Historical context can separate accounts globally while suppressing isolated suspicious sessions. Lower Brier scores coexist with worse remaining-account ranking, illustrating why probability error and subgroup AP must both be examined.

E1/E2 remain excluded from deployment. Their fixed score-smoothing rules are distinct from E3's learned raw-telemetry features. Account-level alerting is a different target and has not been evaluated here.


## E3 raw-telemetry findings

E3 changes pooled AP from 0.9095 to 0.9442, Brier score from 0.0097 to 0.0067, and log loss from 0.0392 to 0.0293. The table and figure show whether this improvement extends to remaining accounts and cold starts. Each fold is included in the CSV/JSON; pooled AP and mean fold AP are different summaries.

On the supplied data, E3 improves overall AP in all five folds, but remaining-account AP improves in only three. Pooled remaining-account AP rises modestly from 0.1237 to 0.1260, with a substantial decline in fold 2. Cold-start pooled AP falls from 1.0000 to 0.9583 and Brier score worsens from 0.0012 to 0.0072. Only six of 140 cold-start sessions are positive. Each individual cold-start fold still has AP 1.0; pooling predictions from different fold models changes their relative ranking. This distinction and the small sample limit conclusions about first-session generalization.

E3 is now the deployed model, refitted on all labeled sessions. Its five-fold metrics reproduce this experiment. The overall improvement is accepted alongside modest remaining-account gains and worse cold starts; these reused folds remain exploratory evidence, not an independent test. Training and replay share a causal feature engine; SQLite commits account state with each score and checkpoint. Equal timestamps remain separate from their own history, invalid/late records do not advance state, and late accepted-account timestamps are rejected explicitly. History has no account expiry yet; production retention policy and drift evaluation remain open. External published scores are not a controlled comparison and are excluded.

| Configuration | Subset | Mean fold AP | Sample SD |
|---|---|---|---|
| stateless | all_accounts | 0.9055 | 0.0435 |
| telemetry_history | all_accounts | 0.9415 | 0.0311 |
| stateless | remaining_accounts | 0.1463 | 0.0926 |
| telemetry_history | remaining_accounts | 0.1632 | 0.0682 |
| stateless | cold_start | 1.0000 | 0.0000 |
| telemetry_history | cold_start | 1.0000 | 0.0000 |


## Timing and deployment

Sorting and computing both score-aggregation variants took 0.1946 seconds on this historical run, excluding inference and IO. This is an offline measurement, not a streaming latency benchmark. E3 deployment adds per-account running statistics and a 24-hour timestamp window; the statistics and pending equal-timestamp observations are recovered transactionally. See [current evaluation](../evaluation.md) for the deployed configuration and README for operational verification.

## Reproduce

Run `make telemetry-analysis` after `make experiments`. Aggregate metrics and this figure are saved here. Per-session scores remain local under `outputs/telemetry_analysis/`.
