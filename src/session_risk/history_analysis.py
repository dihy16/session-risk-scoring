"""Evaluate causal risk history on saved account-disjoint OOF predictions."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from session_risk.data import read_labeled_sessions
from session_risk.features import RAW_FEATURE_FIELDS
from session_risk.history import aggregate_history
from session_risk.sensor_analysis import load_reference, subgroup_masks, summarize_predictions, write_csv
from session_risk.split import iter_account_folds
from session_risk.train import ModelConfig, collect_fold_predictions
from session_risk.telemetry_history import HISTORY_FEATURES, add_telemetry_history


def run_analysis(input_path, output, *, telemetry=False):
    manifest = json.loads(Path("reports/experiments/comparison.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(input_path.read_bytes()).hexdigest()
    if digest != manifest["input_sha256"]:
        raise ValueError("Input differs from the saved experiments. Run make experiments first.")
    selected = manifest["selected"]
    config = ModelConfig(**json.loads(Path("artifacts/model_config.json").read_text(encoding="utf-8")))
    if config != ModelConfig(**manifest["configurations"][selected]):
        raise ValueError("Selected configuration differs from the saved experiments.")
    sessions = read_labeled_sessions(input_path, required_fields=RAW_FEATURE_FIELDS)
    labels = np.array([int(row.pop("label")) for row in sessions])
    accounts = np.array([row["account_id"] for row in sessions])
    folds = np.zeros(len(labels), dtype=int)
    splits = list(iter_account_folds(labels, accounts))
    for fold, (_, indices) in enumerate(splits, 1):
        folds[indices] = fold
    reference_path = Path("outputs/experiments") / selected / "oof_predictions.csv"
    reference = load_reference(reference_path, sessions, labels, accounts, folds)
    start = perf_counter()
    history = aggregate_history(sessions, reference, folds)
    elapsed = perf_counter() - start
    variants = {"stateless": reference, "historical_mean": history["historical_mean"],
                "historical_ew": history["historical_ew"]}
    telemetry_seconds = None
    if telemetry:
        print("Evaluating ten causal telemetry features on the same five folds", flush=True)
        started = perf_counter()
        enriched = add_telemetry_history(sessions)
        evaluation = collect_fold_predictions(enriched, labels, accounts, config=config,
                                               split_indices=splits, extra_numeric_features=HISTORY_FEATURES)
        if not np.array_equal(evaluation.validation_folds, folds):
            raise ValueError("Telemetry and reference fold allocations differ.")
        variants["telemetry_history"] = evaluation.scores
        telemetry_seconds = perf_counter() - started
    masks = subgroup_masks(labels, accounts)
    masks["first_five_sessions"] = history["session_position"] <= 5
    masks["later_sessions"] = history["session_position"] > 5
    masks["cold_start"] = history["prior_sessions"] == 0
    metrics = []
    for name, scores in variants.items():
        for group, mask in masks.items():
            for fold in ("pooled", *range(1, 6)):
                selected_mask = mask if fold == "pooled" else mask & (folds == fold)
                metrics.append({"configuration": name, "subgroup": group, "fold": fold,
                                **summarize_predictions(labels, scores, accounts, selected_mask)})
    summary = {"input_sha256": digest,
               "reference_predictions_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
               "selected_configuration": asdict(config), "alpha": 0.3, "ew_update_weight": 0.3,
               "additional_cv_fits": len(splits) if telemetry else 0,
               "telemetry_features": list(HISTORY_FEATURES) if telemetry else [],
               "telemetry_experiment_seconds": telemetry_seconds, "history_simulation_seconds": elapsed,
               "timing_scope": "Offline sorting plus both history variants; excludes model inference and file IO.",
               "metrics": metrics}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "metrics.csv", metrics)
    (output / "history_analysis.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    local = Path("outputs/telemetry_analysis" if telemetry else "outputs/history_analysis")
    local.mkdir(parents=True, exist_ok=True)
    write_csv(local / "oof_predictions.csv", [
        {"session_id": row["session_id"], "account_id": accounts[index], "label": int(labels[index]),
         "validation_fold": int(folds[index]), "prior_sessions": int(history["prior_sessions"][index]),
         **{name: float(scores[index]) for name, scores in variants.items()}}
        for index, row in enumerate(sessions)])
    save_report(summary, output)
    print(f"Saved history experiment to {output}; deployed model preserved.")
    return summary


def save_report(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    pooled = [row for row in summary["metrics"] if row["fold"] == "pooled"]
    groups = list(dict.fromkeys(row["subgroup"] for row in pooled))
    names = tuple(dict.fromkeys(row["configuration"] for row in pooled))
    telemetry = "telemetry_history" in names
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained")
    for ax, group in zip(axes, groups[:3]):
        for name in names:
            rows = [row for row in summary["metrics"] if row["subgroup"] == group
                    and row["configuration"] == name and row["fold"] != "pooled"]
            ax.plot([row["fold"] for row in rows], [row["average_precision"] for row in rows],
                    marker="o", label=name.replace("_", " "))
        ax.set(title=group.replace("_", " "), xlabel="Validation fold", ylabel="Average precision", xticks=range(1, 6))
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Exploratory account history comparison")
    fig.savefig(output / "fold_ap.png", dpi=160)
    plt.close(fig)
    def fmt(value):
        return "n/a" if value is None else f"{value:.4f}"
    table = "\n".join(
        f"| {row['configuration']} | {row['subgroup']} | {row['sessions']} | {row['positives']} | "
        f"{fmt(row['average_precision'])} | {fmt(row['brier_score'])} | {fmt(row['log_loss'])} |" for row in pooled)
    by_group = {(row["configuration"], row["subgroup"]): row for row in pooled}
    comparisons = []
    for name in names[1:]:
        improved = sum(
            next(row for row in summary["metrics"] if row["configuration"] == name
                 and row["subgroup"] == "remaining_accounts" and row["fold"] == fold)["average_precision"]
            > next(row for row in summary["metrics"] if row["configuration"] == "stateless"
                   and row["subgroup"] == "remaining_accounts" and row["fold"] == fold)["average_precision"]
            for fold in range(1, 6))
        comparisons.append(
            f"- {name} changes overall pooled AP to {fmt(by_group[name, 'all_accounts']['average_precision'])} "
            f"and remaining-account AP to {fmt(by_group[name, 'remaining_accounts']['average_precision'])}; "
            f"it improves remaining-account AP in {improved}/5 folds.")
    comparison_text = "\n".join(comparisons)
    telemetry_method = ""
    telemetry_results = ""
    if telemetry:
        telemetry_method = """
E3 adds ten raw-telemetry history features to the selected logistic regression: previous session count, seconds since the last session, counts in the previous hour and 24 hours, and historical means and current-minus-mean deviations for handshake time, retry count, and sensor consistency. Means skip missing/nonfinite readings and use all earlier observations. Window lower boundaries are included; the current timestamp is excluded. First-session counts are zero; unavailable means, deviations, and elapsed time remain missing.

Features are computed independently within each account before splitting. This is safe here because accounts never span folds and extraction uses neither labels, scores, fitted population statistics, nor later sessions. All models start with empty account history. Median imputation and scaling, including the ten new features, are fitted on training folds only. All original model settings and folds are retained. Five fresh pipelines are trained; the existing artifact is not refitted or replaced.
"""
        baseline = by_group["stateless", "all_accounts"]
        e3 = by_group["telemetry_history", "all_accounts"]
        telemetry_results = f"""
## E3 raw-telemetry findings

E3 changes pooled AP from {fmt(baseline['average_precision'])} to {fmt(e3['average_precision'])}, Brier score from {fmt(baseline['brier_score'])} to {fmt(e3['brier_score'])}, and log loss from {fmt(baseline['log_loss'])} to {fmt(e3['log_loss'])}. The table and figure show whether this improvement extends to remaining accounts and cold starts. Each fold is included in the CSV/JSON; pooled AP and mean fold AP are different summaries.

On the supplied data, E3 improves overall AP in all five folds, but remaining-account AP improves in only three. Pooled remaining-account AP rises modestly from 0.1237 to 0.1260, with a substantial decline in fold 2. Cold-start pooled AP falls from 1.0000 to 0.9583 and Brier score worsens from 0.0012 to 0.0072. Only six of 140 cold-start sessions are positive. Each individual cold-start fold still has AP 1.0; pooling predictions from different fold models changes their relative ranking. This distinction and the small sample limit conclusions about first-session generalization.

This experiment is the final planned substantial modeling comparison. These reused validation folds provide exploratory evidence, not an independent test. Stateful deployment would additionally require causal feature parity, late-event and tie handling, state persistence/expiry, crash recovery, and online latency checks. Keep the current stateless artifact until that engineering work and the subgroup trade-off are reviewed. External published AP numbers are not a controlled comparison with these folds and are excluded from the experiment table.
"""
        fold_table = []
        for group in ("all_accounts", "remaining_accounts", "cold_start"):
            for name in ("stateless", "telemetry_history"):
                values = [row["average_precision"] for row in summary["metrics"] if row["configuration"] == name
                          and row["subgroup"] == group and row["fold"] != "pooled" and row["average_precision"] is not None]
                fold_table.append(f"| {name} | {group} | {fmt(float(np.mean(values)))} | {fmt(float(np.std(values, ddof=1)))} |")
        telemetry_results += "\n| Configuration | Subset | Mean fold AP | Sample SD |\n|---|---|---|---|\n" + "\n".join(fold_table) + "\n"
    text = f"""# Account history experiment

## Method

Reuse the selected model's account-disjoint OOF scores after checking source data, configuration, row identities, labels, accounts, and fold allocation. The two score-aggregation variants require no refitting. Both use a fixed blend weight of 0.3; the exponential update weight is also fixed at 0.3. These values were chosen before this run and were not tuned.

{telemetry_method}

For each account, sort by timezone-aware event time and compute history from strictly earlier timestamps. Cold starts retain the current score. Only original stateless scores update history. Equal-timestamp sessions share pre-batch history; their mean updates the exponential state with retention (1 - 0.3) raised to the batch size. This makes scores invariant to input order within timestamp ties. Session ID breaks ties only for membership of the first-five evaluation subset.

Every account is held out in exactly one fold, so its prior predictions come from the same model trained without that account. Labels define retrospective subgroups and evaluation metrics only. This simulator assumes event-time ordered delivery with a complete history, empty state for every new account, and no TTL. Late events, rejected records, persistent state, restart semantics, and production latency need separate design before deployment.

## Pooled results

| Configuration | Subset | Sessions | Positives | AP | Brier | Log loss |
|---|---|---|---|---|---|---|
{table}

AP depends on subgroup prevalence. Compare variants within each subset. Brier score and log loss measure probability error; lower values are better. Blended scores are exploratory ranking signals and have not been independently calibrated.

![AP for each validation fold](fold_ap.png)

The CSV and JSON include each subset in each of five folds as well as pooled metrics. Fold variability matters, especially for isolated positives. The existing model was selected using these folds, so these results are exploratory rather than an independent generalization estimate. No automatic deployment decision is made from aggregate AP alone.

## Interpretation

{comparison_text}

For E1 and E2, the supplied-data run improves overall AP while reducing remaining-account AP in every fold. Dominant-account AP also declines slightly. Their overall ranking gain therefore should not be described as improved discrimination within either subgroup. Historical context can separate accounts globally while suppressing isolated suspicious sessions. Lower Brier scores coexist with worse remaining-account ranking, illustrating why probability error and subgroup AP must both be examined.

Retain the stateless deployment rather than adopting E1/E2 on this evidence. Their results test two fixed score-smoothing rules and do not establish that raw telemetry history features cannot help. Account-level alerting is a different target and has not been evaluated here.

{telemetry_results}

## Timing and deployment

Sorting and computing both score-aggregation variants took {summary['history_simulation_seconds']:.4f} seconds on this run, excluding inference and IO. This is an offline measurement, not a streaming latency benchmark. Both variants require per-account count, sum, and exponential state. The deployed stateless artifact and replay path are preserved. E3 feature construction and five-fold training duration, when requested, is saved separately in the JSON and includes training. Stateful replay remains follow-up work requiring shared training/replay semantics.

## Reproduce

Run `make {'telemetry-analysis' if telemetry else 'history-analysis'}` after `make experiments`. Aggregate metrics and this figure are saved here. Per-session scores remain local under `outputs/{'telemetry_analysis' if telemetry else 'history_analysis'}/`.
"""
    (output / "history_analysis.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("sessions_train.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/history"))
    parser.add_argument("--telemetry", action="store_true", help="Also train E3 with ten causal telemetry features")
    args = parser.parse_args()
    try:
        run_analysis(args.input, args.output, telemetry=args.telemetry)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"History analysis failed: {error}\n")


if __name__ == "__main__":
    main()
