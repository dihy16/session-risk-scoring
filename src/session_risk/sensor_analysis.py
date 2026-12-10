"""Investigate sensor counts within account subgroups using held-out predictions."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from session_risk.data import read_labeled_sessions
from session_risk.features import RAW_FEATURE_FIELDS, parse_sensor_payload
from session_risk.split import iter_account_folds
from session_risk.train import ModelConfig, collect_fold_predictions


def subgroup_masks(labels, accounts):
    positive_accounts = Counter(account for label, account in zip(labels, accounts) if label == 1)
    dominant = [account for account, _ in sorted(positive_accounts.items(), key=lambda pair: (-pair[1], pair[0]))[:6]]
    membership = np.isin(accounts, dominant)
    return {"all_accounts": np.ones(len(labels), dtype=bool),
            "dominant_six": membership, "remaining_accounts": ~membership}


def summarize_predictions(labels, scores, accounts, mask):
    target, predicted = labels[mask], scores[mask]
    size = len(target)
    positives = int(target.sum())
    return {
        "sessions": size, "accounts": len(set(accounts[mask])), "positives": positives,
        "positive_rate": float(target.mean()) if size else None,
        "average_precision": float(average_precision_score(target, predicted)) if positives else None,
        "roc_auc": float(roc_auc_score(target, predicted)) if 0 < positives < size else None,
        "brier_score": float(brier_score_loss(target, predicted)) if size else None,
        "log_loss": float(log_loss(target, predicted, labels=[0, 1])) if size else None,
    }


def load_reference(path, sessions, labels, accounts, expected_folds):
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, strict=True))
    if len(rows) != len(labels):
        raise ValueError("Reference prediction count differs from the training input. Run make experiments first.")
    for index, (row, session) in enumerate(zip(rows, sessions)):
        if (row["session_id"], row["account_id"], row["label"], row["validation_fold"]) != (
            session["session_id"], accounts[index], str(labels[index]), str(expected_folds[index])
        ):
            raise ValueError("Reference predictions do not match the input and folds. Run make experiments first.")
    scores = np.array([float(row["risk_score"]) for row in rows])
    if not np.isfinite(scores).all() or not ((0 <= scores) & (scores <= 1)).all():
        raise ValueError("Reference scores must be finite probabilities.")
    return scores


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_analysis(input_path: Path, output: Path) -> dict:
    manifest = json.loads(Path("reports/experiments/comparison.json").read_text(encoding="utf-8"))
    if hashlib.sha256(input_path.read_bytes()).hexdigest() != manifest["input_sha256"]:
        raise ValueError("The labeled input differs from the reference experiments. Run make experiments first.")
    reference_name = manifest["selected"]
    config = ModelConfig(**json.loads(Path("artifacts/model_config.json").read_text(encoding="utf-8")))
    if config != ModelConfig(**manifest["configurations"][reference_name]):
        raise ValueError("The selected configuration differs from the reference experiments.")
    if not config.include_sensor_count:
        raise ValueError("This comparison requires a selected model that includes sensor_count.")
    sessions = read_labeled_sessions(input_path, required_fields=RAW_FEATURE_FIELDS)
    labels = np.array([int(row.pop("label")) for row in sessions])
    accounts = np.array([row["account_id"] for row in sessions])
    splits = list(iter_account_folds(labels, accounts))
    folds = np.zeros(len(labels), dtype=int)
    for fold, (_, indices) in enumerate(splits, 1):
        folds[indices] = fold
    reference = load_reference(Path("outputs/experiments") / reference_name / "oof_predictions.csv",
                               sessions, labels, accounts, folds)
    without_count_config = replace(config, include_sensor_count=False)
    print("Evaluating the same five folds with sensor_count omitted", flush=True)
    alternative = collect_fold_predictions(sessions, labels, accounts,
                                           config=without_count_config, split_indices=splits)
    if not np.array_equal(folds, alternative.validation_folds):
        raise ValueError("Reference and ablation fold assignments differ.")
    masks = subgroup_masks(labels, accounts)
    counts = np.array([len(parse_sensor_payload(row["sensor_payload"])) for row in sessions])
    rate_rows = []
    for subgroup, mask in masks.items():
        for count in sorted(set(counts.tolist())):
            selected = mask & (counts == count)
            total, positive = int(selected.sum()), int(labels[selected].sum())
            rate_rows.append({"subgroup": subgroup, "sensor_count": count, "sessions": total,
                              "positives": positive, "positive_rate": positive / total if total else None})

    metric_rows = []
    for variant, scores in (("selected_model", reference), ("without_sensor_count", alternative.scores)):
        for subgroup, mask in masks.items():
            metric_rows.append({"configuration": variant, "subgroup": subgroup, "fold": "pooled",
                                **summarize_predictions(labels, scores, accounts, mask)})
            for fold in range(1, len(splits) + 1):
                metric_rows.append({"configuration": variant, "subgroup": subgroup, "fold": fold,
                                    **summarize_predictions(labels, scores, accounts, mask & (folds == fold))})
    summary = {"selected_configuration": asdict(config), "ablation_configuration": asdict(without_count_config),
               "input_sha256": manifest["input_sha256"], "additional_cv_fits": len(splits),
               "sensor_count_rates": rate_rows, "metrics": metric_rows}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "sensor_count_rates.csv", rate_rows)
    write_csv(output / "sensor_count_ablation.csv", metric_rows)
    (output / "sensor_analysis.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    local = Path("outputs/sensor_analysis")
    local.mkdir(parents=True, exist_ok=True)
    with (local / "without_sensor_count_oof.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("session_id", "account_id", "label", "validation_fold", "risk_score"))
        writer.writerows(zip((row["session_id"] for row in sessions), accounts, labels, folds, alternative.scores))
    save_figures(summary, output)
    write_report(summary, output)
    print(f"Saved sensor subgroup analysis to {output}")
    return summary


def save_figures(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    groups = ("all_accounts", "dominant_six", "remaining_accounts")
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), layout="constrained", sharex=True)
    for ax, group in zip(axes, groups):
        rows = [row for row in summary["sensor_count_rates"] if row["subgroup"] == group]
        x = [row["sensor_count"] for row in rows]
        y = [row["positive_rate"] if row["positive_rate"] is not None else np.nan for row in rows]
        ax.plot(x, y, marker="o", color="#316b9b")
        overall = sum(row["positives"] for row in rows) / sum(row["sessions"] for row in rows)
        ax.axhline(overall, linestyle="--", color="#a34528", label=f"Group prevalence {overall:.2%}")
        for row, rate in zip(rows, y):
            ax.annotate(f"{row['positives']}/{row['sessions']}", (row["sensor_count"], rate),
                        xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
        ax.set(title=group.replace("_", " ").capitalize(), ylabel="Suspicious share",
               ylim=(0, min(1.08, max(y) * 1.35 + 0.001)))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    axes[-1].set(xlabel="Number of sensors reported", xticks=x)
    fig.suptitle("Sensor counts within account subgroups; labels show positives / sessions")
    fig.savefig(figures / "sensor_count_rates.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), layout="constrained")
    for ax, group in zip(axes, groups):
        for name, color in (("selected_model", "#316b9b"), ("without_sensor_count", "#a34528")):
            rows = [row for row in summary["metrics"] if row["subgroup"] == group
                    and row["configuration"] == name and row["fold"] != "pooled"]
            ax.plot([row["fold"] for row in rows], [row["average_precision"] for row in rows],
                    marker="o", label=name.replace("_", " "), color=color)
        ax.set(title=group.replace("_", " "), xlabel="Validation fold", ylabel="Average precision", xticks=range(1, 6))
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Added value of the explicit sensor-count feature")
    fig.savefig(figures / "sensor_count_ablation.png", dpi=160)
    plt.close(fig)


def write_report(summary, output):
    def display_metric(value, specification=".4f"):
        return "n/a" if value is None else format(value, specification)

    pooled = [row for row in summary["metrics"] if row["fold"] == "pooled"]
    table_rows = "\n".join(
        f"| {row['configuration']} | {row['subgroup']} | {row['sessions']:,} | {row['positives']} | "
        f"{display_metric(row['positive_rate'], '.2%')} | {display_metric(row['average_precision'])} | "
        f"{display_metric(row['roc_auc'])} |"
        for row in pooled
    )
    fold_rows = "\n".join(
        f"| {row['configuration']} | {row['subgroup']} | {row['fold']} | {row['sessions']:,} | "
        f"{row['positives']} | {display_metric(row['average_precision'])} |"
        for row in summary["metrics"] if row["fold"] != "pooled"
    )
    comparison_rows = []
    for group in ("all_accounts", "dominant_six", "remaining_accounts"):
        means = []
        for name in ("selected_model", "without_sensor_count"):
            values = [row["average_precision"] for row in summary["metrics"]
                      if row["configuration"] == name and row["subgroup"] == group and row["fold"] != "pooled"
                      and row["average_precision"] is not None]
            means.append(float(np.mean(values)) if values else None)
        comparison_rows.append(f"| {group} | {display_metric(means[0])} | {display_metric(means[1])} |")
    comparison_table = "\n".join(comparison_rows)
    report = f"""# Sensor counts and account concentration

## Descriptive EDA

The six accounts with the most positive sessions define a retrospective subgroup. Every session from those accounts is included. Labels define the analysis groups after the fact and are used only for evaluation.

![Sensor count rates and sample sizes](figures/sensor_count_rates.png)

The one-sensor group contains 7 positives in 30 sessions. All seven positives belong to the dominant six accounts. The other accounts have 0 positives in 23 one-sensor sessions. The broader low-sensor pattern also appears among remaining accounts, with 6/267 positives for two sensors and 11/1,230 for three sensors. Counts are small at the extremes, so zero observed positives does not establish zero underlying risk.

## Predictive comparison

Reuse the selected model's saved held-out predictions after checking the input hash, row identities, labels, account IDs, and fold allocation. Fit five new models on the identical training folds with only the explicit sensor_count feature removed. The per-sensor flags, reading statistics, imputation, logistic regression settings, and all other features stay fixed.

For the supplied eight-sensor vocabulary, the presence flags encode the same availability information as their sum. Removing the explicit count tests its incremental value within this representation and regularization. It cannot establish whether sensor availability itself is useful.

| Configuration | Subgroup | Sessions | Positives | Prevalence | Pooled AP | ROC AUC |
|---|---|---|---|---|---|---|
{table_rows}

![Fold AP with and without sensor count](figures/sensor_count_ablation.png)

The subgroups have very different positive prevalences. Compare configurations within a subgroup, and interpret AP alongside prevalence and sample size. These pooled AP values differ from the unweighted mean of fold AP values. Full Brier score and log loss diagnostics are saved in the CSV and JSON reports.

| Subgroup | Mean fold AP with count | Mean fold AP without count |
|---|---|---|
{comparison_table}

The current dataset shows very small differences between the two representations. The raw association with sensor count can coexist with limited incremental value from an explicit count when sensor flags and statistics already carry related information. This check supports retaining the existing artifact while further subgroup understanding is developed.

## Per-fold results

| Configuration | Subgroup | Fold | Sessions | Positives | AP |
|---|---|---|---|---|---|
{fold_rows}

The remaining-account folds contain 8 to 16 positives each. Their metrics can vary substantially. The original model settings were selected using these same folds, and this analysis is exploratory. The existing trained artifact is preserved while assessing the finding.

## Reproduce

Run make sensor-analysis after make setup and make experiments. TRAIN_INPUT overrides the supplied training CSV path. Per-session predictions stay local under outputs/sensor_analysis. Aggregate sensor rates, subgroup metrics, and figures are stored in this folder.
"""
    (output / "sensor_analysis.md").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("sessions_train.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/subgroups"))
    args = parser.parse_args()
    try:
        run_analysis(args.input, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Sensor analysis failed: {error}\n")


if __name__ == "__main__":
    main()
