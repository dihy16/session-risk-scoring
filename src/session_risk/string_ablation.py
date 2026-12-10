"""Compare structured inputs alone with the selected string-feature pipeline."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from session_risk.data import read_labeled_sessions
from session_risk.features import RAW_CATEGORIES, RAW_FEATURE_FIELDS, RAW_NUMERIC_FIELDS
from session_risk.sensor_analysis import load_reference, subgroup_masks, summarize_predictions, write_csv
from session_risk.split import iter_account_folds
from session_risk.train import ModelConfig, collect_fold_predictions


def run_analysis(input_path, output):
    manifest = json.loads(Path("reports/experiments/comparison.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(input_path.read_bytes()).hexdigest()
    if digest != manifest["input_sha256"]:
        raise ValueError("Input differs from the reference experiments. Run make experiments first.")
    selected = manifest["selected"]
    config = ModelConfig(**json.loads(Path("artifacts/model_config.json").read_text(encoding="utf-8")))
    if config != ModelConfig(**manifest["configurations"][selected]):
        raise ValueError("Selected configuration differs from the reference experiments.")
    sessions = read_labeled_sessions(input_path, required_fields=RAW_FEATURE_FIELDS)
    labels = np.array([int(row.pop("label")) for row in sessions])
    accounts = np.array([row["account_id"] for row in sessions])
    splits = list(iter_account_folds(labels, accounts))
    folds = np.zeros(len(labels), dtype=int)
    for fold, (_, indices) in enumerate(splits, 1):
        folds[indices] = fold
    reference_path = Path("outputs/experiments") / selected / "oof_predictions.csv"
    reference = load_reference(reference_path, sessions, labels, accounts, folds)
    print("Evaluating structured-only inputs on the same five account folds", flush=True)
    alternative = collect_fold_predictions(sessions, labels, accounts, config=config,
                                           split_indices=splits, structured_only=True)
    if not np.array_equal(folds, alternative.validation_folds):
        raise ValueError("Structured-only and reference folds differ.")
    variants = {"structured_only": alternative.scores, "selected_model": reference}
    metrics = []
    for name, scores in variants.items():
        for group, mask in subgroup_masks(labels, accounts).items():
            for fold in ("pooled", *range(1, 6)):
                subset = mask if fold == "pooled" else mask & (folds == fold)
                metrics.append({"configuration": name, "subgroup": group, "fold": fold,
                                **summarize_predictions(labels, scores, accounts, subset)})
    summary = {"input_sha256": digest,
               "reference_predictions_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
               "reference_configuration": asdict(config), "additional_cv_fits": len(splits),
               "structured_numeric_columns": list(RAW_NUMERIC_FIELDS),
               "structured_categorical_columns": list(RAW_CATEGORIES),
               "removed_source_columns": ["event_ts", "sensor_payload", "granted_permissions", "client_ua"],
               "metrics": metrics}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "metrics.csv", metrics)
    (output / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    local = Path("outputs/string_ablation")
    local.mkdir(parents=True, exist_ok=True)
    write_csv(local / "oof_predictions.csv", [
        {"session_id": row["session_id"], "account_id": accounts[index], "label": int(labels[index]),
         "validation_fold": int(folds[index]), "risk_score": float(alternative.scores[index])}
        for index, row in enumerate(sessions)])
    save_report(summary, output)
    print(f"Saved string-feature ablation to {output}; deployed model preserved.")
    return summary


def save_report(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    groups = ("all_accounts", "dominant_six", "remaining_accounts")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained")
    for ax, group in zip(axes, groups):
        for name in ("structured_only", "selected_model"):
            rows = [r for r in summary["metrics"] if r["configuration"] == name
                    and r["subgroup"] == group and r["fold"] != "pooled"]
            ax.plot([r["fold"] for r in rows], [r["average_precision"] for r in rows], marker="o",
                    label=name.replace("_", " "))
        ax.set(title=group.replace("_", " "), xlabel="Validation fold", ylabel="Average precision", xticks=range(1, 6))
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Added value of features derived from string inputs")
    fig.savefig(output / "fold_ap.png", dpi=160)
    plt.close(fig)
    def fmt(value):
        return "n/a" if value is None else f"{value:.4f}"
    table = "\n".join(
        f"| {r['configuration']} | {r['subgroup']} | {r['sessions']} | {r['positives']} | "
        f"{fmt(r['average_precision'])} | {fmt(r['brier_score'])} | {fmt(r['log_loss'])} |"
        for r in summary["metrics"] if r["fold"] == "pooled")
    differences = []
    for group in groups:
        values = {name: [r["average_precision"] for r in summary["metrics"] if r["configuration"] == name
                        and r["subgroup"] == group and r["fold"] != "pooled"]
                  for name in ("structured_only", "selected_model")}
        wins = sum(a > b for a, b in zip(values["selected_model"], values["structured_only"], strict=True))
        differences.append(f"| {group} | {np.mean(values['structured_only']):.4f} | "
                           f"{np.mean(values['selected_model']):.4f} | {wins}/5 |")
    report = f"""# String-feature ablation

## Method

Compare the selected stateless model with a structured-only logistic regression using identical account-grouped folds, classifier settings, training-fold median imputation/scaling, and one-hot encoding. The reference is reused only after checking input hash, configuration, row identities, labels, accounts, and folds. Five additional models are fitted. The deployed artifact is preserved.

Structured-only retains the eleven numeric columns ({', '.join(RAW_NUMERIC_FIELDS)}) and three existing categorical columns ({', '.join(RAW_CATEGORIES)}). It excludes all features derived from event_ts, sensor_payload, granted_permissions, and client_ua: UTC hour/weekday, sensor counts/flags/statistics, permission counts/flags, and app version. The selected model already excludes app major version, so client_ua adds no feature to either side. Existing OS and build-channel fields are retained as independently supplied structured columns.

IDs, noise columns, supplied hour_of_day, and account-history features remain excluded in both variants, matching the selected stateless model. This tests the added value of the currently retained string-derived features jointly; it does not isolate the value of each source or establish the best possible structured-only model.

## Results

| Configuration | Subgroup | Sessions | Positives | Pooled AP | Brier | Log loss |
|---|---|---|---|---|---|---|
{table}

| Subgroup | Structured-only mean fold AP | Selected mean fold AP | Folds favoring selected |
|---|---|---|---|
{chr(10).join(differences)}

![Per-fold AP comparison](fold_ap.png)

AP depends on prevalence, so compare variants within each subgroup. Pooled AP and mean fold AP are different summaries. The CSV and JSON contain fold-level and pooled AP, ROC AUC, Brier score, and log loss. Retrospective subgroup labels are used only for evaluation. The selected configuration was chosen on these same folds; this final diagnostic is exploratory and is not an independent estimate of future performance. No further tuning or automatic model replacement is performed.

## Reproduce

Run `make string-ablation` after `make experiments`. Aggregate metrics and the figure are stored here; per-session predictions remain local under `outputs/string_ablation/`.
"""
    (output / "comparison.md").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("sessions_train.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/string_ablation"))
    args = parser.parse_args()
    try:
        run_analysis(args.input, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"String ablation failed: {error}\n")


if __name__ == "__main__":
    main()
