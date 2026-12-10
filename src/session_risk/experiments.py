"""Compare model choices on identical account-grouped folds and fit the selection."""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from session_risk.data import read_labeled_sessions
from session_risk.features import RAW_FEATURE_FIELDS
from session_risk.reporting import save_evaluation_report
from session_risk.split import iter_account_folds
from session_risk.train import ModelConfig, collect_fold_predictions, fit_and_save, model_metadata

MIN_AP_GAIN = 0.005
MIN_IMPROVED_FOLDS = 3


def experiment_configurations() -> dict[str, ModelConfig]:
    baseline = ModelConfig()
    return {
        "baseline": baseline,
        "without_major_version": replace(baseline, include_major_version=False),
        "sensor_count_only": replace(baseline, include_sensor_details=False),
        "balanced_class_weights": replace(baseline, class_weight="balanced"),
        "numeric_missing_indicators": replace(baseline, add_missing_indicators=True),
    }


def comparison(summary: dict, baseline: dict) -> dict:
    deltas = [row["average_precision"] - reference["average_precision"]
              for row, reference in zip(summary["folds"], baseline["folds"], strict=True)]
    gain = summary["mean_fold_average_precision"] - baseline["mean_fold_average_precision"]
    wins = sum(delta > 0 for delta in deltas)
    return {
        "mean_ap": summary["mean_fold_average_precision"],
        "ap_std": summary["fold_average_precision_sample_std"],
        "mean_ap_gain": gain,
        "improved_folds": wins,
        "qualifies": gain >= MIN_AP_GAIN and wins >= MIN_IMPROVED_FOLDS,
        "fold_ap_deltas": deltas,
        "mean_roc_auc": float(np.mean([row["roc_auc"] for row in summary["folds"]])),
        "mean_brier_score": float(np.mean([row["brier_score"] for row in summary["folds"]])),
        "mean_log_loss": float(np.mean([row["log_loss"] for row in summary["folds"]])),
    }


def combine_changes(configurations: dict[str, ModelConfig], names: list[str]) -> ModelConfig:
    settings = asdict(ModelConfig())
    for name in names:
        settings.update({key: value for key, value in asdict(configurations[name]).items()
                         if value != getattr(ModelConfig(), key)})
    return ModelConfig(**settings)


def run_experiments(input_path: Path, report_dir: Path, local_dir: Path, output_path: Path) -> dict:
    sessions = read_labeled_sessions(input_path, required_fields=RAW_FEATURE_FIELDS)
    labels = [int(row.pop("label")) for row in sessions]
    groups = [row["account_id"] for row in sessions]
    split_indices = list(iter_account_folds(labels, groups))
    fold_hash = hashlib.sha256(json.dumps(split_indices).encode()).hexdigest()
    configurations = experiment_configurations()
    evaluations, summaries, comparisons = {}, {}, {}

    def evaluate(name: str) -> None:
        print(f"Evaluating {name}", flush=True)
        evaluation = collect_fold_predictions(sessions, labels, groups, config=configurations[name],
                                               split_indices=split_indices)
        evaluations[name] = evaluation
        summaries[name] = save_evaluation_report(
            sessions, labels, groups, evaluation.scores, evaluation.validation_folds,
            report_dir / "experiments" / name, model_settings=model_metadata(configurations[name]),
            prediction_dir=local_dir / name,
        )
        comparisons[name] = comparison(summaries[name], summaries["baseline"])
        print(f"{name}: mean AP={comparisons[name]['mean_ap']:.6f}, "
              f"gain={comparisons[name]['mean_ap_gain']:+.6f}, "
              f"improved folds={comparisons[name]['improved_folds']}/5", flush=True)

    for name in list(configurations):
        evaluate(name)
    promising = [name for name, result in comparisons.items() if result["qualifies"]]
    if len(promising) > 1:
        configurations["combined"] = combine_changes(configurations, promising)
        evaluate("combined")
    candidates = ["baseline", *[name for name, result in comparisons.items() if result["qualifies"]]]
    selected = max(candidates, key=lambda name: comparisons[name]["mean_ap"])
    selection = {
        "selected": selected,
        "selection_rule": {"minimum_mean_ap_gain": MIN_AP_GAIN, "minimum_improved_folds": MIN_IMPROVED_FOLDS},
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "fold_allocation_sha256": fold_hash,
        "cv_fits": len(configurations) * len(split_indices),
        "configurations": {name: asdict(config) for name, config in configurations.items()},
        "comparisons": comparisons,
        "inference": "Model-selection results on reused validation folds; future accounts require independent evaluation.",
    }
    destination = report_dir / "experiments"
    (destination / "comparison.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    with (destination / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        columns = ["configuration", "mean_ap", "ap_std", "mean_ap_gain", "improved_folds", "qualifies",
                   "mean_roc_auc", "mean_brier_score", "mean_log_loss"]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for name, result in comparisons.items():
            writer.writerow({"configuration": name, **{key: result[key] for key in columns[1:]}})

    save_comparison_figures(comparisons, evaluations, labels, destination)
    selected_evaluation = evaluations[selected]
    save_evaluation_report(
        sessions, labels, groups, selected_evaluation.scores, selected_evaluation.validation_folds, report_dir,
        model_settings=model_metadata(configurations[selected]), prediction_dir=local_dir / selected,
    )
    fit_and_save(sessions, labels, output_path, config=configurations[selected])
    config_path = output_path.with_name("model_config.json")
    config_path.write_text(json.dumps(asdict(configurations[selected]), indent=2) + "\n", encoding="utf-8")
    write_comparison_report(selection, destination)
    print(f"Selected {selected}. Saved verified full-data model to {output_path} and configuration to {config_path}")
    return selection


def save_comparison_figures(comparisons, evaluations, labels, destination):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from sklearn.metrics import precision_recall_curve

    figures = destination / "figures"
    figures.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for name, result in comparisons.items():
        if name != "baseline":
            ax.plot(range(1, 6), result["fold_ap_deltas"], marker="o", label=name.replace("_", " "))
    ax.axhline(0, color="black", linewidth=1)
    ax.set(xlabel="Validation fold", ylabel="AP difference from baseline", xticks=range(1, 6),
           title="Changes in held-out ranking performance")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    fig.savefig(figures / "fold_ap_differences.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for name, evaluation in evaluations.items():
        precision, recall, _ = precision_recall_curve(labels, evaluation.scores)
        ax.step(recall, precision, where="post", label=name.replace("_", " "))
    ax.axhline(np.mean(labels), color="black", linestyle="--", label="Positive prevalence")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
           title="Pooled held-out precision and recall")
    ax.legend(loc="lower left", fontsize=9, framealpha=1)
    ax.grid(alpha=0.2)
    fig.savefig(figures / "precision_recall_comparison.png", dpi=180)
    plt.close(fig)


def write_comparison_report(selection, destination):
    results = selection["comparisons"]
    qualifying_changes = [name for name, row in results.items() if name != "combined" and row["qualifies"]]
    combination_note = (
        "Multiple changes qualified and were evaluated together in one combined configuration."
        if "combined" in results else
        f"{len(qualifying_changes)} individual change qualified, so the rule selected directly from the individual runs."
    )
    probability_differences = "\n\n".join(
        f"For `{name}`, mean Brier score changed by "
        f"{row['mean_brier_score'] - results['baseline']['mean_brier_score']:+.4f} and mean log loss by "
        f"{row['mean_log_loss'] - results['baseline']['mean_log_loss']:+.4f} relative to the baseline."
        for name, row in results.items() if name != "baseline"
    )
    rows = "\n".join(
        f"| {name} | {row['mean_ap']:.4f} | {row['mean_ap_gain']:+.4f} | {row['improved_folds']} | "
        f"{row['mean_brier_score']:.4f} | {row['mean_log_loss']:.4f} | {row['qualifies']} |"
        for name, row in results.items()
    )
    fold_rows = "\n".join(
        f"| {name} | " + " | ".join(f"{value:+.4f}" for value in row["fold_ap_deltas"]) + " |"
        for name, row in results.items() if name != "baseline"
    )
    text = f"""# Controlled modeling experiments

Selected configuration **{selection['selected']}** using a rule declared before the runs. A candidate qualifies when its mean fold AP improves by at least {MIN_AP_GAIN} and its AP improves on at least {MIN_IMPROVED_FOLDS} of five folds. Among qualifying candidates, choose the highest mean AP. Keep the baseline when all candidates fall below the rule. The rule is a practical selection tolerance.

All configurations used exactly the same five account-grouped folds, labeled input, logistic regression settings, and validation proportions. The four initial alternatives each changed one choice. Multiple qualifying changes trigger one combined run to check their interaction. Total cross-validation fits were {selection['cv_fits']}.

{combination_note}

| Configuration | Mean AP | AP gain | Improved folds | Mean Brier | Mean log loss | Qualifies |
|---|---|---|---|---|---|---|
{rows}

## Differences within each fold

| Configuration | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|
{fold_rows}

![Fold AP differences](figures/fold_ap_differences.png)

![Precision and recall comparison](figures/precision_recall_comparison.png)

## Interpretation

Mean fold AP is the primary ranking metric. Brier score and log loss provide probability diagnostics. Balanced class weighting changes the training objective and can change probability estimates as well as rankings. Inspect its diagnostics alongside AP.

{probability_differences}

The same folds informed configuration selection and measured the displayed scores. Treat these as model-selection results. The folds have overlapping training data, and their differences provide descriptive evidence. Six accounts contain most positive sessions, so future suspicious accounts remain the largest uncertainty. An operational threshold and review budget remain open decisions.

`comparison.json` records the selection rule, configurations, input hash, fold-allocation hash, and detailed differences. Per-configuration folders contain metrics and figures. Per-session predictions stay local under `outputs/experiments/`. The selected pipeline is fitted on all labeled sessions and saved together with `artifacts/model_config.json` for reproducible retraining.

Run `make experiments` to repeat the comparisons. Use `TRAIN_INPUT` to override the labeled CSV location. The stream CSV supplies inference records and does not participate in configuration selection.
"""
    (destination / "evaluation.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("sessions_train.csv"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--local-dir", type=Path, default=Path("outputs/experiments"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/session_risk.joblib"))
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and model output require different paths.")
    run_experiments(args.input, args.report_dir, args.local_dir, args.output)


if __name__ == "__main__":
    main()
