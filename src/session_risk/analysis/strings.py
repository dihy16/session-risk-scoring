"""Compare structured inputs alone with the selected string-feature pipeline."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from session_risk.analysis.evaluation import load_reference_analysis, subgroup_masks, summarize_predictions, write_csv
from session_risk.features import RAW_CATEGORIES, RAW_NUMERIC_FIELDS
from session_risk.train import collect_fold_predictions


def run_analysis(input_path, output, *, local_dir=Path("outputs/string_ablation")):
    reference_data = load_reference_analysis(input_path)
    config = reference_data.config
    sessions, labels, accounts = reference_data.sessions, reference_data.labels, reference_data.accounts
    splits, folds, reference = reference_data.splits, reference_data.folds, reference_data.scores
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
    summary = {"input_sha256": reference_data.manifest["input_sha256"],
               "reference_predictions_sha256": hashlib.sha256(reference_data.prediction_path.read_bytes()).hexdigest(),
               "reference_configuration": asdict(config), "additional_cv_fits": len(splits),
               "structured_numeric_columns": list(RAW_NUMERIC_FIELDS),
               "structured_categorical_columns": list(RAW_CATEGORIES),
               "removed_source_columns": ["event_ts", "sensor_payload", "granted_permissions", "client_ua"],
               "metrics": metrics}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "metrics.csv", metrics)
    (output / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    local = local_dir
    local.mkdir(parents=True, exist_ok=True)
    write_csv(local / "oof_predictions.csv", [
        {"session_id": row["session_id"], "account_id": accounts[index], "label": int(labels[index]),
         "validation_fold": int(folds[index]), "risk_score": float(alternative.scores[index])}
        for index, row in enumerate(sessions)])
    save_figures(summary, output)
    print(f"Saved string-feature ablation to {output}; deployed model preserved.")
    return summary


def save_figures(summary, output):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("sessions_train.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/string_ablation"))
    parser.add_argument("--local-dir", type=Path, default=Path("outputs/string_ablation"))
    args = parser.parse_args()
    try:
        run_analysis(args.input, args.output, local_dir=args.local_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"String ablation failed: {error}\n")


if __name__ == "__main__":
    main()
