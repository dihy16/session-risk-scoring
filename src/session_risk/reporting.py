"""Save metrics and figures from account-grouped held-out predictions."""

import csv
import json
import platform
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

from session_risk.features import Session


def _metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "brier_score": float(brier_score_loss(labels, scores)),
        "log_loss": float(log_loss(labels, scores, labels=[0, 1])),
    }


def save_evaluation_report(
    sessions: Sequence[Session],
    labels: Sequence[int],
    account_ids: Sequence[str],
    scores: np.ndarray,
    folds: np.ndarray,
    output: Path,
    *, model_settings: dict | None = None, prediction_dir: Path | None = None,
) -> dict:
    """Write a reproducible summary using one held-out prediction per session."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    target = np.asarray(labels)
    groups = np.asarray(account_ids)
    if not (len(sessions) == len(target) == len(groups) == len(scores) == len(folds)):
        raise ValueError("Evaluation inputs have different lengths.")
    if not np.isfinite(scores).all() or not ((0 <= scores) & (scores <= 1)).all() or (folds <= 0).any():
        raise ValueError("Every session requires a finite held-out probability and validation fold.")
    fold_metrics = []
    positive_account_counts = np.unique(groups[target == 1], return_counts=True)[1]
    largest_positive_accounts = min(6, len(positive_account_counts))
    concentrated_positives = int(np.sort(positive_account_counts)[-largest_positive_accounts:].sum())
    for fold in sorted(set(folds.tolist())):
        held_out = folds == fold
        if set(groups[held_out]) & set(groups[~held_out]):
            raise ValueError(f"Fold {fold} contains an account that also appears in training.")
        fold_metrics.append({
            "fold": fold,
            "train_sessions": int((~held_out).sum()),
            "validation_sessions": int(held_out.sum()),
            "validation_accounts": len(set(groups[held_out])),
            "positive_sessions": int(target[held_out].sum()),
            "positive_rate": float(target[held_out].mean()),
            **_metrics(target[held_out], scores[held_out]),
        })
    summary = {
        "sessions": len(target),
        "accounts": len(set(account_ids)),
        "positives": int(target.sum()),
        "positive_rate": float(target.mean()),
        "mean_fold_average_precision": float(np.mean([row["average_precision"] for row in fold_metrics])),
        "fold_average_precision_sample_std": float(np.std([row["average_precision"] for row in fold_metrics], ddof=1)),
        "pooled_held_out": _metrics(target, scores),
        "folds": fold_metrics,
        "evaluation": {"splitter": "StratifiedGroupKFold", "n_splits": len(fold_metrics),
                       "shuffle": False, "group": "account_id"},
        "model": model_settings or {},
        "runtime": {"python": platform.python_version(), **{
            name: version(name) for name in ("numpy", "scikit-learn", "matplotlib")
        }},
    }

    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    with (output / "fold_metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(fold_metrics[0]))
        writer.writeheader()
        writer.writerows(fold_metrics)
    prediction_dir = output if prediction_dir is None else prediction_dir
    prediction_dir.mkdir(parents=True, exist_ok=True)
    with (prediction_dir / "oof_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("session_id", "account_id", "label", "validation_fold", "risk_score"))
        writer.writerows(zip((row["session_id"] for row in sessions), account_ids, labels, folds, scores))
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    with plt.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        for row in fold_metrics:
            held_out = folds == row["fold"]
            precision, recall, _ = precision_recall_curve(target[held_out], scores[held_out])
            ax.step(recall, precision, where="post", alpha=0.45, linewidth=1,
                    label=f"Fold {row['fold']} (AP {row['average_precision']:.3f})")
        precision, recall, _ = precision_recall_curve(target, scores)
        pooled_ap = summary["pooled_held_out"]["average_precision"]
        ax.step(recall, precision, where="post", color="#163b68", linewidth=2,
                label=f"Pooled held-out predictions (AP {pooled_ap:.3f})")
        ax.axhline(target.mean(), color="#a34528", linestyle="--", linewidth=1,
                   label=f"Positive prevalence ({target.mean():.1%})")
        ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
               title="Precision and recall on unseen accounts")
        ax.legend(loc="lower left", fontsize=9, framealpha=1)
        ax.grid(alpha=0.15)
        fig.savefig(figures / "precision_recall.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4.8))
        fig.subplots_adjust(left=0.11, right=0.98, bottom=0.27, top=0.87)
        fold_ids = [row["fold"] for row in fold_metrics]
        bars = ax.bar(fold_ids, [row["average_precision"] for row in fold_metrics], color="#316b9b")
        ax.bar_label(bars, fmt="%.3f", padding=-35, color="white")
        ax.scatter(fold_ids, [row["positive_rate"] for row in fold_metrics], marker="D",
                   color="#a34528", zorder=3, label="Fold positive prevalence")
        ax.axhline(summary["mean_fold_average_precision"], color="#163b68", linestyle="--",
                   label=f"Mean fold AP ({summary['mean_fold_average_precision']:.3f})")
        ax.set(xlabel="Validation fold", ylabel="Average precision / prevalence", ylim=(0, 1.07),
               xticks=fold_ids, title="Grouped validation performance by fold")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=9)
        ax.grid(axis="y", alpha=0.15)
        fig.savefig(figures / "fold_average_precision.png", dpi=180)
        plt.close(fig)

    rows = "\n".join(
        f"| {row['fold']} | {row['validation_sessions']:,} | {row['validation_accounts']} | "
        f"{row['positive_sessions']} | {row['positive_rate']:.2%} | {row['average_precision']:.4f} | "
        f"{row['roc_auc']:.4f} | {row['brier_score']:.4f} | {row['log_loss']:.4f} |"
        for row in fold_metrics
    )
    report = f"""# Model evaluation

L2-regularized logistic regression reached mean fold average precision of **{summary['mean_fold_average_precision']:.4f}** across {len(fold_metrics)} account-grouped folds. The sample standard deviation across folds was **{summary['fold_average_precision_sample_std']:.4f}**. This is a descriptive measure of fold variation, with folds sharing overlapping training data.

## Method

The labeled dataset has {len(target):,} sessions from {summary['accounts']} accounts, including {summary['positives']} positives ({target.mean():.2%}). Every session receives one held-out prediction from a model trained on other accounts. All preprocessing, including imputation, scaling, and categorical encoding, is fitted on that fold's training sessions. StratifiedGroupKFold uses five folds with shuffling disabled and preserves the observed class balance as closely as account boundaries permit.

The metrics and figures use held-out predictions. The deployment artifact is fitted separately on all labeled sessions using the selected configuration. Replay labels are unavailable.

The recorded model settings are shown below.

```json
{json.dumps(summary['model'], indent=2)}
```

## Results

| Fold | Sessions | Accounts | Positives | Positive rate | AP | ROC AUC | Brier score | Log loss |
|---|---|---|---|---|---|---|---|---|
{rows}

Average precision is the primary metric because suspicious sessions are rare and ranking them for review matters. Higher AP and ROC AUC indicate better ranking. Lower Brier score and log loss indicate better probability predictions. These diagnostic scores alone do not establish calibration.

![Fold average precision](figures/fold_average_precision.png)

## Precision and recall

![Held-out precision and recall](figures/precision_recall.png)

Pooled held-out AP is **{pooled_ap:.4f}**, calculated across all sessions' held-out scores. Mean fold AP gives each fold equal weight. Pooling combines scores from five separately fitted models, so it also depends on their score scales. The two summaries answer different aggregation questions. The prevalence line describes expected precision for random selection at the dataset's class balance.

## Interpretation and limitations

This evaluation targets new accounts from the same synthetic data distribution. The {largest_positive_accounts} accounts with the most positive sessions contribute {concentrated_positives} of the {summary['positives']} positives, making generalization to other suspicious accounts the largest uncertainty. In the supplied dataset, app major version is constant within an account and could capture account composition. Model choices informed by these folds should be interpreted as model-selection results. Future accounts would provide an independent evaluation.

The report uses probability scores without choosing an alert threshold. A confusion matrix, precision at a chosen review budget, and calibration assessment need an operational decision rule and further validation. Fold dispersion also reflects different positive prevalences and account behaviors.

## Reproduce and inspect

Run `make experiments` to repeat the controlled comparisons and configuration selection. Run `make report` to regenerate the selected model's evaluation. Both commands accept `TRAIN_INPUT="../review-data/sessions_train.csv"` and require the supplied labeled CSV. They install the pinned evaluation dependencies and refit the final artifact.

`fold_metrics.csv` stores the fold statistics, and `metrics.json` includes the summary, model settings, and runtime versions. Per-session held-out predictions are generated locally and excluded from publication. Experiment predictions are saved under the Git-ignored `outputs/experiments/` directory.
"""
    (output / "evaluation.md").write_text(report, encoding="utf-8")
    return summary
