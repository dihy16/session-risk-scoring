"""Account-grouped metrics, cached reference validation, and numerical exports."""

import csv
import hashlib
import json
import platform
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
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

from session_risk.data import read_labeled_sessions
from session_risk.features import RAW_FEATURE_FIELDS, Session
from session_risk.split import iter_account_folds
from session_risk.train import ModelConfig


def _metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "brier_score": float(brier_score_loss(labels, scores)),
        "log_loss": float(log_loss(labels, scores, labels=[0, 1])),
    }


def save_evaluation_results(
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

    return summary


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


@dataclass
class ReferenceEvaluation:
    """Validated selected-model predictions and their source/fold identities."""

    manifest: dict
    config: ModelConfig
    sessions: list[Session]
    labels: np.ndarray
    accounts: np.ndarray
    splits: list[tuple[list[int], list[int]]]
    folds: np.ndarray
    scores: np.ndarray
    prediction_path: Path


def load_reference_analysis(
    input_path: Path, *, manifest_path: Path = Path("reports/experiments/comparison.json"),
    config_path: Path | None = None,
    prediction_dir: Path = Path("outputs/experiments"),
) -> ReferenceEvaluation:
    """Load cached OOF scores only when data, settings, identities and folds agree."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if hashlib.sha256(input_path.read_bytes()).hexdigest() != manifest["input_sha256"]:
        raise ValueError("Input differs from the reference experiments. Run make experiments first.")
    selected = manifest["selected"]
    config = ModelConfig(**manifest["configurations"][selected])
    if config_path is not None and config != ModelConfig(**json.loads(config_path.read_text(encoding="utf-8"))):
        raise ValueError("Selected configuration differs from the reference experiments.")
    sessions = read_labeled_sessions(input_path, required_fields=RAW_FEATURE_FIELDS)
    labels = np.array([int(row.pop("label")) for row in sessions])
    accounts = np.array([row["account_id"] for row in sessions])
    splits = list(iter_account_folds(labels, accounts))
    if hashlib.sha256(json.dumps(splits).encode()).hexdigest() != manifest["fold_allocation_sha256"]:
        raise ValueError("Fold allocations differ from the reference experiments. Run make experiments first.")
    folds = np.zeros(len(labels), dtype=int)
    for fold, (_, indices) in enumerate(splits, 1):
        folds[indices] = fold
    prediction_path = prediction_dir / selected / "oof_predictions.csv"
    scores = load_reference(prediction_path, sessions, labels, accounts, folds)
    return ReferenceEvaluation(manifest, config, sessions, labels, accounts, splits, folds, scores, prediction_path)
