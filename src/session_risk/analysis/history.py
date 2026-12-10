"""Evaluate causal risk history on saved account-disjoint OOF predictions."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from itertools import groupby
from pathlib import Path
from time import perf_counter

import numpy as np

from session_risk.analysis.evaluation import load_reference_analysis, subgroup_masks, summarize_predictions, write_csv
from session_risk.telemetry import HISTORY_FEATURES, add_telemetry_history
from session_risk.train import collect_fold_predictions


def aggregate_history(sessions, scores, folds, *, alpha=0.3, decay=0.3):
    """Return original-order scores, prior counts, and chronological positions.

    decay is the EW update weight, separate from blend weight alpha. Simultaneous
    scores update EW history as their mean with retention (1-decay)**batch_size.
    Session ID breaks timestamp ties only for the first-five evaluation mask.
    """
    scores = np.asarray(scores, dtype=float)
    folds = np.asarray(folds)
    if scores.ndim != 1 or folds.ndim != 1 or len(scores) != len(sessions) or len(folds) != len(sessions):
        raise ValueError("Sessions, scores, and folds must have matching one-dimensional lengths.")
    if not np.isfinite(scores).all() or not ((0 <= scores) & (scores <= 1)).all():
        raise ValueError("History inputs must be finite probabilities.")
    if not math.isfinite(alpha) or not 0 <= alpha <= 1 or not math.isfinite(decay) or not 0 < decay <= 1:
        raise ValueError("alpha must be in [0, 1] and decay in (0, 1].")
    accounts = defaultdict(list)
    identities = set()
    for index, session in enumerate(sessions):
        account, identity = session.get("account_id"), session.get("session_id")
        if not account or not identity or identity in identities:
            raise ValueError("History requires account IDs and unique session IDs.")
        identities.add(identity)
        try:
            timestamp = datetime.fromisoformat(session["event_ts"].replace("Z", "+00:00"))
        except (KeyError, AttributeError, TypeError, ValueError) as error:
            raise ValueError("History requires valid timezone-aware timestamps.") from error
        if timestamp.tzinfo is None:
            raise ValueError("History requires valid timezone-aware timestamps.")
        accounts[account].append((timestamp, identity, index))
    mean_scores, ew_scores = scores.copy(), scores.copy()
    counts = np.zeros(len(scores), dtype=int)
    positions = np.zeros(len(scores), dtype=int)
    for events in accounts.values():
        if len(set(folds[index] for _, _, index in events)) != 1:
            raise ValueError("Every account must belong to one held-out fold.")
        events.sort()
        for position, (_, _, index) in enumerate(events, 1):
            positions[index] = position
        total, count, ew = 0.0, 0, 0.0
        for _, batch in groupby(events, key=lambda event: event[0]):
            indices = [index for _, _, index in batch]
            counts[indices] = count
            if count:
                mean_scores[indices] = (1 - alpha) * scores[indices] + alpha * total / count
                ew_scores[indices] = (1 - alpha) * scores[indices] + alpha * ew
            batch_mean = float(scores[indices].mean())
            retention = (1 - decay) ** len(indices)
            ew = retention * ew + (1 - retention) * batch_mean if count else batch_mean
            total += float(scores[indices].sum())
            count += len(indices)
    return {"historical_mean": mean_scores, "historical_ew": ew_scores,
            "prior_sessions": counts, "session_position": positions}




def run_analysis(input_path, output, *, telemetry=False, local_dir=None):
    reference_data = load_reference_analysis(input_path)
    config = reference_data.config
    sessions, labels, accounts = reference_data.sessions, reference_data.labels, reference_data.accounts
    splits, folds, reference = reference_data.splits, reference_data.folds, reference_data.scores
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
    summary = {"input_sha256": reference_data.manifest["input_sha256"],
               "reference_predictions_sha256": hashlib.sha256(reference_data.prediction_path.read_bytes()).hexdigest(),
               "selected_configuration": asdict(config), "alpha": 0.3, "ew_update_weight": 0.3,
               "additional_cv_fits": len(splits) if telemetry else 0,
               "telemetry_features": list(HISTORY_FEATURES) if telemetry else [],
               "telemetry_experiment_seconds": telemetry_seconds, "history_simulation_seconds": elapsed,
               "timing_scope": "Offline sorting plus both history variants; excludes model inference and file IO.",
               "metrics": metrics}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "metrics.csv", metrics)
    (output / "history_analysis.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    local = local_dir if local_dir is not None else Path("outputs/telemetry_analysis" if telemetry else "outputs/history_analysis")
    local.mkdir(parents=True, exist_ok=True)
    write_csv(local / "oof_predictions.csv", [
        {"session_id": row["session_id"], "account_id": accounts[index], "label": int(labels[index]),
         "validation_fold": int(folds[index]), "prior_sessions": int(history["prior_sessions"][index]),
         **{name: float(scores[index]) for name, scores in variants.items()}}
        for index, row in enumerate(sessions)])
    save_figures(summary, output)
    print(f"Saved history experiment to {output}; deployed model preserved.")
    return summary


def save_figures(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    pooled = [row for row in summary["metrics"] if row["fold"] == "pooled"]
    groups = list(dict.fromkeys(row["subgroup"] for row in pooled))
    names = tuple(dict.fromkeys(row["configuration"] for row in pooled))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("sessions_train.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/history"))
    parser.add_argument("--telemetry", action="store_true", help="Also train E3 with ten causal telemetry features")
    parser.add_argument("--local-dir", type=Path, help="Override the local per-session prediction directory")
    args = parser.parse_args()
    try:
        run_analysis(args.input, args.output, telemetry=args.telemetry, local_dir=args.local_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"History analysis failed: {error}\n")


if __name__ == "__main__":
    main()
