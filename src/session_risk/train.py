"""Evaluate and save the session risk logistic regression pipeline."""

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from session_risk.data import read_labeled_sessions
from session_risk.features import RAW_FEATURE_FIELDS, Session, build_preprocessor
from session_risk.split import iter_account_folds

def build_model() -> Pipeline:
    """Use the same preprocessing and classifier for each fold and the final fit."""
    return Pipeline([
        ("preprocess", build_preprocessor(include_major_version=True)),
        ("classifier", LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000)),
    ])


def evaluate_folds(
    sessions: Sequence[Session], labels: Sequence[int], account_ids: Sequence[str],
    *, report_dir: Path | None = None,
) -> list[tuple[int, int, float]]:
    """Return validation row count, positive count, and AP for each fold."""
    results = []
    predictions = np.full(len(labels), np.nan)
    validation_folds = np.zeros(len(labels), dtype=int)
    for fold, (train_indices, val_indices) in enumerate(iter_account_folds(labels, account_ids), start=1):
        model = build_model()
        model.fit([sessions[index] for index in train_indices], [labels[index] for index in train_indices])
        val_labels = [labels[index] for index in val_indices]
        scores = model.predict_proba([sessions[index] for index in val_indices])[:, 1]
        predictions[val_indices] = scores
        validation_folds[val_indices] = fold
        results.append((len(val_labels), sum(val_labels), average_precision_score(val_labels, scores)))
    if report_dir is not None:
        from session_risk.reporting import save_evaluation_report

        save_evaluation_report(sessions, labels, account_ids, predictions, validation_folds, report_dir)
        print(f"Saved held-out evaluation reports to {report_dir}")
    return results


def fit_and_save(sessions: Sequence[Session], labels: Sequence[int], output: Path) -> None:
    """Fit on all labeled rows and publish the artifact after a round-trip check."""
    model = build_model().fit(sessions, labels)
    sample = sessions[::max(1, len(sessions) // 32)][:32]
    expected = model.predict_proba(sample)

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".joblib", delete=False) as file:
        temporary = Path(file.name)
    try:
        joblib.dump(model, temporary, compress=3)
        restored = joblib.load(temporary).predict_proba(sample)
        if not np.allclose(restored, expected):
            raise ValueError("Saved pipeline did not reproduce its probabilities.")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("sessions_train.csv"),
                        help="Path to the labeled training CSV (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=Path("artifacts/session_risk.joblib"),
                        help="Path for the trained pipeline (default: %(default)s)")
    parser.add_argument("--report-dir", type=Path,
                        help="Also save held-out predictions, metrics, figures, and an evaluation report")
    args = parser.parse_args()

    try:
        if args.output.resolve() == args.input.resolve():
            raise ValueError("The input CSV and model output must have different paths.")
        sessions = read_labeled_sessions(args.input, required_fields=RAW_FEATURE_FIELDS)
        labels = [int(session.pop("label")) for session in sessions]
        account_ids = [session["account_id"] for session in sessions]
        results = evaluate_folds(sessions, labels, account_ids, report_dir=args.report_dir)

        writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
        writer.writerow(("fold", "val_sessions", "val_positives", "val_positive_rate", "average_precision"))
        for fold, (size, positives, ap) in enumerate(results, start=1):
            writer.writerow((fold, size, positives, f"{positives / size:.2%}", f"{ap:.4f}"))
        print(f"Mean average precision: {mean(ap for _, _, ap in results):.4f}", flush=True)

        fit_and_save(sessions, labels, args.output)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))

    print(f"Saved verified pipeline trained on {len(sessions):,} sessions to {args.output}")


if __name__ == "__main__":
    main()
