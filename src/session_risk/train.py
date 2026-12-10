"""Evaluate and save the session risk logistic regression pipeline."""

import argparse
import csv
import json
import sys
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from session_risk.data import read_labeled_sessions
from session_risk.features import RAW_FEATURE_FIELDS, Session, build_preprocessor
from session_risk.split import iter_account_folds
from session_risk.telemetry import HISTORY_FEATURES, HISTORY_VERSION, add_telemetry_history

@dataclass(frozen=True)
class ModelConfig:
    include_major_version: bool = True
    include_sensor_details: bool = True
    add_missing_indicators: bool = False
    class_weight: str | None = None
    include_sensor_count: bool = True
    include_telemetry_history: bool = False

    def __post_init__(self):
        for name in ("include_major_version", "include_sensor_details", "add_missing_indicators", "include_sensor_count", "include_telemetry_history"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean.")
        if self.class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be null or balanced.")


@dataclass
class FoldEvaluation:
    results: list[tuple[int, int, float]]
    scores: np.ndarray
    validation_folds: np.ndarray


def build_model(config: ModelConfig = ModelConfig(), *, extra_numeric_features: tuple[str, ...] = (),
                structured_only: bool = False) -> Pipeline:
    """Use the same preprocessing and classifier for each fold and the final fit."""
    if config.include_telemetry_history:
        if structured_only or extra_numeric_features:
            raise ValueError("Telemetry deployment cannot be combined with a structured-only or custom-feature experiment.")
        extra_numeric_features = HISTORY_FEATURES
    model = Pipeline([
        ("preprocess", build_preprocessor(
            include_major_version=config.include_major_version,
            include_sensor_details=config.include_sensor_details,
            add_missing_indicators=config.add_missing_indicators,
            include_sensor_count=config.include_sensor_count,
            extra_numeric_features=extra_numeric_features,
            structured_only=structured_only,
            require_extra_features=config.include_telemetry_history,
        )),
        ("classifier", LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000,
                                          class_weight=config.class_weight)),
    ])
    model.requires_telemetry_history_ = config.include_telemetry_history
    model.telemetry_history_version_ = HISTORY_VERSION if config.include_telemetry_history else None
    return model


def model_metadata(config: ModelConfig) -> dict:
    classifier = build_model(config).named_steps["classifier"]
    parameters = classifier.get_params()
    return {"type": type(classifier).__name__, **{
        name: parameters[name] for name in ("C", "solver", "max_iter")
    }, **asdict(config)}


def collect_fold_predictions(
    sessions: Sequence[Session], labels: Sequence[int], account_ids: Sequence[str],
    *, config: ModelConfig = ModelConfig(),
    split_indices: Sequence[tuple[list[int], list[int]]] | None = None,
    extra_numeric_features: tuple[str, ...] = (),
    structured_only: bool = False,
) -> FoldEvaluation:
    """Fit fresh pipelines using a fixed allocation and return held-out scores."""
    if config.include_telemetry_history:
        if len(sessions) != len(account_ids) or any(
            (row.get("account_id") or "").strip() != account for row, account in zip(sessions, account_ids)
        ):
            raise ValueError("Evaluation account IDs must match the accounts used to build telemetry history.")
        sessions = add_telemetry_history(sessions)
    if split_indices is None:
        split_indices = list(iter_account_folds(labels, account_ids))
    results = []
    predictions = np.full(len(labels), np.nan)
    validation_folds = np.zeros(len(labels), dtype=int)
    for fold, (train_indices, val_indices) in enumerate(split_indices, start=1):
        if set(train_indices) & set(val_indices):
            raise ValueError(f"Fold {fold} shares training and validation rows.")
        if {account_ids[index] for index in train_indices} & {account_ids[index] for index in val_indices}:
            raise ValueError(f"Fold {fold} shares training and validation accounts.")
        if validation_folds[val_indices].any():
            raise ValueError("A session was allocated to validation more than once.")
        model = build_model(config, extra_numeric_features=extra_numeric_features, structured_only=structured_only)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit([sessions[index] for index in train_indices], [labels[index] for index in train_indices])
        val_labels = [labels[index] for index in val_indices]
        scores = model.predict_proba([sessions[index] for index in val_indices])[:, 1]
        predictions[val_indices] = scores
        validation_folds[val_indices] = fold
        results.append((len(val_labels), sum(val_labels), average_precision_score(val_labels, scores)))
    if not np.isfinite(predictions).all() or (validation_folds == 0).any():
        raise ValueError("Every session requires one finite held-out prediction.")
    return FoldEvaluation(results, predictions, validation_folds)


def evaluate_folds(
    sessions: Sequence[Session], labels: Sequence[int], account_ids: Sequence[str],
    *, report_dir: Path | None = None, config: ModelConfig = ModelConfig(),
) -> list[tuple[int, int, float]]:
    evaluation = collect_fold_predictions(sessions, labels, account_ids, config=config)
    if report_dir is not None:
        from session_risk.analysis.evaluation import save_evaluation_results

        save_evaluation_results(sessions, labels, account_ids, evaluation.scores, evaluation.validation_folds,
                               report_dir, model_settings=model_metadata(config))
        print(f"Saved held-out metrics and figures to {report_dir}")
    return evaluation.results


def fit_and_save(
    sessions: Sequence[Session], labels: Sequence[int], output: Path, *, config: ModelConfig = ModelConfig(),
) -> None:
    """Fit on all labeled rows and publish the artifact after a round-trip check."""
    if config.include_telemetry_history:
        sessions = add_telemetry_history(sessions)
    model = build_model(config).fit(sessions, labels)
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
                        help="Also save held-out predictions, metrics, and figures")
    parser.add_argument("--config", type=Path, default=Path("artifacts/model_config.json"),
                        help="JSON model configuration (default: deployed configuration)")
    args = parser.parse_args()

    try:
        if args.output.resolve() == args.input.resolve():
            raise ValueError("The input CSV and model output must have different paths.")
        config = ModelConfig()
        if args.config is not None:
            config = ModelConfig(**json.loads(args.config.read_text(encoding="utf-8")))
        sessions = read_labeled_sessions(args.input, required_fields=RAW_FEATURE_FIELDS)
        labels = [int(session.pop("label")) for session in sessions]
        account_ids = [session["account_id"] for session in sessions]
        results = evaluate_folds(sessions, labels, account_ids, report_dir=args.report_dir, config=config)

        writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
        writer.writerow(("fold", "val_sessions", "val_positives", "val_positive_rate", "average_precision"))
        for fold, (size, positives, ap) in enumerate(results, start=1):
            writer.writerow((fold, size, positives, f"{positives / size:.2%}", f"{ap:.4f}"))
        print(f"Mean average precision: {mean(ap for _, _, ap in results):.4f}", flush=True)

        fit_and_save(sessions, labels, args.output, config=config)
    except (OSError, ValueError, TypeError, csv.Error) as error:
        parser.error(str(error))

    print(f"Saved verified pipeline trained on {len(sessions):,} sessions to {args.output}")


if __name__ == "__main__":
    main()
