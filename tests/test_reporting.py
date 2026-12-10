import csv
import json
import math
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from session_risk.analysis.evaluation import save_evaluation_results


@unittest.skipUnless(find_spec("matplotlib"), "Install requirements-evaluation.txt to test report generation")
class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name) / "reports"
        self.labels = [0, 1] * 5
        self.accounts = [f"account-{fold}" for fold in range(1, 6) for _ in range(2)]
        self.sessions = [{"session_id": f"session-{index}"} for index in range(10)]
        self.folds = np.repeat(np.arange(1, 6), 2)
        # Each fold has one negative and one positive. Folds 2 and 4 reverse their ranking.
        self.scores = np.array([0.1, 0.8, 0.9, 0.2, 0.3, 0.7, 0.6, 0.4, 0.25, 0.75])

    def test_report_metrics_match_the_saved_predictions(self):
        settings = {"type": "LogisticRegression", "class_weight": "balanced", "include_major_version": False}
        save_evaluation_results(self.sessions, self.labels, self.accounts, self.scores, self.folds, self.output,
                               model_settings=settings)
        summary = json.loads((self.output / "metrics.json").read_text())
        self.assertEqual(summary["model"], settings)
        with (self.output / "oof_predictions.csv").open(newline="") as file:
            predictions = list(csv.DictReader(file))
        with (self.output / "fold_metrics.csv").open(newline="") as file:
            fold_rows = list(csv.DictReader(file))

        self.assertEqual([row["session_id"] for row in predictions], [row["session_id"] for row in self.sessions])
        self.assertEqual([row["account_id"] for row in predictions], self.accounts)
        self.assertEqual([int(row["label"]) for row in predictions], self.labels)
        np.testing.assert_array_equal([int(row["validation_fold"]) for row in predictions], self.folds)
        np.testing.assert_allclose([float(row["risk_score"]) for row in predictions], self.scores)
        self.assertEqual(summary["sessions"], 10)
        self.assertEqual(summary["accounts"], 5)
        self.assertEqual(summary["positives"], 5)
        self.assertEqual(len(fold_rows), 5)

        def probability_errors(rows):
            brier = sum((float(row["risk_score"]) - int(row["label"])) ** 2 for row in rows) / len(rows)
            loss = -sum(math.log(float(row["risk_score"])) if int(row["label"]) else
                        math.log(1 - float(row["risk_score"])) for row in rows) / len(rows)
            return brier, loss

        for result, csv_row in zip(summary["folds"], fold_rows):
            held_out = [row for row in predictions if int(row["validation_fold"]) == result["fold"]]
            brier, loss = probability_errors(held_out)
            expected_ap = {1: 1, 2: 0.5, 3: 1, 4: 0.5, 5: 1}[result["fold"]]
            expected_auc = {1: 1, 2: 0, 3: 1, 4: 0, 5: 1}[result["fold"]]
            self.assertEqual(result["average_precision"], expected_ap)
            self.assertEqual(result["roc_auc"], expected_auc)
            self.assertAlmostEqual(result["brier_score"], brier)
            self.assertAlmostEqual(result["log_loss"], loss)
            self.assertEqual(result["train_sessions"], 8)
            self.assertEqual(result["validation_sessions"], 2)
            self.assertEqual(result["validation_accounts"], 1)
            self.assertEqual(result["positive_sessions"], 1)
            self.assertEqual(result["positive_rate"], 0.5)
            for name in ("average_precision", "roc_auc", "brier_score", "log_loss"):
                self.assertAlmostEqual(float(csv_row[name]), result[name])

        brier, loss = probability_errors(predictions)
        # Positives occur at ranks 2, 3, 4, 6, and 9, and win 16 of 25 positive-negative pairs.
        expected_pooled_ap = (1 / 2 + 2 / 3 + 3 / 4 + 4 / 6 + 5 / 9) / 5
        self.assertAlmostEqual(summary["pooled_held_out"]["average_precision"], expected_pooled_ap)
        self.assertAlmostEqual(summary["pooled_held_out"]["roc_auc"], 16 / 25)
        self.assertAlmostEqual(summary["pooled_held_out"]["brier_score"], brier)
        self.assertAlmostEqual(summary["pooled_held_out"]["log_loss"], loss)
        self.assertAlmostEqual(summary["mean_fold_average_precision"], 0.8)
        self.assertAlmostEqual(summary["fold_average_precision_sample_std"], math.sqrt(0.075))
        self.assertFalse(list(self.output.rglob("*.md")))
        for name in ("precision_recall.png", "fold_average_precision.png"):
            self.assertTrue((self.output / "figures" / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_existing_markdown_is_preserved_when_results_are_refreshed(self):
        self.output.mkdir()
        document = self.output / "evaluation.md"
        contents = "# Maintained evaluation\n\nConclusions reviewed by the author.\n"
        document.write_text(contents, encoding="utf-8")
        save_evaluation_results(self.sessions, self.labels, self.accounts, self.scores, self.folds, self.output)
        self.assertEqual(document.read_text(encoding="utf-8"), contents)

    def test_rejects_accounts_spanning_training_and_validation(self):
        self.accounts[2] = self.accounts[0]
        with self.assertRaisesRegex(ValueError, "also appears in training"):
            save_evaluation_results(self.sessions, self.labels, self.accounts, self.scores, self.folds, self.output)
        self.assertFalse(self.output.exists())
