import csv
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from session_risk.sensor_analysis import load_reference, subgroup_masks, summarize_predictions
from session_risk.train import ModelConfig, build_model


class SensorSubgroupTests(unittest.TestCase):
    def test_groups_are_disjoint_exhaustive_and_include_normal_sessions(self):
        labels, accounts = [], []
        for index in range(1, 9):
            labels.extend([0] + [1] * index)
            accounts.extend([f"a{index}"] * (index + 1))
        labels, accounts = np.array(labels), np.array(accounts)
        masks = subgroup_masks(labels, accounts)
        self.assertTrue(masks["all_accounts"].all())
        self.assertFalse((masks["dominant_six"] & masks["remaining_accounts"]).any())
        self.assertTrue((masks["dominant_six"] | masks["remaining_accounts"]).all())
        self.assertEqual(set(accounts[masks["dominant_six"]]), {f"a{index}" for index in range(3, 9)})
        self.assertEqual(set(labels[masks["dominant_six"]]), {0, 1})
        self.assertEqual(set(labels[masks["remaining_accounts"]]), {0, 1})

    def test_subgroup_metrics_match_known_rankings_and_probability_errors(self):
        labels = np.array([0, 1, 0, 1])
        scores = np.array([0.1, 0.9, 0.8, 0.2])
        result = summarize_predictions(labels, scores, np.array(["a", "a", "b", "b"]), np.ones(4, dtype=bool))
        self.assertEqual((result["sessions"], result["accounts"], result["positives"]), (4, 2, 2))
        self.assertEqual(result["positive_rate"], 0.5)
        self.assertAlmostEqual(result["average_precision"], (1 + 2 / 3) / 2)
        self.assertAlmostEqual(result["roc_auc"], 0.75)
        self.assertAlmostEqual(result["brier_score"], 0.325)
        self.assertAlmostEqual(result["log_loss"], -(2 * math.log(0.9) + 2 * math.log(0.2)) / 4)

    def test_empty_and_single_class_subgroups_have_explicit_unavailable_metrics(self):
        labels, scores = np.array([0, 0]), np.array([0.1, 0.2])
        accounts = np.array(["a", "b"])
        empty = summarize_predictions(labels, scores, accounts, np.zeros(2, dtype=bool))
        self.assertEqual(empty["sessions"], 0)
        self.assertIsNone(empty["average_precision"])
        self.assertIsNone(empty["roc_auc"])
        normal = summarize_predictions(labels, scores, accounts, np.ones(2, dtype=bool))
        self.assertIsNone(normal["average_precision"])
        self.assertIsNone(normal["roc_auc"])
        self.assertAlmostEqual(normal["brier_score"], 0.025)

    def test_count_ablation_removes_only_the_explicit_count_column(self):
        source = [{"sensor_payload": '{"gyro":{"mean":1,"var":2,"n":3}}'}] * 2
        reference = build_model(ModelConfig(include_major_version=False)).named_steps["preprocess"].fit(source)
        alternative = build_model(ModelConfig(include_major_version=False, include_sensor_count=False))
        alternative = alternative.named_steps["preprocess"].fit(source)
        before, after = set(reference.get_feature_names_out()), set(alternative.get_feature_names_out())
        self.assertEqual(before - after, {"numeric__sensor_count"})
        self.assertTrue(after.issubset(before))
        self.assertIn("presence__sensor_gyro_present", after)
        self.assertIn("numeric__sensor_gyro_mean", after)

    def test_reference_cache_requires_identical_labels_ids_and_folds(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            header = ["session_id", "account_id", "label", "validation_fold", "risk_score"]
            valid = [["s1", "a", "0", "1", "0.1"], ["s2", "b", "1", "2", "0.9"]]
            cases = [valid, valid[:-1]]
            for field, value in ((0, "wrong-id"), (1, "wrong-account"), (2, "1"), (3, "2"), (4, "nan")):
                altered = [row.copy() for row in valid]
                altered[0][field] = value
                cases.append(altered)
            for index, rows in enumerate(cases):
                with self.subTest(index=index):
                    with path.open("w", newline="", encoding="utf-8") as file:
                        writer = csv.writer(file)
                        writer.writerows([header, *rows])
                    arguments = (path, [{"session_id": "s1"}, {"session_id": "s2"}], [0, 1], ["a", "b"], [1, 2])
                    if index == 0:
                        np.testing.assert_allclose(load_reference(*arguments), [0.1, 0.9])
                    else:
                        with self.assertRaises(ValueError):
                            load_reference(*arguments)
