import unittest
from dataclasses import asdict

import numpy as np

from session_risk.analysis.experiments import combine_changes, comparison, experiment_configurations
from session_risk.features import build_preprocessor, extract_session_features
from session_risk.train import ModelConfig, build_model, collect_fold_predictions, model_metadata


class ExperimentConfigurationTests(unittest.TestCase):
    def test_initial_alternatives_each_change_one_setting(self):
        configurations = experiment_configurations()
        self.assertEqual(len(configurations), 5)
        baseline = asdict(configurations["baseline"])
        for name, config in configurations.items():
            if name != "baseline":
                with self.subTest(name=name):
                    self.assertEqual(sum(value != baseline[key] for key, value in asdict(config).items()), 1)

    def test_sensor_count_variant_removes_exactly_the_sensor_details(self):
        source = [{"sensor_payload": '{"gyro":{"mean":1,"var":2,"n":3}}'}] * 2
        rich = build_preprocessor(include_major_version=True).fit(source)
        simple = build_preprocessor(include_major_version=True, include_sensor_details=False).fit(source)
        rich_names = set(rich.get_feature_names_out())
        simple_names = set(simple.get_feature_names_out())
        self.assertEqual(len(rich_names - simple_names), 32)
        self.assertTrue(simple_names.issubset(rich_names))
        self.assertIn("numeric__sensor_count", simple_names)
        self.assertFalse(any(name.startswith("presence__sensor_") for name in simple_names))
        self.assertFalse(any(name.startswith("numeric__sensor_gyro_") for name in simple_names))

    def test_missing_indicators_distinguish_imputed_values_from_measured_zero(self):
        source = [
            {"battery_level": "", "sensor_consistency": ""},
            {"battery_level": "0", "sensor_consistency": "0"},
            {"battery_level": "80", "sensor_consistency": "1"},
        ]
        preprocessor = build_preprocessor(add_missing_indicators=True).fit(source)
        matrix = preprocessor.transform(source)
        names = list(preprocessor.get_feature_names_out())
        for field in ("battery_level", "sensor_consistency"):
            column = names.index(f"presence__{field}_missing")
            np.testing.assert_array_equal(matrix[:, column], [1, 0, 0])
            features = extract_session_features(source[0], add_missing_indicators=True)
            self.assertEqual(features[f"{field}_missing"], 1)
            self.assertTrue(np.isnan(features[field]))

    def test_major_version_and_class_weights_follow_configuration(self):
        configurations = experiment_configurations()
        for name, config in configurations.items():
            with self.subTest(name=name):
                model = build_model(config)
                self.assertEqual(model.named_steps["classifier"].class_weight, config.class_weight)
                columns = model.named_steps["preprocess"].named_steps["extract"].kw_args["columns"]
                self.assertEqual("app_major_version" in columns, config.include_major_version)
                metadata = model_metadata(config)
                for field, value in asdict(config).items():
                    self.assertEqual(metadata[field], value)

    def test_all_variants_use_the_supplied_fold_allocations(self):
        sessions = [{"session_id": f"s{index}", "battery_level": str(10 + 80 * (index % 2))}
                    for index in range(4)]
        labels = [0, 1, 0, 1]
        accounts = ["a", "a", "b", "b"]
        splits = [([2, 3], [0, 1]), ([0, 1], [2, 3])]
        for name, config in experiment_configurations().items():
            with self.subTest(name=name):
                evaluation = collect_fold_predictions(sessions, labels, accounts, config=config, split_indices=splits)
                np.testing.assert_array_equal(evaluation.validation_folds, [1, 1, 2, 2])
                self.assertTrue(np.isfinite(evaluation.scores).all())


class SelectionRuleTests(unittest.TestCase):
    @staticmethod
    def summary(average_precisions):
        return {
            "mean_fold_average_precision": float(np.mean(average_precisions)),
            "fold_average_precision_sample_std": float(np.std(average_precisions, ddof=1)),
            "folds": [{"average_precision": value, "roc_auc": 0.9,
                       "brier_score": 0.02, "log_loss": 0.1} for value in average_precisions],
        }

    def test_selection_requires_mean_gain_and_three_fold_improvements(self):
        baseline = self.summary([0.7] * 5)
        cases = (
            ([0.71, 0.71, 0.71, 0.699, 0.699], True),
            ([0.76, 0.7, 0.7, 0.7, 0.7], False),
            ([0.701] * 5, False),
            ([0.7] * 5, False),
        )
        for values, qualifies in cases:
            with self.subTest(values=values):
                result = comparison(self.summary(values), baseline)
                self.assertEqual(result["qualifies"], qualifies)

    def test_combination_contains_only_the_qualifying_changes(self):
        configurations = experiment_configurations()
        combined = combine_changes(configurations, ["without_major_version", "numeric_missing_indicators"])
        self.assertEqual(combined, ModelConfig(include_major_version=False, add_missing_indicators=True))
