import unittest

import numpy as np

from session_risk.features import RAW_CATEGORIES, RAW_NUMERIC_FIELDS, build_preprocessor
from session_risk.train import ModelConfig, build_model, collect_fold_predictions


class StringAblationTests(unittest.TestCase):
    @staticmethod
    def rows():
        return [{**{name: str(index + 1) for name in RAW_NUMERIC_FIELDS},
                 "session_id": f"s{index}", "connection_type": "wifi", "os_family": "android",
                 "app_build_channel": "release", "event_ts": "2026-01-01T12:00:00Z",
                 "sensor_payload": '{"gyro":{"mean":1,"var":2,"n":3}}',
                 "granted_permissions": "camera;sms", "client_ua": "gcapp/6.1.2"}
                for index in range(4)]

    def test_schema_contains_only_existing_structured_inputs(self):
        preprocessor = build_preprocessor(include_major_version=True, structured_only=True).fit(self.rows())
        columns = preprocessor.named_steps["extract"].kw_args["columns"]
        self.assertEqual(columns, (*RAW_NUMERIC_FIELDS, *RAW_CATEGORIES))
        names = preprocessor.get_feature_names_out()
        self.assertEqual(len(names), 14)  # Eleven numbers plus one observed value per category.
        self.assertFalse(any("sensor_gyro" in name or "utc_" in name or "permission" in name for name in names))
        with self.assertRaises(ValueError):
            build_preprocessor(structured_only=True, extra_numeric_features=("history_feature",))

    def test_string_values_and_excluded_fields_cannot_affect_predictions(self):
        source = self.rows()
        config = ModelConfig(include_major_version=False)
        model = build_model(config, structured_only=True).fit(source, [0, 0, 1, 1])
        changed = [dict(row, event_ts="invalid", sensor_payload="invalid-json",
                        granted_permissions="unfamiliar", client_ua="gcapp/99.8.7",
                        hour_of_day="17", account_id="other", noise_a="999") for row in source]
        np.testing.assert_array_equal(model.predict_proba(source), model.predict_proba(changed))
        self.assertEqual(model.named_steps["classifier"].get_params(),
                         build_model(config).named_steps["classifier"].get_params())

    def test_folds_and_existing_default_schema_are_preserved(self):
        source = self.rows()
        evaluation = collect_fold_predictions(source, [0, 1, 0, 1], ["a", "a", "b", "b"],
            split_indices=[([2, 3], [0, 1]), ([0, 1], [2, 3])], structured_only=True)
        np.testing.assert_array_equal(evaluation.validation_folds, [1, 1, 2, 2])
        self.assertTrue(np.isfinite(evaluation.scores).all())
        default = build_model().named_steps["preprocess"].fit(source)
        self.assertIn("numeric__sensor_count", default.get_feature_names_out())
        self.assertIn("numeric__utc_hour_sin", default.get_feature_names_out())
