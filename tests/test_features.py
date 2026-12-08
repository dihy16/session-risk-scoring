import math
import sys
import unittest
from unittest.mock import patch

from session_risk.features import NUMERIC_FEATURES, build_preprocessor, extract_session_features


class SensorPayloadTests(unittest.TestCase):
    def test_invalid_payloads_preserve_other_session_features(self):
        depth = sys.getrecursionlimit() + 1
        payloads = {
            "truncated": '{"gyro":',
            "deeply nested": '{"gyro":' + "[" * depth + "0" + "]" * depth + "}",
        }
        for description, payload in payloads.items():
            with self.subTest(description=description):
                self.assert_sensor_fallback(payload)

    def test_json_value_error_preserves_other_session_features(self):
        with patch("session_risk.features.json.loads", side_effect=ValueError("invalid number")):
            self.assert_sensor_fallback('{"gyro":{"n":42}}')

    def assert_sensor_fallback(self, payload):
        features = extract_session_features({"sensor_payload": payload, "retry_count": "2"})
        self.assertTrue(math.isnan(features["sensor_count"]))
        self.assertTrue(math.isnan(features["sensor_gyro_present"]))
        self.assertTrue(math.isnan(features["sensor_gyro_n"]))
        self.assertEqual(features["retry_count"], 2.0)


class ImputationTests(unittest.TestCase):
    def test_median_is_fitted_before_scaling_and_reused_for_validation(self):
        training = [{"battery_level": level} for level in ("20", "40", "80", "")]
        preprocessor = build_preprocessor().fit(training)
        numeric = preprocessor.named_steps["transform"].named_transformers_["numeric"]
        battery_index = NUMERIC_FEATURES.index("battery_level")

        matrix = preprocessor.transform([{"battery_level": level} for level in ("", "40", "1000")])

        self.assertEqual(numeric.named_steps["impute"].statistics_[battery_index], 40)
        self.assertEqual(numeric.named_steps["scale"].mean_[battery_index], 45)
        self.assertAlmostEqual(matrix[0, battery_index], matrix[1, battery_index])

    def test_missing_flags_are_filled_and_observed_absences_are_retained(self):
        reporting = {"sensor_payload": '{"gyro":{"mean":0,"var":1,"n":3}}',
                     "granted_permissions": "camera"}
        empty = {"sensor_payload": "{}", "granted_permissions": "contacts"}
        unreadable = {"sensor_payload": '{"gyro":', "granted_permissions": ""}
        preprocessor = build_preprocessor().fit([reporting, reporting, empty])
        names = list(preprocessor.get_feature_names_out())
        matrix = preprocessor.transform([empty, unreadable])

        for feature in ("sensor_gyro_present", "permission_camera_present"):
            flag_index = names.index(f"presence__{feature}")
            self.assertEqual(list(matrix[:, flag_index]), [0, 1])
        gyro_mean_index = names.index("numeric__sensor_gyro_mean")
        self.assertEqual(list(matrix[:, gyro_mean_index]), [0, 0])

    def test_all_missing_training_columns_keep_their_feature_names(self):
        preprocessor = build_preprocessor().fit([{}, {}])
        names = list(preprocessor.get_feature_names_out())
        row = preprocessor.transform([{}])[0]

        self.assertEqual(len(row), len(names))
        self.assertEqual(row[names.index("numeric__sensor_gyro_mean")], 0)
        self.assertEqual(row[names.index("presence__sensor_gyro_present")], 0)
        self.assertTrue(all(math.isfinite(value) for value in row))
