import math
import sys
import unittest
from unittest.mock import patch

import numpy as np

from session_risk.features import NUMERIC_FEATURES, build_preprocessor, extract_session_features


class FeatureExtractionTests(unittest.TestCase):
    def test_timezone_conversion_updates_utc_hour_and_weekday(self):
        features = extract_session_features({"event_ts": "2026-01-02T00:30:00+02:00"})
        self.assertAlmostEqual(features["utc_hour_sin"], math.sin(math.tau * 22 / 24))
        self.assertAlmostEqual(features["utc_hour_cos"], math.cos(math.tau * 22 / 24))
        self.assertEqual(features["utc_weekday"], "3")
        midnight = extract_session_features({"event_ts": "2026-01-02T00:00:00Z"})
        self.assertAlmostEqual(midnight["utc_hour_sin"], 0)
        self.assertAlmostEqual(midnight["utc_hour_cos"], 1)
        self.assertEqual(midnight["utc_weekday"], "4")

    def test_client_format_variants_produce_the_same_major_version(self):
        for client in ("GCApp/6.12.3 (Android)", " gcapp - 6.12.3 ", "GcApp v6.12.3"):
            with self.subTest(client=client):
                features = extract_session_features({"client_ua": client}, include_major_version=True)
                self.assertEqual(features["app_major_version"], "6")
        invalid = extract_session_features({"client_ua": "unrecognized"}, include_major_version=True)
        self.assertIsNone(invalid["app_major_version"])

    def test_permissions_are_normalized_deduplicated_and_unknown_names_count(self):
        features = extract_session_features({"granted_permissions": " CAMERA ;camera; LOC.FINE ; new.permission ;; "})
        self.assertEqual(features["permission_count"], 3)
        self.assertEqual(features["permission_camera_present"], 1)
        self.assertEqual(features["permission_loc.fine_present"], 1)
        self.assertEqual(features["permission_contacts_present"], 0)
        self.assertNotIn("permission_new.permission_present", features)

    def test_unknown_sensors_count_without_changing_the_feature_schema(self):
        features = extract_session_features({"sensor_payload":
            '{" GYRO ":{"mean":2,"var":3,"n":4},"future":{"mean":5,"var":6,"n":7}}'})
        self.assertEqual(features["sensor_count"], 2)
        self.assertEqual(features["sensor_gyro_present"], 1)
        self.assertEqual(features["sensor_gyro_mean"], 2)
        self.assertEqual(features["sensor_gyro_var"], 3)
        self.assertEqual(features["sensor_gyro_n"], 4)
        self.assertEqual(features["sensor_accel_present"], 0)
        self.assertTrue(math.isnan(features["sensor_accel_mean"]))
        self.assertNotIn("sensor_future_present", features)

    def test_unseen_categories_keep_the_fitted_schema_and_encode_as_zeros(self):
        training = {"connection_type": "wifi", "os_family": "android", "client_ua": "GCApp/6.0.0"}
        preprocessor = build_preprocessor(include_major_version=True).fit([training, training])
        names = list(preprocessor.get_feature_names_out())
        matrix = preprocessor.transform([
            {"connection_type": "satellite", "os_family": "future-os", "client_ua": "GCApp/99.0.0"}
        ])
        self.assertEqual(matrix.shape, (1, len(names)))
        self.assertTrue(np.isfinite(matrix).all())
        for prefix in ("categorical__connection_type_", "categorical__os_family_", "categorical__app_major_version_"):
            columns = [index for index, name in enumerate(names) if name.startswith(prefix)]
            self.assertTrue(columns)
            np.testing.assert_array_equal(matrix[0, columns], np.zeros(len(columns)))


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
