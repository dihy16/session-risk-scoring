import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from session_risk.data import read_labeled_sessions
from session_risk.split import read_split_inputs


class LabeledDataTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "training.csv"

    def write_csv(self, contents):
        self.path.write_text(contents, encoding="utf-8-sig", newline="")

    def test_normalizes_ids_and_labels_and_preserves_raw_features(self):
        self.write_csv("session_id,account_id,label,battery_level\n s1 , a1 , 1 ,\ns2,a1,0,42\n")
        rows = read_labeled_sessions(self.path, required_fields=("battery_level",))
        self.assertEqual(rows[0], {"session_id": "s1", "account_id": "a1", "label": "1", "battery_level": ""})
        self.assertEqual(rows[1]["battery_level"], "42")
        self.assertEqual(read_split_inputs(self.path), (["s1", "s2"], ["a1", "a1"], [1, 0]))

    def test_rejects_invalid_labels(self):
        for label in ("", "2", "-1", "1.0", "true"):
            with self.subTest(label=label):
                self.write_csv(f"session_id,account_id,label\ns1,a1,{label}\n")
                with self.assertRaisesRegex(ValueError, "binary label"):
                    read_labeled_sessions(self.path)

    def test_rejects_duplicate_ids_after_whitespace_normalization(self):
        self.write_csv("session_id,account_id,label\ns1,a1,0\n s1 ,a2,1\n")
        with self.assertRaisesRegex(ValueError, "Duplicate session_id on CSV line 3"):
            read_labeled_sessions(self.path)

    def test_rejects_missing_header_and_blank_ids(self):
        cases = (
            ("session_id,label\ns1,1\n", "Missing CSV columns: account_id"),
            ("session_id,account_id,label\n ,a1,1\n", "requires both IDs"),
            ("session_id,account_id,label\ns1, ,1\n", "requires both IDs"),
        )
        for contents, message in cases:
            with self.subTest(contents=contents):
                self.write_csv(contents)
                with self.assertRaisesRegex(ValueError, message):
                    read_labeled_sessions(self.path)

    def test_checks_additional_required_feature_headers(self):
        self.write_csv("session_id,account_id,label\ns1,a1,1\n")
        with self.assertRaisesRegex(ValueError, "Missing CSV columns: sensor_payload"):
            read_labeled_sessions(self.path, required_fields=("sensor_payload",))
