import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from session_risk.replay import run_replay
from session_risk.verify import verify_outputs
from test_replay import make_stream


class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.input = root / "stream.csv"
        self.scores = root / "scores.csv"
        self.rejected = root / "rejected.jsonl"
        self.model = Path(__file__).resolve().parents[1] / "artifacts/session_risk.joblib"
        self.input.write_text(make_stream(
            {}, {"event_ts": ""}, {}, '"unterminated',
            {"battery_level": "", "sensor_consistency": ""},
        ).getvalue(), encoding="utf-8", newline="")
        with self.assertLogs("session_risk.replay", level="WARNING"):
            run_replay(self.input, self.model, self.scores, self.rejected, queue_size=1)

    def verify(self):
        return verify_outputs(self.input, self.model, self.scores, self.rejected)

    def test_real_artifact_replay_matches_batch_predictions(self):
        self.assertEqual(self.verify(), (3, 2))

    def test_committed_ci_fixture_has_three_scores_and_two_rejections(self):
        fixture = Path(__file__).resolve().parent / "fixtures/stream_smoke.csv"
        with self.assertLogs("session_risk.replay", level="WARNING"):
            stats = run_replay(fixture, self.model, self.scores, self.rejected,
                               state_path=self.scores.parent / "smoke.sqlite3")
        self.assertEqual((stats.scored, stats.rejected), (3, 2))
        self.assertEqual(verify_outputs(fixture, self.model, self.scores, self.rejected), (3, 2))

    def test_e3_late_sessions_are_rejected_without_poisoning_account_history(self):
        self.assertTrue(joblib.load(self.model).requires_telemetry_history_)
        self.input.write_text(make_stream(
            {"event_ts": "2026-01-01T01:00:00Z"},
            {"event_ts": "2026-01-01T00:00:00Z", "handshake_ms": "999"},
            {"event_ts": "2026-01-01T02:00:00Z"},
        ).getvalue(), encoding="utf-8", newline="")
        with self.assertLogs("session_risk.replay", level="WARNING"):
            stats = run_replay(self.input, self.model, self.scores, self.rejected,
                               state_path=self.scores.parent / "history.sqlite3")
        self.assertEqual((stats.scored, stats.rejected), (2, 1))
        self.assertIn("precedes", json.loads(self.rejected.read_text())["reason"])
        self.assertEqual(self.verify(), (2, 1))

    def test_rejects_missing_duplicate_reordered_and_invalid_scores(self):
        with self.scores.open(newline="", encoding="utf-8") as file:
            header, *rows = list(csv.reader(file))
        cases = {
            "missing score": rows[:-1],
            "duplicate score": rows + [rows[0]],
            "wrong order": list(reversed(rows)),
            "nonfinite score": [[rows[0][0], "nan"], *rows[1:]],
            "out of range": [[rows[0][0], "1.5"], *rows[1:]],
            "wrong prediction": [[rows[0][0], str(1 - float(rows[0][1]))], *rows[1:]],
        }
        for name, changed in cases.items():
            with self.subTest(name=name):
                with self.scores.open("w", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file)
                    writer.writerows([header, *changed])
                with self.assertRaises(ValueError):
                    self.verify()

    def test_rejects_missing_duplicate_and_mismatched_dead_letters(self):
        entries = [json.loads(line) for line in self.rejected.read_text().splitlines()]
        cases = (
            entries[:-1], entries + [entries[0]],
            [dict(entries[0], raw_record="incorrect"), entries[1]],
            [dict(entries[0], reason="incorrect"), entries[1]],
            [dict(entries[0], line_number=True), entries[1]],
        )
        for changed in cases:
            with self.subTest(entries=changed):
                self.rejected.write_text("".join(json.dumps(row) + "\n" for row in changed), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.verify()

    def test_rejects_duplicate_input_ids(self):
        self.input.write_text(make_stream({"session_id": "same"}, {"session_id": "same"}).getvalue(),
                              encoding="utf-8", newline="")
        with self.assertRaisesRegex(ValueError, "duplicate session_id"):
            self.verify()

    def test_header_only_stream_is_supported(self):
        self.input.write_text(make_stream().getvalue(), encoding="utf-8", newline="")
        run_replay(self.input, self.model, self.scores, self.rejected)
        self.assertEqual(self.verify(), (0, 0))
