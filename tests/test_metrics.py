import json
import unittest

from session_risk.metrics import BOUNDS, Timing
from test_replay import StringIO, make_stream, run_fixture


class MetricsTests(unittest.TestCase):
    def test_histogram_has_bounded_storage_and_known_percentile_bounds(self):
        timing = Timing()
        self.assertIsNone(timing.summary()["p99_ms"])
        for value in range(1, 101):
            timing.observe(value / 1000)
        result = timing.summary()
        self.assertEqual(result["count"], 100)
        self.assertAlmostEqual(result["total_seconds"], 5.05)
        for percentile in (50, 95, 99):
            self.assertGreaterEqual(result[f"p{percentile}_ms"], percentile)
            self.assertLessEqual(result[f"p{percentile}_ms"], min(100, percentile * 2 ** 0.25))
        self.assertEqual(len(timing.buckets), len(BOUNDS) + 1)
        timing.observe(BOUNDS[-1] * 2)
        self.assertEqual(len(timing.buckets), len(BOUNDS) + 1)
        for bad in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                timing.observe(bad)

    def test_replay_metrics_account_for_rejections_and_successful_records(self):
        with self.assertLogs("session_risk.replay", level="WARNING"):
            stats = run_fixture(make_stream({}, {"event_ts": ""}, {}), StringIO(), StringIO())
        summary = stats.summary()
        self.assertEqual(summary["stages"]["end_to_end"]["count"], 3)
        self.assertEqual(summary["stages"]["validation"]["count"], 3)
        self.assertEqual(summary["stages"]["persistence"]["count"], 3)
        self.assertEqual(summary["stages"]["model"]["count"], 2)
        self.assertEqual(summary["stages"]["queue_wait"]["count"], 3)
        self.assertEqual(summary["stages"]["input_read"]["count"], 4)  # Includes EOF.
        self.assertGreater(summary["throughput_records_per_second"], 0)
        json.dumps(summary, allow_nan=False)
