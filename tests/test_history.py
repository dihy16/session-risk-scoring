import unittest

import numpy as np

from session_risk.analysis.history import aggregate_history


def session(identity, account, timestamp):
    return {"session_id": identity, "account_id": account, "event_ts": timestamp}


class AccountHistoryTests(unittest.TestCase):
    def test_hand_calculated_mean_and_exponential_scores_exclude_current(self):
        rows = [session(str(i), "a", f"2026-01-01T0{i}:00:00Z") for i in range(4)]
        result = aggregate_history(rows, [0.8, 0.2, 0.6, 0.4], [1] * 4, alpha=0.5, decay=0.5)
        np.testing.assert_allclose(result["historical_mean"], [0.8, 0.5, 0.55, (0.4 + 1.6 / 3) / 2])
        np.testing.assert_allclose(result["historical_ew"], [0.8, 0.5, 0.55, 0.475])
        np.testing.assert_array_equal(result["prior_sessions"], [0, 1, 2, 3])

    def test_accounts_are_isolated_and_unsorted_rows_keep_original_alignment(self):
        rows = [session("a2", "a", "2026-01-02T00:00:00Z"),
                session("b1", "b", "2026-01-01T00:00:00Z"),
                session("a1", "a", "2026-01-01T00:00:00Z")]
        result = aggregate_history(rows, [0.2, 0.1, 0.8], [1, 2, 1], alpha=0.5)
        np.testing.assert_allclose(result["historical_mean"], [0.5, 0.1, 0.8])
        np.testing.assert_array_equal(result["session_position"], [2, 1, 1])

    def test_future_data_and_labels_cannot_change_earlier_predictions(self):
        rows = [session(str(i), "a", f"2026-01-01T0{i}:00:00Z") for i in range(4)]
        original = aggregate_history(rows[:3], [0.2, 0.7, 0.5], [1] * 3)
        for row in rows:
            row["label"] = "1"  # Labels are never consumed by history extraction.
        extended = aggregate_history(rows, [0.2, 0.7, 0.5, 0.99], [1] * 4)
        for name in original:
            np.testing.assert_array_equal(original[name], extended[name][:3])

    def test_equivalent_timezones_and_ties_share_strictly_prior_history(self):
        rows = [session("first", "a", "2026-01-01T00:00:00Z"),
                session("tie1", "a", "2026-01-01T01:00:00Z"),
                session("tie2", "a", "2026-01-01T08:00:00+07:00"),
                session("last", "a", "2026-01-01T02:00:00Z")]
        scores = np.array([0.2, 0.4, 0.8, 0.5])
        result = aggregate_history(rows, scores, [1] * 4, alpha=0.5, decay=0.5)
        np.testing.assert_array_equal(result["prior_sessions"], [0, 1, 1, 3])
        np.testing.assert_allclose(result["historical_ew"], [0.2, 0.3, 0.5, 0.5])
        permutation = [3, 2, 0, 1]
        permuted = aggregate_history([rows[i] for i in permutation], scores[permutation], [1] * 4,
                                     alpha=0.5, decay=0.5)
        for name in result:
            np.testing.assert_allclose(result[name][permutation], permuted[name])

    def test_zero_blend_and_first_five_positions(self):
        rows = [session(str(i), "a", f"2026-01-01T0{i}:00:00Z") for i in range(7)]
        scores = np.linspace(0, 1, 7)
        result = aggregate_history(rows, scores, [1] * 7, alpha=0)
        np.testing.assert_array_equal(result["historical_mean"], scores)
        np.testing.assert_array_equal(result["historical_ew"], scores)
        self.assertEqual(int((result["session_position"] <= 5).sum()), 5)

    def test_invalid_inputs_and_mixed_account_folds_are_rejected(self):
        rows = [session("s1", "a", "2026-01-01T00:00:00Z"),
                session("s2", "a", "2026-01-02T00:00:00Z")]
        cases = [([0.2], [1, 1], {}), ([float("nan"), 0.5], [1, 1], {}),
                 ([0.2, 1.5], [1, 1], {}), ([0.2, 0.5], [1, 2], {}),
                 ([0.2, 0.5], [1, 1], {"alpha": -0.1}),
                 ([0.2, 0.5], [1, 1], {"decay": 0})]
        for scores, folds, options in cases:
            with self.subTest(scores=scores, folds=folds, options=options), self.assertRaises(ValueError):
                aggregate_history(rows, scores, folds, **options)
        for timestamp in ("bad", "2026-01-01T00:00:00", None):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                aggregate_history([session("s", "a", timestamp)], [0.1], [1])
        with self.assertRaises(ValueError):
            aggregate_history([rows[0], rows[0]], [0.1, 0.2], [1, 1])
