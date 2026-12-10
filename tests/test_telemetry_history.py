import json
import unittest
from copy import deepcopy

import numpy as np

from session_risk.features import build_preprocessor
from session_risk.analysis.history import HISTORY_FEATURES, add_telemetry_history
from session_risk.train import ModelConfig, build_model, collect_fold_predictions
from session_risk.telemetry import LateSessionError, TelemetryHistory


def row(identity, time, account="a", handshake="10", retry="1", consistency="0.8"):
    return {"session_id": identity, "account_id": account, "event_ts": time,
            "handshake_ms": handshake, "retry_count": retry, "sensor_consistency": consistency}


class TelemetryHistoryTests(unittest.TestCase):
    def test_lru_eviction_reloads_committed_history_with_identical_features(self):
        source = [row("s0", "2026-01-01T00:00:00Z"),
                  row("s1", "2026-01-01T00:00:00Z", account="b"),
                  row("s2", "2026-01-01T01:00:00Z", handshake="30"),
                  row("s3", "2026-01-01T00:00:00Z", account="c"),
                  row("s4", "2026-01-01T01:00:00Z", account="b"),
                  row("s5", "2026-01-01T01:00:00Z", handshake="70"),
                  row("s6", "2026-01-01T02:00:00Z", handshake="90")]
        expected = add_telemetry_history(source)
        for capacity in (1, 2):
            backing = {}
            history = TelemetryHistory(max_cached_accounts=capacity, load_account=backing.get)
            for index, session in enumerate(source):
                actual, update = history.prepare(session)
                np.testing.assert_allclose([actual[name] for name in HISTORY_FEATURES],
                                           [expected[index][name] for name in HISTORY_FEATURES], equal_nan=True)
                backing[update[0]] = deepcopy(update[1])  # Successful write-through commit.
                history.apply(update)
                self.assertLessEqual(len(history.accounts), capacity)
                if capacity == 2 and index == 2:
                    self.assertEqual(list(history.accounts), ["b", "a"])
                if capacity == 2 and index == 3:
                    self.assertEqual(list(history.accounts), ["a", "c"])
            self.assertEqual(history.peak_cached_accounts, capacity)
            self.assertGreater(history.cache_evictions, 0)
            self.assertEqual(history.cache_hits + history.cache_misses, len(source))
            self.assertEqual(set(backing), {"a", "b", "c"})

    def test_lru_prepare_and_late_rejection_do_not_change_cache_or_backing(self):
        backing = {}
        history = TelemetryHistory(max_cached_accounts=1, load_account=backing.get)
        for session in (row("a", "2026-01-01T01:00:00Z"), row("b", "2026-01-01T00:00:00Z", account="b")):
            _, update = history.prepare(session)
            backing[update[0]] = deepcopy(update[1])
            history.apply(update)
        before = deepcopy(backing)
        self.assertEqual(list(history.accounts), ["b"])
        with self.assertRaises(LateSessionError):
            history.prepare(row("late", "2026-01-01T00:00:00Z"))
        actual, update = history.prepare(row("next", "2026-01-01T02:00:00Z"))
        self.assertEqual(actual["history_previous_sessions"], 1)
        self.assertEqual(list(history.accounts), ["b"])
        self.assertEqual(backing, before)  # A failed/uncommitted candidate has no side effects.
        self.assertEqual(history.cache_evictions, 1)
        backing[update[0]] = deepcopy(update[1])
        history.apply(update)
        self.assertEqual(list(history.accounts), ["a"])
        self.assertEqual(history.cache_evictions, 2)

    def test_bounded_cache_requires_persistence_and_valid_capacity(self):
        with self.assertRaisesRegex(ValueError, "persistent"):
            TelemetryHistory(max_cached_accounts=1)
        for capacity in (0, -1, True, 1.5):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TelemetryHistory(max_cached_accounts=capacity, load_account=lambda account: None)
        with self.assertRaisesRegex(ValueError, "exceed"):
            TelemetryHistory({"a": {}, "b": {}}, max_cached_accounts=1, load_account=lambda account: None)

    def test_incremental_history_matches_batch_across_serialization_and_ties(self):
        source = [row("s0", "2026-01-01T00:00:00Z"),
                  row("s1", "2026-01-01T01:00:00Z", handshake="30"),
                  row("s2", "2026-01-01T08:00:00+07:00", handshake="50"),
                  row("s3", "2026-01-02T01:00:00Z", handshake="90"),
                  row("s4", "2026-01-02T01:00:01Z", account="b")]
        expected = add_telemetry_history(source)
        history = TelemetryHistory()
        for index, session in enumerate(source):
            actual, update = history.prepare(session)
            np.testing.assert_allclose([actual[name] for name in HISTORY_FEATURES],
                                       [expected[index][name] for name in HISTORY_FEATURES], equal_nan=True)
            history.apply(update)
            history = TelemetryHistory(json.loads(json.dumps(history.accounts, allow_nan=False)))

    def test_preparing_or_rejecting_late_session_does_not_advance_history(self):
        history = TelemetryHistory()
        source = row("s", "2026-01-01T01:00:00Z")
        _, update = history.prepare(source)
        self.assertEqual(history.accounts, {})
        history.apply(update)
        snapshot = json.dumps(history.accounts, sort_keys=True)
        with self.assertRaises(LateSessionError):
            history.prepare(row("late", "2026-01-01T00:59:59Z"))
        self.assertEqual(json.dumps(history.accounts, sort_keys=True), snapshot)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            TelemetryHistory({"a": {"version": -1}})

    def test_deployment_configuration_requires_explicit_history_and_preserves_folds(self):
        source = [row(f"{account}{index}", f"2026-01-01T0{index}:00:00Z", account=account)
                  for account in ("a", "b") for index in range(2)]
        config = ModelConfig(include_major_version=False, include_telemetry_history=True)
        model = build_model(config)
        self.assertTrue(model.requires_telemetry_history_)
        with self.assertRaisesRegex(ValueError, "Telemetry features are required"):
            model.fit(source, [0, 1, 0, 1])
        model.fit(add_telemetry_history(source), [0, 1, 0, 1])
        with self.assertRaisesRegex(ValueError, "Telemetry features are required"):
            model.predict_proba(source)
        evaluation = collect_fold_predictions(source, [0, 1, 0, 1], ["a", "a", "b", "b"], config=config,
            split_indices=[([2, 3], [0, 1]), ([0, 1], [2, 3])])
        np.testing.assert_array_equal(evaluation.validation_folds, [1, 1, 2, 2])
        self.assertTrue(np.isfinite(evaluation.scores).all())
        with self.assertRaisesRegex(ValueError, "account IDs must match"):
            collect_fold_predictions(source, [0, 1, 0, 1], ["wrong"] * 4, config=config)

    def test_means_deviations_and_missing_observations_are_hand_calculated(self):
        source = [row("s1", "2026-01-01T00:00:00Z"),
                  row("s2", "2026-01-01T01:00:00Z", handshake="", retry="3", consistency="nan"),
                  row("s3", "2026-01-01T02:00:00Z", handshake="30", retry="4", consistency="0.5")]
        result = add_telemetry_history(source)
        self.assertNotIn("history_previous_sessions", source[0])
        self.assertEqual(result[0]["history_previous_sessions"], 0)
        self.assertTrue(np.isnan(result[0]["history_mean_handshake_ms"]))
        self.assertTrue(np.isnan(result[0]["history_seconds_since_last"]))
        self.assertEqual(result[2]["history_mean_handshake_ms"], 10)
        self.assertEqual(result[2]["history_deviation_handshake_ms"], 20)
        self.assertEqual(result[2]["history_mean_retry_count"], 2)
        self.assertEqual(result[2]["history_deviation_retry_count"], 2)
        self.assertAlmostEqual(result[2]["history_deviation_sensor_consistency"], -0.3)
        self.assertEqual(result[2]["history_seconds_since_last"], 3600)
        self.assertEqual(result[2]["history_previous_sessions"], 2)
        self.assertTrue(np.isnan(result[1]["history_deviation_handshake_ms"]))

    def test_time_window_boundaries_and_simultaneous_sessions(self):
        source = [row("s0", "2026-01-01T00:00:00Z"),
                  row("s1", "2026-01-01T23:00:00Z"),
                  row("s2", "2026-01-02T00:00:00Z"),
                  row("s3", "2026-01-02T07:00:00+07:00"),
                  row("s4", "2026-01-02T00:00:01Z")]
        result = add_telemetry_history(source)
        for index in (2, 3):
            self.assertEqual(result[index]["history_previous_sessions"], 2)
            self.assertEqual(result[index]["history_sessions_1h"], 1)
            self.assertEqual(result[index]["history_sessions_24h"], 2)
        self.assertEqual(result[4]["history_sessions_1h"], 2)
        self.assertEqual(result[4]["history_sessions_24h"], 3)
        self.assertEqual(result[4]["history_seconds_since_last"], 1)

    def test_causality_account_isolation_and_input_order(self):
        source = [row("s1", "2026-01-01T00:00:00Z"), row("s2", "2026-01-01T01:00:00Z")]
        original = add_telemetry_history(source)
        extended = source + [row("other", "2026-01-01T00:30:00Z", account="b", handshake="99999"),
                             row("future", "2026-01-02T00:00:00Z", handshake="99999")]
        for record in extended:
            record["label"] = "1"
            record["risk_score"] = "0.99"
        changed = add_telemetry_history(extended)
        permuted = {r["session_id"]: r for r in add_telemetry_history(list(reversed(extended)))}
        for index in range(2):
            expected = [original[index][name] for name in HISTORY_FEATURES]
            np.testing.assert_allclose(expected, [changed[index][name] for name in HISTORY_FEATURES], equal_nan=True)
            np.testing.assert_allclose(expected, [permuted[source[index]["session_id"]][name] for name in HISTORY_FEATURES], equal_nan=True)
        self.assertEqual(changed[2]["history_previous_sessions"], 0)

    def test_adds_exactly_ten_scaled_numeric_columns_and_training_only_imputation(self):
        config = ModelConfig(include_major_version=False)
        source = add_telemetry_history([
            row("s1", "2026-01-01T00:00:00Z"), row("s2", "2026-01-01T01:00:00Z"),
            row("s3", "2026-01-01T02:00:00Z", handshake="30")])
        baseline = build_model(config).named_steps["preprocess"].fit(source)
        preprocess = build_model(config, extra_numeric_features=HISTORY_FEATURES).named_steps["preprocess"].fit(source)
        self.assertEqual(set(preprocess.get_feature_names_out()) - set(baseline.get_feature_names_out()),
                         {f"numeric__{name}" for name in HISTORY_FEATURES})
        numeric = preprocess.named_steps["transform"].named_transformers_["numeric"]
        names = list(preprocess.named_steps["extract"].kw_args["columns"])
        mean_index = names.index("history_mean_handshake_ms")
        self.assertEqual(numeric.named_steps["impute"].statistics_[mean_index], 10)
        statistics = numeric.named_steps["impute"].statistics_.copy()
        validation = [dict(source[0], history_mean_handshake_ms=999999)]
        self.assertTrue(np.isfinite(preprocess.transform(validation)).all())
        np.testing.assert_array_equal(numeric.named_steps["impute"].statistics_, statistics)
        with self.assertRaises(ValueError):
            build_preprocessor(extra_numeric_features=("handshake_ms",))

    def test_evaluation_keeps_supplied_account_folds(self):
        source = [row(f"{account}{index}", f"2026-01-01T0{index}:00:00Z", account=account,
                      handshake=str(10 + 80 * index)) for account in ("a", "b") for index in range(2)]
        enriched = add_telemetry_history(source)
        evaluation = collect_fold_predictions(enriched, [0, 1, 0, 1], ["a", "a", "b", "b"],
            split_indices=[([2, 3], [0, 1]), ([0, 1], [2, 3])], extra_numeric_features=HISTORY_FEATURES)
        np.testing.assert_array_equal(evaluation.validation_folds, [1, 1, 2, 2])
        self.assertTrue(np.isfinite(evaluation.scores).all())

    def test_invalid_timestamp_and_duplicate_ids_fail_explicitly(self):
        for timestamp in ("bad", "2026-01-01T00:00:00", None):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                add_telemetry_history([row("s", timestamp)])
        same = row("s", "2026-01-01T00:00:00Z")
        with self.assertRaises(ValueError):
            add_telemetry_history([same, same])
