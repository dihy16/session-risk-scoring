import csv
import json
import os
import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import enumerate as active_threads
from unittest.mock import patch

from session_risk import recovery, replay
from session_risk.recovery import ReplayState, file_identity
from session_risk.verify import verify_outputs
from test_replay import make_stream


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.input = self.root / "stream.csv"
        self.state = self.root / "replay.sqlite3"
        self.scores = self.root / "scores.csv"
        self.rejected = self.root / "rejected.jsonl"
        self.model = Path(__file__).resolve().parents[1] / "artifacts/session_risk.joblib"
        self.input.write_text(make_stream(
            {}, {"event_ts": ""}, {}, {"sensor_payload": "broken"},
            {"battery_level": "", "sensor_consistency": ""}, {"connection_type": "unfamiliar"},
        ).getvalue(), encoding="utf-8", newline="")

    def run_replay(self, **options):
        with patch.object(replay.LOGGER, "warning"):
            return replay.run_replay(self.input, self.model, self.scores, self.rejected,
                                     state_path=self.state, queue_size=1, **options)

    def state_info(self):
        with closing(sqlite3.connect(self.state)) as db:
            checkpoint, complete = db.execute("SELECT last_line,completed FROM replay_run").fetchone()
            lines = [row[0] for row in db.execute("SELECT line_number FROM results ORDER BY line_number")]
        return checkpoint, complete, lines

    def assert_complete(self):
        self.assertEqual(verify_outputs(self.input, self.model, self.scores, self.rejected), (4, 2))
        self.assertEqual(self.state_info(), (7, 1, list(range(2, 8))))
        self.assertFalse(any(thread.name == "session-risk-producer" for thread in active_threads()))

    def crash_process(self, phase, line=3, capacity=1000, batch_size=1):
        # os._exit bypasses finally/rollback/close so SQLite must recover a real process crash.
        script = r'''
import os, sys
from pathlib import Path
from session_risk import recovery, replay
source, model, scores, rejected, state = map(Path, sys.argv[1:6])
phase, target, capacity, batch_size = sys.argv[6], int(sys.argv[7]), int(sys.argv[8]), int(sys.argv[9])
original_commit = recovery.ReplayState._commit
def crash_commit(self):
    current = self.last_line
    if current == target and phase == "before_commit":
        os._exit(91)
    original_commit(self)
    if current == target and phase == "after_commit":
        os._exit(91)
recovery.ReplayState._commit = crash_commit
original_replace = recovery.os.replace
original_sync = recovery.os.fsync
original_export = recovery.ReplayState.export
export_line = None

def track_export(self, *args):
    global export_line
    export_line = self.last_line
    return original_export(self, *args)
recovery.ReplayState.export = track_export

def crash_sync(descriptor):
    original_sync(descriptor)
    if phase == "append" and export_line == target:
        os._exit(91)
recovery.os.fsync = crash_sync
def crash_replace(source, destination):
    original_replace(source, destination)
    if phase == "export" and Path(destination) == scores:
        import csv
        with scores.open(newline="") as file:
            rows = list(csv.reader(file))
        temporary_rejected = recovery.export_temporary(rejected)
        if len(rows) > 1 and temporary_rejected.exists() and temporary_rejected.read_text().strip():
            os._exit(91)
recovery.os.replace = crash_replace
replay.run_replay(source, model, scores, rejected, state_path=state, queue_size=1,
                  export_every=2 if phase == "append" else 1,
                  export_mode="full" if phase == "export" else "incremental", max_cached_accounts=capacity,
                  batch_size=batch_size, batch_wait_ms=1000)
'''
        result = subprocess.run(
            [sys.executable, "-c", script, *map(str, (self.input, self.model, self.scores, self.rejected, self.state)),
             phase, str(line), str(capacity), str(batch_size)], capture_output=True, text=True, timeout=30,
            env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"),
        )
        self.assertEqual(result.returncode, 91, result.stdout + result.stderr)

    def test_hard_crash_before_commit_rolls_back_score_and_rejection_with_checkpoint(self):
        for line in (2, 3):
            with self.subTest(line=line):
                self.crash_process("before_commit", line)
                self.assertEqual(self.state_info(), (line - 1, 0, list(range(2, line))))
                stats = self.run_replay(export_every=1)
                self.assertEqual(stats.resumed, line - 2)
                self.assert_complete()
                self.state.unlink()

    def test_hard_crash_after_commit_resumes_without_reprocessing_committed_rows(self):
        for line in (2, 3):
            with self.subTest(line=line):
                self.crash_process("after_commit", line)
                self.assertEqual(self.state_info(), (line, 0, list(range(2, line + 1))))
                original = replay._parse_record
                with patch.object(replay, "_parse_record", wraps=original) as parse:
                    stats = self.run_replay()
                self.assertEqual(stats.resumed, line - 1)
                self.assertEqual([call.args[0].line_number for call in parse.call_args_list], list(range(line + 1, 8)))
                self.assert_complete()
                self.state.unlink()

    def test_crash_between_export_replacements_is_repaired(self):
        self.crash_process("export")
        self.assertEqual(self.state_info(), (3, 0, [2, 3]))
        # Simulate an interrupted or externally damaged derived export as well.
        self.rejected.write_text('{"incomplete":', encoding="utf-8")
        stats = self.run_replay()
        self.assertEqual(stats.resumed, 2)
        self.assert_complete()
        self.assertFalse(recovery.export_temporary(self.scores).exists())
        self.assertFalse(recovery.export_temporary(self.rejected).exists())

    def test_crash_during_incremental_append_is_rebuilt_without_missing_or_duplicate_rows(self):
        self.crash_process("append", line=3)
        self.assertEqual(self.state_info(), (3, 0, [2, 3]))
        self.assertEqual(self.run_replay(export_every=2).resumed, 2)
        self.assert_complete()

    def test_incremental_export_visits_each_new_row_once_and_skips_duplicate_final_export(self):
        stats = self.run_replay(export_every=2)
        self.assertEqual(stats.export_rows, 6)
        self.assertEqual(stats.metrics.timings["export"].count, 4)  # Startup plus three suffixes.
        expected = self.scores.read_bytes(), self.rejected.read_bytes()
        resumed = self.run_replay(export_every=2)
        self.assertEqual(resumed.export_rows, 6)  # Exactly one startup repair.
        self.assertEqual(resumed.metrics.timings["export"].count, 1)
        self.state.unlink()
        full = self.run_replay(export_every=2, export_mode="full")
        self.assertEqual(full.export_rows, 18)
        self.assertEqual((self.scores.read_bytes(), self.rejected.read_bytes()), expected)
        self.assert_complete()

    def test_batch_sizes_preserve_history_predictions_rejections_and_cache_bounds(self):
        import numpy as np
        self.eviction_stream()
        reference = None
        for size in (1, 2, 8, 16, 32, 64):
            with self.subTest(size=size):
                stats = self.run_replay(batch_size=size, batch_wait_ms=1000, max_cached_accounts=1)
                with self.scores.open(newline="") as file:
                    rows = list(csv.DictReader(file))
                current = [row["session_id"] for row in rows], [float(row["risk_score"]) for row in rows]
                if reference is None:
                    reference = current, self.rejected.read_bytes()
                self.assertEqual(current[0], reference[0][0])
                np.testing.assert_allclose(current[1], reference[0][1], rtol=1e-7, atol=1e-10)
                self.assertEqual(self.rejected.read_bytes(), reference[1])
                self.assertEqual(verify_outputs(self.input, self.model, self.scores, self.rejected), (6, 2))
                self.assertEqual(stats.peak_cached_accounts, 1)
                if size >= 8:
                    self.assertEqual(stats.inference_calls, 1)
                    self.assertEqual(stats.inferred_rows, 6)
                    self.assertGreater(stats.batch_history_hits, 0)
                self.state.unlink()

    def test_batch_inference_failure_commits_no_speculative_history(self):
        self.eviction_stream()
        loaded = replay._load_model(self.model)
        with patch.object(replay, "_load_model", return_value=loaded), \
                patch.object(replay, "_scores", side_effect=ValueError("inference failed")), \
                self.assertRaisesRegex(RuntimeError, "inference failed"):
            self.run_replay(batch_size=8, batch_wait_ms=1000, max_cached_accounts=1)
        self.assertEqual(self.state_info(), (1, 0, []))
        with ReplayState(self.state, file_identity(self.input), file_identity(self.model)) as state:
            self.assertEqual(list(state.iter_histories()), [])
        self.run_replay(batch_size=16, max_cached_accounts=1)
        self.assertEqual(verify_outputs(self.input, self.model, self.scores, self.rejected), (6, 2))

    def test_batch_crashes_recover_committed_prefix_and_discard_speculative_suffix(self):
        self.eviction_stream()
        for phase in ("before_commit", "after_commit", "append"):
            with self.subTest(phase=phase):
                self.crash_process(phase, line=4 if phase != "append" else 3, capacity=1, batch_size=8)
                self.run_replay(batch_size=16, max_cached_accounts=1, export_every=2)
                self.assertEqual(verify_outputs(self.input, self.model, self.scores, self.rejected), (6, 2))
                with closing(sqlite3.connect(self.state)) as db:
                    counts = [json.loads(row[0]) for row in db.execute("SELECT state_json FROM account_history")]
                self.assertEqual(sum(row["count"] + row["pending_count"] for row in counts), 6)
                self.state.unlink()

    def test_metrics_json_is_aggregate_and_cannot_overwrite_input(self):
        destination = self.root / "metrics.json"
        stats = self.run_replay(metrics_path=destination)
        self.assertEqual(json.loads(destination.read_text()), stats.summary())
        self.assertNotIn("session_id", destination.read_text())
        with self.assertRaisesRegex(ValueError, "distinct paths"):
            self.run_replay(metrics_path=self.input)

    def test_performance_benchmark_excludes_warmups_and_publishes_only_aggregate_results(self):
        from session_risk.analysis.performance import run_benchmark
        self.eviction_stream()
        output = self.root / "performance"
        cases = {"full_1": {"export_mode": "full", "batch_size": 1},
                 "delta_8": {"export_mode": "incremental", "batch_size": 8}}
        with patch.object(replay.LOGGER, "warning"), patch("builtins.print"):
            result = run_benchmark(self.input, self.model, output, cases=cases, repeats=2, warmups=1)
        self.assertEqual(len(result["runs"]), 4)
        self.assertEqual({row["repeat"] for row in result["runs"]}, {1, 2})
        self.assertEqual(len(result["summary"]), 2)
        for row in result["summary"]:
            self.assertEqual((row["scored"], row["rejected"]), (6, 2))
            self.assertTrue(row["prediction_parity"])
        self.assertEqual({path.name for path in output.iterdir()}, {"summary.csv", "metrics.json"})
        self.assertEqual(json.loads((output / "metrics.json").read_text()), result)

    def test_completed_resume_only_rebuilds_exports_without_scoring(self):
        self.run_replay()
        self.scores.write_text("partial", encoding="utf-8")
        self.rejected.unlink()
        with patch.object(replay, "_parse_record", side_effect=AssertionError("committed record parsed again")):
            stats = self.run_replay()
        self.assertEqual((stats.scored, stats.rejected, stats.resumed), (4, 2, 6))
        self.assert_complete()

    def test_changed_input_is_rejected_before_outputs_are_modified(self):
        self.run_replay()
        before = (self.scores.read_bytes(), self.rejected.read_bytes())
        self.input.write_bytes(self.input.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            self.run_replay()
        self.assertEqual((self.scores.read_bytes(), self.rejected.read_bytes()), before)
        self.assertEqual(self.state_info(), (7, 1, list(range(2, 8))))

    def test_changed_model_is_rejected_before_outputs_are_modified(self):
        self.run_replay()
        before = (self.scores.read_bytes(), self.rejected.read_bytes())
        changed = self.root / "different-model.joblib"
        changed.write_bytes(self.model.read_bytes() + b"different artifact bytes")
        model = replay._load_model(self.model)
        with patch.object(replay, "_load_model", return_value=model), self.assertRaisesRegex(ValueError, "identity mismatch"):
            replay.run_replay(self.input, changed, self.scores, self.rejected, state_path=self.state)
        self.assertEqual((self.scores.read_bytes(), self.rejected.read_bytes()), before)

    def test_identical_retries_deduplicate_but_conflicts_and_gaps_fail(self):
        with ReplayState(self.state, "input", "model") as state:
            self.assertTrue(state.save(2, "s1", "raw", score=0.25))
            self.assertFalse(state.save(2, "s1", "raw", score=0.25))
            with self.assertRaisesRegex(ValueError, "Conflicting retry"):
                state.save(2, "s1", "raw", score=0.5)
            with self.assertRaisesRegex(ValueError, "consecutively"):
                state.save(4, "s3", "raw", score=0.5)
            self.assertTrue(state.save(3, None, "bad row", reason="broken"))
            self.assertFalse(state.save(3, None, "bad row", reason="broken"))
            self.assertEqual(state.counts(), (1, 1))
            self.assertEqual(state.last_line, 3)

    def eviction_stream(self):
        self.input.write_text(make_stream(
            {"account_id": "a", "event_ts": "2026-01-01T00:00:00Z", "handshake_ms": "10"},
            {"account_id": "b", "event_ts": "2026-01-01T00:00:00Z", "handshake_ms": "20"},
            {"account_id": "a", "event_ts": "2026-01-01T01:00:00Z", "handshake_ms": "30"},
            {"account_id": "c", "event_ts": "2026-01-01T00:00:00Z", "handshake_ms": "40"},
            {"account_id": "a", "event_ts": "2026-01-01T02:00:00Z", "sensor_payload": "broken"},
            {"account_id": "b", "event_ts": "2025-12-31T23:00:00Z"},
            {"account_id": "a", "event_ts": "2026-01-01T01:00:00Z", "handshake_ms": "70"},
            {"account_id": "a", "event_ts": "2026-01-01T02:00:00Z", "sensor_consistency": ""},
        ).getvalue(), encoding="utf-8", newline="")

    def test_lru_predictions_rejections_and_history_match_unlimited(self):
        self.eviction_stream()
        reference = None
        for capacity in (0, 3, 2, 1):
            with self.subTest(capacity=capacity):
                stats = self.run_replay(max_cached_accounts=capacity)
                actual = self.scores.read_bytes(), self.rejected.read_bytes()
                reference = actual if reference is None else reference
                self.assertEqual(actual, reference)
                self.assertEqual(verify_outputs(self.input, self.model, self.scores, self.rejected), (6, 2))
                self.assertEqual(stats.cache_hits + stats.cache_misses, 7)
                self.assertLessEqual(stats.peak_cached_accounts, capacity or 3)
                if capacity in (1, 2):
                    self.assertGreater(stats.cache_evictions, 0)
                with closing(sqlite3.connect(self.state)) as db:
                    snapshots = {account: json.loads(snapshot) for account, snapshot in db.execute(
                        "SELECT account_id,state_json FROM account_history")}
                self.assertEqual({account: data["count"] + data["pending_count"] for account, data in snapshots.items()},
                                 {"a": 4, "b": 1, "c": 1})
                self.state.unlink()

    def test_crash_after_eviction_restores_history_before_and_after_commit(self):
        self.eviction_stream()
        self.run_replay(max_cached_accounts=0)
        reference = self.scores.read_bytes(), self.rejected.read_bytes()
        self.state.unlink()
        for phase in ("before_commit", "after_commit"):
            with self.subTest(phase=phase):
                self.crash_process(phase, line=4, capacity=1)  # Account a was evicted by b on line 3.
                stats = self.run_replay(max_cached_accounts=1)
                self.assertEqual((self.scores.read_bytes(), self.rejected.read_bytes()), reference)
                self.assertEqual((stats.scored, stats.rejected, stats.peak_cached_accounts), (6, 2, 1))
                self.assertEqual(verify_outputs(self.input, self.model, self.scores, self.rejected), (6, 2))
                self.state.unlink()

    def test_failed_reload_transaction_does_not_advance_persisted_account(self):
        self.eviction_stream()
        original = ReplayState._commit
        def fail_reloaded_account(state):
            if state.last_line == 4:
                raise sqlite3.OperationalError("reloaded account commit failed")
            original(state)
        with patch.object(ReplayState, "_commit", fail_reloaded_account), self.assertRaises(sqlite3.Error):
            self.run_replay(max_cached_accounts=1, batch_size=8, batch_wait_ms=1000)
        with ReplayState(self.state, file_identity(self.input), file_identity(self.model)) as state:
            self.assertEqual(state.last_line, 3)
            account = state.history("a")
            self.assertEqual(account["count"] + account["pending_count"], 1)
        self.run_replay(max_cached_accounts=1)
        self.assertEqual(verify_outputs(self.input, self.model, self.scores, self.rejected), (6, 2))

    def test_completed_resume_keeps_cache_empty_and_no_state_remains_unbounded(self):
        self.eviction_stream()
        self.run_replay(max_cached_accounts=0)
        with patch.object(ReplayState, "history", side_effect=AssertionError("eager account load")):
            stats = self.run_replay(max_cached_accounts=1)
        self.assertEqual((stats.cache_hits, stats.cache_misses, stats.peak_cached_accounts), (0, 0, 0))
        with patch.object(replay.LOGGER, "warning"):
            stats = replay.run_replay(self.input, self.model, self.scores, self.rejected, max_cached_accounts=1)
        self.assertEqual(stats.peak_cached_accounts, 3)
        self.assertEqual(verify_outputs(self.input, self.model, self.scores, self.rejected), (6, 2))

    def test_cache_benchmark_exports_aggregate_parity_and_capacity_metrics(self):
        from session_risk.analysis.cache import run_benchmark
        self.eviction_stream()
        output = self.root / "benchmark"
        with patch.object(replay.LOGGER, "warning"), patch("builtins.print"):
            summary = run_benchmark(self.input, self.model, output, capacities=(0, 2, 1))
        self.assertEqual([row["max_cached_accounts"] for row in summary["rows"]], [0, 2, 1])
        for row in summary["rows"]:
            self.assertTrue(row["prediction_parity"])
            self.assertLessEqual(row["peak_cached_accounts"], row["max_cached_accounts"] or 3)
            self.assertEqual((row["scored"], row["rejected"]), (6, 2))
            self.assertGreater(row["throughput_records_per_second"], 0)
        self.assertTrue((output / "metrics.json").exists())
        self.assertTrue((output / "metrics.csv").exists())
        self.assertFalse(list(output.rglob("*.md")))

    def test_invalid_cache_limit_is_rejected_before_creating_state(self):
        with self.assertRaises(ValueError):
            self.run_replay(max_cached_accounts=-1)
        self.assertFalse(self.state.exists())

    def test_duplicate_queue_delivery_does_not_duplicate_results_or_counts(self):
        original = replay._produce
        def duplicate_delivery(source, queue, slots, stop, interval, stats, start_line=2):
            class DuplicateQueue:
                def put_nowait(self, item):
                    queue.put_nowait(item)
                    if isinstance(item, replay.Record):
                        # Respect the same bounded-slot contract for the duplicate delivery.
                        while not stop.is_set():
                            if slots.acquire(timeout=0.05):
                                queue.put_nowait(item)
                                break
                def qsize(self):
                    return queue.qsize()
            original(source, DuplicateQueue(), slots, stop, interval, stats, start_line)
        for size in (1, 8):
            with self.subTest(size=size), patch.object(replay, "_produce", duplicate_delivery):
                stats = self.run_replay(batch_size=size, batch_wait_ms=1000)
            self.assertEqual((stats.scored, stats.rejected), (4, 2))
            self.assert_complete()
            self.state.unlink()

    def test_telemetry_state_resumes_in_the_same_transaction_as_scores(self):
        self.assertTrue(replay._load_model(self.model)[0].requires_telemetry_history_)
        self.input.write_text(make_stream(
            {"event_ts": "2026-01-01T00:00:00Z", "handshake_ms": "10"}, {"event_ts": ""},
            {"event_ts": "2026-01-01T01:00:00Z", "handshake_ms": "30"},
            {"event_ts": "2026-01-01T02:00:00Z", "sensor_payload": "broken"},
            {"event_ts": "2026-01-01T03:00:00Z", "battery_level": "", "sensor_consistency": ""},
            {"event_ts": "2026-01-01T04:00:00Z", "handshake_ms": "50"},
        ).getvalue(), encoding="utf-8", newline="")
        for phase, accepted in (("before_commit", 1), ("after_commit", 2)):
            with self.subTest(phase=phase):
                self.crash_process(phase, line=4)
                with closing(sqlite3.connect(self.state)) as db:
                    snapshot = json.loads(db.execute("SELECT state_json FROM account_history").fetchone()[0])
                self.assertEqual(snapshot["count"] + snapshot["pending_count"], accepted)
                self.run_replay(export_every=1)
                self.assert_complete()
                with closing(sqlite3.connect(self.state)) as db:
                    snapshot = json.loads(db.execute("SELECT state_json FROM account_history").fetchone()[0])
                self.assertEqual(snapshot["count"] + snapshot["pending_count"], 4)
                self.assertEqual(snapshot["observed"]["sensor_consistency"] + snapshot["pending_observed"]["sensor_consistency"], 3)
                self.state.unlink()

    def test_database_commit_failure_rolls_back_and_stops_producer(self):
        with patch.object(ReplayState, "_commit", side_effect=sqlite3.OperationalError("disk full")), \
                patch.object(replay.ReplayStats, "log") as log, self.assertRaisesRegex(sqlite3.Error, "disk full"):
            self.run_replay()
        log.assert_not_called()
        self.assertEqual(self.state_info(), (1, 0, []))
        self.assertFalse(any(thread.name == "session-risk-producer" for thread in active_threads()))
        self.run_replay()
        self.assert_complete()

    def test_final_export_failure_keeps_all_committed_results_for_retry(self):
        original = ReplayState.export
        calls = 0
        def fail_final(state, *args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("export failed")
            return original(state, *args)
        with patch.object(ReplayState, "export", fail_final), patch.object(replay.ReplayStats, "log") as log, \
                self.assertRaisesRegex(OSError, "export failed"):
            self.run_replay(export_every=100)
        log.assert_not_called()
        self.assertEqual(self.state_info(), (7, 1, list(range(2, 8))))
        self.assertEqual(self.run_replay().resumed, 6)
        self.assert_complete()

    def test_database_is_exclusively_owned_until_replay_releases_it(self):
        with ReplayState(self.state, "input", "model"):
            with self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
                ReplayState(self.state, "input", "model")
        with ReplayState(self.state, "input", "model") as state:
            self.assertEqual(state.last_line, 1)

    def test_export_fsync_failure_preserves_database_and_is_repaired(self):
        original = recovery.os.fsync
        calls = 0
        def fail_final_flush(descriptor):
            nonlocal calls
            calls += 1
            if calls == 3:  # Two startup snapshot files precede the final snapshot.
                raise OSError("snapshot fsync failed")
            return original(descriptor)
        with patch.object(recovery.os, "fsync", fail_final_flush), \
                self.assertRaisesRegex(OSError, "fsync failed"):
            self.run_replay(export_every=100)
        self.assertEqual(self.state_info(), (7, 1, list(range(2, 8))))
        self.assertEqual(self.run_replay().resumed, 6)
        self.assert_complete()

    def test_inconsistent_checkpoint_fails_before_export(self):
        self.run_replay()
        before = self.scores.read_bytes(), self.rejected.read_bytes()
        with closing(sqlite3.connect(self.state)) as db:
            db.execute("DELETE FROM results WHERE line_number=3")
            db.commit()
        with self.assertRaisesRegex(ValueError, "checkpoint.*inconsistent"):
            self.run_replay()
        self.assertEqual((self.scores.read_bytes(), self.rejected.read_bytes()), before)

    def test_missing_account_history_is_refused_before_export(self):
        self.run_replay()
        before = self.scores.read_bytes(), self.rejected.read_bytes()
        with closing(sqlite3.connect(self.state)) as db:
            db.execute("DELETE FROM account_history")
            db.commit()
        with self.assertRaisesRegex(ValueError, "history state does not match"):
            self.run_replay()
        self.assertEqual((self.scores.read_bytes(), self.rejected.read_bytes()), before)

    def test_cli_defaults_to_durable_state_and_reuses_it(self):
        arguments = [sys.executable, "-m", "session_risk.replay", "--input", str(self.input),
                     "--model", str(self.model), "--output", str(self.scores), "--dead-letter", str(self.rejected)]
        for expected in ("resumed=0", "resumed=6"):
            result = subprocess.run(arguments, cwd=self.root, capture_output=True, text=True, timeout=30,
                                    env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(expected, result.stderr)
        self.assertTrue((self.root / "outputs/replay.sqlite3").exists())
        self.assertEqual(verify_outputs(self.input, self.model, self.scores, self.rejected), (4, 2))

    def test_corrupt_state_and_reserved_path_collisions_leave_outputs_untouched(self):
        self.scores.write_text("keep", encoding="utf-8")
        self.state.write_text("not sqlite", encoding="utf-8")
        with self.assertRaises(sqlite3.DatabaseError):
            self.run_replay()
        self.assertEqual(self.scores.read_text(), "keep")
        with self.assertRaisesRegex(ValueError, "distinct paths"):
            replay.run_replay(self.input, self.model, self.scores, self.rejected,
                              state_path=recovery.export_temporary(self.scores))
        self.assertEqual(self.scores.read_text(), "keep")

    def test_header_only_input_is_complete_and_resumable(self):
        self.input.write_text(make_stream().getvalue(), encoding="utf-8", newline="")
        self.assertEqual(self.run_replay().processed, 0)
        self.assertEqual(self.run_replay().resumed, 0)
        self.assertEqual(self.state_info(), (1, 1, []))
        self.assertEqual(verify_outputs(self.input, self.model, self.scores, self.rejected), (0, 0))

    def test_identity_is_content_based_and_independent_of_filename(self):
        self.run_replay()
        moved = self.root / "same-contents.csv"
        moved.write_bytes(self.input.read_bytes())
        self.assertEqual(file_identity(moved), file_identity(self.input))
        stats = replay.run_replay(moved, self.model, self.scores, self.rejected, state_path=self.state)
        self.assertEqual(stats.resumed, 6)
        self.assert_complete()
