import csv
import json
import unittest
from contextlib import nullcontext
from io import BytesIO, StringIO, TextIOWrapper
from pathlib import Path
from queue import Queue
from threading import Event, Semaphore, Thread, enumerate as active_threads
from unittest.mock import patch

import numpy as np

from session_risk import replay

COLUMNS = sorted(replay.REQUIRED_HEADERS)
PATHS = tuple(Path(name) for name in ("stream.csv", "model.joblib", "scores.csv", "rejected.jsonl"))


def make_stream(*records: dict[str, str] | str) -> StringIO:
    source = StringIO()
    writer = csv.DictWriter(source, fieldnames=COLUMNS)
    writer.writeheader()
    for index, record in enumerate(records, start=1):
        if isinstance(record, str):
            source.write(record + "\n")
            continue
        session = dict.fromkeys(COLUMNS, "")
        session.update(dict.fromkeys(replay.NUMERIC_FIELDS, "1"))
        session.update(session_id=f"s{index}", account_id="a1", event_ts="2026-01-01T00:00:00Z",
                       sensor_payload='{"gyro":{"mean":0,"var":1,"n":3}}')
        session.update(record)
        writer.writerow(session)
    source.seek(0)
    return source


class FixedModel:
    def predict_proba(self, sessions):
        return np.array([[0.75, 0.25]] * len(sessions))


def run_fixture(source, scored, rejected, *, queue_size=1, close_outputs=False, **options):
    files = dict(zip((PATHS[0], PATHS[2], PATHS[3]), (source, scored, rejected)))

    def open_file(path, *args, **kwargs):
        if close_outputs and path != PATHS[0]:
            return files[path]
        return nullcontext(files[path])

    with (
        patch.object(Path, "open", autospec=True, side_effect=open_file),
        patch.object(replay, "_load_model", return_value=(FixedModel(), 1)),
    ):
        return replay.run_replay(*PATHS, queue_size=queue_size, **options)


class ReplayTests(unittest.TestCase):
    def test_partial_batch_flushes_without_waiting_for_another_arrival(self):
        clock = [0.0]
        class TimedQueue:
            first = True
            def get(self, timeout):
                if self.first:
                    self.first = False
                    return replay.Record(2, "row", 0)
                clock[0] += timeout
                raise replay.Empty()
        class LiveProducer:
            def is_alive(self):
                return True
        stats = replay.ReplayStats()
        with patch.object(replay, "monotonic", side_effect=lambda: clock[0]):
            batches = replay._batches(TimedQueue(), Semaphore(0), LiveProducer(), stats, 64, 0.01)
            self.assertEqual([record.raw for record in next(batches)], ["row"])
            self.assertAlmostEqual(clock[0], 0.01)
            batches.close()

    def test_invalid_batch_options_fail_before_opening_any_file(self):
        for options in ({"batch_size": 0}, {"batch_size": True}, {"batch_size": 1.5},
                        {"batch_wait_ms": -1}, {"batch_wait_ms": float("nan")},
                        {"batch_wait_ms": float("inf")}):
            with self.subTest(options=options), patch.object(Path, "open") as file_open, self.assertRaises(ValueError):
                replay.run_replay(*PATHS, **options)
            file_open.assert_not_called()

    def test_rejects_bad_rows_and_scores_blank_optional_values(self):
        source = make_stream(
            '"unterminated', {},
            {"session_id": ""}, {},
            {"event_ts": ""}, {},
            {"sensor_payload": '{"gyro":'}, {},
            {"handshake_ms": "N/A"}, {},
            {"battery_level": "NaN"}, {},
            {"battery_level": " ", "sensor_consistency": ""},
        )
        scored, rejected = StringIO(), StringIO()
        with self.assertLogs(replay.LOGGER, level="WARNING") as logs:
            stats = run_fixture(source, scored, rejected)

        self.assertEqual((stats.scored, stats.rejected), (7, 6))
        self.assertEqual(len(logs.output), 6)
        scores = list(csv.DictReader(StringIO(scored.getvalue())))
        self.assertEqual([row["session_id"] for row in scores], ["s2", "s4", "s6", "s8", "s10", "s12", "s13"])
        self.assertTrue(all(float(row["risk_score"]) == 0.25 for row in scores))
        dead_letters = [json.loads(line) for line in rejected.getvalue().splitlines()]
        self.assertEqual([record["line_number"] for record in dead_letters], [2, 4, 6, 8, 10, 12])
        for record, expected in zip(dead_letters, ("CSV syntax", "session_id", "event_ts", "sensor_payload",
                                                   "handshake_ms", "battery_level")):
            self.assertIn(expected, record["reason"])
        self.assertEqual(dead_letters[0]["raw_record"], '"unterminated')
        self.assertEqual(dead_letters[-1]["session_id"], "s11")

    def test_unusable_model_leaves_outputs_untouched(self):
        for error in (FileNotFoundError("missing model"), ValueError("corrupt artifact")):
            with (
                self.subTest(error=error),
                patch.object(replay.joblib, "load", side_effect=error),
                patch.object(Path, "open") as file_open,
                self.assertRaisesRegex(RuntimeError, "Cannot load a usable model"),
            ):
                replay.run_replay(*PATHS)
            file_open.assert_not_called()

    def test_drains_queued_records_after_eof(self):
        eof_queued = Event()

        class EofQueue(Queue):
            def put_nowait(self, item):
                super().put_nowait(item)
                if item is None:
                    eof_queued.set()

        class WaitForEofOutput(StringIO):
            def write(self, value):
                if value.startswith("s1,") and not eof_queued.wait(timeout=2):
                    raise AssertionError("Producer did not enqueue EOF while the consumer was busy")
                return super().write(value)

        scored = WaitForEofOutput()
        with patch.object(replay, "Queue", EofQueue):
            stats = run_fixture(make_stream({}, {}, {}), scored, StringIO(), queue_size=4)
        self.assertEqual(stats.scored, 3)
        self.assertEqual(scored.getvalue().splitlines(), ["session_id,risk_score", "s1,0.25", "s2,0.25", "s3,0.25"])

    def test_output_write_failure_stops_producer_when_queue_is_full(self):
        queue = Queue(maxsize=1)
        full_after_second_row = Event()
        original_put = queue.put_nowait

        def signal_full(item):
            original_put(item)
            if isinstance(item, replay.Record) and item.line_number == 3:
                full_after_second_row.set()

        class FailingOutput(StringIO):
            def write(self, value):
                if value.startswith("s1,"):
                    if not full_after_second_row.wait(timeout=2) or not queue.full():
                        raise AssertionError("Queue did not fill while writing the first score")
                    raise OSError("disk full")
                return super().write(value)

        with (
            patch.object(replay, "Queue", return_value=queue),
            patch.object(queue, "put_nowait", side_effect=signal_full),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            run_fixture(make_stream({}, {}, {}), FailingOutput(), StringIO())
        self.assertFalse(any(thread.name == "session-risk-producer" for thread in active_threads()))

    def test_producer_waits_for_a_slot_before_reading_next_row(self):
        waiting = Event()

        class ObservedSemaphore(Semaphore):
            def acquire(self, timeout):
                if super().acquire(blocking=False):
                    return True
                waiting.set()
                return super().acquire(timeout=timeout)

        source = StringIO("first\nsecond\n")
        queue = Queue(maxsize=1)
        slots = ObservedSemaphore(1)
        stop = Event()
        stats = replay.ReplayStats()
        producer = Thread(target=replay._produce, args=(source, queue, slots, stop, 0, stats))
        producer.start()
        try:
            self.assertTrue(waiting.wait(timeout=2))
            self.assertEqual(source.tell(), len("first\n"))
            self.assertEqual(queue.get(timeout=2).raw, "first")
            slots.release()
            self.assertEqual(queue.get(timeout=2).raw, "second")
            slots.release()
            self.assertIsNone(queue.get(timeout=2))
        finally:
            stop.set()
            producer.join(timeout=2)
        self.assertFalse(producer.is_alive())
        self.assertGreaterEqual(stats.producer_blocked, 1)
        self.assertGreater(stats.metrics.timings["backpressure"].total, 0)


class ReplayFailureTests(unittest.TestCase):
    def assert_producer_stopped(self):
        self.assertFalse(any(thread.name == "session-risk-producer" for thread in active_threads()))

    def test_input_read_error_preserves_prior_scores_and_stops_the_producer(self):
        class FailingInput(StringIO):
            calls = 0

            def readline(self, *args, **kwargs):
                self.calls += 1
                if self.calls == 4:
                    raise OSError("input read failed")
                return super().readline(*args, **kwargs)

        source = FailingInput(make_stream({}, {}, {}).getvalue())
        scored = StringIO()
        with self.assertRaisesRegex(RuntimeError, "Cannot read stream CSV: input read failed") as caught:
            run_fixture(source, scored, StringIO())
        self.assertIsInstance(caught.exception.__cause__, OSError)
        self.assertEqual(scored.getvalue().splitlines(), ["session_id,risk_score", "s1,0.25", "s2,0.25"])
        self.assert_producer_stopped()

    def test_dead_letter_write_failure_stops_the_producer(self):
        class FailingDeadLetter(StringIO):
            def write(self, value):
                raise OSError("dead-letter disk full")

        scored = StringIO()
        with (
            patch.object(replay.ReplayStats, "log") as log,
            self.assertRaisesRegex(OSError, "dead-letter disk full"),
        ):
            run_fixture(make_stream({"event_ts": ""}, {}, {}), scored, FailingDeadLetter())
        log.assert_not_called()
        self.assertEqual(scored.getvalue(), "session_id,risk_score\n")
        self.assert_producer_stopped()

    def test_final_output_flush_failures_propagate_without_reporting_success(self):
        class FailingFlush(TextIOWrapper):
            fail_flush = True
            flush_attempted = False

            def flush(self):
                self.flush_attempted = True
                if self.fail_flush:
                    raise OSError("final flush failed")
                return super().flush()

        for sink in ("scores", "dead-letter"):
            with self.subTest(sink=sink):
                output = FailingFlush(BytesIO(), encoding="utf-8")
                scored = output if sink == "scores" else StringIO()
                rejected = output if sink == "dead-letter" else StringIO()
                try:
                    with (
                        patch.object(replay.ReplayStats, "log") as log,
                        self.assertRaisesRegex(OSError, "final flush failed"),
                    ):
                        run_fixture(make_stream({}, {}), scored, rejected, close_outputs=True)
                    self.assertTrue(output.flush_attempted)
                    log.assert_not_called()
                    self.assert_producer_stopped()
                finally:
                    output.fail_flush = False
                    output.close()
