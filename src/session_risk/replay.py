"""Replay session CSV records through a saved risk scoring pipeline."""

import argparse
import csv
import json
import logging
import sqlite3
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import combinations
from math import isfinite
from pathlib import Path
from queue import Empty, Queue
from threading import TIMEOUT_MAX, Event, Semaphore, Thread
from time import perf_counter as monotonic
from typing import TextIO

import joblib
from sklearn.pipeline import Pipeline

from session_risk.features import (
    RAW_FEATURE_FIELDS,
    RAW_NUMERIC_FIELDS,
    SENSOR_STATS,
    Session,
    parse_number,
    parse_sensor_payload,
    parse_utc_timestamp,
)
from session_risk.recovery import ReplayState, export_temporary, file_identity
from session_risk.metrics import ReplayMetrics
from session_risk.telemetry import (
    HISTORY_FEATURES, HISTORY_VERSION, LateSessionError, TelemetryHistory, uses_telemetry, validate_history_state,
)

LOGGER = logging.getLogger(__name__)
IDENTIFIERS = ("session_id", "account_id")
NUMERIC_FIELDS = (*RAW_NUMERIC_FIELDS, "hour_of_day", "noise_a", "noise_b", "noise_c")
OPTIONAL_NUMERIC_FIELDS = {"battery_level", "sensor_consistency"}
REQUIRED_HEADERS = {*IDENTIFIERS, *RAW_FEATURE_FIELDS, *NUMERIC_FIELDS}


@dataclass(frozen=True)
class Record:
    line_number: int
    raw: str
    read_at: float


@dataclass
class ReplayStats:
    scored: int = 0
    rejected: int = 0
    peak_queue_depth: int = 0
    latency_sum: float = 0.0
    latency_max: float = 0.0
    resumed: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    cache_evictions: int = 0
    peak_cached_accounts: int = 0
    metrics: ReplayMetrics = field(default_factory=ReplayMetrics)
    elapsed_seconds: float = 0.0
    producer_blocked: int = 0
    export_rows: int = 0

    @property
    def processed(self) -> int:
        return self.scored + self.rejected

    def log(self, phase: str, elapsed: float) -> None:
        latency = self.metrics.timings["end_to_end"].summary()
        LOGGER.info(
            "%s processed=%d scored=%d rejected=%d throughput=%.1f rows/s "
            "mean_latency=%.2f ms max_latency=%.2f ms peak_queue_depth=%d resumed=%d "
            "cache_hits=%d cache_misses=%d cache_evictions=%d peak_cached_accounts=%d "
            "p50_latency_ms=%s p95_latency_ms=%s p99_latency_ms=%s producer_blocked=%d",
            phase, self.processed, self.scored, self.rejected,
            (self.processed - self.resumed) / elapsed if elapsed else 0.0,
            1000 * self.latency_sum / (self.processed - self.resumed) if self.processed > self.resumed else 0.0,
            1000 * self.latency_max, self.peak_queue_depth, self.resumed,
            self.cache_hits, self.cache_misses, self.cache_evictions, self.peak_cached_accounts,
            latency["p50_ms"], latency["p95_ms"], latency["p99_ms"], self.producer_blocked,
        )

    def summary(self):
        return {"processed": self.processed, "scored": self.scored, "rejected": self.rejected,
                "resumed": self.resumed, "elapsed_seconds": self.elapsed_seconds,
                "throughput_records_per_second": (self.processed - self.resumed) / self.elapsed_seconds
                    if self.elapsed_seconds else 0.0,
                "peak_queue_depth": self.peak_queue_depth, "producer_blocked": self.producer_blocked,
                "export_rows": self.export_rows,
                "cache": {name: getattr(self, name) for name in
                          ("cache_hits", "cache_misses", "cache_evictions", "peak_cached_accounts")},
                "stages": self.metrics.summary(),
                "percentiles": "Bounded quarter-octave histogram upper estimates; <=18.93% bucket rounding "
                               "above 1 microsecond, clamped to observed maximum."}


def _scores(model: Pipeline, positive_index: int, sessions, metrics=None):
    if metrics is not None and isinstance(model, Pipeline):
        with metrics.time("feature_preprocessing"):
            features = model[:-1].transform(sessions)
        with metrics.time("inference"):
            probabilities = model.steps[-1][1].predict_proba(features)
    else:
        probabilities = model.predict_proba(sessions)
    scores = [float(row[positive_index]) for row in probabilities]
    if len(scores) != len(sessions) or any(not 0 <= score <= 1 for score in scores):
        raise ValueError("The model returned an invalid risk score.")
    return scores


def _score(model: Pipeline, positive_index: int, session: Session, metrics=None) -> float:
    return _scores(model, positive_index, [session], metrics)[0]


def _load_model(path: Path) -> tuple[Pipeline, int]:
    try:
        model = joblib.load(path)
        if not isinstance(model, Pipeline) or set(model.classes_) != {0, 1}:
            raise ValueError("Expected a fitted binary scikit-learn pipeline.")
        positive_index = list(model.classes_).index(1)
        if uses_telemetry(model) and getattr(model, "telemetry_history_version_", None) != HISTORY_VERSION:
            raise ValueError("Unsupported telemetry-history feature contract.")
        probe = dict.fromkeys(HISTORY_FEATURES, float("nan")) if uses_telemetry(model) else {}
        _score(model, positive_index, probe)
    except Exception as error:
        raise RuntimeError(f"Cannot load a usable model from {path}: {error}") from error
    return model, positive_index


def _read_header(source: TextIO) -> list[str]:
    columns = next(csv.reader([source.readline()], strict=True), [])
    missing = REQUIRED_HEADERS.difference(columns)
    if missing:
        raise ValueError(f"Missing stream CSV columns: {', '.join(sorted(missing))}")
    if len(set(columns)) != len(columns):
        raise ValueError("The stream CSV header contains duplicate columns.")
    return columns


def _validation_error(session: dict[str, str]) -> str | None:
    for field in IDENTIFIERS:
        if not session[field].strip():
            return f"{field} is blank"
    if parse_utc_timestamp(session["event_ts"]) is None:
        return "event_ts must be an ISO 8601 timestamp with a timezone"

    payload = parse_sensor_payload(session["sensor_payload"])
    if payload is None:
        return "sensor_payload must be a JSON object"
    for name, readings in payload.items():
        if not isinstance(readings, dict):
            return f"sensor_payload reading for {name!r} must be an object"
        for field in SENSOR_STATS:
            value = readings.get(field)
            if type(value) not in (int, float) or not isfinite(parse_number(value)):
                return f"sensor_payload reading {name!r}.{field} must be a finite number"

    for field in NUMERIC_FIELDS:
        value = session[field].strip()
        if not value and field in OPTIONAL_NUMERIC_FIELDS:
            continue
        if not isfinite(parse_number(value)):
            return f"{field} must be a finite number"
    return None


def _parse_record(record: Record, columns: list[str]) -> tuple[dict[str, str], str | None]:
    try:
        values = next(csv.reader([record.raw], strict=True), [])
    except csv.Error as error:
        return {}, f"Invalid CSV syntax: {error}"
    session = dict(zip(columns, values))
    if len(values) != len(columns):
        return session, f"Expected {len(columns)} CSV fields, found {len(values)}"
    return session, _validation_error(session)


def _produce(
    source: TextIO,
    queue: Queue[Record | Exception | None],
    slots: Semaphore,
    stop: Event,
    interval: float,
    stats: ReplayStats,
    start_line: int = 2,
) -> None:
    line_number = start_line
    while not stop.is_set():
        # Reserve space before reading so a full queue actually pauses ingestion.
        # Check availability separately so uncontended lock overhead is not called backpressure.
        if not slots.acquire(timeout=0):
            stats.producer_blocked += 1
            with stats.metrics.time("backpressure"):
                while not stop.is_set() and not slots.acquire(timeout=0.05):
                    pass
        if stop.is_set():
            return
        try:
            with stats.metrics.time("input_read"):
                raw = source.readline()
        except Exception as error:
            queue.put_nowait(error)
            return
        if not raw:
            queue.put_nowait(None)
            return
        queue.put_nowait(Record(line_number, raw.rstrip("\r\n"), monotonic()))
        stats.peak_queue_depth = max(stats.peak_queue_depth, queue.qsize())
        line_number += 1
        if interval and stop.wait(interval):
            return


def run_replay(
    input_path: Path,
    model_path: Path,
    output_path: Path,
    dead_letter_path: Path,
    *,
    queue_size: int = 256,
    rate: float = 0,
    state_path: Path | None = None,
    export_every: int = 100,
    max_cached_accounts: int = 1000,
    metrics_path: Path | None = None,
) -> ReplayStats:
    """Score in order; optional SQLite state resumes and repairs exported outputs."""
    if queue_size < 1:
        raise ValueError("Queue size must be at least 1.")
    if not isfinite(rate) or rate < 0:
        raise ValueError("Replay rate must be finite and nonnegative.")
    interval = 1 / rate if rate else 0
    if interval > TIMEOUT_MAX:
        raise ValueError("Replay rate is too small for the system timer.")
    if export_every < 1:
        raise ValueError("Export interval must be at least 1.")
    if type(max_cached_accounts) is not int or max_cached_accounts < 0:
        raise ValueError("Maximum cached accounts must be a nonnegative integer (0 means unlimited).")

    files = [input_path, model_path, output_path, dead_letter_path]
    if metrics_path is not None:
        files.append(metrics_path)
    if state_path is not None:
        files.extend([state_path, export_temporary(output_path), export_temporary(dead_letter_path),
                      *(Path(str(state_path) + suffix) for suffix in ("-journal", "-wal", "-shm"))])
    paths = [path.resolve() for path in files]
    for left, right in combinations(paths, 2):
        if left == right or (left.exists() and right.exists() and left.samefile(right)):
            raise ValueError("Input, model, outputs, recovery state and its reserved files require distinct paths.")

    startup = monotonic()
    model, positive_index = _load_model(model_path)
    stop = Event()
    queue: Queue[Record | Exception | None] = Queue(maxsize=queue_size)
    slots = Semaphore(queue_size)
    stats = ReplayStats()
    with ExitStack() as stack:
        source = stack.enter_context(input_path.open(encoding="utf-8-sig", newline=""))
        columns = _read_header(source)
        state = None
        history = TelemetryHistory() if uses_telemetry(model) else None
        start_line = 2
        if state_path is not None:
            identities = (file_identity(input_path), file_identity(model_path))
            state = stack.enter_context(ReplayState(state_path, *identities))
            stats.scored, stats.rejected = state.counts()
            stats.resumed = stats.processed
            if history is not None:
                accepted = 0
                for account, snapshot in state.iter_histories():
                    validate_history_state(account, snapshot)
                    accepted += snapshot["count"] + snapshot["pending_count"]
                    del snapshot
                if accepted != stats.scored:
                    raise ValueError("Account-history state does not match committed scores.")
                history = TelemetryHistory(load_account=state.history,
                                           max_cached_accounts=max_cached_accounts or None)
                LOGGER.info("SQLite-backed account cache capacity=%s", max_cached_accounts or "unlimited")
            start_line = state.last_line + 1
            # Physical-line framing permits scanning the prefix without parsing or scoring it.
            for _ in range(state.last_line - 1):
                if not source.readline():
                    raise ValueError("Input ended before the saved checkpoint.")
            with stats.metrics.time("export"):
                state.export(output_path, dead_letter_path)
            stats.export_rows += stats.processed
            LOGGER.info("Recovery state %s: resuming at CSV line %d (%d committed records)",
                        state_path, start_line, stats.resumed)
        else:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            dead_letter_path.parent.mkdir(parents=True, exist_ok=True)
            scored_file = stack.enter_context(output_path.open("w", encoding="utf-8", newline=""))
            rejected_file = stack.enter_context(dead_letter_path.open("w", encoding="utf-8", newline="\n"))
            writer = csv.writer(scored_file, lineterminator="\n")
            writer.writerow(("session_id", "risk_score"))
        stats.metrics.observe("startup", monotonic() - startup)
        started = monotonic()
        producer = Thread(
            target=_produce, args=(source, queue, slots, stop, interval, stats),
            kwargs={"start_line": start_line}, name="session-risk-producer",
        )
        producer.start()
        try:
            while True:
                try:
                    item = queue.get(timeout=0.1)
                except Empty:
                    if not producer.is_alive() and queue.empty():
                        raise RuntimeError("The replay producer stopped before signaling end of input.")
                    continue
                slots.release()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise RuntimeError(f"Cannot read stream CSV: {item}") from item
                if state is not None and state.already_committed(item.line_number, item.raw):
                    continue
                stats.metrics.observe("queue_wait", monotonic() - item.read_at)
                with stats.metrics.time("validation"):
                    session, reason = _parse_record(item, columns)
                session_id = session.get("session_id", "").strip()
                enriched, update = session, None
                if reason is None and history is not None:
                    try:
                        with stats.metrics.time("history"):
                            enriched, update = history.prepare(session)
                    except LateSessionError as error:
                        reason = str(error)
                    finally:
                        stats.cache_hits = history.cache_hits
                        stats.cache_misses = history.cache_misses
                if reason is not None:
                    if state is not None:
                        with stats.metrics.time("persistence"):
                            saved = state.save(item.line_number, session_id or None, item.raw, reason=reason)
                        if not saved:
                            continue
                    else:
                        record = {"line_number": item.line_number, "session_id": session_id or None,
                                  "reason": reason, "raw_record": item.raw}
                        with stats.metrics.time("persistence"):
                            rejected_file.write(json.dumps(record) + "\n")
                    stats.rejected += 1
                    LOGGER.warning("Rejected CSV line %d, session %r: %s", item.line_number, session_id, reason)
                else:
                    try:
                        with stats.metrics.time("model"):
                            score = _score(model, positive_index, enriched, stats.metrics)
                    except Exception as error:
                        raise RuntimeError(f"Cannot score CSV line {item.line_number}: {error}") from error
                    if state is not None:
                        with stats.metrics.time("persistence"):
                            saved = state.save(item.line_number, session_id, item.raw, score=score, history_update=update)
                        if not saved:
                            continue
                    else:
                        with stats.metrics.time("persistence"):
                            writer.writerow((session_id, score))
                    if history is not None:
                        history.apply(update)
                        stats.cache_evictions = history.cache_evictions
                        stats.peak_cached_accounts = history.peak_cached_accounts
                    stats.scored += 1

                latency = monotonic() - item.read_at
                stats.latency_sum += latency
                stats.latency_max = max(stats.latency_max, latency)
                stats.metrics.observe("end_to_end", latency)
                if state is not None and (stats.processed - stats.resumed) % export_every == 0:
                    with stats.metrics.time("export"):
                        state.export(output_path, dead_letter_path)
                    stats.export_rows += stats.processed
                if stats.processed % 1000 == 0:
                    stats.log("Progress", monotonic() - started)
        finally:
            stop.set()
            producer.join()
        if state is not None:
            if identities != (file_identity(input_path), file_identity(model_path)):
                raise ValueError("Input or model changed during replay; do not modify them while a run is active.")
            state.finish()
            with stats.metrics.time("export"):
                state.export(output_path, dead_letter_path)
            stats.export_rows += stats.processed

    stats.elapsed_seconds = monotonic() - started
    if metrics_path is not None:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(stats.summary(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    stats.log("Complete", monotonic() - started)
    LOGGER.info("Stage totals (seconds): %s", json.dumps({name: value["total_seconds"]
                for name, value in stats.metrics.summary().items()}))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("stream_sessions.csv"),
                        help="Session CSV (default: %(default)s)")
    parser.add_argument("--model", type=Path, default=Path("artifacts/session_risk.joblib"),
                        help="Fitted pipeline (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=Path("outputs/scores.csv"),
                        help="Scored output (default: %(default)s)")
    parser.add_argument("--dead-letter", type=Path, default=Path("outputs/rejected.jsonl"),
                        help="Rejected records (default: %(default)s)")
    parser.add_argument("--queue-size", type=int, default=256,
                        help="Maximum queued records (default: %(default)s)")
    parser.add_argument("--rate", type=float, default=0,
                        help="Maximum records per second (default: 0, unthrottled)")
    parser.add_argument("--state", type=Path, default=Path("outputs/replay.sqlite3"),
                        help="Durable SQLite state; same input/model resumes (default: %(default)s)")
    parser.add_argument("--no-state", action="store_true", help="Use legacy direct-file replay without crash recovery")
    parser.add_argument("--export-every", type=int, default=100,
                        help="Refresh durable-mode exports after this many new records (default: %(default)s)")
    parser.add_argument("--max-cached-accounts", type=int, default=1000,
                        help="Durable E3 account cache limit (default: 1000; 0 unlimited; ignored with --no-state)")
    parser.add_argument("--metrics", type=Path, help="Write aggregate stage/latency/backpressure metrics as JSON")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        run_replay(args.input, args.model, args.output, args.dead_letter,
                   queue_size=args.queue_size, rate=args.rate,
                   state_path=None if args.no_state else args.state, export_every=args.export_every,
                   max_cached_accounts=args.max_cached_accounts, metrics_path=args.metrics)
    except (OSError, RuntimeError, ValueError, csv.Error, sqlite3.Error) as error:
        parser.exit(1, f"Replay failed: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Replay interrupted. With recovery enabled, rerun using the same --state to resume and repair exports.\n")


if __name__ == "__main__":
    main()
