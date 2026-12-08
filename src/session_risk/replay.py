"""Replay session CSV records through a saved risk scoring pipeline."""

import argparse
import csv
import json
import logging
from dataclasses import dataclass
from itertools import combinations
from math import isfinite
from pathlib import Path
from queue import Empty, Queue
from threading import TIMEOUT_MAX, Event, Semaphore, Thread
from time import monotonic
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

    @property
    def processed(self) -> int:
        return self.scored + self.rejected

    def log(self, phase: str, elapsed: float) -> None:
        LOGGER.info(
            "%s processed=%d scored=%d rejected=%d throughput=%.1f rows/s "
            "mean_latency=%.2f ms max_latency=%.2f ms peak_queue_depth=%d",
            phase, self.processed, self.scored, self.rejected,
            self.processed / elapsed if elapsed else 0.0,
            1000 * self.latency_sum / self.processed if self.processed else 0.0,
            1000 * self.latency_max, self.peak_queue_depth,
        )


def _score(model: Pipeline, positive_index: int, session: Session) -> float:
    score = float(model.predict_proba([session])[0, positive_index])
    if not 0 <= score <= 1:
        raise ValueError("The model returned an invalid risk score.")
    return score


def _load_model(path: Path) -> tuple[Pipeline, int]:
    try:
        model = joblib.load(path)
        if not isinstance(model, Pipeline) or set(model.classes_) != {0, 1}:
            raise ValueError("Expected a fitted binary scikit-learn pipeline.")
        positive_index = list(model.classes_).index(1)
        _score(model, positive_index, {})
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
) -> None:
    line_number = 2
    while not stop.is_set():
        # Reserve space before reading so a full queue actually pauses ingestion.
        if not slots.acquire(timeout=0.05):
            continue
        if stop.is_set():
            return
        try:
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
) -> ReplayStats:
    """Score a file in order and return counts after both outputs close."""
    if queue_size < 1:
        raise ValueError("Queue size must be at least 1.")
    if not isfinite(rate) or rate < 0:
        raise ValueError("Replay rate must be finite and nonnegative.")
    interval = 1 / rate if rate else 0
    if interval > TIMEOUT_MAX:
        raise ValueError("Replay rate is too small for the system timer.")

    paths = [path.resolve() for path in (input_path, model_path, output_path, dead_letter_path)]
    for left, right in combinations(paths, 2):
        if left == right or (left.exists() and right.exists() and left.samefile(right)):
            raise ValueError("Input, model, scored output, and dead-letter output require distinct paths.")

    model, positive_index = _load_model(model_path)
    stop = Event()
    queue: Queue[Record | Exception | None] = Queue(maxsize=queue_size)
    slots = Semaphore(queue_size)
    stats = ReplayStats()
    with input_path.open(encoding="utf-8-sig", newline="") as source:
        columns = _read_header(source)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        dead_letter_path.parent.mkdir(parents=True, exist_ok=True)
        with (
            output_path.open("w", encoding="utf-8", newline="") as scored_file,
            dead_letter_path.open("w", encoding="utf-8", newline="\n") as rejected_file,
        ):
            writer = csv.writer(scored_file, lineterminator="\n")
            writer.writerow(("session_id", "risk_score"))
            started = monotonic()
            producer = Thread(
                target=_produce, args=(source, queue, slots, stop, interval, stats),
                name="session-risk-producer",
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

                    session, reason = _parse_record(item, columns)
                    session_id = session.get("session_id", "").strip()
                    if reason is not None:
                        record = {
                            "line_number": item.line_number,
                            "session_id": session_id or None,
                            "reason": reason,
                            "raw_record": item.raw,
                        }
                        rejected_file.write(json.dumps(record) + "\n")
                        stats.rejected += 1
                        LOGGER.warning("Rejected CSV line %d, session %r: %s", item.line_number, session_id, reason)
                    else:
                        try:
                            score = _score(model, positive_index, session)
                        except Exception as error:
                            raise RuntimeError(f"Cannot score CSV line {item.line_number}: {error}") from error
                        writer.writerow((session_id, score))
                        stats.scored += 1

                    latency = monotonic() - item.read_at
                    stats.latency_sum += latency
                    stats.latency_max = max(stats.latency_max, latency)
                    if stats.processed % 1000 == 0:
                        stats.log("Progress", monotonic() - started)
            finally:
                stop.set()
                producer.join()

    stats.log("Complete", monotonic() - started)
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
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        run_replay(args.input, args.model, args.output, args.dead_letter,
                   queue_size=args.queue_size, rate=args.rate)
    except (OSError, RuntimeError, ValueError, csv.Error) as error:
        parser.exit(1, f"Replay failed: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Replay interrupted. Output may be partial.\n")


if __name__ == "__main__":
    main()
