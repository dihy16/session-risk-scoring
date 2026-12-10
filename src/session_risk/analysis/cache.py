"""Measure SQLite-backed account-cache bounds and prediction parity."""

import argparse
import csv
import json
import logging
import os
import platform
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from session_risk.analysis.evaluation import write_csv
from session_risk.recovery import file_identity
from session_risk.replay import _load_model, run_replay
from session_risk.telemetry import uses_telemetry
from session_risk.verify import verify_outputs


def run_benchmark(input_path, model_path, output, *, capacities=(0, 40, 10, 5, 1)):
    """Run fresh states sequentially; publish aggregates, never session-level output."""
    if not capacities or capacities[0] != 0 or any(type(cap) is not int or cap < 0 for cap in capacities):
        raise ValueError("Capacities must start with unlimited (0), followed by nonnegative integers.")
    if not uses_telemetry(_load_model(model_path)[0]):
        raise ValueError("Cache benchmarking requires a telemetry-history model.")
    identities = file_identity(input_path), file_identity(model_path)
    rows, reference_ids, reference_scores, reference_rejections = [], None, None, None
    with TemporaryDirectory(prefix="session-risk-cache-") as directory:
        for index, capacity in enumerate(capacities):
            local = Path(directory) / str(index)
            scores, rejected = local / "scores.csv", local / "rejected.jsonl"
            started = perf_counter()
            stats = run_replay(input_path, model_path, scores, rejected,
                               state_path=local / "state.sqlite3", max_cached_accounts=capacity)
            elapsed = perf_counter() - started
            verify_outputs(input_path, model_path, scores, rejected)
            with scores.open(encoding="utf-8", newline="") as file:
                scored = list(csv.DictReader(file))
            ids = [row["session_id"] for row in scored]
            probabilities = np.array([float(row["risk_score"]) for row in scored])
            rejections = [json.loads(line) for line in rejected.read_text(encoding="utf-8").splitlines()]
            if index == 0:
                reference_ids, reference_scores, reference_rejections = ids, probabilities, rejections
            parity = ids == reference_ids and rejections == reference_rejections \
                and probabilities.shape == reference_scores.shape \
                and np.allclose(probabilities, reference_scores, rtol=1e-7, atol=1e-10)
            if not parity or (capacity and stats.peak_cached_accounts > capacity):
                raise ValueError(f"Cache parity or capacity check failed for capacity {capacity}.")
            requests = stats.cache_hits + stats.cache_misses
            rows.append({"max_cached_accounts": capacity, "scored": stats.scored, "rejected": stats.rejected,
                         "prediction_parity": bool(parity), "peak_cached_accounts": stats.peak_cached_accounts,
                         "cache_hits": stats.cache_hits, "cache_misses": stats.cache_misses,
                         "cache_evictions": stats.cache_evictions,
                         "hit_rate": stats.cache_hits / requests if requests else None,
                         "elapsed_seconds": elapsed, "throughput_records_per_second": stats.processed / elapsed})
            print(f"capacity={capacity or 'unlimited'} parity=passed peak={stats.peak_cached_accounts} "
                  f"throughput={stats.processed / elapsed:.1f} records/s", flush=True)
    if identities != (file_identity(input_path), file_identity(model_path)):
        raise ValueError("Benchmark input or model changed during the run.")
    summary = {"input_sha256": identities[0], "model_sha256": identities[1],
               "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                           "sqlite": sqlite3.sqlite_version,
                           "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
                           "omp_threads": os.environ.get("OMP_NUM_THREADS")},
               "method": "One sequential pass per capacity; fresh temporary SQLite states on local storage. "
                         "Timing includes startup, recovery validation, scoring, commits and exports; excludes verification. "
                         "Fixed-order measurements are descriptive, not a statistically controlled speed comparison.",
               "rows": rows}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "metrics.csv", rows)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("stream_sessions.csv"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/session_risk.joblib"))
    parser.add_argument("--output", type=Path, default=Path("reports/cache"))
    parser.add_argument("--capacities", type=int, nargs="+", default=[0, 40, 10, 5, 1], help="0 means unlimited; first must be 0")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_benchmark(args.input, args.model, args.output, capacities=args.capacities)


if __name__ == "__main__":
    main()
