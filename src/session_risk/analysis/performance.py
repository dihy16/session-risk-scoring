"""Controlled, sequential full-stream replay benchmark with aggregate results only."""

import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import random
import sqlite3
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info

from session_risk.analysis.evaluation import write_csv
from session_risk.recovery import file_identity
from session_risk.replay import run_replay
from session_risk.verify import verify_outputs


def source_identity():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for name in ("replay.py", "recovery.py", "telemetry.py", "metrics.py"):
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def run_benchmark(input_path, model_path, output, *, cases=None, repeats=3, warmups=1):
    cases = cases or {"full_exports_batch_1": {"export_mode": "full", "batch_size": 1}}
    if type(repeats) is not int or repeats < 1 or type(warmups) is not int or warmups < 0:
        raise ValueError("Benchmark repeats must be positive and warmups nonnegative integers.")
    identities = file_identity(input_path), file_identity(model_path)
    rows, reference = [], None
    order = list(cases)
    rng = random.Random(42)
    with TemporaryDirectory(prefix="session-risk-performance-") as temporary:
        for iteration in range(-warmups, repeats):
            rng.shuffle(order)
            for name in order:
                local = Path(temporary) / f"{iteration}-{name}"
                scores, rejected = local / "scores.csv", local / "rejected.jsonl"
                started = perf_counter()
                stats = run_replay(input_path, model_path, scores, rejected,
                                   state_path=local / "state.sqlite3", **cases[name])
                wall = perf_counter() - started
                verify_outputs(input_path, model_path, scores, rejected)
                with scores.open(encoding="utf-8", newline="") as file:
                    records = list(csv.DictReader(file))
                current = ([r["session_id"] for r in records],
                           np.array([float(r["risk_score"]) for r in records]), rejected.read_bytes())
                if reference is None:
                    reference = current
                if current[0] != reference[0] or current[2] != reference[2] \
                        or current[1].shape != reference[1].shape \
                        or not np.allclose(current[1], reference[1], rtol=1e-7, atol=1e-10):
                    raise ValueError(f"Prediction parity failed for {name}.")
                if iteration >= 0:
                    rows.append({"case": name, "repeat": iteration + 1, "wall_seconds": wall,
                                 "wall_records_per_second": stats.processed / wall,
                                 "prediction_parity": True, **stats.summary()})
                print(f"{name} iteration={iteration + 1} wall={wall:.3f}s parity=passed "
                      f"model={stats.metrics.timings['model'].total:.3f}s "
                      f"persistence={stats.metrics.timings['persistence'].total:.3f}s "
                      f"export={stats.metrics.timings['export'].total:.3f}s", flush=True)
    if identities != (file_identity(input_path), file_identity(model_path)):
        raise ValueError("Input or model changed during the benchmark.")
    summary = []
    for name in cases:
        runs = [row for row in rows if row["case"] == name]
        summary.append({"case": name, "repeats": repeats, "scored": runs[0]["scored"],
                        "rejected": runs[0]["rejected"], "prediction_parity": True,
                        "median_wall_seconds": statistics.median(r["wall_seconds"] for r in runs),
                        "median_records_per_second": statistics.median(r["wall_records_per_second"] for r in runs),
                        "min_records_per_second": min(r["wall_records_per_second"] for r in runs),
                        "max_records_per_second": max(r["wall_records_per_second"] for r in runs),
                        **{f"{stage}_seconds": statistics.median(r["stages"][stage]["total_seconds"] for r in runs)
                           for stage in runs[0]["stages"]},
                        **{f"latency_p{p}_ms": statistics.median(r["stages"]["end_to_end"][f"p{p}_ms"] for r in runs)
                           for p in (50, 95, 99)},
                        "export_rows": runs[0]["export_rows"]})
    result = {"input_sha256": identities[0], "model_sha256": identities[1], "source_sha256": source_identity(),
              "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                          "sqlite": sqlite3.sqlite_version, "visible_cpus": os.cpu_count(),
                          "cpu_quota": Path("/sys/fs/cgroup/cpu.max").read_text().strip()
                              if Path("/sys/fs/cgroup/cpu.max").exists() else None,
                          "memory_limit": Path("/sys/fs/cgroup/memory.max").read_text().strip()
                              if Path("/sys/fs/cgroup/memory.max").exists() else None,
                          "threadpools": [{key: pool[key] for key in ("internal_api", "num_threads", "version")}
                                          for pool in threadpool_info()],
                          "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
                          "omp_threads": os.environ.get("OMP_NUM_THREADS")},
              "settings": {"repeats": repeats, "warmups_per_case": warmups, "shuffle_seed": 42,
                           "cases": cases, "queue_size": 256, "max_cached_accounts": 1000,
                           "export_every": 100, "rate": 0},
              "method": "Sequential full-stream trials, fresh local SQLite state each time; warmups excluded. "
                        "Case order shuffled per round. Wall time includes startup, commits and exports; "
                        "verification is outside timing. Percentiles are bounded histogram upper estimates. "
                        "Model stage includes feature_preprocessing and inference, so stage totals overlap.",
              "summary": summary, "runs": rows}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", summary)
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("stream_sessions.csv"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/session_risk.joblib"))
    parser.add_argument("--output", type=Path, default=Path("reports/performance/baseline"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--phase", choices=("baseline", "optimized"), default="baseline")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 16, 32, 64])
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if any(size < 1 for size in args.batch_sizes):
        parser.error("Batch sizes must be positive.")
    cases = {"full_exports_batch_1": {"export_mode": "full", "batch_size": 1}} if args.phase == "baseline" else {
        f"incremental_exports_batch_{size}": {"export_mode": "incremental", "batch_size": size}
        for size in args.batch_sizes}
    run_benchmark(args.input, args.model, args.output, cases=cases, repeats=args.repeats, warmups=args.warmups)


if __name__ == "__main__":
    main()
