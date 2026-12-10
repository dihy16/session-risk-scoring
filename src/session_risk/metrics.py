"""Bounded streaming timing summaries; no per-session samples are retained."""

from bisect import bisect_left
from contextlib import contextmanager
from math import ceil, isfinite
from threading import Lock
from time import perf_counter as monotonic

# Quarter-octave upper bounds, from one microsecond to roughly 72 minutes.
# Percentiles are histogram estimates (at most 18.93% bucket rounding).
BOUNDS = tuple(1e-6 * 2 ** (index / 4) for index in range(129))
STAGES = ("input_read", "backpressure", "queue_wait", "batch_assembly", "validation", "history", "model", "feature_preprocessing", "inference",
          "persistence", "export", "end_to_end", "startup")


class Timing:
    def __init__(self):
        self.count = 0
        self.total = 0.0
        self.maximum = 0.0
        self.buckets = [0] * (len(BOUNDS) + 1)
        self.lock = Lock()

    def observe(self, seconds):
        if not isfinite(seconds) or seconds < 0:
            raise ValueError("Duration must be finite and nonnegative.")
        with self.lock:
            self.count += 1
            self.total += seconds
            self.maximum = max(self.maximum, seconds)
            self.buckets[bisect_left(BOUNDS, seconds)] += 1

    def summary(self):
        with self.lock:
            result = {"count": self.count, "total_seconds": self.total,
                      "mean_ms": 1000 * self.total / self.count if self.count else None,
                      "max_ms": 1000 * self.maximum if self.count else None}
            for percentile in (50, 95, 99):
                target, cumulative = ceil(self.count * percentile / 100), 0
                value = None
                if self.count:
                    for index, count in enumerate(self.buckets):
                        cumulative += count
                        if cumulative >= target:
                            value = min(BOUNDS[index], self.maximum) if index < len(BOUNDS) else self.maximum
                            break
                result[f"p{percentile}_ms"] = 1000 * value if value is not None else None
            return result


class ReplayMetrics:
    def __init__(self):
        self.timings = {stage: Timing() for stage in STAGES}

    def observe(self, stage, seconds):
        self.timings[stage].observe(seconds)

    @contextmanager
    def time(self, stage):
        started = monotonic()
        try:
            yield
        finally:
            self.observe(stage, monotonic() - started)

    def summary(self):
        return {stage: timing.summary() for stage, timing in self.timings.items()}
