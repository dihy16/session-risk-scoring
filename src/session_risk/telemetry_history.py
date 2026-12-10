"""Label-free, strictly past account telemetry for controlled offline evaluation."""

from collections import defaultdict, deque
from datetime import timedelta
from itertools import groupby
from math import isfinite, nan

from session_risk.features import parse_number, parse_utc_timestamp

HISTORY_SOURCES = ("handshake_ms", "retry_count", "sensor_consistency")
HISTORY_FEATURES = (
    "history_previous_sessions", "history_seconds_since_last", "history_sessions_1h",
    "history_sessions_24h",
    *(name for field in HISTORY_SOURCES for name in (f"history_mean_{field}", f"history_deviation_{field}")),
)


def add_telemetry_history(sessions):
    """Return copied rows in input order, with ten causal numeric features.

    Windows include the lower boundary and exclude the current timestamp.
    Tied timestamps share pre-batch state. Counts include every earlier session;
    means use only finite observed values, before any imputation. No-history
    means, deviations and elapsed times remain missing for fold-fitted imputation.
    """
    rows = [dict(row) for row in sessions]
    accounts = defaultdict(list)
    identities = set()
    for index, row in enumerate(rows):
        identity, account = row.get("session_id"), row.get("account_id")
        timestamp = parse_utc_timestamp(row.get("event_ts"))
        if not identity or not account or identity in identities or timestamp is None:
            raise ValueError("Telemetry history requires unique IDs, account IDs and timezone-aware timestamps.")
        identities.add(identity)
        accounts[account].append((timestamp, identity, index))
    for events in accounts.values():
        events.sort()
        previous_count, last_timestamp = 0, None
        sums = dict.fromkeys(HISTORY_SOURCES, 0.0)
        observed = dict.fromkeys(HISTORY_SOURCES, 0)
        windows = {1: deque(), 24: deque()}
        for timestamp, batch in groupby(events, key=lambda event: event[0]):
            indices = [index for _, _, index in batch]
            for hours, window in windows.items():
                boundary = timestamp - timedelta(hours=hours)
                while window and window[0] < boundary:
                    window.popleft()
            for index in indices:
                row = rows[index]
                row["history_previous_sessions"] = previous_count
                row["history_seconds_since_last"] = (timestamp - last_timestamp).total_seconds() if last_timestamp else nan
                for hours, window in windows.items():
                    row[f"history_sessions_{hours}h"] = len(window)
                for field in HISTORY_SOURCES:
                    mean = sums[field] / observed[field] if observed[field] else nan
                    row[f"history_mean_{field}"] = mean
                    row[f"history_deviation_{field}"] = parse_number(row.get(field)) - mean
            # Update only after every simultaneous session has received its features.
            for index in indices:
                for field in HISTORY_SOURCES:
                    value = parse_number(rows[index].get(field))
                    if isfinite(value):
                        sums[field] += value
                        observed[field] += 1
                for window in windows.values():
                    window.append(timestamp)
            previous_count += len(indices)
            last_timestamp = timestamp
    return rows
