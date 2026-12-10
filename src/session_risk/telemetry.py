"""Shared causal account telemetry for batch training and ordered replay."""

from collections import OrderedDict, defaultdict
from copy import deepcopy
from datetime import datetime, timedelta
from math import isfinite, nan

from session_risk.features import parse_number, parse_utc_timestamp

HISTORY_VERSION = 1
HISTORY_SOURCES = ("handshake_ms", "retry_count", "sensor_consistency")
HISTORY_FEATURES = (
    "history_previous_sessions", "history_seconds_since_last", "history_sessions_1h", "history_sessions_24h",
    *(name for field in HISTORY_SOURCES for name in (f"history_mean_{field}", f"history_deviation_{field}")),
)


class LateSessionError(ValueError):
    """An accepted account timeline must never move backwards."""


def _empty_state():
    return {"version": HISTORY_VERSION, "count": 0, "sums": dict.fromkeys(HISTORY_SOURCES, 0.0),
            "observed": dict.fromkeys(HISTORY_SOURCES, 0), "recent": [], "last_ts": None,
            "pending_ts": None, "pending_count": 0, "pending_sums": dict.fromkeys(HISTORY_SOURCES, 0.0),
            "pending_observed": dict.fromkeys(HISTORY_SOURCES, 0)}


def validate_history_state(account, state):
    """Validate a stored snapshot without retaining it in the cache."""
    if not isinstance(account, str) or not isinstance(state, dict) or set(state) != set(_empty_state()) \
            or state["version"] != HISTORY_VERSION or any(
                type(state[name]) is not int or state[name] < 0 for name in ("count", "pending_count")
            ):
        raise ValueError("Invalid or incompatible account-history state.")


class TelemetryHistory:
    """Prepare history without mutating it; apply only after scoring/storage succeeds.

    Equal-timestamp observations remain pending until the timestamp advances.
    They never contribute to one another's features, even across crash/restart.
    """

    def __init__(self, accounts=None, *, max_cached_accounts=None, load_account=None):
        if load_account is not None and not callable(load_account):
            raise ValueError("Account-history loader must be callable.")
        if max_cached_accounts is not None and (type(max_cached_accounts) is not int or max_cached_accounts < 1):
            raise ValueError("Cache capacity must be a positive integer or None.")
        if max_cached_accounts is not None and load_account is None:
            raise ValueError("Eviction requires a persistent account-history loader.")
        if max_cached_accounts is not None and len(accounts or {}) > max_cached_accounts:
            raise ValueError("Initial histories exceed cache capacity; load them lazily instead.")
        self.accounts = OrderedDict(deepcopy(accounts or {}))
        self.max_cached_accounts = max_cached_accounts
        self.load_account = load_account
        self.cache_hits = 0
        self.cache_misses = 0
        self.cache_evictions = 0
        self.batch_hits = 0
        self.peak_cached_accounts = len(self.accounts)
        for account, state in self.accounts.items():
            validate_history_state(account, state)

    def prepare(self, session, *, staged=None):
        account = (session.get("account_id") or "").strip()
        timestamp = parse_utc_timestamp(session.get("event_ts"))
        if not account or timestamp is None:
            raise ValueError("Telemetry history requires an account ID and timezone-aware timestamp.")
        if staged is not None and account in staged:
            # Earlier valid rows in the inference batch, never committed-cache mutations.
            self.batch_hits += 1
            stored = staged[account]
        elif account in self.accounts:
            self.cache_hits += 1
            stored = self.accounts[account]
        else:
            self.cache_misses += 1
            stored = self.load_account(account) if self.load_account is not None else None
            if stored is not None:
                validate_history_state(account, stored)
        state = deepcopy(stored) if stored is not None else _empty_state()
        pending = datetime.fromisoformat(state["pending_ts"]) if state["pending_ts"] else None
        if pending is not None and timestamp < pending:
            raise LateSessionError("event_ts precedes this account's last accepted session")
        if pending is not None and timestamp > pending:
            state["count"] += state["pending_count"]
            for field in HISTORY_SOURCES:
                state["sums"][field] += state["pending_sums"][field]
                state["observed"][field] += state["pending_observed"][field]
            state["recent"].extend([state["pending_ts"]] * state["pending_count"])
            state["last_ts"] = state["pending_ts"]
            state["pending_count"] = 0
            state["pending_sums"] = dict.fromkeys(HISTORY_SOURCES, 0.0)
            state["pending_observed"] = dict.fromkeys(HISTORY_SOURCES, 0)
        state["pending_ts"] = timestamp.isoformat()
        boundary = timestamp - timedelta(hours=24)
        state["recent"] = [time for time in state["recent"] if datetime.fromisoformat(time) >= boundary]
        row = dict(session)
        row["history_previous_sessions"] = state["count"]
        row["history_seconds_since_last"] = (timestamp - datetime.fromisoformat(state["last_ts"])).total_seconds() \
            if state["last_ts"] else nan
        row["history_sessions_1h"] = sum(datetime.fromisoformat(time) >= timestamp - timedelta(hours=1)
                                         for time in state["recent"])
        row["history_sessions_24h"] = len(state["recent"])
        for field in HISTORY_SOURCES:
            mean = state["sums"][field] / state["observed"][field] if state["observed"][field] else nan
            value = parse_number(session.get(field))
            row[f"history_mean_{field}"] = mean
            row[f"history_deviation_{field}"] = value - mean
            if isfinite(value):
                state["pending_sums"][field] += value
                state["pending_observed"][field] += 1
        state["pending_count"] += 1
        return row, (account, state)

    def apply(self, update):
        """Update recency/cache only after the caller has persisted the candidate."""
        account, state = update
        if account not in self.accounts and self.max_cached_accounts is not None \
                and len(self.accounts) >= self.max_cached_accounts:
            self.accounts.popitem(last=False)
            self.cache_evictions += 1
        self.accounts[account] = state
        self.accounts.move_to_end(account)
        self.peak_cached_accounts = max(self.peak_cached_accounts, len(self.accounts))


def add_telemetry_history(sessions):
    """Compute label-free history chronologically per account, retaining input order."""
    rows = [dict(row) for row in sessions]
    accounts, identities = defaultdict(list), set()
    for index, row in enumerate(rows):
        identity = (row.get("session_id") or "").strip()
        account = (row.get("account_id") or "").strip()
        timestamp = parse_utc_timestamp(row.get("event_ts"))
        if not identity or not account or identity in identities or timestamp is None:
            raise ValueError("Telemetry history requires unique IDs, accounts and timezone-aware timestamps.")
        identities.add(identity)
        accounts[account].append((timestamp, identity, index))
    history = TelemetryHistory()
    for events in accounts.values():
        for _, _, index in sorted(events):
            rows[index], update = history.prepare(rows[index])
            history.apply(update)
    return rows


def uses_telemetry(model) -> bool:
    return bool(getattr(model, "requires_telemetry_history_", False))
