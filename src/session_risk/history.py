"""Causal account-risk aggregation for offline experiments.

Only raw stateless scores enter history. Adjusted scores are never fed back.
Equal-timestamp sessions see the same pre-batch state, independent of CSV order.
"""

from collections import defaultdict
from datetime import datetime
from itertools import groupby
import math

import numpy as np


def aggregate_history(sessions, scores, folds, *, alpha=0.3, decay=0.3):
    """Return original-order scores, prior counts, and chronological positions.

    decay is the EW update weight, separate from blend weight alpha. Simultaneous
    scores update EW history as their mean with retention (1-decay)**batch_size.
    Session ID breaks timestamp ties only for the first-five evaluation mask.
    """
    scores = np.asarray(scores, dtype=float)
    folds = np.asarray(folds)
    if scores.ndim != 1 or folds.ndim != 1 or len(scores) != len(sessions) or len(folds) != len(sessions):
        raise ValueError("Sessions, scores, and folds must have matching one-dimensional lengths.")
    if not np.isfinite(scores).all() or not ((0 <= scores) & (scores <= 1)).all():
        raise ValueError("History inputs must be finite probabilities.")
    if not math.isfinite(alpha) or not 0 <= alpha <= 1 or not math.isfinite(decay) or not 0 < decay <= 1:
        raise ValueError("alpha must be in [0, 1] and decay in (0, 1].")
    accounts = defaultdict(list)
    identities = set()
    for index, session in enumerate(sessions):
        account, identity = session.get("account_id"), session.get("session_id")
        if not account or not identity or identity in identities:
            raise ValueError("History requires account IDs and unique session IDs.")
        identities.add(identity)
        try:
            timestamp = datetime.fromisoformat(session["event_ts"].replace("Z", "+00:00"))
        except (KeyError, AttributeError, TypeError, ValueError) as error:
            raise ValueError("History requires valid timezone-aware timestamps.") from error
        if timestamp.tzinfo is None:
            raise ValueError("History requires valid timezone-aware timestamps.")
        accounts[account].append((timestamp, identity, index))
    mean_scores, ew_scores = scores.copy(), scores.copy()
    counts = np.zeros(len(scores), dtype=int)
    positions = np.zeros(len(scores), dtype=int)
    for events in accounts.values():
        if len(set(folds[index] for _, _, index in events)) != 1:
            raise ValueError("Every account must belong to one held-out fold.")
        events.sort()
        for position, (_, _, index) in enumerate(events, 1):
            positions[index] = position
        total, count, ew = 0.0, 0, 0.0
        for _, batch in groupby(events, key=lambda event: event[0]):
            indices = [index for _, _, index in batch]
            counts[indices] = count
            if count:
                mean_scores[indices] = (1 - alpha) * scores[indices] + alpha * total / count
                ew_scores[indices] = (1 - alpha) * scores[indices] + alpha * ew
            batch_mean = float(scores[indices].mean())
            retention = (1 - decay) ** len(indices)
            ew = retention * ew + (1 - retention) * batch_mean if count else batch_mean
            total += float(scores[indices].sum())
            count += len(indices)
    return {"historical_mean": mean_scores, "historical_ew": ew_scores,
            "prior_sessions": counts, "session_position": positions}
