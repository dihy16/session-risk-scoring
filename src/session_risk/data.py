"""Load and validate the labeled sessions used for training and splitting."""

import csv
from collections.abc import Iterable
from pathlib import Path


def read_labeled_sessions(
    path: Path, *, required_fields: Iterable[str] = ()
) -> list[dict[str, str]]:
    """Read raw CSV fields and normalize the session ID, account ID, and label."""
    required = {"session_id", "account_id", "label", *required_fields}
    sessions = []
    seen_sessions = set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")

        for row in reader:
            session_id = (row["session_id"] or "").strip()
            account_id = (row["account_id"] or "").strip()
            label = (row["label"] or "").strip()
            if not session_id or not account_id or label not in {"0", "1"}:
                raise ValueError(f"CSV line {reader.line_num} requires both IDs and a binary label.")
            if session_id in seen_sessions:
                raise ValueError(f"Duplicate session_id on CSV line {reader.line_num}: {session_id}")

            seen_sessions.add(session_id)
            session = {name: value or "" for name, value in row.items() if name is not None}
            session.update(session_id=session_id, account_id=account_id, label=label)
            sessions.append(session)
    return sessions
