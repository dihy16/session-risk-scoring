"""Check completed replay outputs against their input and saved model."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path

import numpy as np

from session_risk.replay import Record, _load_model, _parse_record, _read_header
from session_risk.telemetry import LateSessionError, TelemetryHistory, add_telemetry_history, uses_telemetry


def verify_outputs(
    input_path: Path,
    model_path: Path,
    output_path: Path,
    dead_letter_path: Path,
) -> tuple[int, int]:
    """Return scored and rejected counts after all acceptance checks pass."""
    valid_sessions = []
    model, positive_index = _load_model(model_path)
    history = TelemetryHistory() if uses_telemetry(model) else None
    expected_rejections = {}
    seen_ids = set()
    with input_path.open(encoding="utf-8-sig", newline="") as source:
        columns = _read_header(source)
        for line_number, raw in enumerate(source, start=2):
            record = Record(line_number, raw.rstrip("\r\n"), 0)
            session, reason = _parse_record(record, columns)
            if reason is None and history is not None:
                try:
                    _, update = history.prepare(session)
                    history.apply(update)
                except LateSessionError as error:
                    reason = str(error)
            session_id = session.get("session_id", "").strip()
            if session_id:
                if session_id in seen_ids:
                    raise ValueError(f"Input contains duplicate session_id {session_id!r} on line {line_number}.")
                seen_ids.add(session_id)
            if reason is None:
                valid_sessions.append(session)
            else:
                expected_rejections[line_number] = {
                    "line_number": line_number,
                    "session_id": session_id or None,
                    "reason": reason,
                    "raw_record": record.raw,
                }

    actual_rejections = {}
    with dead_letter_path.open(encoding="utf-8") as rejected_file:
        for line_number, raw in enumerate(rejected_file, start=1):
            rejection = json.loads(raw)
            if not isinstance(rejection, dict) or type(rejection.get("line_number")) is not int:
                raise ValueError(f"Dead-letter entry {line_number} requires an integer line_number.")
            input_line = rejection["line_number"]
            if input_line in actual_rejections:
                raise ValueError(f"Duplicate dead-letter entry for input line {input_line}.")
            actual_rejections[input_line] = rejection
    if actual_rejections != expected_rejections:
        raise ValueError("Dead-letter entries do not match the malformed input records and rejection reasons.")

    scores = []
    actual_ids = []
    with output_path.open(encoding="utf-8", newline="") as scored_file:
        reader = csv.reader(scored_file, strict=True)
        if next(reader, []) != ["session_id", "risk_score"]:
            raise ValueError("Scores CSV requires the header session_id,risk_score.")
        for line_number, row in enumerate(reader, start=2):
            if len(row) != 2:
                raise ValueError(f"Scores CSV line {line_number} requires exactly two fields.")
            score = float(row[1])
            if not isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Invalid risk score on scores CSV line {line_number}.")
            actual_ids.append(row[0])
            scores.append(score)

    expected_ids = [session["session_id"].strip() for session in valid_sessions]
    if actual_ids != expected_ids:
        raise ValueError("Scored session IDs do not match valid input records exactly once in file order.")

    if valid_sessions:
        inputs = add_telemetry_history(valid_sessions) if history is not None else valid_sessions
        expected_scores = model.predict_proba(inputs)[:, positive_index]
        if not np.allclose(scores, expected_scores, rtol=1e-7, atol=1e-10):
            raise ValueError("Streaming scores do not match batch predictions from the saved model.")
    return len(scores), len(actual_rejections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("stream_sessions.csv"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/session_risk.joblib"))
    parser.add_argument("--output", type=Path, default=Path("outputs/scores.csv"))
    parser.add_argument("--dead-letter", type=Path, default=Path("outputs/rejected.jsonl"))
    args = parser.parse_args()
    try:
        scored, rejected = verify_outputs(args.input, args.model, args.output, args.dead_letter)
    except (OSError, RuntimeError, ValueError, csv.Error) as error:
        parser.exit(1, f"Verification failed: {error}\n")
    print(f"Input records accounted for: {scored + rejected}")
    print(f"Scored sessions: {scored}")
    print(f"Rejected sessions: {rejected}")
    print("All risk scores finite and within [0, 1]")
    print("Input ordering preserved, with unique session IDs and complete record accounting")
    print("Dead-letter records and reasons match input validation")
    print("Streaming and batch predictions match (rtol=1e-7, atol=1e-10)")
    print("All acceptance checks passed.")


if __name__ == "__main__":
    main()
