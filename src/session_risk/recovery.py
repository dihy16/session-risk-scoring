"""Durable ordered replay results and repairable CSV/JSONL snapshots."""

import csv
import hashlib
import json
import os
import sqlite3
from math import isfinite
from pathlib import Path

CONTRACT_VERSION = 2


def file_identity(path: Path) -> str:
    """Identify immutable input/model bytes independently of their location."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_temporary(path: Path) -> Path:
    return path.with_name(path.name + ".replay-tmp")


class ReplayState:
    """One input/model pair per database, exclusively owned by one replay.

    Exclusive locking with a rollback journal retains the writer lock between
    transactions. A process exit releases it; SQLite recovers pending work on open.
    The journal belongs with the DB and must never be removed during recovery.
    """

    def __init__(self, path: Path, input_hash: str, model_hash: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=0)
        self.run_id = hashlib.sha256(f"{CONTRACT_VERSION}:{input_hash}:{model_hash}".encode()).hexdigest()
        try:
            db = self.connection
            db.execute("PRAGMA locking_mode=EXCLUSIVE")
            db.execute("PRAGMA journal_mode=DELETE")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN EXCLUSIVE")
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not tables:
                db.execute("""CREATE TABLE replay_run (
                    id INTEGER PRIMARY KEY CHECK(id=1), run_id TEXT NOT NULL,
                    input_sha256 TEXT NOT NULL, model_sha256 TEXT NOT NULL,
                    contract_version INTEGER NOT NULL, last_line INTEGER NOT NULL CHECK(last_line>=1),
                    completed INTEGER NOT NULL CHECK(completed IN (0,1)))""")
                db.execute("""CREATE TABLE results (
                    run_id TEXT NOT NULL, line_number INTEGER NOT NULL CHECK(line_number>=2),
                    session_id TEXT, raw_record TEXT NOT NULL, risk_score REAL, reason TEXT,
                    PRIMARY KEY(run_id, line_number),
                    CHECK((risk_score IS NOT NULL AND risk_score>=0 AND risk_score<=1 AND reason IS NULL)
                       OR (risk_score IS NULL AND reason IS NOT NULL)))""")
                db.execute("""CREATE TABLE account_history (
                    run_id TEXT NOT NULL, account_id TEXT NOT NULL, state_json TEXT NOT NULL,
                    PRIMARY KEY(run_id, account_id))""")
                db.execute("INSERT INTO replay_run VALUES (1,?,?,?,?,1,0)",
                           (self.run_id, input_hash, model_hash, CONTRACT_VERSION))
            elif tables != {"replay_run", "results", "account_history"}:
                raise ValueError("State database has an unsupported schema; use a different --state path.")
            row = db.execute("SELECT run_id,input_sha256,model_sha256,contract_version FROM replay_run WHERE id=1").fetchone()
            if row != (self.run_id, input_hash, model_hash, CONTRACT_VERSION):
                raise ValueError("State identity mismatch: input, model, or recovery contract changed. Use a new --state path.")
            count, minimum, maximum = db.execute(
                "SELECT COUNT(*),MIN(line_number),MAX(line_number) FROM results WHERE run_id=?", (self.run_id,)
            ).fetchone()
            if count != self.last_line - 1 or (count and (minimum != 2 or maximum != self.last_line)):
                raise ValueError("State checkpoint and stored result lines are inconsistent.")
            if db.execute("SELECT COUNT(*) FROM results WHERE run_id<>?", (self.run_id,)).fetchone()[0]:
                raise ValueError("State database contains results from an unexpected run.")
            db.commit()
        except BaseException:
            self.connection.rollback()
            self.connection.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.connection.close()

    @property
    def last_line(self) -> int:
        return self.connection.execute("SELECT last_line FROM replay_run WHERE id=1").fetchone()[0]

    def counts(self) -> tuple[int, int]:
        return self.connection.execute(
            "SELECT COUNT(risk_score),COUNT(reason) FROM results WHERE run_id=?", (self.run_id,)
        ).fetchone()

    def _commit(self):
        self.connection.commit()

    def iter_histories(self):
        """Stream snapshots for startup integrity checks, one account at a time."""
        for account, snapshot in self.connection.execute(
            "SELECT account_id,state_json FROM account_history WHERE run_id=?", (self.run_id,)
        ):
            yield account, json.loads(snapshot)

    def history(self, account: str) -> dict | None:
        row = self.connection.execute(
            "SELECT state_json FROM account_history WHERE run_id=? AND account_id=?", (self.run_id, account)
        ).fetchone()
        return json.loads(row[0]) if row is not None else None

    def already_committed(self, line_number: int, raw: str) -> bool:
        if line_number > self.last_line:
            return False
        row = self.connection.execute("SELECT raw_record FROM results WHERE run_id=? AND line_number=?",
                                      (self.run_id, line_number)).fetchone()
        if row != (raw,):
            raise ValueError("Conflicting retry for an already committed source line.")
        return True

    def save(self, line_number: int, session_id: str | None, raw: str,
             *, score: float | None = None, reason: str | None = None, history_update=None) -> bool:
        """Commit a result and its checkpoint together; identical retries are no-ops."""
        if (score is None) == (reason is None) or (score is not None and (not isfinite(score) or not 0 <= score <= 1)):
            raise ValueError("A stored result must contain exactly one finite probability or rejection reason.")
        result = (session_id, raw, score, reason)
        try:
            self.connection.execute("BEGIN EXCLUSIVE")
            existing = self.connection.execute(
                "SELECT session_id,raw_record,risk_score,reason FROM results WHERE run_id=? AND line_number=?",
                (self.run_id, line_number),
            ).fetchone()
            if existing is not None:
                if existing != result:
                    raise ValueError("Conflicting retry for an already committed source line.")
                self.connection.rollback()
                return False
            if line_number != self.last_line + 1:
                raise ValueError("Results must be committed consecutively in source order.")
            self.connection.execute("INSERT INTO results VALUES (?,?,?,?,?,?)", (self.run_id, line_number, *result))
            if history_update is not None:
                account, snapshot = history_update
                self.connection.execute("""INSERT INTO account_history VALUES (?,?,?)
                    ON CONFLICT(run_id,account_id) DO UPDATE SET state_json=excluded.state_json""",
                    (self.run_id, account, json.dumps(snapshot, allow_nan=False)))
            self.connection.execute("UPDATE replay_run SET last_line=?,completed=0 WHERE id=1", (line_number,))
            self._commit()
            return True
        except BaseException:
            self.connection.rollback()
            raise

    def finish(self):
        with self.connection:
            self.connection.execute("UPDATE replay_run SET completed=1 WHERE id=1")

    def _write_export_rows(self, scored, rejected, after_line):
        writer, count = csv.writer(scored, lineterminator="\n"), 0
        for line, identity, raw, score, reason in self.connection.execute(
            """SELECT line_number,session_id,raw_record,risk_score,reason FROM results
               WHERE run_id=? AND line_number>? ORDER BY line_number""", (self.run_id, after_line)
        ):
            if reason is None:
                writer.writerow((identity, score))
            else:
                rejected.write(json.dumps({"line_number": line, "session_id": identity,
                                           "reason": reason, "raw_record": raw}) + "\n")
            count += 1
        for file in (scored, rejected):
            file.flush()
            os.fsync(file.fileno())
        return count

    def export(self, output: Path, dead_letter: Path, after_line: int | None = None):
        """Rebuild on startup; append committed suffixes while this process owns exports.

        The caller advances its in-memory export watermark only after both files
        sync successfully. An interrupted append is repaired by a full rebuild on
        restart, never by trusting an export file's length or contents.
        """
        if after_line is not None:
            if type(after_line) is not int or not 1 <= after_line <= self.last_line:
                raise ValueError("Export watermark must be within the committed input prefix.")
            # r+ fails if an output disappeared; do not silently recreate a partial export.
            with output.open("r+", encoding="utf-8", newline="") as scored, \
                    dead_letter.open("r+", encoding="utf-8", newline="\n") as rejected:
                scored.seek(0, os.SEEK_END)
                rejected.seek(0, os.SEEK_END)
                return self._write_export_rows(scored, rejected, after_line)
        temporary = [export_temporary(path) for path in (output, dead_letter)]
        try:
            for path in (output, dead_letter):
                path.parent.mkdir(parents=True, exist_ok=True)
            with temporary[0].open("w", encoding="utf-8", newline="") as scored, \
                    temporary[1].open("w", encoding="utf-8", newline="\n") as rejected:
                writer = csv.writer(scored, lineterminator="\n")
                writer.writerow(("session_id", "risk_score"))
                count = self._write_export_rows(scored, rejected, 1)
            os.replace(temporary[0], output)
            os.replace(temporary[1], dead_letter)
            return count
        finally:
            # A hard crash can bypass this; the next export overwrites these reserved files.
            for path in temporary:
                path.unlink(missing_ok=True)
