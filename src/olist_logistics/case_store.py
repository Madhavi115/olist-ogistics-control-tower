"""SQLite-backed human review of historical, AI-assisted shipment investigations.

No real-world shipment actions are performed. The application is a local prototype.
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

DEFAULT_DB = Path(os.environ.get("OLIST_CASE_DB", "artifacts/investigation_cases.sqlite3"))
VALID_DECISIONS = {"approved", "rejected", "needs_information"}


class CaseNotFoundError(LookupError):
    pass


class InvalidDecisionError(ValueError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connection(db_path: Path = DEFAULT_DB):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 15000")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DEFAULT_DB) -> None:
    with connection(db_path) as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS cases (
            id TEXT PRIMARY KEY,
            order_id TEXT NOT NULL UNIQUE,
            risk_score REAL NOT NULL CHECK(risk_score >= 0 AND risk_score <= 1),
            status TEXT NOT NULL DEFAULT 'pending',
            model TEXT NOT NULL,
            recommendation TEXT NOT NULL,
            verified_findings_json TEXT NOT NULL,
            ai_context_json TEXT,
            ai_status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS review_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id TEXT NOT NULL REFERENCES cases(id),
            from_status TEXT NOT NULL,
            decision TEXT NOT NULL,
            reviewer TEXT NOT NULL,
            notes TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_cases_status ON cases(status);
        CREATE INDEX IF NOT EXISTS idx_events_case ON review_events(case_id, id);
        """)


def _decode_case(row: sqlite3.Row) -> dict:
    data = dict(row)
    data["verified_findings"] = json.loads(data.pop("verified_findings_json"))
    raw = data.pop("ai_context_json")
    data["ai_context"] = json.loads(raw) if raw else None
    return data


def get_case(case_id: str, db_path: Path = DEFAULT_DB) -> dict:
    init_db(db_path)
    with connection(db_path) as conn:
        row = conn.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
        if row is None:
            raise CaseNotFoundError(case_id)
        events = conn.execute(
            "SELECT from_status, decision, reviewer, notes, created_at "
            "FROM review_events WHERE case_id = ? ORDER BY id", (case_id,)
        ).fetchall()
    data = _decode_case(row)
    data["history"] = [dict(event) for event in events]
    return data


def list_cases(status: str | None = None, db_path: Path = DEFAULT_DB) -> list[dict]:
    init_db(db_path)
    if status is not None and status not in {"pending", *VALID_DECISIONS}:
        raise ValueError("Unknown status")
    sql = "SELECT * FROM cases"
    params: tuple[str, ...] = ()
    if status is not None:
        sql += " WHERE status = ?"
        params = (status,)
    sql += " ORDER BY created_at DESC, id DESC LIMIT 200"
    with connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_decode_case(row) for row in rows]



def case_summary(db_path: Path = DEFAULT_DB) -> dict[str, int]:
    """Return exact case totals across the entire database, not just the first page."""
    init_db(db_path)
    summary = {key: 0 for key in ("total", "pending", "needs_information", "approved", "rejected")}
    with connection(db_path) as conn:
        rows = conn.execute("SELECT status, COUNT(*) AS count FROM cases GROUP BY status").fetchall()
    for row in rows:
        if row["status"] in summary:
            summary[row["status"]] = int(row["count"])
            summary["total"] += int(row["count"])
    return summary


def create_priority_cases(investigation: dict, db_path: Path = DEFAULT_DB) -> list[dict]:
    """Persist selected results of a trusted in-process investigation response.

    Repeating the same batch is idempotent on order_id; prior human decisions
    are never overwritten. AI narrative remains batch-level, unverified context.
    """
    ranking = investigation["ranking"]
    ranked = [r for r in ranking["ranked_shipments"] if r["priority_investigation"]]
    findings = {f["order_id"]: f for f in investigation.get("verified_findings", [])}
    ai_context = investigation.get("ai_analysis")
    ai_status = str(investigation.get("ai_status", "unavailable"))
    now = utc_now()
    init_db(db_path)
    ids = []
    with connection(db_path) as conn:
        for shipment in ranked:
            order_id = shipment["order_id"]
            case_id = str(uuid4())
            score = float(shipment["delay_risk_score"])
            if not 0 <= score <= 1:
                raise ValueError("Invalid score")
            conn.execute(
                "INSERT OR IGNORE INTO cases "
                "(id, order_id, risk_score, status, model, recommendation, "
                "verified_findings_json, ai_context_json, ai_status, created_at, updated_at) "
                "VALUES (?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?)",
                (
                    case_id, order_id, score, ranking.get("model", "unknown"),
                    "Check available shipping and carrier evidence; decide whether further investigation is needed.",
                    json.dumps(findings.get(order_id, {}), ensure_ascii=False),
                    json.dumps(ai_context, ensure_ascii=False) if ai_context else None,
                    ai_status, now, now,
                ),
            )
            row = conn.execute("SELECT id FROM cases WHERE order_id = ?", (order_id,)).fetchone()
            ids.append(row["id"])
    return [get_case(case_id, db_path) for case_id in ids]


def review_case(case_id: str, decision: str, reviewer: str, notes: str,
                db_path: Path = DEFAULT_DB) -> dict:
    if decision not in VALID_DECISIONS:
        raise InvalidDecisionError("Unsupported decision")
    if not reviewer.strip() or not notes.strip():
        raise InvalidDecisionError("Reviewer and reason are required")
    if len(reviewer) > 100 or len(notes) > 2000:
        raise InvalidDecisionError("Reviewer or notes too long")
    init_db(db_path)
    with connection(db_path) as conn:
        # Atomic status transition and history append; no last-write-wins updates.
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT status FROM cases WHERE id = ?", (case_id,)).fetchone()
        if row is None:
            raise CaseNotFoundError(case_id)
        old = row["status"]
        if old not in {"pending", "needs_information"}:
            raise InvalidDecisionError("A final decision cannot be changed")
        if old == "needs_information" and decision == "needs_information":
            raise InvalidDecisionError("Case already needs information")
        now = utc_now()
        conn.execute("UPDATE cases SET status = ?, updated_at = ? WHERE id = ?",
                     (decision, now, case_id))
        conn.execute(
            "INSERT INTO review_events (case_id, from_status, decision, reviewer, notes, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (case_id, old, decision, reviewer.strip(), notes.strip(), now),
        )
    return get_case(case_id, db_path)
