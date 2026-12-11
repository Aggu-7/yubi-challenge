"""SQLite results store: one row per call x rule, idempotent on (call_id, rule_id, policy_version).

Re-auditing a call (a redelivered queue message, a re-run) overwrites its rows
instead of adding duplicates, so counts such as violations per 1k calls stay right.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from voiceaudit.models import CallReport, Escalation, Evidence, Flag, Layer, ReviewItem, RuleVerdict, Severity, Verdict

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    call_id TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    start_layer TEXT NOT NULL,
    transcript_tokens INTEGER NOT NULL,
    tokens_used INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    safety_gate_passed INTEGER NOT NULL,
    task_completed INTEGER,
    flags_json TEXT NOT NULL,
    escalations_json TEXT NOT NULL,
    audited_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (call_id, policy_version)
);
CREATE TABLE IF NOT EXISTS verdicts (
    call_id TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    verdict TEXT NOT NULL,
    confidence REAL NOT NULL,
    severity TEXT NOT NULL,
    decided_by TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    rationale TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    tokens_used INTEGER NOT NULL,
    PRIMARY KEY (call_id, rule_id, policy_version)
);
CREATE TABLE IF NOT EXISTS review_queue (
    call_id TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    severity TEXT NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    PRIMARY KEY (call_id, rule_id, policy_version)
);
CREATE INDEX IF NOT EXISTS verdicts_rule ON verdicts(rule_id, verdict);
"""


class Store:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        # one connection shared by worker threads: every use goes through this lock
        self._lock = threading.RLock()
        self.conn.executescript(SCHEMA)

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock, self.conn:
            yield self.conn

    def save(self, report: CallReport, severities: dict[str, Severity], critical: set[str]) -> None:
        pv, cid = report.policy_version, report.call_id
        with self._tx() as c:
            c.execute(
                """INSERT INTO calls (call_id, policy_version, start_layer, transcript_tokens, tokens_used,
                       latency_ms, safety_gate_passed, task_completed, flags_json, escalations_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(call_id, policy_version) DO UPDATE SET
                       start_layer=excluded.start_layer, transcript_tokens=excluded.transcript_tokens,
                       tokens_used=excluded.tokens_used, latency_ms=excluded.latency_ms,
                       safety_gate_passed=excluded.safety_gate_passed, task_completed=excluded.task_completed,
                       flags_json=excluded.flags_json, escalations_json=excluded.escalations_json,
                       audited_at=datetime('now')""",
                (cid, pv, report.start_layer.value, report.transcript_tokens, report.tokens_used,
                 report.latency_ms, int(report.safety_gate_passed(critical)),
                 None if report.task_completed is None else int(report.task_completed),
                 json.dumps([f.model_dump() for f in report.flags]),
                 json.dumps([e.model_dump(mode="json") for e in report.escalations])),
            )
            # a re-audit replaces the call's rule rows entirely
            c.execute("DELETE FROM verdicts WHERE call_id=? AND policy_version=?", (cid, pv))
            c.executemany(
                """INSERT INTO verdicts (call_id, rule_id, policy_version, verdict, confidence, severity,
                       decided_by, evidence_json, rationale, latency_ms, tokens_used)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                [(cid, v.rule_id, pv, v.verdict.value, v.confidence, severities[v.rule_id].value,
                  v.decided_by.value, json.dumps([e.model_dump() for e in v.evidence]), v.rationale,
                  v.latency_ms, v.tokens_used) for v in report.verdicts],
            )
            # drop open review items this audit no longer raises (NOT IN () is not valid SQL,
            # and NOT IN (NULL) matches nothing, so the empty case is handled separately)
            open_ids = sorted({r.rule_id for r in report.review})
            stale_sql = "DELETE FROM review_queue WHERE call_id=? AND policy_version=? AND status='open'"
            if open_ids:
                stale_sql += f" AND rule_id NOT IN ({','.join('?' * len(open_ids))})"
            c.execute(stale_sql, (cid, pv, *open_ids))
            c.executemany(
                """INSERT INTO review_queue (call_id, rule_id, policy_version, severity, reason)
                   VALUES (?,?,?,?,?)
                   ON CONFLICT(call_id, rule_id, policy_version) DO UPDATE SET
                       severity=excluded.severity, reason=excluded.reason""",
                [(cid, r.rule_id, pv, r.severity.value, r.reason) for r in report.review],
            )

    def load_report(self, call_id: str, policy_version: str) -> CallReport | None:
        with self._lock:
            row = self.conn.execute("SELECT * FROM calls WHERE call_id=? AND policy_version=?",
                                    (call_id, policy_version)).fetchone()
            if row is None:
                return None
            verdicts = tuple(
                RuleVerdict(call_id=call_id, rule_id=r["rule_id"], verdict=Verdict(r["verdict"]),
                            confidence=r["confidence"], decided_by=Layer(r["decided_by"]),
                            evidence=tuple(Evidence(**e) for e in json.loads(r["evidence_json"])),
                            rationale=r["rationale"], latency_ms=r["latency_ms"], tokens_used=r["tokens_used"])
                for r in self.conn.execute(
                    "SELECT * FROM verdicts WHERE call_id=? AND policy_version=? ORDER BY rule_id",
                    (call_id, policy_version)))
            review = tuple(
                ReviewItem(rule_id=r["rule_id"], severity=Severity(r["severity"]), reason=r["reason"])
                for r in self.conn.execute(
                    "SELECT * FROM review_queue WHERE call_id=? AND policy_version=? ORDER BY rule_id",
                    (call_id, policy_version)))
            tc = row["task_completed"]
            return CallReport(
                call_id=call_id, policy_version=policy_version, start_layer=Layer(row["start_layer"]),
                verdicts=verdicts, review=review,
                flags=tuple(Flag(**f) for f in json.loads(row["flags_json"])),
                escalations=tuple(Escalation(**e) for e in json.loads(row["escalations_json"])),
                transcript_tokens=row["transcript_tokens"], tokens_used=row["tokens_used"],
                latency_ms=row["latency_ms"], task_completed=None if tc is None else bool(tc),
            )

    def has_call(self, call_id: str, policy_version: str) -> bool:
        with self._lock:
            return self.conn.execute("SELECT 1 FROM calls WHERE call_id=? AND policy_version=?",
                                     (call_id, policy_version)).fetchone() is not None

    def count_calls(self, policy_version: str | None = None) -> int:
        with self._lock:
            q, args = "SELECT COUNT(*) FROM calls", ()
            if policy_version:
                q, args = q + " WHERE policy_version=?", (policy_version,)
            return self.conn.execute(q, args).fetchone()[0]

    def violations_per_1k(self, policy_version: str | None = None) -> dict[str, dict[str, float]]:
        """Bot-behaviour metric (no labels needed): violations per 1,000 audited calls, by rule."""
        with self._lock:
            n = self.count_calls(policy_version)
            where, args = ("WHERE verdict='violated'" + (" AND policy_version=?" if policy_version else ""),
                           (policy_version,) if policy_version else ())
            rows = self.conn.execute(
                f"SELECT rule_id, severity, COUNT(*) AS k FROM verdicts {where} GROUP BY rule_id, severity "
                "ORDER BY rule_id", args).fetchall()
            return {r["rule_id"]: {"severity": r["severity"], "count": r["k"],
                                   "per_1k": 1000 * r["k"] / n if n else 0.0} for r in rows}

    def review_queue(self, status: str = "open") -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                """SELECT * FROM review_queue WHERE status=?
                   ORDER BY CASE severity WHEN 'critical' THEN 0 WHEN 'major' THEN 1 ELSE 2 END, call_id, rule_id""",
                (status,)).fetchall()
            return [dict(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            self.conn.close()
