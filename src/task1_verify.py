"""Independent standard-library CSV and SQLite checks for the fixed source package."""
from __future__ import annotations

import csv
import gzip
import json
import sqlite3
from pathlib import Path


def independent_counts(part: Path, policy: dict) -> dict[str, int]:
    with sqlite3.connect(":memory:") as db:
        definitions = {
            "m": ("measurements.csv.gz", "session_id ts_local device_id tech serving x_m y_m ul_mbps owd_ul_ms rtt_ms"),
            "s": ("sessions.csv", "session_id device_id tech start_local end_local status"),
            "q": ("pqos_queries.csv", "query_id device_id session_id t_query_local"),
            "h": ("pqos_history.csv.gz", "query_id device_id tech rel_s ts_local ul_mbps"),
        }
        for name, (filename, fields) in definitions.items():
            fields = fields.split()
            columns = fields + (["payload"] if name == "m" else [])
            db.execute(f"CREATE TABLE {name} ({','.join(columns)})")
            reader = gzip.open if filename.endswith(".gz") else open
            with reader(part / filename, "rt", encoding="utf-8-sig", newline="") as handle:
                rows = csv.DictReader(handle)
                db.executemany(f"INSERT INTO {name} VALUES ({','.join('?' for _ in columns)})",
                               (tuple(row[key] or None for key in fields)
                                + ((json.dumps(list(row.values()), separators=(",", ":")),) if name == "m" else ())
                                for row in rows))
        db.executescript("""
            CREATE INDEX m_key ON m(session_id, ts_local);
            CREATE UNIQUE INDEX s_key ON s(session_id);
            CREATE UNIQUE INDEX q_key ON q(query_id);
            CREATE INDEX h_key ON h(query_id, rel_s);
        """)
        statements = {
            "campaign_raw": "SELECT COUNT(*) FROM m",
            "session_roster": "SELECT COUNT(*) FROM s",
            "completed": "SELECT COUNT(*) FROM s WHERE status='completed'",
            "aborted": "SELECT COUNT(*) FROM s WHERE status='aborted'",
            "held_out": "SELECT COUNT(*) FROM s WHERE status='held_out'",
            "queries": "SELECT COUNT(*) FROM q",
            "history": "SELECT COUNT(*) FROM h",
            "query_sessions": "SELECT COUNT(DISTINCT session_id) FROM q",
            "distinct_session_seconds": "SELECT COUNT(*) FROM (SELECT DISTINCT session_id,ts_local FROM m)",
            "exact_duplicate_extra": "SELECT COUNT(*) - COUNT(DISTINCT payload) FROM m",
            "conflicting_keys": "SELECT COUNT(*) FROM (SELECT session_id,ts_local FROM m GROUP BY session_id,ts_local HAVING COUNT(DISTINCT payload)>1)",
            "negative_owd": "SELECT COUNT(*) FROM m WHERE CAST(owd_ul_ms AS REAL)<0",
            "suspect_ul": "SELECT COUNT(*) FROM m WHERE CAST(ul_mbps AS REAL)>?",
            "origin_rows": "SELECT COUNT(*) FROM m WHERE CAST(x_m AS REAL)=0 AND CAST(y_m AS REAL)=0",
            "zero_ul": "SELECT COUNT(*) FROM m WHERE CAST(ul_mbps AS REAL)=0",
            "out_of_bounds": "SELECT COUNT(*) FROM m LEFT JOIN s USING (session_id) WHERE start_local IS NULL OR end_local IS NULL OR ts_local<start_local OR ts_local>=end_local",
            "recorded_seconds": "SELECT SUM(unixepoch(end_local) - unixepoch(start_local)) FROM s WHERE status<>'held_out'",
            "nominal_abort_remainder": "SELECT SUM(MAX(0, ? - (unixepoch(end_local)-unixepoch(start_local)))) FROM s WHERE status='aborted'",
            "overlapping_queries_in_campaign": "SELECT COUNT(*) FROM q WHERE EXISTS (SELECT 1 FROM m WHERE m.session_id=q.session_id)",
            "history_offset_errors": "SELECT COUNT(*) FROM h JOIN q USING(query_id) WHERE unixepoch(h.ts_local)-unixepoch(q.t_query_local)<>CAST(rel_s AS INTEGER)",
            "history_healthy_errors": "SELECT COUNT(*) FROM h WHERE CAST(rel_s AS INTEGER)>=? AND CAST(ul_mbps AS REAL)<?",
        }
        params = {
            "suspect_ul": (policy["ulp_suspect_mbps_above"],),
            "nominal_abort_remainder": (policy["nominal_session_seconds"],),
            "history_healthy_errors": (1-policy["pqos"]["healthy_seconds"], policy["pqos"]["healthy_ul_min_mbps"]),
        }
        return {name: int(db.execute(query, params.get(name, ())).fetchone()[0] or 0)
                for name, query in statements.items()}


def verify_counts(independent: dict, m, s, q, h):
    """Introduce no population assumptions beyond the observed current dataset."""
    calculated = {
        "campaign_raw": len(m), "session_roster": len(s),
        **{status: int(s.status.eq(status).sum()) for status in ("completed", "aborted", "held_out")},
        "queries": len(q), "history": len(h), "query_sessions": q.session_id.nunique(),
        "distinct_session_seconds": int(m.grid_eligible.sum()),
        "exact_duplicate_extra": int(m.exact_duplicate_extra.sum()),
        "conflicting_keys": len(m.loc[m.candidate_key_conflict, ["session_id", "ts_local"]].drop_duplicates()),
        "negative_owd": int(m.negative_owd.sum()), "suspect_ul": int(m.ul_magnitude_suspect.sum()),
        "origin_rows": int(m.at_coordinate_origin.sum()), "zero_ul": int(m.observed_zero_ul.sum()),
        "out_of_bounds": int((~m.in_recorded_window).sum()), "recorded_seconds": int(s.recorded_window_seconds.sum()),
        "nominal_abort_remainder": int(s.post_abort_unobserved_nominal_seconds.sum()),
        "overlapping_queries_in_campaign": int(q.session_id.isin(m.session_id).sum()),
        "history_offset_errors": int(h.relative_offset_mismatch.sum()),
        "history_healthy_errors": int(h.healthy_window_breach.sum()),
    }
    mismatch = {key: (calculated[key], value) for key, value in independent.items() if calculated[key] != value}
    if mismatch:
        raise ValueError(f"Independent CSV/SQLite reconciliation failed: {mismatch}")
    return calculated
