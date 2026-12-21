"""Independent raw-CSV/SQLite verification of the full 12-cell decisions."""
from __future__ import annotations

import csv
from fractions import Fraction
import gzip
import math
import sqlite3


def raw_metrics(root, ul_screen):
    req = {}
    with (root/"requirements.csv").open(newline="",encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            req[row["device_type"]] = tuple(float(row[k]) for k in ("ul_min_mbps","ul_availability_pct","rtt_max_ms","rtt_percentile"))
    with sqlite3.connect(":memory:") as sql:
        sql.executescript("""
        CREATE TABLE devices(id TEXT PRIMARY KEY, kind TEXT);
        CREATE TABLE sessions(id TEXT PRIMARY KEY, device TEXT, tech TEXT, status TEXT, started TEXT, ended TEXT);
        CREATE TABLE samples(session TEXT, stamp TEXT, device TEXT, tech TEXT, ul REAL, rtt REAL,
                             PRIMARY KEY(session,stamp)) WITHOUT ROWID;
        """)
        with (root/"devices.csv").open(newline="",encoding="utf-8") as handle:
            sql.executemany("INSERT INTO devices VALUES(?,?)",((r["device_id"],r["device_type"]) for r in csv.DictReader(handle)))
        with (root/"sessions.csv").open(newline="",encoding="utf-8") as handle:
            sql.executemany("INSERT INTO sessions VALUES(?,?,?,?,?,?)",
                ((r["session_id"],r["device_id"],r["tech"],r["status"],r["start_local"],r["end_local"] or None) for r in csv.DictReader(handle)))
        with gzip.open(root/"measurements.csv.gz","rt",newline="",encoding="utf-8") as handle:
            rows=csv.DictReader(handle)
            sql.executemany("INSERT OR IGNORE INTO samples VALUES(?,?,?,?,?,?)",
                ((r["session_id"],r["ts_local"],r["device_id"],r["tech"],float(r["ul_mbps"]),float(r["rtt_ms"])) for r in rows))
        sql.execute("""CREATE VIEW campaign AS
            SELECT kind, m.*, s.status FROM samples AS m JOIN sessions AS s ON m.session=s.id
            JOIN devices AS d ON m.device=d.id WHERE s.status IN ('completed','aborted')
            AND m.stamp>=s.started AND m.stamp<s.ended AND m.tech=s.tech AND m.device=s.device""")
        cells={}
        for device,(ul_floor,ul_pct,rtt_cap,p) in req.items():
            for tech in ("LTE","NR_NSA","NR_SA","WIFI6"):
                stats=sql.execute("""
                    SELECT COUNT(*), SUM(ul BETWEEN 0 AND ?), SUM(ul>=? AND ul<=?), SUM(ul>=0),SUM(ul>=?),
                           SUM(rtt>0),SUM(rtt>?) FROM campaign WHERE kind=? AND tech=?
                    """,(ul_screen,ul_floor,ul_screen,ul_floor,rtt_cap,device,tech)).fetchone()
                ro=sql.execute("""
                    SELECT COUNT(*), SUM(status='aborted'),
                           SUM(CASE WHEN status='aborted' THEN 600-(unixepoch(ended)-unixepoch(started)) ELSE 0 END)
                    FROM sessions JOIN devices ON device=devices.id WHERE kind=? AND tech=? AND status<>'held_out'
                    """,(device,tech)).fetchone()
                order=[x[0] for x in sql.execute("SELECT rtt FROM campaign WHERE kind=? AND tech=? AND rtt>0 ORDER BY rtt",(device,tech))]
                cells[(device,tech)]=(stats,ro,order,(ul_floor,ul_pct,rtt_cap,p))
        return cells


def verify_absolute_outputs(cells, matrix, denominator):
    for row in matrix.itertuples(index=False):
        device,tech=row.device_type,row.tech
        (n,ul_n,ul_success,raw_n,raw_hit,rtt_n,rtt_bad),(session_n,aborts,post_abort),order,target=cells[(device,tech)]
        ul_floor,ul_pct,rtt_cap,p=target
        actual=(row.observed_seconds,row.sessions,row.recorded_abort_sessions,row.nominal_post_abort_unknown_seconds,
                row.ul_observed_eligible_seconds,row.ul_threshold_successes,row.rtt_observed_eligible_seconds,row.rtt_exceedances)
        expected=(n,session_n,aborts,post_abort,ul_n,ul_success,rtt_n,rtt_bad)
        if expected!=actual:
            raise ValueError(f"Independent raw count mismatch for {(device,tech)}: {expected} != {actual}")
        assert (row.ul_floor_mbps,row.ul_target_pct,row.rtt_threshold_ms,row.rtt_percentile)==target
        policies=denominator.loc[denominator.device_type.eq(device)&denominator.tech.eq(tech)].set_index("policy")
        cases={
            "A_OBSERVED_STRICT":(ul_n,ul_success,0),
            "A_OBSERVED_AS_RECORDED":(raw_n,raw_hit,0),
            "B_CONFIRMED_BOUNDARY_MARKER":(ul_n,ul_success,aborts),
            "C_NOMINAL_ABORT_UNAVAILABLE":(ul_n,ul_success,post_abort),
        }
        for name,(uplink_n,hit,missing) in cases.items():
            r=policies.loc[name]
            if name=="A_OBSERVED_STRICT":
                assert row.ul_observed_pct==r.ul_availability_pct and row.rtt_observed_ms==r.rtt_required_quantile_ms
                assert row.ul_empirical==r.ul_empirical and row.rtt_empirical==r.rtt_empirical
            assert (r.ul_success_seconds,r.ul_denominator_seconds,r.rtt_denominator_seconds,r.rtt_exceedance_count)==(
                hit,uplink_n+missing,rtt_n+missing,rtt_bad+missing)
            rank=math.ceil(Fraction(str(p))*(len(order)+missing)/100)
            q=math.inf if rank>len(order) else order[rank-1]
            assert q==r.rtt_required_quantile_ms
            assert ("PASS" if q<=rtt_cap else "FAIL")==r.rtt_empirical
            good=100*Fraction(hit,uplink_n+missing)>=Fraction(str(ul_pct))
            assert ("PASS" if good else "FAIL")==r.ul_empirical
        joint="PASS" if row.ul_empirical==row.rtt_empirical=="PASS" else "FAIL"
        assert joint==row.observed_joint_empirical
        expected_decision=("CONDITIONAL" if row.unresolved_ul_magnitude_rows else
                           "MEETS_EMPIRICAL_REQUIREMENT" if joint=="PASS" else "DOES_NOT_MEET_EMPIRICAL_REQUIREMENT")
        assert expected_decision==row.feasibility_classification
        assert row.statistical_assurance=="INSUFFICIENT_EVIDENCE"
    return {"verified_cells":len(cells),"verified_denominator_rows":len(denominator)}
