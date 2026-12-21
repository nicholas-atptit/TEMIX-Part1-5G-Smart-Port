"""Generate the TEMIX Task 1 audit from sealed inputs and verify it before publication."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import pyarrow.parquet as pq
import yaml

from src.task1_data import PART, read_datasets, sha256_file, structure_checks, verify_source
from src.task1_campaign import (add_sequence_diagnostics, common_support, coverage_tables,
                                measurement_diagnostics, prepare, temporal_audit)
from src.task1_verify import independent_counts, verify_counts

OUT = Path("outputs/task1")
DATA = Path("data/audited")
REPORT = Path("docs/TASK1_DATA_AUDIT_REPORT.md")
MANIFEST = OUT / "artifact_manifest.csv"
CODE = [Path("scripts/run_task1.py"), *sorted(path.relative_to(ROOT) for path in (ROOT/"src").glob("task1_*.py")),
        Path("configs/task1.yaml"), Path("configs/project.yaml")]


def eligibility_table(m, q, h):
    campaign_flags = ["grid_eligible", "descriptive_eligible", "throughput_eligible", "latency_eligible",
                      "availability_observation_eligible", "fair_comparison_context_eligible",
                      "pqos_development_sample_eligible", "heldout_device_time_embargo",
                      "held_out_record", "heldout_inference_eligible"]
    history_flags = ["pqos_history_sample_eligible", "future_timestamp", "relative_offset_mismatch",
                     "outside_history_grid", "before_session_start", "healthy_window_breach",
                     "conflicting_underlying_session_second"]
    campaigns = m[["source_row", "session_id", "device_id", "tech", "ts_utc", *campaign_flags]].assign(
        record_kind="measurement", source_dataset="measurements.csv.gz")
    queries = q[["source_row", "session_id", "device_id", "tech", "query_id", "anchor_utc", "history_rows",
                 "valid_history_rows", "heldout_inference_eligible"]].assign(
                     record_kind="query", source_dataset="pqos_queries.csv")
    histories = h[["source_row", "session_id", "device_id", "tech", "query_id", "ts_utc", "anchor_utc", "rel_s",
                   *history_flags]].assign(record_kind="query_history", source_dataset="pqos_history.csv.gz")
    flags = pd.concat([campaigns, queries, histories], ignore_index=True)
    for col in set(campaign_flags+history_flags):
        flags[col] = flags[col].astype("boolean")
    return flags


def gate_results(m, s, q, joins, schema, matrix):
    critical_structural = (joins.extra_rows.ne(0).any() or joins.ambiguous_parent_rows.gt(0).any()
                           or schema.invalid_values.gt(0).any() or m.session_device_mismatch.any() or m.session_tech_mismatch.any())
    basic_joins = joins.loc[~joins["join"].isin(("measurement berth exposure", "measurements -> sites (exact ID)"))]
    critical_structural = critical_structural or basic_joins.unmatched_left_rows.gt(0).any() or m.serving_site_status.eq("unresolved").any()
    time_failure = not m.in_recorded_window.all() or s.recorded_window_seconds.le(0).any()
    session_failure = (~s.status.eq("held_out") & ~s.availability_session_eligible).any()
    actual_holdout_overlap = q.session_id.isin(m.session_id).any()
    wrong_development = (m.pqos_development_sample_eligible &
                         (m.heldout_device_time_embargo | m.held_out_record)).any()
    cutoff_failure = actual_holdout_overlap or wrong_development or not q.heldout_inference_eligible.all()
    fine = matrix.loc[matrix.level.eq("C"), "classification"]
    weak = fine.ne("CONDITIONALLY_COMPARABLE").sum()
    entries = [
        ("G1", "Source integrity", "PASS", "Archive and eight input datasets verified against baseline and source inventory.", "data_inventory.csv"),
        ("G2", "Structural and referential integrity", "FAIL" if critical_structural else "PASS_WITH_WARNINGS",
         "Row-conserving joins; exact repeats flagged; generic Wi-Fi AP has no exact site identifier.", "referential_integrity.csv; join_audit.csv"),
        ("G3", "Temporal integrity", "FAIL" if time_failure else "PASS_WITH_WARNINGS",
         "UTC and half-open campaign bounds checked; cross-session same-device timestamp overlap remains.", "temporal_integrity.csv"),
        ("G4", "Session integrity", "FAIL" if session_failure else "PASS_WITH_WARNINGS",
         "Abort event is known, remainder after early termination is unobserved, held-out end remains null.", "session_integrity.csv"),
        ("G5", "Measurement validity", "PASS_WITH_WARNINGS",
         "KPI eligibility is field-specific; OWD, UL magnitude and coordinates have distinct treatments.", "measurement_quality.csv"),
        ("G6", "Campaign coverage", "PASS_WITH_WARNINGS", "Four technologies and three device types covered; realised exposures unequal.", "campaign_coverage.csv; campaign_imbalance.csv"),
        ("G7", "Technology comparability", "PASS_WITH_WARNINGS", f"{weak}/{len(fine)} fine pair rows lack adequate shared support under the locked rule.",
         "comparability_matrix.csv; common_support.csv"),
        ("G7", "Fine comparisons lacking adequate support", "INSUFFICIENT_EVIDENCE" if weak else "NOT_APPLICABLE",
         "Fine comparisons require both arms to satisfy the locked coverage rule.", "comparability_matrix.csv"),
        ("G8", "Held-out isolation and leakage controls", "FAIL" if cutoff_failure else "PASS_WITH_WARNINGS",
         "Session and query contracts checked. Device-time overlap is guarded; future split validation still needed.", "temporal_integrity.csv; data/audited/analysis_eligibility.parquet"),
        ("G9", "Task 2 observed RTT and session exposure", "PASS_WITH_WARNINGS",
         "Observed estimands may proceed if approved; post-termination telemetry absent.", "tail_evidence_readiness.csv; session_integrity.csv"),
        ("G9", "Requested extreme-tail assurance", "INSUFFICIENT_EVIDENCE",
         "Raw counts are not independent exposures, and rare-event sufficiency has not been demonstrated.", "tail_evidence_readiness.csv"),
        ("G9", "UL throughput and availability", "PASS_WITH_WARNINGS",
         "Strict UL and disputed-exposure treatments are specified. Unconditional estimates have unresolved scale risk.", "measurement_quality.csv"),
        ("G9", "Task 3 candidate preparation", "FAIL" if cutoff_failure else "PASS_WITH_WARNINGS",
         "Eligibility is sample-level only. Chronological window/label construction remains downstream.", "data/audited/analysis_eligibility.parquet"),
        ("G10", "Reproducibility", "PASS", "Independent raw CSV/SQLite reconciliation and staged evidence manifest validation.", "artifact_manifest.csv"),
    ]
    return pd.DataFrame(entries, columns=["gate_id", "scope", "status", "reason", "evidence"])


def write_report(path, m, s, q, h, imbalance, matrix, tail, gates, issues, verified):
    chronological = m.loc[m.grid_eligible, "ts_local"]
    fine = matrix.loc[matrix.level.eq("C")]
    broad = matrix.loc[matrix.level.eq("B")]
    weak = fine.loc[fine.classification.ne("CONDITIONALLY_COMPARABLE")]
    expected = tail.expected_upper_tail_rows
    agv_expected = tail.loc[tail.device_type.eq("agv"), "expected_upper_tail_rows"]
    conservative = m.heldout_device_time_embargo & m.grid_eligible
    footprints = q.loc[q.heldout_inference_eligible, "session_id"].nunique()
    suspect = m.loc[m.ul_magnitude_suspect, "ul_mbps"]
    observed_sessions = int(s.observed_sample_seconds.gt(0).sum())
    abort = s.loc[s.status.eq("aborted")]
    dev = m.loc[m.descriptive_eligible & m.tech.eq("NR_SA") & m.device_type.eq("quay_crane")]
    quality_overall = "/".join(f"{r.tech} {r.aborts}/{r.sessions}" for r in imbalance.loc[imbalance.device_type.eq("all")].itertuples())
    statuses = ", ".join(f"{name} {count}" for name, count in sorted(fine.classification.value_counts().items()))
    lines = [
        "# Task 1 data audit report", "",
        "**Task 1 audit.** This audit profiles the synthetic campaign, records issues and classifies the comparisons that its design supports. Task 2 and Task 3 build on this audited layer under their own eligibility, comparison and validation rules.", "",
        "## Campaign profile", "",
        f"The measurement file contains **{len(m):,} rows** and **{int(m.grid_eligible.sum()):,} distinct linked session-seconds** from {m.device_id.nunique()} devices in {m.tech.nunique()} technology arms, from {chronological.min()} to {chronological.max()} local time (UTC+7). There are **{len(s):,} sessions**, including {verified['completed']} completed, {verified['aborted']} aborted and {verified['held_out']} held out. Measurements cover {observed_sessions} of {int(s.status.ne('held_out').sum())} non-held-out sessions. Profile tables cover device, site label, region, date, six-hour band, ship proxy, mobility proxy and session status. Held-out histories are scoped to inference. [Inventory](../outputs/task1/data_inventory.csv) · [Coverage](../outputs/task1/campaign_coverage.csv) · [Session evidence](../outputs/task1/session_integrity.csv)", "",
        "## Observed measurement and design findings", "",
        f"- **Repeated records.** {int(m.exact_duplicate_extra.sum()):,} extra exact copies and {int(m.candidate_key_conflict.sum()):,} conflicting key rows. Only one representative is eligible per identical session-second. The canonical table retains all source records. {int(m.coincident_device_second.sum()):,} session-second rows coincide on device/time across sessions, including {int(m.coincident_same_tech_device_second.sum()):,} in same-technology coincidences. Distinct session IDs remain intact. [Referential integrity](../outputs/task1/referential_integrity.csv) · [Temporal integrity](../outputs/task1/temporal_integrity.csv)",
        f"- **KPI validity.** {int(m.negative_owd.sum()):,} negative one-way delays are physically invalid. {len(suspect):,} UL rows exceed the 500 Mbps audit screen, including {int(suspect.mod(1).eq(0).sum()):,} whole-number values. Possible mixed units remain unconfirmed. {int(m.observed_zero_ul.sum()):,} zero UL records remain observations with an ambiguous outage interpretation. Positive high RTT is retained. [Measurement quality](../outputs/task1/measurement_quality.csv)",
        f"- **Location and site identity.** {int(m.at_coordinate_origin.sum()):,} origin rows are flagged and removed only from context-based denominators. {int(m.serving_site_status.eq('wifi_ap_aggregated').sum()):,} Wi-Fi rows use a generic AP label. Per-AP handover and serving-site matches are unsupported. Berth presence is a UTC interval and quay-span proxy. [Join audit](../outputs/task1/join_audit.csv) · [Coverage](../outputs/task1/campaign_coverage.csv)",
        f"- **Abort and missingness.** Observed aborted/non-held-out counts are {quality_overall}. Abort events occurred on {abort.device_type.nunique()} device type ({', '.join(sorted(abort.device_type.unique()))}). The recorded half-open windows contain {int(s.missing_within_recorded_seconds.sum()):,} unobserved seconds after key reconciliation. Under the nominal 600-second plan, **{int(s.post_abort_unobserved_nominal_seconds.sum()):,} further seconds** are unobserved after abort. These sessions supplied {int(abort.observed_sample_seconds.sum()):,} recorded seconds before the endpoint. Their last recorded samples include {int(abort.last_observed_ul_mbps.eq(0).sum())} zero-UL readings and {int(abort.last_observed_pkt_loss_pct.eq(100).sum())} full-packet-loss readings. The session status supplies evidence of link loss and the exact outage timing remains unknown. [Session evidence](../outputs/task1/session_integrity.csv) · [Imbalance](../outputs/task1/campaign_imbalance.csv)",
        f"- **Held-out queries.** {len(q):,} queries and {len(h):,} history rows are supplied across {q.session_id.nunique()} held-out sessions. {int(q.heldout_inference_eligible.sum()):,} queries across {footprints} sessions meet the audited input contract. {int((m.observed_in_heldout_device_time & m.grid_eligible).sum()):,} recorded campaign session-seconds intersect exact held-out device times, with {int((m.observed_in_heldout_link_time & m.grid_eligible).sum()):,} on the same technology. The conservative guard covers {int(conservative.sum()):,} campaign session-seconds. The NR_SA quay-crane development population has {int(dev.pqos_development_sample_eligible.sum()):,} sample-eligible seconds before anchor and label construction, with {int(dev.ul_magnitude_suspect.sum()):,} UL magnitude flags and {int(dev.negative_owd.sum()):,} negative OWD flags in that population. [Temporal integrity](../outputs/task1/temporal_integrity.csv) · [Eligibility layer](../data/audited/analysis_eligibility.parquet)",
        "", "The issue register separates observations from possible causes and gives row and session counts, units of analysis, treatments and downstream consequences. [Issue register](../outputs/task1/data_issue_register.csv)", "",
        "## Comparability and tail evidence", "",
        f"Level A permits observed-campaign descriptions across all {len(fine)} device-type/pair combinations. Level B has {int(broad.classification.eq('CONDITIONALLY_COMPARABLE').sum())}/{len(broad)} conditional contrasts in coarse shared shift/zone/ship strata. Level C applies the same-device, same-local-date and 300 m along-quay criteria. Its results are **{statuses}**. Campaign scheduling, simultaneous sessions, unmeasured network load and probe configuration prevent causal interpretation. Matched strata describe only retained exposure. [Comparison matrix](../outputs/task1/comparability_matrix.csv) · [Per-stratum support](../outputs/task1/common_support.csv)", "",
    ]
    if len(weak):
        lines.extend(["Fine comparisons without adequate support include:", ""])
        lines.extend(f"- {r.device_type} {r.tech_a} / {r.tech_b}: {r.classification}, {r.support_share_a:.1%} and {r.support_share_b:.1%} retained."
                     for r in weak.itertuples())
        lines.append("")
    lines.extend([
        f"Nominal expected observations above the requested RTT percentiles range from **{expected.min():.2f} to {expected.max():.2f} per cell**, with only {agv_expected.min():.2f}–{agv_expected.max():.2f} at the AGV 99.99th percentile. Cells have {tail.sessions_with_eligible_rtt.min()}–{tail.sessions_with_eligible_rtt.max()} sessions containing admissible RTT. Pooled, within-session centered lag-1 correlations range from {tail.pooled_centered_lag1_rtt_correlation.min():.2f} to {tail.pooled_centered_lag1_rtt_correlation.max():.2f}. Overlapping exposure and termination limit effective sample size. Resampling cannot produce evidence of an unobserved rare event. [Tail evidence readiness](../outputs/task1/tail_evidence_readiness.csv)", "",
        "## Gates and handoff", "",
        f"The audit produced {len(issues)} issue entries and {len(gates)} purpose-specific results across G1–G10. Source integrity and reproducibility checks pass. Fine comparisons outside support and extreme-tail assurance remain unresolved. The data layer supports Task 2 with explicit eligibility, comparison and denominator policies and Task 3 with leakage-controlled labels and chronological validation. [Gates](../outputs/task1/quality_gate_results.csv) · [Downstream policy](TASK1_DOWNSTREAM_DATA_POLICY.md)", "",
        "## Audit figures", "",
        "[Device and technology](../outputs/task1/figures/device_technology_coverage.png) · "
        "[Temporal and spatial coverage](../outputs/task1/figures/temporal_spatial_coverage.png) · "
        "[Session terminations](../outputs/task1/figures/session_termination.png) · "
        "[KPI validity](../outputs/task1/figures/measurement_validity_by_technology.png) · "
        "[Common support](../outputs/task1/figures/common_support.png)", "",
        "The reproduction command and independent checks are documented in the [repository README](../README.md).", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def write_frame(frame, path):
    if path.suffix == ".parquet":
        frame.to_parquet(path, engine="pyarrow", compression="zstd", index=False)
        if pq.ParquetFile(path).metadata.num_rows != len(frame):
            raise ValueError(f"Parquet row count mismatch for {path.name}")
    else:
        frame.to_csv(path, index=False, lineterminator="\n")


def build(stage, extracted, source_receipts, policy, independent):
    os.environ["MPLCONFIGDIR"] = str(stage.parent / "mpl-cache")
    os.environ["MPLBACKEND"] = "Agg"
    from src.task1_reporting import (issue_register, plot_audit, referential_tables, tail_readiness)

    for directory in (OUT / "figures", DATA, Path("docs")):
        (stage/directory).mkdir(parents=True, exist_ok=True)
    frames, inventory, schema = read_datasets(extracted, source_receipts, policy["local_utc_offset_hours"])
    structure = structure_checks(frames)
    m, s, q, h, joins = prepare(frames, policy)
    s["heldout_query_count"] = s.session_id.map(q.session_id.value_counts()).fillna(0).astype("int64")
    temporal = temporal_audit(m, s, q, h, frames["ship_calls.csv"])
    add_sequence_diagnostics(m, policy)
    occupied = m.loc[m.descriptive_eligible].sort_values(["session_id", "ts_utc"])
    endpoints = occupied.groupby("session_id").tail(1).set_index("session_id")
    s = s.join(endpoints[["ul_mbps", "rtt_ms", "pkt_loss_pct"]].add_prefix("last_observed_"), on="session_id")
    for column in ("observed_zero_ul", "observed_full_packet_loss", "throughput_eligible", "latency_eligible"):
        values = occupied.groupby("session_id")[column].sum()
        s[column + "_seconds"] = s.session_id.map(values).fillna(0).astype("int64")
    coverage, imbalance = coverage_tables(m, s, policy)
    matrix, support = common_support(m, policy["comparison"])
    tail = tail_readiness(m, s, frames["requirements.csv"], policy)
    issues = issue_register(m, s, q, h, coverage, matrix, tail)
    verified = verify_counts(independent, m, s, q, h)
    referential = referential_tables(m, s, q, h, joins, frames["ship_calls.csv"])
    referential = pd.concat([structure, referential], ignore_index=True)
    gates = gate_results(m, s, q, joins, schema, matrix)
    tables = {
        "data_inventory": inventory, "schema_validation": schema, "referential_integrity": referential,
        "join_audit": joins, "temporal_integrity": temporal, "session_integrity": s,
        "measurement_quality": measurement_diagnostics(m, h), "campaign_coverage": coverage,
        "campaign_imbalance": imbalance, "common_support": support, "comparability_matrix": matrix,
        "data_issue_register": issues, "quality_gate_results": gates, "tail_evidence_readiness": tail,
    }
    for name, data in tables.items():
        write_frame(data, stage/OUT/f"{name}.csv")
    for name, data in (("audited_measurements", m), ("audited_sessions", s), ("analysis_eligibility", eligibility_table(m, q, h))):
        write_frame(data, stage/DATA/f"{name}.parquet")
    plot_audit(stage/OUT/"figures", m, imbalance, coverage, matrix)
    write_report(stage/REPORT, m, s, q, h, imbalance, matrix, tail, gates, issues, verified)
    return verified


def artifact_hashes(stage):
    return {str(path.relative_to(stage).as_posix()): sha256_file(path)
            for path in sorted(stage.rglob("*")) if path.is_file() and path != stage/MANIFEST}


def build_manifest(stage, archive, extracted, source_receipts):
    packages = {name: importlib.metadata.version(name) for name in ("pandas", "numpy", "pyarrow", "matplotlib", "PyYAML")}
    versions = json.dumps({"python": platform.python_version(), **packages}, sort_keys=True)
    files = [(path, "generated") for path in artifact_hashes(stage)]
    files += [(archive.relative_to(ROOT).as_posix(), "raw_archive")]
    files += [(str((extracted/row["filename"]).relative_to(ROOT).as_posix()), "raw_member") for row in source_receipts]
    files += [(path.as_posix(), "implementation") for path in CODE]
    files += [(f"docs/{name}.md", "audit_policy") for name in (
        "TASK1_DOWNSTREAM_DATA_POLICY", "TASK1_LEGACY_REUSE_LEDGER", "TASK1_REQUIREMENTS_COVERAGE")]
    with (stage/MANIFEST).open("x", newline="", encoding="utf-8") as handle:
        rows = csv.writer(handle, lineterminator="\n")
        rows.writerow(["path", "kind", "bytes", "sha256", "producer_versions"])
        for relative, kind in sorted(files):
            file = (stage if kind == "generated" else ROOT)/relative
            rows.writerow([relative, kind, file.stat().st_size, sha256_file(file), versions])
    with (stage/MANIFEST).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            file = (stage if row["kind"] == "generated" else ROOT)/row["path"]
            if file.stat().st_size != int(row["bytes"]) or sha256_file(file) != row["sha256"]:
                raise ValueError(f"Manifest mismatch for {row['path']}")


def publish(stage):
    files = sorted(path.relative_to(stage) for path in stage.rglob("*") if path.is_file())
    for relative in [path for path in files if path != MANIFEST] + [MANIFEST]:
        target = ROOT/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.resolve().is_relative_to(ROOT):
            raise ValueError(f"Output target leaves workspace: {relative}")
        # A new sibling inherits the workspace ACL. Moving directly from a private
        # TemporaryDirectory would keep its Windows owner-only access on the product.
        sibling = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
        with sibling.open("xb") as writer:
            try:
                with (stage/relative).open("rb") as reader:
                    shutil.copyfileobj(reader, writer)
            except BaseException:
                writer.close()
                sibling.unlink()
                raise
        try:
            if sha256_file(sibling) != sha256_file(stage/relative):
                raise ValueError(f"Publish copy changed {relative}")
            os.replace(sibling, target)
        finally:
            sibling.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-repeat", action="store_true", help="Build twice in clean staging directories and compare SHA-256.")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT/"configs/project.yaml").read_text(encoding="utf-8"))
    policy = yaml.safe_load((ROOT/"configs/task1.yaml").read_text(encoding="utf-8"))
    archive, extracted = (ROOT/config["source"][key] for key in ("archive", "extracted_root"))
    if policy["expected_sample_seconds"] != 1:
        raise ValueError("This audit models the supplied nominal one-second grid")
    expected = config["source"]["archive_sha256"]
    receipts = verify_source(archive, extracted, expected)
    independent = independent_counts(extracted/PART, policy)
    (ROOT/"outputs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/"outputs", prefix=".task1-stage-") as scratch:
        stage = Path(scratch)/"first"
        verified = build(stage, extracted, receipts, policy, independent)
        build_manifest(stage, archive, extracted, receipts)
        if args.verify_repeat:
            repeat = Path(scratch)/"repeat"
            build(repeat, extracted, receipts, policy, independent)
            build_manifest(repeat, archive, extracted, receipts)
            if artifact_hashes(stage) != artifact_hashes(repeat) or sha256_file(stage/MANIFEST) != sha256_file(repeat/MANIFEST):
                raise ValueError("Repeat build is not byte-identical")
            print("Repeat build: byte-identical CSV, Parquet, PNG, report and manifest")
        if verify_source(archive, extracted, expected) != receipts:
            raise ValueError("Source inputs changed during Task 1")
        publish(stage)
    print("Independent CSV/SQLite checks:", json.dumps(verified, sort_keys=True))
    print("Task 1 audit published to", ROOT/OUT)


if __name__ == "__main__":
    main()
