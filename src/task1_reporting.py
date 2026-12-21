"""Task 1 evidence tables, issue register and diagnostic figures."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.task1_data import DEVICE_TYPES, TECH


def tail_readiness(m, s, requirements, policy):
    out = []
    approved = m.loc[m.latency_eligible].sort_values(["session_id", "ts_utc"]).copy()
    session = approved.groupby("session_id")
    within_session = approved.rtt_ms - session.rtt_ms.transform("mean")
    approved["centered"] = within_session
    approved["lag1"] = approved.groupby("session_id").centered.shift().where(session.ts_utc.diff().dt.total_seconds().eq(1))
    pcts = requirements.set_index("device_type").rtt_percentile
    for kind in DEVICE_TYPES:
        for tech in TECH:
            sample = approved.loc[approved.tech.eq(tech) & approved.device_type.eq(kind)]
            scope = s.loc[s.tech.eq(tech) & s.device_type.eq(kind) & s.status.ne("held_out")]
            n = len(sample)
            percentile = float(pcts[kind])
            expected = n * (100 - percentile) / 100
            pairs = sample.lag1.notna()
            rho = sample.loc[pairs, "centered"].corr(sample.loc[pairs, "lag1"]) if pairs.sum() > 2 else math.nan
            out.append(dict(device_type=kind, tech=tech, required_percentile=percentile,
                            eligible_rtt_observations=n, sessions_with_eligible_rtt=sample.session_id.nunique(),
                            campaign_sessions=len(scope), unique_devices=sample.device_id.nunique(),
                            local_days=sample.local_date.nunique(), expected_upper_tail_rows=expected,
                            empirical_step_percentage_points=100/n if n else None,
                            within_session_contiguous_pairs=int(pairs.sum()), pooled_centered_lag1_rtt_correlation=rho,
                            aborted_sessions=int(scope.status.eq("aborted").sum()),
                            observed_rtt_rows_in_aborted_sessions=int(sample.status.eq("aborted").sum()),
                            nominal_unobserved_post_abort_seconds=int(scope.post_abort_unobserved_nominal_seconds.sum()),
                            resolution_diagnostic=("LESS_THAN_ONE_EXPECTED_TAIL_ROW" if expected < policy["tail"]["min_expected_tail_rows_diagnostic"]
                                                   else "AT_LEAST_ONE_EXPECTED_TAIL_ROW"),
                            independence="Session count is a cluster count; independence across sessions not established",
                            limitation="Valid observed RTT only; informative truncation and correlated 1 Hz samples limit inference"))
    return pd.DataFrame(out)


def referential_tables(m, s, q, h, joins, calls):
    referential = []
    for join in joins.itertuples(index=False):
        referential.append(dict(dataset=join.join, check="unmatched_join_rows", affected_count=join.unmatched_left_rows,
                                denominator=join.left_rows, grain="rows", note=join.unmatched_key_examples))
    for name, frame, rules in (
        ("measurements", m, {"session_device_mismatch": m.session_device_mismatch,
                             "session_tech_mismatch": m.session_tech_mismatch,
                             "unexpected_serving": m.serving_site_status.eq("unresolved"),
                             "wifi_generic_serving": m.serving_site_status.eq("wifi_ap_aggregated")}),
        ("queries", q, {"device_session_mismatch": q.device_id.ne(q.session_device_id).fillna(True),
                       "not_nr_sa_heldout": ~(q.status.eq("held_out") & q.tech.eq("NR_SA")).fillna(False),
                       "not_quay_crane": ~q.device_type.eq("quay_crane").fillna(False)}),
        ("history", h, {"query_identity_mismatch": h.identity_mismatch,
                       "non_macro_serving": ~h.site_kind.eq("public macro (LTE B3 + NR n78)").fillna(False)}),
        ("ship_calls", calls, {"invalid_time_or_span":
          ~(calls.berth_start_utc_normalized.lt(calls.berth_end_utc_normalized)
            & calls.quay_x_from_m.le(calls.quay_x_to_m)).fillna(False)}),
    ):
        for check, mask in rules.items():
            referential.append(dict(dataset=name, check=check, affected_count=int(mask.sum()), denominator=len(frame),
                                    grain="rows", note="Expected exact match unless described as a proxy"))
    return pd.DataFrame(referential)


def issue_register(m, s, q, h, coverage, matrix, tail):
    rows = []
    def add(category, dataset, field, entity, description, evidence, row_count, session_count,
            denominator, cause, certainty, severity, treatment, justification, impact2, impact3,
            risk, status, denominator_grain="source rows"):
        rows.append(dict(issue_id=f"T1-{len(rows)+1:02d}", issue_category=category, source_dataset=dataset,
                         affected_variable=field, affected_entity=entity, issue_description=description,
                         evidence_reference=evidence, affected_row_count=row_count, affected_session_count=session_count,
                         denominator=denominator, denominator_grain=denominator_grain,
                         affected_percentage=round(100*row_count/denominator, 6) if denominator else None,
                         likely_cause=cause, cause_certainty=certainty, severity=severity, treatment=treatment,
                         treatment_justification=justification, task2_impact=impact2, task3_impact=impact3, residual_risk=risk,
                         resolution_status=status))
    n = len(m)
    def measurement(mask, category, field, entity, description, evidence, cause, certainty, severity,
                    treatment, justification, impact2, impact3, risk, status):
        add(category, "measurements.csv.gz", field, entity, description, evidence, int(mask.sum()),
            m.loc[mask, "session_id"].nunique(), n, cause, certainty, severity, treatment, justification,
            impact2, impact3, risk, status)

    measurement(m.exact_duplicate_extra, "structural", "session_id,ts_local", "campaign records",
        "Exact duplicate records inflate row-weighted summaries.",
        "outputs/task1/referential_integrity.csv exact_duplicate_extra_rows",
        "Repeated identical source lines; ingestion reason undocumented", "OBSERVED_PATTERN", "HIGH",
        "Retain all records; count one presence marker per session-second.", "Exact payload is repeated at the candidate key.",
        "Use representative observation counts.", "Keep repeating copies out of development.", "Source cause unverified.", "CONTROLLED")
    if m.candidate_key_conflict.any():
        measurement(m.candidate_key_conflict, "structural", "session_id,ts_local", "campaign records",
            "Multiple payloads share a candidate key.", "outputs/task1/referential_integrity.csv conflicting_key_participant_rows",
            "Unresolved competing payloads", "UNKNOWN", "HIGH", "Keep all payloads and exclude from numerical eligibility.",
            "No authoritative version.", "Keep grid presence but flag unreliable values.", "Do not label or use affected values.",
            "Repair requires source clarification.", "OPEN")
    measurement(m.negative_owd, "measurement", "owd_ul_ms", "all affected technologies",
        "Negative one-way delay violates the physical time definition.",
        "outputs/task1/measurement_quality.csv owd_negative", "Clock offset or measurement/encoding issue",
        "HYPOTHESIS", "HIGH", "Flag as invalid OWD and retain raw values. Keep separately valid RTT.",
        "A one-way travel time cannot be negative.", "Use validated RTT; do not substitute OWD.",
        "Exclude negative OWD values and test shift before using any OWD features.",
        "Positive OWD may also contain systematic timing error.", "OPEN")
    measurement(m.ul_magnitude_suspect, "measurement", "ul_mbps", "all affected technologies",
        "Positive UL has a high-magnitude regime requiring unit review.",
        "outputs/task1/measurement_quality.csv ul_magnitude_suspect and ul_suspect_whole_number",
        "Possible mixed unit representation; no authoritative conversion supplied", "HYPOTHESIS", "HIGH",
        "Keep raw; quarantine values above the documented audit screen from strict UL eligibility; compare as-recorded and unresolved bounds.",
        "Screen isolates a magnitude anomaly without converting units or deleting campaign records.",
        "UL time-availability may be selection-sensitive; disputed seconds remain in denominator scenarios.",
        "Training and held-out inputs may have different scales.", "Units for suspect observations and cutoff adequacy unverified.", "OPEN")
    measurement(m.at_coordinate_origin, "measurement", "x_m,y_m", "campaign positions at (0,0)",
        "An exact origin coordinate is present in an otherwise structured trajectory.",
        "outputs/task1/measurement_quality.csv coordinate_origin and one_second_position_step_high",
        "Possible placeholder or location artefact; origin is not geometrically impossible", "HYPOTHESIS", "MEDIUM",
        "Keep telemetry, label location unknown for the primary comparison; review as-recorded spatial sensitivity.",
        "Ship or location classification would be fragile.", "Exclude from spatial strata only.",
        "Mask location; retain other eligible features.", "Survey boundary and default encoding unavailable.", "OPEN")
    measurement(m.position_step_high, "measurement", "x_m,y_m", "contiguous recorded positions",
        "Some adjacent reported positions are separated by over 100 m in one second.",
        "outputs/task1/measurement_quality.csv one_second_position_step_high and high_step_touches_coordinate_origin",
        "Origin encoding or synthetic positional discontinuity", "HYPOTHESIS", "MEDIUM",
        "Flag large steps; keep endpoint telemetry; do not infer mobility between these positions.",
        "No verified velocity limit or corrected coordinates were supplied.",
        "Evaluate location sensitivity, especially near a stratum boundary.",
        "Do not derive a speed feature from flagged steps.", "True trajectory and clock alignment unavailable.", "OPEN")
    measurement(m.serving_site_status.eq("wifi_ap_aggregated"), "referential", "serving", "WIFI6",
        "Wi-Fi records use the aggregate AP identifier while the site register lists individual APs.",
        "outputs/task1/join_audit.csv measurements -> sites (exact ID); outputs/task1/measurement_quality.csv wifi_serving_name_aggregated",
        "Aggregate serving label in the source", "OBSERVED_ENCODING", "MEDIUM",
        "Preserve AP as unknown individual ID; never substitute a nearest AP as an observed association.",
        "Exact site match is unavailable.", "No AP-specific link or roaming comparison.",
        "Wi-Fi is outside the official predictive cohort.", "Wi-Fi transitions unobservable.", "OPEN")
    measurement(m.rsrp_not_validated_for_wifi, "measurement", "rsrp_dbm", "WIFI6",
        "Wi-Fi records contain values in a radio field labelled RSRP.",
        "outputs/task1/measurement_quality.csv WIFI6 rsrp_dbm profile and applicability",
        "Measurement or generator convention unprovided", "UNKNOWN", "MEDIUM",
        "Keep values; avoid cross-technology RSRP comparison.", "Wi-Fi measurement semantics and calibration are undocumented.",
        "Use geometry and network-specific measurements.", "Radio field interpretation should be NR_SA-specific.",
        "Radio metrics could differ by measurement method.", "OPEN")
    measurement(m.observed_zero_ul, "measurement", "ul_mbps", "WIFI6",
        "Recorded zero uplink throughput is distinct from missing telemetry.",
        "outputs/task1/measurement_quality.csv ul_zero",
        "Could be a real stall or source encoding", "HYPOTHESIS", "MEDIUM", "Retain zero as recorded UL; do not infer a link outage.",
        "There is a timestamped telemetry record.", "Include valid zero throughput in observed UL exposure.",
        "Zeros are not in the supplied NR_SA campaign cohort by this check.", "Probe method undocumented.", "CONTROLLED")
    measurement(m.high_rtt_diagnostic, "measurement", "rtt_ms", "recorded high RTT",
        "High RTT values are present above the audit display screen.",
        "outputs/task1/measurement_quality.csv rtt_high_diagnostic", "Potential genuine degradation",
        "UNKNOWN", "INFORMATIONAL", "Retain positive finite RTT.", "The diagnostic screen is not a service threshold.",
        "Tail evidence requires these records.", "Keep eligible history extremes.", "RTT probe semantics unavailable.", "RETAINED")
    measurement(m.coincident_device_second, "design", "device_id,ts_utc", "overlapping campaign sessions",
        "Same-device timestamps recur across distinct sessions, including same-technology instances.",
        "outputs/task1/temporal_integrity.csv coincident_cross_session_device_second_rows and same-tech companion",
        "Concurrent sessions or scheduling/synthetic generator overlap", "HYPOTHESIS", "HIGH",
        "Retain distinct session IDs; use device/day groupings and inspect overlaps before exposure weighting.",
        "Rows represent distinct test sessions and are not exact key duplicates.",
        "Do not treat concurrent exposures or sessions as independent.", "Group shared device-time footprints when splitting.",
        "Operating concurrency and sample provenance unverified.", "OPEN")
    observed = int(s.observed_sample_seconds.sum())
    ab = s.status.eq("aborted")
    add("design", "sessions.csv", "status,end_local", "non-held-out sessions",
        "Link-loss termination truncates some session observation windows.",
        "outputs/task1/session_integrity.csv link_loss_reported_at_session_level and post_abort_unobserved_nominal_seconds",
        int(ab.sum()), int(ab.sum()), int(s.status.ne("held_out").sum()), "Link loss as defined in the brief",
        "DOCUMENTED", "HIGH", "Keep failed sessions and separate recorded exposure from nominal unobserved remainder.",
        "Session event is recorded; exact duration of outage is unknown.",
        "Show observed and loss-sensitive denominator policies.", "Aborted session end may bound a positive event; post-end samples unknown.",
        "No post-termination telemetry or independent loss event times.", "OPEN", "non-held-out session rows")
    held = s.status.eq("held_out")
    add("holdout", "sessions.csv", "end_local", "held-out sessions",
        "Held-out end times and outcomes are absent.",
        "outputs/task1/temporal_integrity.csv heldout_missing_end; outputs/task1/session_integrity.csv",
        int((held & s.end_utc.isna()).sum()), int(held.sum()), int(held.sum()), "Holdout construction",
        "OBSERVED_PATTERN", "MEDIUM", "Keep end null and quarantine held-out sessions for inference.",
        "Nominal guard is a separate scheduling assumption.", "Exclude from known-duration and link-loss main denominators.",
        "Score histories only; no held-out outcome reconstruction.", "Actual session end unavailable.", "CONTROLLED", "held-out session rows")
    add("holdout", "pqos_queries.csv", "session_id", "held-out roster",
        "Some held-out roster sessions have no supplied query.", "outputs/task1/session_integrity.csv heldout_query_count",
        int((held & s.heldout_query_count.eq(0)).sum()), int((held & s.heldout_query_count.eq(0)).sum()), int(held.sum()),
        "Eligibility or query construction not documented for these sessions", "UNKNOWN", "LOW",
        "Keep held-out roster intact; target all supplied query IDs only.", "The query list defines inference scope.",
        "Held sessions stay out of the campaign denominator.", "No scoring requests for unqueried sessions.",
        "Reasons for absence are unavailable.", "CONTROLLED", "held-out session rows")
    measurement(m.observed_in_heldout_device_time & m.grid_eligible, "holdout", "device_id,ts_utc",
        "campaign and held-out histories", "Device timestamps coincide across campaign and held-out history; session keys remain disjoint.",
        "outputs/task1/temporal_integrity.csv exact_heldout_device_second_overlap and same-tech companion",
        "Overlapping campaign scheduling", "OBSERVED_PATTERN", "HIGH",
        "Embargo same-device time spans for predictive development; keep exposure in Task 1 profiling.",
        "Prevents overlap even when technology differs.", "No change to recorded campaign exposure.",
        "Concrete overlap barred from development; split on session/time later.", "Held-out end is unknown; guard uses nominal window.", "CONTROLLED")
    anchor_days = q.t_query_local.str[:10].nunique()
    add("holdout", "pqos_queries.csv; pqos_history.csv.gz", "t_query_local,rel_s,ul_mbps", "NR_SA quay-crane query cohort",
        f"All supplied queries are healthy-link selections from {anchor_days} local dates.",
        "outputs/task1/data_inventory.csv; outputs/task1/temporal_integrity.csv healthy_window_breach",
        len(q), q.session_id.nunique(), len(q), "Official query construction", "DOCUMENTED", "MEDIUM",
        "Match the healthy-anchor rule when constructing development examples.",
        "The scoring cohort represents selected windows and lacks outcome labels.",
        "Keep query history out of pooled campaign estimates.", "Assess performance on independently labelled comparable healthy anchors.",
        "Coverage of future operating conditions is unknown.", "OPEN", "query rows")
    add("holdout", "pqos_history.csv.gz", "session_id,ts_utc", "held-out observation windows",
        "Separate queries reuse some underlying session seconds.",
        "outputs/task1/temporal_integrity.csv repeated_underlying_session_second and conflicting_underlying_session_second",
        int(h.repeated_underlying_session_second.sum()), h.loc[h.repeated_underlying_session_second, "session_id"].nunique(),
        len(h), "Overlapping rolling histories", "OBSERVED_PATTERN", "INFORMATIONAL", "Keep query-specific rows without pooling them as independent.",
        "Query anchors are distinct.", "Not in the feasibility cohort.", "Evaluate dependence by session/event; keep one prediction per query.",
        "Query-level performance will not equal event-level performance.", "RETAINED")
    scope = matrix.loc[matrix.level.eq("C")]
    weak = scope.classification.ne("CONDITIONALLY_COMPARABLE")
    add("design", "measurements.csv.gz; sessions.csv", "technology,device,location,time,ship context", "fine technology pairs",
        "Some fine comparisons have no or thin overlap under the locked rule.",
        "outputs/task1/comparability_matrix.csv level C and outputs/task1/common_support.csv",
        int(weak.sum()), None, len(scope), "Campaign exposures distributed unequally",
        "OBSERVED_PATTERN", "HIGH", "Publish comparison classes and full-arm/excluded footprints.",
        "Context imbalance limits comparison scope.", "Keep unsupported strata descriptive and name residual confounding.",
        "Avoid pooling technologies or generalizing to unobserved device/contexts.", "Observational confounding remains.", "OPEN",
        "level C comparison rows")
    full_share = m.loc[m.grid_eligible, "tech"].value_counts()
    add("design", "measurements.csv.gz; sessions.csv", "technology,device_type", "largest technology exposure",
        "Observation weighting differs across technologies and session/device profiles.",
        "outputs/task1/campaign_imbalance.csv and outputs/task1/campaign_coverage.csv",
        int(full_share.iloc[0]), s.loc[s.tech.eq(full_share.index[0]) & s.status.ne("held_out"), "session_id"].nunique(),
        observed, "Unequal realized scheduling and session duration", "OBSERVED_PATTERN", "MEDIUM",
        "Report session and observed-time denominators and stratified counts.",
        "The most-recorded arm otherwise dominates pooled summaries.", "Choose the estimand before averaging.",
        "Design chronological, device-aware validation.", "Assignment mechanism and load are unavailable.", "OPEN",
        "distinct campaign session-seconds")
    times = coverage.loc[coverage.level.eq("tech_day_shift")]
    missing = times.observed_seconds.eq(0)
    add("design", "measurements.csv.gz", "technology,local_date,shift_start_hour", "campaign calendar grid",
        "Some technology/date/shift combinations have no recorded exposure.",
        "outputs/task1/campaign_coverage.csv tech_day_shift and observed_seconds=0",
        int(missing.sum()), None, len(times), "Realized scheduling and exposure", "OBSERVED_PATTERN", "MEDIUM",
        "Materialize empty calendar cells and omit unsupported dates/shifts from fine contrasts.",
        "An empty calendar cell is coverage evidence, not an observed zero KPI.",
        "Avoid extrapolating performance into absent context.",
        "Preserve time-aware validation and document context coverage.", "Intent of the campaign schedule is unknown.", "OPEN",
        "technology × local date × six-hour shift bins")
    add("documentation", "measurements.csv.gz", "session_id", "measurements header",
        "README KPI column list omits the session_id present in the file.", "outputs/task1/schema_validation.csv source_discrepancy",
        n, m.session_id.nunique(), n, "Brief field list is incomplete", "OBSERVED", "LOW",
        "Keep the actual header and verify the session relationship.", "Physical schema supplies the join key.",
        "Use session-based exposure.", "Use session grouping for leakage checks.", "None for observed schema.", "CONTROLLED")
    add("design", "ship_calls.csv", "berth window and x span", "quayside ship-context inference",
        "Schedule-based berth exposure is a spatial and temporal proxy.",
        "outputs/task1/campaign_coverage.csv tech_ship and outputs/task1/join_audit.csv measurement berth exposure",
        int(m.zone.eq("quayside").sum()), m.loc[m.zone.eq("quayside"), "session_id"].nunique(), n,
        "Actual blockage and real-time publication timestamps were not supplied", "DOCUMENTED_LIMITATION", "MEDIUM",
        "Use only for retrospective context; treat occupancy overlap as a possible exposure.",
        "A valid schedule join does not establish obstruction.", "Report space/time proxy associations only.",
        "Keep retrospective ship attributes out of scoring without as-of evidence.",
        "Actual crane reach and radio obstruction remain unobserved.", "OPEN")
    agv = tail.loc[tail.device_type.eq("agv")]
    add("tail_support", "measurements.csv.gz", "rtt_ms", "AGV 99.99th-percentile cells",
        f"The AGV cells have {agv.expected_upper_tail_rows.min():.2f}–"
        f"{agv.expected_upper_tail_rows.max():.2f} nominal expected rows in the requested upper tail.",
        "outputs/task1/tail_evidence_readiness.csv resolution_diagnostic",
        len(agv), int(agv.sessions_with_eligible_rtt.sum()), len(agv), "Finite observations at extreme requested percentiles",
        "OBSERVED_SUPPORT", "HIGH", "Report nominal resolution, cluster counts and dependence without extrapolating.",
        "Expected tail count is sample-scale arithmetic, not independent event evidence.",
        "Cannot certify the tail solely from raw sample size or bootstrap.",
        "Do not use sparse RTT tail summaries as validation evidence.", "Rare events may be absent despite observing long sequences.", "OPEN",
        "AGV technology cells")
    return pd.DataFrame(rows)


def plot_audit(directory: Path, m, imbalance, coverage, matrix):
    plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    labels = ["LTE", "5G NSA", "5G SA", "Wi-Fi 6"]
    colors = ("#0D7190", "#7546A9", "#00846B", "#BB530F")
    def save(fig, name):
        fig.savefig(directory / name, bbox_inches="tight", metadata={"Software": "TEMIX Task 1"})
        plt.close(fig)

    grid = coverage.loc[coverage.level.eq("tech_device")].pivot(
        index="device_id", columns="tech", values="observed_seconds").reindex(columns=TECH).fillna(0)
    fig, ax = plt.subplots(figsize=(7, 5))
    image = ax.imshow(grid, cmap="Blues", aspect="auto")
    ax.set(xticks=range(4), xticklabels=labels, yticks=range(len(grid)), yticklabels=grid.index,
           title="Observed session-seconds by device and technology")
    fig.colorbar(image, ax=ax, label="Session-seconds")
    save(fig, "device_technology_coverage.png")

    days = coverage.loc[coverage.level.eq("tech_local_day")].pivot(
        index="local_date", columns="tech", values="observed_seconds").reindex(columns=TECH).fillna(0)
    spatial = coverage.loc[coverage.level.eq("tech_zone")].groupby(["tech", "zone"]).observed_seconds.sum().unstack().reindex(TECH).fillna(0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    days.plot(ax=a, color=colors, marker=".", legend=False)
    a.legend(labels, loc="upper left", fontsize=8)
    a.set(xlabel="Local date (UTC+7)", ylabel="Session-seconds", title="Temporal coverage")
    a.tick_params(axis="x", rotation=40, labelsize=8)
    (100*spatial.div(spatial.sum(axis=1), axis=0)).plot.bar(ax=b, stacked=True, color=("#D7833F","#197F77","#9AA4B2"))
    b.set(xlabel="", ylabel="Percent of reported exposure", title="Spatial coverage", xticklabels=labels)
    b.tick_params(axis="x", rotation=0)
    save(fig, "temporal_spatial_coverage.png")

    overall = imbalance.loc[imbalance.device_type.eq("all")].set_index("tech").reindex(TECH)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, overall.completed, color="#167D7F", label="Completed")
    ax.bar(labels, overall.aborts, bottom=overall.completed, color="#BD4F31", label="Link-loss termination")
    for i, row in enumerate(overall.itertuples()):
        ax.text(i, row.sessions + 3, f"{row.aborts}/{row.sessions}", ha="center")
    ax.set(ylabel="Non-held-out sessions", title="Terminations by technology", ylim=(0, overall.sessions.max() * 1.15))
    ax.legend(frameon=False)
    save(fig, "session_termination.png")

    anomalies = m.groupby("tech")[["negative_owd", "ul_magnitude_suspect", "at_coordinate_origin"]].mean().reindex(TECH)
    fig, ax = plt.subplots(figsize=(8, 4))
    (100*anomalies).plot.bar(ax=ax, color=("#245994","#BE531C","#787BA8"))
    ax.set(xlabel="", xticklabels=labels, ylabel="% of input record rows", title="KPI validity and coordinate flags")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(["Negative one-way delay", "UL magnitude flagged", "Coordinate origin"], frameon=False)
    save(fig, "measurement_validity_by_technology.png")

    fine = matrix.loc[matrix.level.eq("C")].copy()
    display_tech = dict(zip(TECH, labels))
    fine["pair"] = fine.tech_a.map(display_tech) + " / " + fine.tech_b.map(display_tech)
    fine["minimum_share"] = 100*fine[["support_share_a", "support_share_b"]].min(axis=1)
    heat = fine.pivot(index="device_type", columns="pair", values="minimum_share").reindex(DEVICE_TYPES)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    im = ax.imshow(heat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set(xticks=range(len(heat.columns)), xticklabels=heat.columns, yticks=range(len(heat)),
           yticklabels=["AGV", "Quay crane", "Yard crane"],
           title="Fine common support: smaller of the two retained exposure shares")
    ax.tick_params(axis="x", rotation=28)
    for i in range(len(heat)):
        for j in range(len(heat.columns)):
            value = heat.iloc[i,j]
            ax.text(j, i, f"{value:.1f}%", ha="center", va="center", color="white" if value>55 else "#102030")
    fig.colorbar(im, ax=ax, label="% of eligible observations")
    save(fig, "common_support.png")
