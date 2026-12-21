"""Campaign geometry, purpose-specific eligibility and common-support accounting."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from src.task1_data import (DEVICE_TYPES, KPI, TECH, attach, cutoff_flags,
                            gap_counts, heldout_embargo, session_windows)


def categories(conditions, labels, default):
    return np.select([value.fillna(False).to_numpy(dtype=bool) for value in conditions], labels, default)


def ship_matches(samples: pd.DataFrame, calls: pd.DataFrame) -> np.ndarray:
    """Count recorded berth calls at eligible quayside positions and UTC times."""
    hits = np.zeros(len(samples), dtype="int16")
    for call in calls.itertuples():
        mask = (samples.zone.eq("quayside") & samples.ts_utc.ge(call.berth_start_utc_normalized)
                & samples.ts_utc.lt(call.berth_end_utc_normalized)
                & samples.x_m.between(call.quay_x_from_m, call.quay_x_to_m))
        hits += mask.fillna(False).to_numpy(dtype="int16")
    return hits


def location_and_time(samples: pd.DataFrame, calls: pd.DataFrame, policy: dict) -> pd.DataFrame:
    samples["at_coordinate_origin"] = samples.x_m.eq(0) & samples.y_m.eq(0)
    samples["spatial_valid"] = (np.isfinite(samples.x_m) & np.isfinite(samples.y_m)
                                & ~samples.at_coordinate_origin).fillna(False)
    samples["zone"] = categories([~samples.spatial_valid, samples.y_m.lt(0).fillna(False),
                                  samples.y_m.le(policy["quayside_max_y_m"]).fillna(False)],
                                 ["unknown", "seaward", "quayside"], default="inland")
    samples["x_band_start_m"] = (np.floor(samples.x_m / policy["x_band_m"]) * policy["x_band_m"]).where(samples.spatial_valid).astype("Int64")
    samples["berth_calls_matching"] = ship_matches(samples, calls)
    samples["ship_exposure_proxy"] = categories(
        [samples.zone.eq("unknown"), ~samples.zone.eq("quayside"), samples.ts_utc.isna(), samples.berth_calls_matching.gt(0)],
        ["unknown", "not_applicable", "unknown", "present"], default="absent")
    local = samples.ts_utc + pd.Timedelta(hours=policy["local_utc_offset_hours"])
    samples["local_date"] = local.dt.strftime("%Y-%m-%d")
    samples["shift_start_hour"] = (local.dt.hour // policy["shift_hours"] * policy["shift_hours"]).astype("Int64")
    return samples


def kpi_flags(samples: pd.DataFrame, policy: dict):
    for col in KPI:
        samples[f"missing_or_nonfinite_{col}"] = (samples[col].isna() | ~np.isfinite(samples[col])).fillna(True)
    samples["ul_magnitude_suspect"] = samples.ul_mbps.gt(policy["ulp_suspect_mbps_above"]).fillna(False)
    samples["negative_ul"] = samples.ul_mbps.lt(0).fillna(False)
    samples["negative_dl"] = samples.dl_mbps.lt(0).fillna(False)
    samples["nonpositive_rtt"] = samples.rtt_ms.le(0).fillna(False)
    samples["negative_owd"] = samples.owd_ul_ms.lt(0).fillna(False)
    samples["owd_exceeds_rtt"] = samples.owd_ul_ms.gt(samples.rtt_ms).fillna(False)
    samples["loss_out_of_range"] = (~samples.pkt_loss_pct.between(0, 100) & samples.pkt_loss_pct.notna()).fillna(False)
    samples["observed_zero_ul"] = samples.ul_mbps.eq(0).fillna(False)
    samples["observed_full_packet_loss"] = samples.pkt_loss_pct.eq(100).fillna(False)
    samples["high_rtt_diagnostic"] = samples.rtt_ms.gt(policy["rtt_diagnostic_ms_above"]).fillna(False)
    samples["rsrp_not_validated_for_wifi"] = samples.tech.eq("WIFI6").fillna(False)
    for col in ("negative_ul", "negative_dl", "nonpositive_rtt", "negative_owd",
                "owd_exceeds_rtt", "loss_out_of_range"):
        samples[col] = samples[col].astype(bool)


def prepare(frames: dict, policy: dict):
    joins = []
    dev, sites, req = (frames[name] for name in ("devices.csv", "sites.csv", "requirements.csv"))
    dev = attach(dev, req, "device_type", {"source_row": "requirement_source_row"}, "devices -> requirements", joins)
    session = attach(frames["sessions.csv"], dev, "device_id", {"device_type": "device_type"}, "sessions -> devices", joins)
    session = session.rename(columns={"start_local_normalized": "start_utc", "end_local_normalized": "end_utc"})
    m = attach(frames["measurements.csv.gz"], session, "session_id",
               {"start_utc": "start_utc", "end_utc": "end_utc", "status": "status",
                "tech": "session_tech", "device_id": "session_device_id"},
               "measurements -> sessions", joins)
    m = attach(m, dev, "device_id", {"device_type": "device_type", "use_case": "use_case"}, "measurements -> devices", joins)
    m = attach(m, sites.rename(columns={"site_id": "serving"}), "serving",
               {"kind": "site_kind"}, "measurements -> sites (exact ID)", joins)
    m = m.rename(columns={"ts_local_normalized": "ts_utc"})
    m["serving_site_status"] = categories(
        [m.tech.eq("WIFI6") & m.serving.eq("AP"),
         (m.tech.eq("WIFI6") & m.site_kind.eq("Wi-Fi 6 private"))
         | (~m.tech.eq("WIFI6") & m.site_kind.eq("public macro (LTE B3 + NR n78)"))],
        ["wifi_ap_aggregated", "compatible_site_id"], default="unresolved")
    m["session_device_mismatch"] = m.session_device_id.notna() & m.device_id.ne(m.session_device_id).fillna(True)
    m["session_tech_mismatch"] = m.session_tech.notna() & m.tech.ne(m.session_tech).fillna(True)
    m["in_recorded_window"] = m.ts_utc.ge(m.start_utc) & m.ts_utc.lt(m.end_utc)
    m["held_out_record"] = m.status.eq("held_out").fillna(False)
    linked = (m.in_recorded_window & ~m.candidate_key_missing & ~m.session_device_mismatch
              & ~m.session_tech_mismatch & m.device_type.isin(DEVICE_TYPES) & m.tech.isin(TECH)
              & m.status.isin(("completed", "aborted")))
    # One presence marker per timestamp is enough to measure coverage, even with conflicting payloads.
    m["grid_eligible"] = False
    m.loc[m.loc[linked].drop_duplicates(["session_id", "ts_utc"]).index, "grid_eligible"] = True
    m["descriptive_eligible"] = m.grid_eligible & ~m.candidate_key_conflict
    m = location_and_time(m, frames["ship_calls.csv"], policy)
    spatial_rows = int(m.zone.eq("quayside").sum())
    joins.append(dict(join="measurement berth exposure", key="UTC interval [start,end) and quay x span",
                      expectation="many matches counted in place, no row expansion", left_rows=len(m),
                      right_rows=len(frames["ship_calls.csv"]), usable_right_rows=len(frames["ship_calls.csv"]),
                      output_rows=len(m), unmatched_left_rows=int(m.berth_calls_matching.eq(0).sum()),
                      unmatched_left_distinct_keys=pd.NA, unmatched_key_examples="No active spatial overlap, including non-quayside rows",
                      ambiguous_parent_rows=0, extra_rows=0, eligible_left_rows=spatial_rows))
    kpi_flags(m, policy)
    m["throughput_eligible"] = (m.descriptive_eligible & ~m.missing_or_nonfinite_ul_mbps
                                 & ~m.negative_ul & ~m.ul_magnitude_suspect)
    m["latency_eligible"] = m.descriptive_eligible & ~m.missing_or_nonfinite_rtt_ms & ~m.nonpositive_rtt
    m["availability_observation_eligible"] = m.descriptive_eligible & ~m.missing_or_nonfinite_pkt_loss_pct & ~m.loss_out_of_range
    m["fair_comparison_context_eligible"] = m.descriptive_eligible & m.spatial_valid & m.ship_exposure_proxy.ne("unknown")
    m["observation_state"] = categories(
        [m.held_out_record, ~linked, m.candidate_key_conflict, m.exact_duplicate_extra,
         m.observed_full_packet_loss, m.observed_zero_ul],
        ["held_out", "unresolved_record", "conflicting_observation", "exact_duplicate_extra",
         "observed_full_packet_loss", "observed_zero_ul"], default="observed_telemetry")

    q = frames["pqos_queries.csv"].rename(columns={"t_query_local_normalized": "anchor_utc"})
    q = attach(q, session, "session_id", {"start_utc": "start_utc", "device_id": "session_device_id",
               "status": "status", "tech": "tech"}, "queries -> sessions", joins)
    q = attach(q, dev, "device_id", {"device_type": "device_type"}, "queries -> devices", joins)
    h = frames["pqos_history.csv.gz"].rename(columns={"ts_local_normalized": "ts_utc"})
    h = attach(h, q, "query_id", {"session_id": "session_id", "anchor_utc": "anchor_utc",
               "device_id": "query_device_id", "tech": "query_tech", "start_utc": "start_utc"},
               "history -> queries", joins)
    h = attach(h, dev, "device_id", {"device_type": "device_type"}, "history -> devices", joins)
    h = attach(h, sites.rename(columns={"site_id": "serving"}), "serving", {"kind": "site_kind"},
               "history -> sites (exact ID)", joins)
    kpi_flags(h, policy)
    h = h.join(cutoff_flags(h, policy["pqos"]["history_seconds"]))
    h["identity_mismatch"] = (h.device_id.ne(h.query_device_id) | h.tech.ne(h.query_tech)).fillna(True)
    h["before_session_start"] = h.ts_utc.lt(h.start_utc)
    h["pqos_history_sample_eligible"] = (~h[["future_timestamp", "relative_offset_mismatch", "outside_history_grid",
        "missing_cutoff_timestamp", "identity_mismatch", "before_session_start", "candidate_key_missing",
        "candidate_key_duplicate"]].any(axis=1)
        & ~h.missing_or_nonfinite_ul_mbps & ~h.negative_ul & ~h.ul_magnitude_suspect)
    last_seconds = h.rel_s.ge(1 - policy["pqos"]["healthy_seconds"]).fillna(False)
    h["healthy_window_breach"] = last_seconds & (~h.ul_mbps.ge(policy["pqos"]["healthy_ul_min_mbps"]).fillna(False))
    q = q.join(h.groupby("query_id").agg(history_rows=("ts_utc", "size"),
                valid_history_rows=("pqos_history_sample_eligible", "sum"),
                unhealthy_window_rows=("healthy_window_breach", "sum")), on="query_id", validate="one_to_one")
    q["heldout_inference_eligible"] = (q.status.eq("held_out") & q.tech.eq("NR_SA")
        & q.device_type.eq("quay_crane") & q.device_id.eq(q.session_device_id)
        & q.anchor_utc.ge(q.start_utc) & q.history_rows.eq(policy["pqos"]["history_seconds"])
        & q.valid_history_rows.eq(policy["pqos"]["history_seconds"]) & q.unhealthy_window_rows.eq(0)
        & ~q.candidate_key_missing & ~q.candidate_key_duplicate).fillna(False)
    m["heldout_device_time_embargo"] = heldout_embargo(
        m, session, q, policy["nominal_session_seconds"], policy["pqos"]["horizon_seconds"])
    m["pqos_development_sample_eligible"] = (m.throughput_eligible & m.device_type.eq("quay_crane")
                                             & m.tech.eq("NR_SA") & ~m.heldout_device_time_embargo)
    m["heldout_inference_eligible"] = False
    session = session_windows(session, m, policy["nominal_session_seconds"])
    return m, session, q, h, pd.DataFrame(joins)


def temporal_audit(m, s, q, h, calls):
    supported = m.loc[m.grid_eligible]
    gap_count, missing = gap_counts(m)
    duplicate_seconds = supported.duplicated(["device_id", "ts_utc"], keep=False)
    duplicate_link_seconds = supported.duplicated(["device_id", "tech", "ts_utc"], keep=False)
    held_device_time = pd.MultiIndex.from_frame(h[["device_id", "ts_utc"]].drop_duplicates())
    held_link_time = pd.MultiIndex.from_frame(h[["device_id", "tech", "ts_utc"]].drop_duplicates())
    m["observed_in_heldout_device_time"] = pd.MultiIndex.from_frame(m[["device_id", "ts_utc"]]).isin(held_device_time)
    m["observed_in_heldout_link_time"] = pd.MultiIndex.from_frame(m[["device_id", "tech", "ts_utc"]]).isin(held_link_time)
    m["coincident_device_second"] = m.index.isin(supported.index[duplicate_seconds])
    m["coincident_same_tech_device_second"] = m.index.isin(supported.index[duplicate_link_seconds])
    h["repeated_underlying_session_second"] = h.duplicated(["session_id", "ts_utc"], keep=False)
    # Reused windows are expected. Different payloads for the same underlying sample would be a defect.
    payload = h[["session_id", "ts_utc", "tech", "serving", *KPI]].drop_duplicates()
    h["conflicting_underlying_session_second"] = pd.MultiIndex.from_frame(h[["session_id", "ts_utc"]]).isin(
        pd.MultiIndex.from_frame(payload.loc[payload.duplicated(["session_id", "ts_utc"], keep=False), ["session_id", "ts_utc"]].drop_duplicates()))
    m["observed_duration_gap_row"] = False
    ordered = supported.sort_values(["session_id", "ts_utc"])
    delta = ordered.groupby("session_id").ts_utc.diff().dt.total_seconds()
    m.loc[ordered.index, "observed_duration_gap_row"] = delta.gt(1).to_numpy()

    records = []
    def add(dataset, metric, count, denominator, grain, note=""):
        records.append(dict(dataset=dataset, check=metric, affected_count=int(count),
                            denominator=int(denominator), grain=grain, note=note))

    for name, column, norm in (
        ("measurements", "ts_local", "ts_utc"), ("sessions", "start_local", "start_utc"),
        ("sessions", "end_local", "end_utc"), ("queries", "t_query_local", "anchor_utc"),
        ("history", "ts_local", "ts_utc")):
        frame = {"measurements": m, "sessions": s, "queries": q, "history": h}[name]
        add(name, column + "_parse_failures", (frame[column].notna() & frame[norm].isna()).sum(), len(frame), "rows")
    add("measurements", "source_order_backward_within_session", m.groupby("session_id").ts_utc.diff().dt.total_seconds().lt(0).sum(), len(m), "rows")
    add("measurements", "duplicate_session_timestamp_rows", m.duplicated(["session_id", "ts_utc"], keep=False).sum(), len(m), "rows")
    for key, mask in {
        "before_session_start": m.ts_utc.lt(m.start_utc), "at_recorded_end": m.ts_utc.eq(m.end_utc),
        "after_recorded_end": m.ts_utc.gt(m.end_utc), "orphan_or_missing_bounds": m.start_utc.isna() | m.end_utc.isna(),
        "exact_heldout_device_second_overlap": m.observed_in_heldout_device_time & m.grid_eligible,
        "exact_heldout_same_tech_second_overlap": m.observed_in_heldout_link_time & m.grid_eligible,
        "heldout_device_time_embargo": m.heldout_device_time_embargo & m.grid_eligible,
    }.items():
        add("measurements", key, mask.sum(), len(m) if "overlap" not in key and "embargo" not in key else len(supported), "rows")
    add("measurements", "chronological_gaps_gt_1s", gap_count, len(supported) - supported.session_id.nunique(), "intervals")
    add("measurements", "interior_missing_seconds", missing, int(s.recorded_window_seconds.sum()), "seconds")
    add("measurements", "coincident_cross_session_device_second_rows", duplicate_seconds.sum(), len(supported), "rows")
    add("measurements", "coincident_cross_session_device_tech_second_rows", duplicate_link_seconds.sum(), len(supported), "rows")
    add("sessions", "chronological_source_order_backward", s.start_utc.diff().dt.total_seconds().lt(0).sum(), len(s), "rows",
        "Roster order can differ from time order")
    add("sessions", "nonpositive_recorded_duration", s.recorded_window_seconds.le(0).sum(), len(s), "sessions")
    add("sessions", "heldout_missing_end", (s.status.eq("held_out") & s.end_utc.isna()).sum(), s.status.eq("held_out").sum(), "sessions")
    for col in ("future_timestamp", "relative_offset_mismatch", "outside_history_grid", "missing_cutoff_timestamp",
                "identity_mismatch", "before_session_start", "healthy_window_breach",
                "repeated_underlying_session_second", "conflicting_underlying_session_second"):
        add("history", col, h[col].sum(), len(h), "rows")
    add("history", "distinct_underlying_session_seconds", len(h[["session_id", "ts_utc"]].drop_duplicates()), len(h), "seconds",
        "A physical session-second can recur in multiple query histories")
    add("queries", "query_cutoff_before_start", q.anchor_utc.lt(q.start_utc).sum(), len(q), "queries")
    add("queries", "failed_inference_history_contract", (~q.heldout_inference_eligible).sum(), len(q), "queries")
    add("queries", "campaign_session_key_overlap", q.session_id.isin(m.session_id).sum(), len(q), "queries")
    bad_calls = (calls.berth_start_utc_normalized.isna() | calls.berth_end_utc_normalized.isna()
                 | calls.berth_start_utc_normalized.ge(calls.berth_end_utc_normalized))
    add("ship_calls", "invalid_normalized_berth_interval", bad_calls.sum(), len(calls), "calls")
    return pd.DataFrame(records)


def measurement_diagnostics(m, h):
    records = []
    for name, data in (("measurements", m), ("history", h)):
        for tech, part in data.groupby("tech", sort=True):
            for col in KPI:
                values = part[col]
                valid = values[np.isfinite(values).fillna(False)]
                records.append(dict(dataset=name, tech=tech, metric=col, statistic="profile", row_count=len(part),
                                    missing=int(values.isna().sum()), nonfinite=int((values.notna() & ~np.isfinite(values)).sum()),
                                    zero=int(values.eq(0).sum()), negative=int(values.lt(0).sum()),
                                    min=valid.min(), p01=valid.quantile(.01), median=valid.median(), p99=valid.quantile(.99), max=valid.max(),
                                    value_count=len(valid), units=("m" if col.endswith("_m") else
                                            {"rtt_ms":"ms","owd_ul_ms":"ms","ul_mbps":"Mbps","dl_mbps":"Mbps",
                                             "pkt_loss_pct":"%","rsrp_dbm":"dBm","sinr_db":"dB"}[col]),
                                    applicability="Wi-Fi RSRP semantics unverified" if tech=="WIFI6" and col=="rsrp_dbm" else "as labelled"))
            diagnostic = {
                "ul_magnitude_suspect": part.ul_magnitude_suspect,
                "ul_suspect_whole_number": part.ul_magnitude_suspect & part.ul_mbps.mod(1).eq(0),
                "ul_zero": part.observed_zero_ul,
                "rtt_high_diagnostic": part.high_rtt_diagnostic,
                "owd_negative": part.negative_owd,
                "owd_gt_rtt": part.owd_exceeds_rtt,
                "loss_invalid": part.loss_out_of_range,
                "coordinate_origin": part.x_m.eq(0) & part.y_m.eq(0),
            }
            if name == "measurements":
                diagnostic.update({
                    "one_second_position_step_high": part.position_step_high,
                    "high_step_touches_coordinate_origin": part.position_step_high_at_origin,
                    "serving_transition_contiguous": part.serving_transition_contiguous,
                    "multi_ship_proxy_matches": part.berth_calls_matching.gt(1),
                    "wifi_serving_name_aggregated": part.serving_site_status.eq("wifi_ap_aggregated"),
                })
            for metric, mask in diagnostic.items():
                records.append(dict(dataset=name, tech=tech, metric=metric, statistic="diagnostic", row_count=len(part),
                                    value_count=int(mask.sum())))
    return pd.DataFrame(records)


def add_sequence_diagnostics(m: pd.DataFrame, policy: dict):
    ordered = m.loc[m.descriptive_eligible].sort_values(["session_id", "ts_utc"])
    groups = ordered.groupby("session_id")
    previous = groups[["serving", "x_m", "y_m", "spatial_valid"]].shift()
    consecutive = groups.ts_utc.diff().dt.total_seconds().eq(1)
    steps = np.hypot(ordered.x_m - previous.x_m, ordered.y_m - previous.y_m)
    m["serving_transition_contiguous"] = False
    m["position_step_high"] = False
    m["mobility_proxy"] = "unknown"
    m.loc[ordered.index, "serving_transition_contiguous"] = (
        consecutive & ordered.serving.ne(previous.serving).fillna(False)).to_numpy()
    m.loc[ordered.index, "position_step_high"] = (
        consecutive & steps.gt(policy["position_step_diagnostic_m_above"]).fillna(False)).to_numpy()
    m["position_step_high_at_origin"] = False
    origin_in_step = ordered.at_coordinate_origin | (previous.x_m.eq(0) & previous.y_m.eq(0)).fillna(False)
    m.loc[ordered.index, "position_step_high_at_origin"] = (m.loc[ordered.index, "position_step_high"] & origin_in_step).to_numpy()
    usable_positions = (consecutive & ordered.spatial_valid & previous.spatial_valid.fillna(False)
                        & ~m.loc[ordered.index, "position_step_high"])
    m.loc[ordered.index[usable_positions], "mobility_proxy"] = np.where(
        steps.loc[usable_positions].gt(0), "reported_position_changed", "reported_position_unchanged")


def coverage_tables(m, s, policy):
    kept = m.loc[m.grid_eligible].copy()
    described = m.loc[m.descriptive_eligible]
    coverage = []
    def group_samples(data, name, keys, full_grid=None):
        result = data.groupby(keys, dropna=False).agg(
            observation_rows=("source_row", "size"), session_count=("session_id", "nunique"),
            unique_devices=("device_id", "nunique"), observed_seconds=("grid_eligible", "sum"),
            ul_suspect_rows=("ul_magnitude_suspect", "sum"), negative_owd_rows=("negative_owd", "sum"))
        if full_grid is not None:
            result = result.reindex(full_grid, fill_value=0)
        coverage.append(result.reset_index().assign(level=name))
    days = sorted(kept.local_date.dropna().unique())
    for name, keys in {
        "tech_device": ["tech", "device_type", "device_id"], "tech_device_type": ["tech", "device_type"],
        "tech_serving": ["tech", "serving", "serving_site_status"], "tech_zone": ["tech", "zone", "x_band_start_m"],
        "tech_local_day": ["tech", "local_date"], "tech_shift": ["tech", "shift_start_hour"],
        "tech_day_shift": ["tech", "local_date", "shift_start_hour"],
        "tech_status": ["tech", "status"], "tech_ship": ["tech", "zone", "ship_exposure_proxy"],
        "tech_mobility_proxy": ["tech", "device_type", "mobility_proxy"],
        "tech_pair_context": ["tech", "device_type", "zone", "shift_start_hour", "ship_exposure_proxy"],
    }.items():
        dimensions = {"tech_local_day": [TECH, days],
                      "tech_day_shift": [TECH, days, range(0, 24, policy["shift_hours"])]}
        grid = pd.MultiIndex.from_product(dimensions[name], names=keys) if name in dimensions else None
        group_samples(kept, name, keys, grid)
    group_samples(m, "raw_tech_device_type", ["tech", "device_type"])
    group_samples(described, "nonconflicting_tech_device_type", ["tech", "device_type"])
    keys = ["tech", "device_type", "device_id", "status"]
    s = s.assign(local_date=(s.start_utc + pd.Timedelta(hours=policy["local_utc_offset_hours"])).dt.strftime("%Y-%m-%d"))
    for level, roster_keys in (("session_roster", keys),
                               ("session_local_day", ["tech", "device_type", "local_date", "status"])):
        roster = s.groupby(roster_keys, dropna=False).agg(session_count=("session_id", "size"),
            unique_devices=("device_id", "nunique"), observed_seconds=("observed_sample_seconds", "sum")).reset_index()
        coverage.append(roster.assign(level=level))
    rows = []
    for tech in TECH:
        tech_scope = s.loc[s.tech.eq(tech) & s.status.ne("held_out")]
        tech_rows = kept.loc[kept.tech.eq(tech)]
        for kind in ("all", *DEVICE_TYPES):
            scope = tech_scope if kind == "all" else tech_scope.loc[tech_scope.device_type.eq(kind)]
            sample = tech_rows if kind == "all" else tech_rows.loc[tech_rows.device_type.eq(kind)]
            count, aborted = len(scope), int(scope.status.eq("aborted").sum())
            origin = int(sample.at_coordinate_origin.sum())
            rows.append(dict(tech=tech, device_type=kind, sessions=count, aborts=aborted, abort_rate=aborted/count if count else None,
                             completed=int(scope.status.eq("completed").sum()), unique_devices=scope.device_id.nunique(),
                             local_days=scope.local_date.nunique(), observed_seconds=len(sample), origin_seconds=origin,
                             session_composition_share=count/len(tech_scope) if len(tech_scope) else None,
                             observation_composition_share=len(sample)/len(tech_rows) if len(tech_rows) else None,
                             post_abort_unobserved_nominal_seconds=int(scope.post_abort_unobserved_nominal_seconds.sum())))
    return pd.concat(coverage, ignore_index=True), pd.DataFrame(rows)


B_STRATA = ["zone", "shift_start_hour", "ship_exposure_proxy"]
C_STRATA = ["device_id", "local_date", "x_band_start_m", *B_STRATA]


def common_support(m: pd.DataFrame, policy: dict):
    """Intersect context keys and count distinct session footprints on each arm."""
    matrix, strata = [], []
    populations = {
        "A": "Recorded eligible non-held-out campaign observations per individual technology",
        "B": "Recorded non-held-out observations in shared coarse operating strata",
        "C": "Recorded non-held-out observations for the same devices on the same dates in shared fine strata",
    }
    total = m.loc[m.descriptive_eligible]
    for kind in DEVICE_TYPES:
        base = total.loc[total.device_type.eq(kind)]
        for a, b in combinations(TECH, 2):
            population = base.loc[base.tech.isin((a, b))]
            arm_a = population.loc[population.tech.eq(a)]
            arm_b = population.loc[population.tech.eq(b)]
            for level, keys in (("A", []), ("B", B_STRATA), ("C", C_STRATA)):
                conditions = "|".join(keys)
                supported = population
                shared = union = 0
                if keys:
                    candidates = population.loc[population.fair_comparison_context_eligible]
                    grouped = candidates.groupby(keys + ["tech"], dropna=False, observed=True)
                    counts = grouped.size().unstack("tech", fill_value=0).reindex(columns=[a, b], fill_value=0)
                    n_sessions = grouped.session_id.nunique().unstack("tech", fill_value=0).reindex(columns=[a, b], fill_value=0)
                    both = counts[a].gt(0) & counts[b].gt(0)
                    shared, union = int(both.sum()), len(counts)
                    supported = candidates.loc[pd.MultiIndex.from_frame(candidates[keys]).isin(counts.index[both])]
                    for values, counts_at in counts.iterrows():
                        session_at = n_sessions.loc[values]
                        strata.append(dict(device_type=kind, tech_a=a, tech_b=b, level=level,
                                           **dict(zip(keys, values)), observations_a=int(counts_at[a]),
                                           observations_b=int(counts_at[b]), sessions_a=int(session_at[a]),
                                           sessions_b=int(session_at[b]), shared=bool(both.loc[values])))
                ap, bp = supported.loc[supported.tech.eq(a)], supported.loc[supported.tech.eq(b)]
                a_session, b_session = ap.session_id.nunique(), bp.session_id.nunique()
                a_day, b_day = ap.local_date.nunique(), bp.local_date.nunique()
                a_share, b_share = (len(ap)/len(arm_a) if len(arm_a) else 0, len(bp)/len(arm_b) if len(arm_b) else 0)
                if arm_a.empty or arm_b.empty:
                    status, reason = "INSUFFICIENT_EVIDENCE", "At least one arm has no eligible observations"
                elif level == "A":
                    status, reason = "COMPARABLE", "Descriptive comparison only; populations differ"
                elif not shared:
                    status, reason = "NOT_COMPARABLE", "No shared documented stratum"
                elif (shared < policy["min_shared_strata"] or min(a_session, b_session) < policy["min_sessions_per_arm"]
                      or min(a_day, b_day) < policy["min_days_per_arm"] or min(a_share,b_share) < policy["min_observation_share_per_arm"]):
                    status, reason = "INSUFFICIENT_EVIDENCE", "Overlap is below the prespecified coverage rule"
                else:
                    status, reason = "CONDITIONALLY_COMPARABLE", "Supported strata only; residual confounding persists"
                matrix.append(dict(device_type=kind, tech_a=a, tech_b=b, level=level, classification=status,
                                   reason=reason, target_population=populations[level], conditioning=conditions,
                                   comparison_unit="session-second for exposure; session for grouping",
                                   total_observations_a=len(arm_a), total_observations_b=len(arm_b),
                                   total_sessions_a=arm_a.session_id.nunique(), total_sessions_b=arm_b.session_id.nunique(),
                                   supported_observations_a=len(ap), supported_observations_b=len(bp),
                                   supported_sessions_a=a_session, supported_sessions_b=b_session, supported_days_a=a_day, supported_days_b=b_day,
                                   excluded_observations_a=len(arm_a)-len(ap), excluded_observations_b=len(arm_b)-len(bp),
                                   excluded_sessions_a=arm_a.session_id.nunique()-a_session, excluded_sessions_b=arm_b.session_id.nunique()-b_session,
                                   support_share_a=a_share, support_share_b=b_share, shared_strata=shared if keys else None,
                                   unsupported_strata=union-shared if keys else None,
                                   residual_confounding="Scheduling, load, probe configuration and unmeasured environment"))
    return pd.DataFrame(matrix), pd.DataFrame(strata)
