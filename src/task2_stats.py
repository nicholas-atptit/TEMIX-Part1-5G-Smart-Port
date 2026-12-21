"""Absolute Task 2 estimands and local-calendar uncertainty."""
from __future__ import annotations

from fractions import Fraction
import math

import numpy as np
import pandas as pd
from scipy.stats import beta

from src.task1_data import DEVICE_TYPES, TECH


CELL_KEYS = ("device_type", "tech")
REQ_COLUMNS = ("device_type", "ul_min_mbps", "ul_availability_pct", "rtt_max_ms", "rtt_percentile")


def load_requirements(path):
    req = pd.read_csv(path)
    if tuple(req.columns) != REQ_COLUMNS or set(req.device_type) != set(DEVICE_TYPES) or req.device_type.duplicated().any():
        raise ValueError("Requirements schema or device types differ from the supplied contract")
    numeric = req[list(REQ_COLUMNS[1:])]
    if not np.isfinite(numeric).all().all() or numeric.le(0).any().any():
        raise ValueError("Requirements must be positive finite thresholds")
    if req[["ul_availability_pct", "rtt_percentile"]].gt(100).any().any():
        raise ValueError("Percent thresholds must be within (0, 100]")
    return req.set_index("device_type")


def requirement_estimands(req):
    rows = []
    for device, row in req.iterrows():
        rows.extend([
            dict(device_type=device, metric="UL threshold availability", threshold=row.ul_min_mbps, unit="Mbps",
                 required_percentage=row.ul_availability_pct, eligible_population="Non-held-out linked campaign session-seconds",
                 numerator="Eligible seconds with UL >= threshold", denominator="Eligible UL seconds per policy",
                 missing_and_invalid="Unknown in scheduled bounds. Omit from observed KPI denominator; retain source and exposure.",
                 confirmed_failure="B adds a boundary event marker; C classifies simulated nominal post-abort time unavailable.",
                 percentile_method="", source="requirements.csv; Part 1 README lines 29–37 and 49–52"),
            dict(device_type=device, metric="Required RTT percentile", threshold=row.rtt_max_ms, unit="ms",
                 required_percentage=row.rtt_percentile, eligible_population="Non-held-out linked campaign session-seconds",
                 numerator="Eligible seconds with RTT <= threshold", denominator="Eligible RTT seconds per policy",
                 missing_and_invalid="Unknown in scheduled bounds. Keep positive valid RTT, including extremes.",
                 confirmed_failure="B/C code failures as +infinity in explicitly labelled scenarios.",
                 percentile_method="Inverse empirical CDF (nearest rank, inclusive threshold)",
                 source="requirements.csv; Part 1 README lines 49–52; primer section 4"),
            dict(device_type=device, metric="Link-loss session termination", threshold=None, unit="session event",
                 required_percentage=None, eligible_population="Non-held-out roster sessions",
                 numerator="Roster sessions with status=aborted", denominator="All eligible non-held-out roster sessions",
                 missing_and_invalid="No unobserved duration assigned to the event. Held-out roster excluded.",
                 confirmed_failure="One aborted session contributes one event.", percentile_method="",
                 source="Part 1 README lines 32 and 52; primer section 4"),
        ])
    return pd.DataFrame(rows)


def percent(n, d):
    return 100 * n / d if d else math.nan


def percentile_rank(percentage, n):
    value = Fraction(str(percentage)) * n / 100
    return math.ceil(value)


def empirical_quantile(values, percentage, virtual_failures=0):
    """Order statistic of finite observed values plus optional +Inf failure opportunities."""
    values = np.asarray(values, dtype=float)
    n = len(values) + virtual_failures
    if n == 0:
        return math.nan
    rank = percentile_rank(percentage, n)
    if rank > len(values):
        return math.inf
    return float(np.partition(values, rank - 1)[rank - 1])


def passes_count(hits, n, percentage):
    return None if n == 0 else bool(hits >= percentile_rank(percentage, n))


def pass_label(result):
    return "PASS" if result is True else "FAIL" if result is False else "INSUFFICIENT_EVIDENCE"


def analytic_population(measurements, sessions, req):
    """Apply the approved flags without changing source numeric units."""
    roster = sessions.loc[sessions.availability_session_eligible & sessions.status.ne("held_out")].copy()
    data = measurements.loc[measurements.descriptive_eligible & ~measurements.held_out_record].copy()
    if data.duplicated(["session_id", "ts_utc"]).any() or not data.session_id.isin(roster.session_id).all():
        raise ValueError("Analytical observations do not reconcile to the bounded non-held-out roster")
    data["ul_raw_valid"] = ~data.missing_or_nonfinite_ul_mbps & ~data.negative_ul
    data["ul_threshold_mbps"] = data.device_type.map(req.ul_min_mbps)
    data["rtt_threshold_ms"] = data.device_type.map(req.rtt_max_ms)
    data["ul_hit"] = data.ul_mbps.ge(data.ul_threshold_mbps) & data.ul_raw_valid
    data["ul_strict_hit"] = data.ul_hit & data.throughput_eligible
    data["rtt_bad"] = data.rtt_ms.gt(data.rtt_threshold_ms) & data.latency_eligible
    data["dl_valid"] = ~data.missing_or_nonfinite_dl_mbps & ~data.negative_dl
    data["loss_valid"] = data.availability_observation_eligible
    data["same_link_second_weight"] = 1 / data.groupby(["device_id", "tech", "ts_utc"]).ts_utc.transform("size")
    return data, roster


def denominator_rows(cell, scope, requirement, identity, marker_count=1):
    """Account for known hits, observed denominators, failure markers and unknown time separately."""
    strict = int(cell.throughput_eligible.sum())
    raw = int(cell.ul_raw_valid.sum())
    successes = int(cell.ul_strict_hit.sum())
    raw_successes = int(cell.ul_hit.sum())
    rtt_eligible = cell.loc[cell.latency_eligible, "rtt_ms"].to_numpy(dtype=float)
    rtt_pass = len(rtt_eligible) - int(cell.rtt_bad.sum())
    post_abort = int(scope.post_abort_unobserved_nominal_seconds.sum())
    aborts = int(scope.link_loss_reported_at_session_level.sum())
    recorded_window = int(scope.recorded_window_seconds.sum())
    nominal = int(scope.nominal_session_seconds_assumption.sum())
    markers = aborts * marker_count
    if markers > post_abort or max(strict, raw, len(rtt_eligible)) > recorded_window or recorded_window + post_abort > nominal:
        raise ValueError(f"Denominator reconciliation failed for {identity}")
    rows = []
    for policy, ul_hit, ul_n, failures in [
        ("A_OBSERVED_STRICT", successes, strict, 0),
        ("A_OBSERVED_AS_RECORDED", raw_successes, raw, 0),
        ("B_CONFIRMED_BOUNDARY_MARKER", successes, strict, markers),
        ("C_NOMINAL_ABORT_UNAVAILABLE", successes, strict, post_abort),
    ]:
        ul_total, rtt_total = ul_n + failures, len(rtt_eligible) + failures
        rows.append(dict(**identity, policy=policy, ul_success_seconds=ul_hit, ul_denominator_seconds=ul_total,
                         ul_availability_pct=percent(ul_hit, ul_total), ul_empirical=pass_label(passes_count(ul_hit, ul_total, requirement.ul_availability_pct)),
                         rtt_valid_observed_seconds=len(rtt_eligible), rtt_success_seconds=rtt_pass,
                         rtt_denominator_seconds=rtt_total, rtt_exceedance_count=rtt_total-rtt_pass,
                         rtt_exceedance_pct=percent(rtt_total-rtt_pass, rtt_total),
                         rtt_required_quantile_ms=empirical_quantile(rtt_eligible, requirement.rtt_percentile, failures),
                         rtt_empirical=pass_label(passes_count(rtt_pass, rtt_total, requirement.rtt_percentile)),
                         confirmed_link_loss_sessions=aborts, imputed_failed_opportunities=failures,
                         recorded_window_seconds=recorded_window, nominal_scheduled_seconds=nominal,
                         nominal_post_abort_unknown_seconds=post_abort if failures != post_abort else 0,
                         ul_unknown_of_nominal=nominal-ul_total, rtt_unknown_of_nominal=nominal-rtt_total))
    for row in rows:
        row.update(
            scheduled_ul_lower_pct=percent(row["ul_success_seconds"], nominal),
            scheduled_ul_upper_pct=percent(row["ul_success_seconds"]+row["ul_unknown_of_nominal"], nominal),
            scheduled_rtt_exceedance_lower_pct=percent(row["rtt_exceedance_count"], nominal),
            scheduled_rtt_exceedance_upper_pct=percent(row["rtt_exceedance_count"]+row["rtt_unknown_of_nominal"], nominal),
        )
    return rows


def circular_block_weights(days, block_length, repetitions, seed):
    """Adapt VSEF's circular date sampler to whole-panel day counts."""
    n = len(days)
    if n < 1 or not 1 <= block_length <= n or repetitions < 1:
        raise ValueError("Invalid calendar block size or replication count")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(repetitions, math.ceil(n/block_length)))
    sample = ((starts[:, :, None] + np.arange(block_length)) % n).reshape(repetitions, -1)[:, :n]
    counts = np.zeros((repetitions, n), dtype=int)
    np.add.at(counts, (np.arange(repetitions)[:, None], sample), 1)
    return counts


def draw_intervals(draw_values, confidence, min_valid):
    values = np.asarray(draw_values, dtype=float)
    good = values[np.isfinite(values)]
    if len(good) < math.ceil(min_valid * len(values)):
        return (math.nan, math.nan, len(good), "TOO_FEW_VALID_DRAWS")
    if np.allclose(good, good[0], rtol=0, atol=1e-12):
        return (math.nan, math.nan, len(good), "DEGENERATE_RESAMPLING")
    alpha = (1-confidence)/2
    lower, upper = np.quantile(good, [alpha, 1-alpha])
    return (float(lower), float(upper), len(good), "COHORT_CONDITIONAL_INTERVAL")


def daily_ratio(draws, daily_numerator, daily_denominator):
    numerator, denominator = draws @ daily_numerator, draws @ daily_denominator
    output = np.full(numerator.shape, np.nan, dtype=float)
    return np.divide(100*numerator, denominator, out=output, where=denominator > 0)


def cluster_interval(cell, dates, draw, numerator, denominator, policy):
    daily = cell.groupby("local_date")[[numerator, denominator]].sum().reindex(dates, fill_value=0)
    days = int(daily[denominator].gt(0).sum())
    if days < policy["min_observed_calendar_days_per_arm"]:
        return (math.nan, math.nan, 0, "INSUFFICIENT_OBSERVED_DAYS")
    rates = daily_ratio(draw, daily[numerator].to_numpy(dtype=int), daily[denominator].to_numpy(dtype=int))
    return draw_intervals(rates, policy["confidence_level"], policy["min_valid_replication_fraction"])


def upper_binomial_reference(events, n, confidence):
    if n == 0:
        return math.nan
    return 1.0 if events == n else float(beta.ppf(confidence, events+1, n-events))


def absolute_analysis(data, roster, req, phase1_tail, dates, draws, policy):
    kpis, reliability, denominators, latency, assurance = [], [], [], [], []
    tail_source = phase1_tail.set_index(list(CELL_KEYS))
    for device in DEVICE_TYPES:
        target = req.loc[device]
        for tech in TECH:
            meter = data.loc[data.device_type.eq(device) & data.tech.eq(tech)]
            sessions = roster.loc[roster.device_type.eq(device) & roster.tech.eq(tech)]
            key = dict(device_type=device, tech=tech)
            policies = denominator_rows(meter, sessions, target, key, policy["nominal_abort_failure_markers_per_session"])
            denominators.extend(policies)
            primary, raw, _, _ = policies
            n = primary["rtt_valid_observed_seconds"]
            violation_count = primary["rtt_exceedance_count"]
            rtt = meter.loc[meter.latency_eligible, "rtt_ms"]
            session_grain = meter.groupby("session_id").agg(ul_n=("throughput_eligible","sum"),
                ul_hit=("ul_strict_hit","sum"), rtt_n=("latency_eligible","sum"), rtt_bad=("rtt_bad","sum"))
            ul_ci = cluster_interval(meter, dates, draws, "ul_strict_hit", "throughput_eligible", policy)
            rtt_ci = cluster_interval(meter, dates, draws, "rtt_bad", "latency_eligible", policy)
            event_cap = 1-float(Fraction(str(target.rtt_percentile))/100)
            ref = upper_binomial_reference(violation_count, n, policy["confidence_level"])
            prior = tail_source.loc[(device,tech)]
            latency.append(dict(**key, eligible_rtt_seconds=n, observed_rtt_required_percentile=target.rtt_percentile,
                rtt_ceiling_ms=target.rtt_max_ms, rtt_empirical_ms=primary["rtt_required_quantile_ms"],
                rtt_linear_sensitivity_ms=rtt.quantile(target.rtt_percentile/100, interpolation="linear") if n else math.nan,
                rtt_exceedances=violation_count, rtt_exceedance_pct=primary["rtt_exceedance_pct"],
                rtt_available_in_aborted_sessions=int((meter.latency_eligible & meter.status.eq("aborted")).sum()),
                rtt_unknown_within_recorded=int(sessions.recorded_window_seconds.sum())-n,
                p50_ms=rtt.median(), p95_ms=rtt.quantile(.95), p99_ms=rtt.quantile(.99), observed_max_rtt_ms=rtt.max(),
                nearest_rank=percentile_rank(target.rtt_percentile,n), method="inverse empirical CDF; RTT above ceiling strictly exceeds",
                equal_session_mean_rtt_exceedance_pct=100*session_grain.rtt_bad.div(session_grain.rtt_n.replace(0,np.nan)).mean()))
            assurance.append(dict(**key, rtt_nominal_exceedance_cap_pct=100*event_cap, rtt_observed_n=n,
                observed_exceedances=violation_count, expected_tail_rows=n*event_cap,
                resolution_pp=100/n if n else math.nan, sessions_with_eligible_rtt=int(session_grain.rtt_n.gt(0).sum()),
                devices=meter.device_id.nunique(), local_dates=meter.loc[meter.latency_eligible,"local_date"].nunique(),
                independent_trials_established=False, centered_within_session_lag1_rtt_correlation=prior.pooled_centered_lag1_rtt_correlation,
                contiguous_rtt_pairs=prior.within_session_contiguous_pairs, iid_exact_one_sided_upper_pct=100*ref,
                iid_zero_failure_reference_n=math.ceil(math.log1p(-policy["confidence_level"])/math.log1p(-event_cap)),
                iid_reference_meets_cap=ref<=event_cap, cohort_day_block_lower_pct=rtt_ci[0], cohort_day_block_upper_pct=rtt_ci[1],
                finite_non_degenerate_status=rtt_ci[3], valid_draws=rtt_ci[2], calendar_block_days=policy["primary_calendar_block_days"],
                statistical_assurance="INSUFFICIENT_EVIDENCE", reason="Synthetic observed cohort, non-independent exposure and unknown time after aborts"))
            for field, valid, label, unit in [
                ("ul_mbps", meter.throughput_eligible, "UL_STRICT", "Mbps"),
                ("ul_mbps", meter.ul_raw_valid, "UL_AS_RECORDED", "Mbps"),
                ("dl_mbps", meter.dl_valid, "DL", "Mbps"),
                ("rtt_ms", meter.latency_eligible, "RTT", "ms"),
                ("pkt_loss_pct", meter.loss_valid, "PACKET_LOSS", "%"),
            ]:
                x = meter.loc[valid, field]
                kpis.append(dict(**key, metric=label, units=unit, n=len(x), sessions=meter.loc[valid,"session_id"].nunique(),
                    devices=meter.loc[valid,"device_id"].nunique(), observed_campaign_seconds=len(meter),
                    nominal_scheduled_seconds=int(sessions.nominal_session_seconds_assumption.sum()),
                    minimum=x.min(), p01=x.quantile(.01), p05=x.quantile(.05), median=x.median(),
                    p95=x.quantile(.95), p99=x.quantile(.99), maximum=x.max(),
                    ul_success_seconds=primary["ul_success_seconds"] if label=="UL_STRICT" else raw["ul_success_seconds"] if label=="UL_AS_RECORDED" else None,
                    ul_availability_pct=primary["ul_availability_pct"] if label=="UL_STRICT" else raw["ul_availability_pct"] if label=="UL_AS_RECORDED" else None,
                    ul_day_block_lower_pct=ul_ci[0] if label=="UL_STRICT" else None,
                    ul_day_block_upper_pct=ul_ci[1] if label=="UL_STRICT" else None,
                    ul_interval_status=ul_ci[3] if label=="UL_STRICT" else "",
                    ul_valid_draws=ul_ci[2] if label=="UL_STRICT" else None,
                    ul_equal_session_average_pct=100*session_grain.ul_hit.div(session_grain.ul_n.replace(0,np.nan)).mean() if label=="UL_STRICT" else None,
                    audit_screen_flag_rows=int(meter.ul_magnitude_suspect.sum()) if field=="ul_mbps" else None))
            aborted = sessions.loc[sessions.link_loss_reported_at_session_level]
            complete = int(sessions.status.eq("completed").sum())
            exposure = int(sessions.observed_sample_seconds.sum())
            reliability.append(dict(**key, sessions=len(sessions), completed_sessions=complete, aborted_sessions=len(aborted),
                unique_devices=sessions.device_id.nunique(), nominal_scheduled_seconds=int(sessions.nominal_session_seconds_assumption.sum()),
                recorded_window_seconds=int(sessions.recorded_window_seconds.sum()), observed_seconds=exposure,
                missing_in_recorded_window_seconds=int(sessions.missing_within_recorded_seconds.sum()),
                completion_pct=percent(complete,len(sessions)), link_loss_session_pct=percent(len(aborted),len(sessions)),
                observed_seconds_in_aborted_sessions=int(aborted.observed_sample_seconds.sum()),
                nominal_unobserved_post_abort_seconds=int(aborted.post_abort_unobserved_nominal_seconds.sum()),
                observed_abort_duration_min_s=aborted.recorded_window_seconds.min(),
                observed_abort_duration_median_s=aborted.recorded_window_seconds.median(),
                observed_abort_duration_max_s=aborted.recorded_window_seconds.max(),
                last_observed_abort_ul_zero=int(aborted.last_observed_ul_mbps.eq(0).sum()),
                last_observed_abort_full_packet_loss=int(aborted.last_observed_pkt_loss_pct.eq(100).sum())))
    return dict(kpi_summary=pd.DataFrame(kpis), session_reliability=pd.DataFrame(reliability),
                denominator_sensitivity=pd.DataFrame(denominators), latency_percentiles=pd.DataFrame(latency),
                tail_assurance=pd.DataFrame(assurance))
