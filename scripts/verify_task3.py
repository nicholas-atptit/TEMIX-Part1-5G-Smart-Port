
"""Reconcile the frozen Task 3 benchmark without running selection or official inference."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
import csv
from datetime import timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_curve
import yaml

from scripts.run_task3 import verify_runtime
from src.task3_models import fit_model, probability_logit, select_features

OUT = ROOT / "outputs/task3"
DATA = ROOT / "data/task3"
PART = ROOT / "source/Candidate_Package/Part1_5G_Smart_Port"
BASELINE = OUT / "artifact_manifest.csv"
MODEL_PATH = "deliverables/task3_model.joblib"
PRED_PATH = "deliverables/pqos_predictions.csv"
LOCK_PATH = "outputs/task3/final_model_selection.json"
SECOND = pd.Timedelta(seconds=1)
CAPS = (1, 5, 10)
GROUPS = ("F1", "F2", "F3", "F4", "F5")


def require(condition, description):
    if not condition:
        raise ValueError(f"Verification stopped: {description}")


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def baseline_hashes():
    with BASELINE.open(encoding="utf-8", newline="") as man:
        records = list(csv.DictReader(man))
    evidence = {BASELINE.relative_to(ROOT).as_posix(): sha256(BASELINE)}
    for row in records:
        path = ROOT / row["path"]
        require(path.resolve().is_relative_to(ROOT) and path.stat().st_size == int(row["bytes"]),
                f"invalid manifest path or size for {row['path']}")
        digest = sha256(path)
        require(digest == row["sha256"], f"published digest differs for {row['path']}")
        evidence[row["path"]] = digest
    return evidence


def published_csv(name):
    return pd.read_csv(OUT / f"{name}.csv", float_precision="round_trip")


def deployment_indices(labels, features, plan):
    require(labels.anchor_id.is_unique and features.anchor_id.equals(labels.anchor_id), "label/feature anchor keys")
    active = plan[plan.fold.eq("deployment_development")]
    ids = pd.Index(labels.anchor_id)
    blocks = {role: ids.get_indexer(g.anchor_id) for role, g in active.groupby("role", sort=False)}
    roles = ("fit", "calibration", "operating", "temporal_evaluation")
    require(set(blocks) == set(roles), "frozen deployment roles")
    require(all((ix >= 0).all() and np.all(ix[1:] > ix[:-1]) for ix in blocks.values()),
            "frozen anchor order or unknown key")
    require(active.anchor_id.is_unique and active.groupby("session_id").role.nunique().eq(1).all(),
            "shared anchor or session between deployment roles")
    for prev, later in zip(roles, roles[1:]):
        require(labels.iloc[blocks[prev]].label_end_utc.max() < labels.iloc[blocks[later]].history_start_utc.min(),
                f"history/outcome overlap between {prev} and {later}")
    return blocks


def replay(family, kind, set_names, x, y, blocks, config, mode, rounds, locked):
    if (family, kind) == (locked.family, "full"):
        require(locked.features == set_names and locked.calibration_mode == mode, "locked feature/calibration mismatch")
        return locked
    bundle = fit_model(family, set_names, x, y, blocks["fit"], config, rounds=rounds)
    if mode == "sigmoid":
        calibration = y.iloc[blocks["calibration"]].binary_target.notna().to_numpy()
        indices = blocks["calibration"][calibration]
        p = bundle.raw(x.iloc[indices])
        estimator = LogisticRegression(C=1000, solver="lbfgs", max_iter=400, random_state=config["seed"])
        bundle.calibrator = estimator.fit(probability_logit(p), y.iloc[indices].binary_target.to_numpy(dtype=int))
        bundle.calibration_mode = mode
    else:
        require(mode == "raw", f"unknown frozen calibration method {mode}")
    return bundle


def empirical_points(y, scores, caps=CAPS):
    """Find the last whole-score block at or below each integer negative budget."""
    require(np.isfinite(scores).all() and np.isin(y, [0, 1]).all(), "invalid ROC inputs")
    counts = pd.DataFrame({"score": scores, "y": y}).groupby("score", sort=True).y.agg(["sum", "size"]).iloc[::-1]
    tp = counts["sum"].to_numpy(dtype=int)
    fp = counts["size"].to_numpy(dtype=int) - tp
    positive, negative = int(tp.sum()), int(fp.sum())
    require(positive > 0 and negative > 0, "ROC needs both classes")
    cum_tp, cum_fp = np.r_[0, tp.cumsum()], np.r_[0, fp.cumsum()]
    raw_scores = counts.index.to_numpy()
    expected_fpr, expected_recall, _ = roc_curve(y, scores, drop_intermediate=False)
    rows = []
    for percent in caps:
        budget = percent * negative // 100
        k = np.searchsorted(cum_fp, budget, side="right") - 1
        recall, fpr = cum_tp[k] / positive, cum_fp[k] / negative
        valid = expected_fpr <= percent / 100
        j = np.flatnonzero(valid)[-1]
        require(recall == expected_recall[j] and fpr == expected_fpr[j], "tie-block calculation differs from sklearn ROC")
        threshold = float(raw_scores[k-1]) if k else None
        predicted = scores >= threshold if threshold is not None else np.zeros(len(scores), dtype=bool)
        require((np.count_nonzero(predicted & (y == 1)), np.count_nonzero(predicted & (y == 0)))
                == (cum_tp[k], cum_fp[k]), "ROC threshold does not reproduce counts")
        rows.append(dict(target_fpr=percent / 100, achieved_fpr=fpr, recall=recall,
                         tp=cum_tp[k], fp=cum_fp[k], fn=positive-cum_tp[k], tn=negative-cum_fp[k],
                         n_positives=positive, n_negatives=negative, max_false_positives=budget,
                         unique_scores=len(counts), all_tied_score_groups=int(counts["size"].gt(1).sum()),
                         threshold=threshold, alert_rule="score >= threshold" if k else "NO_ALERTS",
                         next_excluded_score=float(raw_scores[k]) if k < len(counts) else None,
                         next_block_negatives=int(fp[k]) if k < len(counts) else 0,
                         next_block_positives=int(tp[k]) if k < len(counts) else 0))
    return rows


def verify_existing_scores(model, kind, labels, scores, thresholds, expected):
    require(np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all(), f"invalid {model}/{kind} probability")
    ap = average_precision_score(labels, scores)
    brier = np.mean((scores - labels) ** 2)
    require(np.allclose([ap, brier], [expected.average_precision, expected.brier], atol=2e-13, rtol=0),
            f"regenerated AP or Brier differs for {model}/{kind}")
    for row in thresholds.itertuples():
        alerts = scores >= row.threshold
        tp, fp = int((alerts & (labels == 1)).sum()), int((alerts & (labels == 0)).sum())
        require((tp, fp, int(labels.sum()) - tp, int((labels == 0).sum()) - fp)
                == (row.tp, row.fp, row.fn, row.tn), f"regenerated operating threshold counts differ for {model}")


def rebuild_observations(labels, x, roster, events, spec):
    """Derive evaluation labels and onsets from audited seconds instead of the event summaries."""
    bounds = published_csv("fold_summary").loc[
        lambda d: d.fold.eq("deployment_development") & d.role.eq("temporal_evaluation")].iloc[0]
    zone = timezone(timedelta(hours=7))
    start = pd.Timestamp(bounds.start_local, tz=zone)
    end = pd.Timestamp(bounds.end_local, tz=zone) + pd.Timedelta(days=1)
    sessions = roster.loc[roster.status.isin(["completed", "aborted"]) & roster.start_utc.ge(start) & roster.end_utc.le(end)
                          & roster.tech.eq(spec["technology"]) & roster.device_type.eq(spec["device_type"])]
    audit = pd.read_parquet(ROOT / "data/audited/audited_measurements.parquet")
    select = (audit.session_id.isin(sessions.session_id) & audit.pqos_development_sample_eligible
              & ~audit.held_out_record & ~audit.heldout_device_time_embargo)
    seconds = audit.loc[select].sort_values(["session_id", "ts_utc"])
    require(not seconds.duplicated(["session_id", "ts_utc"]).any(), "duplicate audited evaluation session-second")
    width, healthy, horizon = (spec[k] for k in ("history_seconds", "healthy_history_seconds", "horizon_seconds"))
    low, healthy_min = spec["drop_ul_below_mbps"], spec["healthy_ul_min_mbps"]
    raw_anchors, raw_events, raw_left, samples = [], set(), set(), []
    for sid, g in seconds.groupby("session_id", sort=False):
        for _, trace in g.groupby(g.ts_utc.diff().ne(SECOND).cumsum(), sort=False):
            t, u = trace.ts_utc.tolist(), trace.ul_mbps.tolist()
            raw_events.update((sid, t[i]) for i in range(1, len(u)) if u[i] < low <= u[i-1])
            if u[0] < low:
                raw_left.add((sid, t[0]))
            valid = []
            for i in range(width - 1, len(trace)):
                if min(u[i-healthy+1:i+1]) < healthy_min:
                    continue
                lead = next((j for j, ul in enumerate(u[i+1:i+horizon+1], 1) if ul < low), None)
                status = 1 if lead else 0 if i+horizon < len(trace) else -1
                raw_anchors.append((int(trace.source_row.iloc[i]), sid, t[i], status, lead or 0))
                valid.append(i)
            if valid:
                for i in sorted({valid[0], valid[len(valid)//2], valid[-1]}):
                    samples.append((int(trace.source_row.iloc[i]), trace.iloc[i-width+1:i+1]))
    independently = pd.DataFrame(raw_anchors, columns=["anchor_id", "session_id", "ts_utc", "label", "lead"]).set_index("anchor_id")
    require(independently.index.is_unique and set(independently.index) == set(labels.anchor_id),
            "independent evaluation anchor population differs from the frozen fold")
    check = independently.loc[labels.anchor_id]
    require(np.array_equal(check.label, labels.binary_target.fillna(-1))
            and np.array_equal(check.lead, labels.first_observed_failure_lead_s.fillna(0))
            and check.ts_utc.reset_index(drop=True).equals(labels.ts_utc.reset_index(drop=True))
            and np.array_equal(check.session_id, labels.session_id), "causal anchor/label/time alignment differs")
    require(not labels.session_status.eq("held_out").any(), "official holdout present in benchmark")
    require(x.anchor_id.equals(labels.anchor_id), "per-row audit misaligned")
    registry = events.loc[events.session_id.isin(sessions.session_id)]
    ul_rows = registry.loc[registry.record_type.eq("UL_DEGRADATION")]
    observed_ul = ul_rows.loc[~ul_rows.left_censored.eq(True)]
    onset_map = dict(zip(zip(observed_ul.session_id, observed_ul.onset_utc), observed_ul.event_id))
    require(set(onset_map) == raw_events and len(onset_map) == len(observed_ul), "observed onset inventory differs")
    require(raw_left == set(zip(ul_rows.loc[ul_rows.left_censored.eq(True),"session_id"],
                                ul_rows.loc[ul_rows.left_censored.eq(True),"onset_utc"])),
            "left-censored inventory differs")
    return onset_map, len(raw_left), int(registry.record_type.eq("DOCUMENTED_LINK_LOSS").sum()), samples


def reference_features(history, sites, config):
    """Scalar implementation for a single trailing window, with explicit lag indexing."""
    values, widths = {}, {}

    def put(key, value, width):
        values[key], widths[key] = value, width

    signals = (("ul", "ul_mbps", 0, 500), ("dl", "dl_mbps", 0, np.inf),
               ("sinr", "sinr_db", -np.inf, np.inf), ("rsrp", "rsrp_dbm", -np.inf, np.inf),
               ("rtt", "rtt_ms", np.nextafter(0., 1.), np.inf), ("loss", "pkt_loss_pct", 0, 100))
    for p, column, low, high in signals:
        v = np.array([float(z) if pd.notna(z) and np.isfinite(z) and low <= z <= high else np.nan
                      for z in history[column]])
        broadband = p in ("ul", "dl")
        put(f"{p}_now", v[-1], 1)
        for lag in config["lags_s"] if broadband else ():
            put(f"{p}_lag_{lag}", v[-1-lag], 1+lag)
        for width in config["windows"]:
            w = v[-width:]
            funcs = {"mean": np.mean, "median": np.median, "min": np.min, "std": np.std, "range": np.ptp}
            if broadband:
                funcs.update(max=np.max, p10=lambda z: np.quantile(z, .10), p90=lambda z: np.quantile(z, .90))
            for suffix, func in funcs.items():
                put(f"{p}_{suffix}_{width}", func(w), width)
            slope = np.polyfit(np.arange(width), w, 1)[0] if np.isfinite(w).all() else np.nan
            put(f"{p}_slope_{width}", slope, width)
            put(f"{p}_delta_{width}", w[-1]-w[0], width)
        if broadband:
            put(f"{p}_first_diff", v[-1]-v[-2], 2)
            for a, b in ((5, 20), (10, 60)):
                put(f"{p}_mean_{a}_minus_{b}", float(np.float32(np.mean(v[-a:]))-np.float32(np.mean(v[-b:]))), b)
            run = 0
            for old, new in zip(v[-2:-11:-1], v[-1:-10:-1]):
                if not (new < old):
                    break
                run += 1
            put(f"{p}_declining_run_10", run, 10)
    for t in (30, 40):
        put(f"ul_margin_{t}", np.float32(values["ul_now"])-t, 1)
    slope = values["ul_slope_5"]
    put("ul_falling_5", slope < -1e-12 if np.isfinite(slope) else np.nan, 5)
    row = history.iloc[-1]
    x, y = float(row.x_m), float(row.y_m)
    valid = np.isfinite([x, y]).all() and (x != 0 or y != 0)
    site = sites.get(row.serving)
    put("x_m", x if valid else np.nan, 1)
    put("y_m", y if valid else np.nan, 1)
    put("serving_site_distance_m", np.hypot(x-site[0], y-site[1]) if valid and site else np.nan, 1)
    serving = history.serving.fillna("").tolist()
    changes = [i for i, (a, b) in enumerate(zip(serving[:-1], serving[1:]), 1) if a and b and a != b]
    for width in (5, 10, 60):
        put(f"serving_changes_{width}", sum(i >= 61-width for i in changes), width)
    put("serving_change_age_capped_59", 59-max(changes, default=0), 60)
    time = row.ts_utc.astimezone(timezone(timedelta(hours=7)))
    angle = 2*np.pi*(time.hour*3600 + time.minute*60 + time.second)/86400
    put("local_time_sin", np.sin(angle), 1)
    put("local_time_cos", np.cos(angle), 1)
    return values, widths


def verify_windows(samples, features, registry, config):
    by_id = features.set_index("anchor_id")
    sites = {r.site_id: (r.x_m, r.y_m) for r in pd.read_csv(PART/"sites.csv").itertuples()}
    declared = registry.set_index("feature").lookback_seconds.to_dict()
    order = registry.feature.tolist()
    def expected_group(key):
        prefix, _, statistic = key.partition("_")
        if prefix in ("ul", "dl"):
            dynamics = ("slope", "std", "range", "delta", "first_diff", "declining_run", "falling")
            return "F2" if statistic.startswith(dynamics) or "_minus_" in key else "F1"
        if prefix in ("rsrp", "sinr"):
            return "F3"
        if prefix in ("rtt", "loss"):
            return "F4"
        return "F5"
    require(registry.feature.map(expected_group).equals(registry.group), "feature registry group membership differs")
    for anchor_id, history in samples:
        values, widths = reference_features(history, sites, config)
        require(widths == declared, "rolling-window feature membership or lookback differs from registry")
        expected = np.asarray([values[k] for k in order], dtype=np.float32)
        actual = by_id.loc[anchor_id, order].to_numpy(dtype=np.float32)
        okay = np.isclose(expected, actual, atol=3e-6, rtol=2e-6, equal_nan=True)
        require(okay.all(), f"independent trailing calculation differs for anchor {anchor_id}: {np.array(order)[~okay]}")
    return len(samples)


def feature_profile(x, selected_sets, registry, train, test):
    fit, evaluation = x.iloc[train], x.iloc[test]
    rows = []
    for r in registry.itertuples(index=False):
        entry = dict(record_type="feature", feature=r.feature, lookback_seconds=r.lookback_seconds, group=r.group)
        entry.update({f"in_{key}": r.feature in columns for key, columns in selected_sets.items()})
        for part, df in (("fit", fit), ("evaluation", evaluation)):
            series = df[r.feature]
            counts = series.value_counts(dropna=True)
            observed = counts.sum()
            entry[f"{part}_missing_rows"] = len(series) - observed
            entry[f"{part}_missing_rate"] = 1 - observed / len(series)
            entry[f"{part}_unique_observed"] = len(counts)
            entry[f"{part}_dominant_observed_share"] = counts.iloc[0]/observed if observed else np.nan
        rows.append(entry)
    return pd.DataFrame(rows)


def verify_logistic(bundle, x, train, evaluation, config):
    fit = x.iloc[train][bundle.features].to_numpy(dtype=np.float32)
    score = x.iloc[evaluation][bundle.features].to_numpy(dtype=np.float32)
    median = np.array([np.median(c[~np.isnan(c)]) if np.isfinite(c).any() else 0 for c in fit.T], dtype=np.float32)
    np.testing.assert_allclose(bundle.imputer.statistics_, median, rtol=0, atol=0)
    train_filled = np.where(np.isnan(fit), median, fit)
    np.testing.assert_allclose(bundle.scaler.mean_, train_filled.mean(axis=0, dtype=np.float64), rtol=0, atol=2e-12)
    np.testing.assert_allclose(bundle.scaler.var_, train_filled.var(axis=0, dtype=np.float64), rtol=1e-11, atol=1e-12)
    filled = np.where(np.isnan(score), median, score)
    filled -= bundle.scaler.mean_
    filled /= bundle.scaler.scale_
    transformed = bundle.scaler.transform(bundle.imputer.transform(score))
    np.testing.assert_allclose(filled, transformed, rtol=2e-7, atol=4e-6)
    coef, intercept = bundle.estimator.coef_[0], bundle.estimator.intercept_[0]
    expected = bundle.raw(x.iloc[evaluation])
    np.testing.assert_allclose(expit(transformed @ coef + intercept), expected, rtol=0, atol=2e-12)
    error = np.max(np.abs(expit(filled @ coef + intercept) - expected))
    require(error <= 2e-6, "float32 independent preprocessing exceeds probability tolerance")
    est = bundle.estimator
    require(est.C == config["logistic_c"] and est.solver == "lbfgs" and est.l1_ratio == 0
            and est.class_weight is None and int(est.n_iter_[0]) < est.max_iter, "ablation regularization or convergence")
    return int(est.n_iter_[0]), error


def ablation_record(kind, model, evaluation, scores, raw, profile, train, expected, sample_count, fit_checks):
    columns = profile.loc[profile[f"in_{kind}"]]
    row = dict(record_type="ablation_summary", feature_set=kind, features=len(columns),
               labelled_evaluation_rows=len(evaluation), labelled_fit_rows=len(train),
               validation_average_precision=expected.validation_ap, locked_calibration=model.calibration_mode,
               average_precision=average_precision_score(evaluation.binary_target, scores),
               raw_average_precision=average_precision_score(evaluation.binary_target, raw),
               sigmoid_slope=float(model.calibrator.coef_[0, 0]) if model.calibrator is not None else np.nan,
               independent_window_anchors=sample_count, regularization_C=model.estimator.C,
               regularization="L2", solver_iterations=fit_checks[0], preprocessing_parity=True,
               independent_float32_probability_max_abs_error=fit_checks[1])
    for group in GROUPS:
        row[group] = int(columns.group.eq(group).sum())
    for part in ("fit", "evaluation"):
        row[f"{part}_missing_cells"] = int(columns[f"{part}_missing_rows"].sum())
        row[f"{part}_all_missing_features"] = int(columns[f"{part}_unique_observed"].eq(0).sum())
        row[f"{part}_constant_features"] = int(columns[f"{part}_unique_observed"].eq(1).sum())
        row[f"{part}_near_constant_features"] = int((columns[f"{part}_unique_observed"].gt(1) &
                                                     columns[f"{part}_dominant_observed_share"].ge(.99)).sum())
    row["fit_missing_cell_rate"] = row["fit_missing_cells"] / (len(columns) * len(train))
    row["evaluation_missing_cell_rate"] = row["evaluation_missing_cells"] / (len(columns) * len(evaluation))
    row["label_prevalence"] = float(evaluation.binary_target.mean())
    day_rows = []
    for date, group in evaluation.groupby("local_date", sort=True):
        s = scores[evaluation.index.get_indexer(group.index)]
        day_rows.append(dict(record_type="ablation_by_day", feature_set=kind, local_date=date,
                             labelled_evaluation_rows=len(group), label_prevalence=float(group.binary_target.mean()),
                             average_precision=average_precision_score(group.binary_target, s)))
    return row, day_rows


def reconcile_events(labels, probabilities, threshold, onset_map, left_censored, loss_sessions, model):
    positive, warned, by_session = defaultdict(list), defaultdict(list), defaultdict(list)
    false, unknown_alerts = [], 0
    for row, score in zip(labels.itertuples(), probabilities):
        alert = score >= threshold
        sid, t = row.session_id, row.ts_utc
        by_session[sid].append(t)
        if pd.isna(row.binary_target):
            unknown_alerts += int(alert)
        elif row.binary_target == 1:
            lead = int(row.first_observed_failure_lead_s)
            identifier = onset_map[sid, t + lead * SECOND]
            require(identifier == row.episode_id and 1 <= lead <= 10, "frozen first-onset attribution differs")
            positive[identifier].append(lead)
            if alert:
                warned[identifier].append(lead)
        elif alert:
            false.append((sid, t))
    false_keys = set(false)
    starts = sum(1 for sid, t in false if (sid, t - SECOND) not in false_keys)
    summary = published_csv("event_level_metrics").loc[
        lambda d: d.model.eq(model) & d.target_fpr.eq(.05)].iloc[0]
    known = int(labels.binary_target.notna().sum())
    opportunities = len(positive)
    ten = sum(10 in leads for leads in positive.values())
    detected = len(warned)
    timely = sum(10 in leads for leads in warned.values())
    n = len(onset_map)
    hours = known/3600
    counts = dict(events_with_observed_onset=n, left_censored_ul_episodes=left_censored,
                  unresolved_loss_sessions=loss_sessions, events_with_eligible_opportunity=opportunities,
                  events_with_timely_opportunity=ten, events_without_opportunity=n-opportunities,
                  events_without_timely_opportunity=n-ten, event_detections=detected, timely_events=timely,
                  events_missed_with_opportunity=opportunities-detected, timely_opportunities_missed=ten-timely,
                  repeated_alert_anchors=sum(len(group)-1 for group in warned.values()),
                  alerts_with_unresolved_target=unknown_alerts, confirmed_false_alert_seconds=len(false),
                  confirmed_false_alert_runs=starts, all_eligible_monitoring_session_hours=len(labels)/3600,
                  labelled_monitoring_session_hours=hours, detected_fraction=detected/n,
                  recall_given_opportunity=detected/opportunities, timely_fraction=timely/n,
                  timely_recall_given_opportunity=timely/ten, false_alert_runs_per_labelled_hour=starts/hours,
                  false_alert_seconds_per_labelled_hour=len(false)/hours)
    fractions = {"detected_fraction": (detected,n), "recall_given_opportunity": (detected,opportunities),
                 "timely_fraction": (timely,n), "timely_recall_given_opportunity": (timely,ten),
                 "false_alert_runs_per_labelled_hour": (starts,hours),
                 "false_alert_seconds_per_labelled_hour": (len(false),hours),
                 "labelled_monitoring_session_hours": (known,3600),
                 "all_eligible_monitoring_session_hours": (len(labels),3600)}
    reconciled = []
    for key, observed in counts.items():
        require(np.isclose(summary[key], observed, atol=2e-12, rtol=0), f"independent warning metric {key} differs")
        numerator, denominator = fractions.get(key, (None,None))
        reconciled.append(dict(metric=key, value=observed, phase3_value=summary[key], numerator=numerator,
                               denominator=denominator, check="MATCH"))
    previous = published_csv("warning_lead_time").loc[
        lambda d: d.model.eq(model) & d.target_fpr.eq(.05)].set_index("event_id")
    require(previous.index.is_unique and set(previous.index) == set(onset_map.values()), "published event IDs differ")
    for event, r in previous.iterrows():
        available = positive.get(event, [])
        alerts = warned.get(event, [])
        require((r.eligible_anchors, r.alerting_anchors, r.timely_opportunity, r.detected, r.timely) ==
                (len(available), len(alerts), 10 in available, bool(alerts), 10 in alerts)
                and (r.lead_seconds == max(alerts) if alerts else pd.isna(r.lead_seconds)),
                f"episode-level record differs: {event}")

    # Context only: some eligible anchors can be too close to two onsets to credit both.
    for times in by_session.values():
        times.sort()
    any_window, exact_ten = 0, 0
    for sid, onset in onset_map:
        times = by_session[sid]
        left = bisect_left(times, onset - 10 * SECOND)
        right = bisect_left(times, onset)
        any_window += int(right > left)
        exact_ten += int(right > left and times[left] == onset - 10 * SECOND)
    extras = dict(labelled_eligible_anchor_seconds=known, all_eligible_anchor_seconds=len(labels),
                  eligible_unknown_anchor_seconds=len(labels)-known,
                  duplicate_labelled_device_time_rows=int(labels.loc[labels.binary_target.notna()]
                                                           .duplicated(["device_id","ts_utc"]).sum()),
                  detected_only_at_lead_under_10s=detected-timely, sessions_with_confirmed_false_alerts=len({sid for sid,_ in false}),
                  events_with_any_eligible_anchor_in_prior_10s_without_first_hit_attribution=any_window,
                  events_with_eligible_anchor_at_exactly_10s_without_first_hit_attribution=exact_ten,
                  events_with_no_eligible_anchor_in_prior_10s=n-any_window,
                  events_with_opportunity_assigned_only_to_an_earlier_onset=any_window-opportunities,
                  events_with_no_eligible_anchor_at_exactly_10s=n-exact_ten,
                  events_with_exactly_10s_anchor_assigned_to_an_earlier_onset=exact_ten-ten)
    for key, observed in extras.items():
        reconciled.append(dict(metric=key, value=observed, check="INDEPENDENT_CONTEXT"))
    return pd.DataFrame(reconciled), dict(counts, **extras)


def write_report(fixed, groups, ev, snapshot):
    summary = groups.loc[groups.record_type.eq("ablation_summary")].set_index("feature_set")
    daily = groups.loc[groups.record_type.eq("ablation_by_day")].pivot(index="local_date", columns="feature_set",
                                                                      values="average_precision")
    full = summary.loc["full"]
    short = summary.loc["short_1_to_20"]
    long = summary.loc["long_30_to_60"]
    operating = published_csv("operating_thresholds_evaluation").loc[
        lambda d: d.model.eq("M2") & d.target_fpr.eq(.05)].iloc[0]
    common = published_csv("feature_registry").loc[lambda d:d.lookback_seconds.eq(1),"feature"].size

    def table(head, rows):
        return "\n".join(["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * len(head)) + " |",
                          *["| " + " | ".join(map(str, row)) + " |" for row in rows]])

    roc_table = table(["Model", "≤1% recall / FPR", "≤5% recall / FPR", "≤10% recall / FPR"],
        [[name,*[f"{r.recall:.2%} / {r.achieved_fpr:.4%}" for r in group.itertuples()]]
         for name,group in fixed.groupby("model", sort=False)])
    ablation_table = table(["Feature set", "Features", "Forward AP", "Temporal AP", "Fit missing cells",
                            "Temporal missing cells", "Temporal constant / near-constant"],
        [[kind,int(r.features),f"{r.validation_average_precision:.4f}",f"{r.average_precision:.4f}",
          f"{int(r.fit_missing_cells):,} ({r.fit_missing_cell_rate:.4%})",
          f"{int(r.evaluation_missing_cells):,} ({r.evaluation_missing_cell_rate:.4%})",
          f"{int(r.evaluation_constant_features)} / {int(r.evaluation_near_constant_features)}"]
         for kind,r in summary.iterrows()])
    day_table = table(["Local date", "Short AP", "Current + long AP", "Full AP"],
        [[date,f"{r.short_1_to_20:.4f}",f"{r.long_30_to_60:.4f}",f"{r.full:.4f}"] for date,r in daily.iterrows()])
    all_events = ev["events_with_observed_onset"]
    any_opportunity = ev["events_with_eligible_opportunity"]
    timely_opportunity = ev["events_with_timely_opportunity"]
    detected = ev["event_detections"]
    timely = ev["timely_events"]
    hashes = table(["Protected artifact", "SHA-256"], [[f"`{p}`",snapshot[p]] for p in (MODEL_PATH,PRED_PATH,LOCK_PATH)])
    command = r".\.venv-task3\Scripts\python.exe -B scripts/verify_task3.py"
    text = f"""# Task 3.1 — Final verification

**PASS_WITH_WARNINGS.** The frozen Logistic Regression, official submission and operating thresholds remain the Task 3 outputs. This addendum qualifies how the benchmark and operational rates should be read. [Original execution report](TASK3_FINAL_EXECUTION_REPORT.md)

## 1. Recall at a common empirical false-positive budget

The retrospective ROC uses the same 790 positive and 13,617 negative anchors for every family. For each budget, it accepts score groups in decreasing order up to the last whole group allowed by the integer false-positive count. Ties stay together, with no random allocation or interpolation. A constant score can emit no alarms at all three budgets. Every point agrees with an independent call to scikit-learn's full ROC function.

{roc_table}

These thresholds were derived using the evaluation labels, so they describe retrospective discrimination. For the prospective-threshold simulation, the cutoff was chosen on the earlier operating day. The locked M2 cutoff targeting 5% attained **{operating.recall:.2%} recall at {operating.fpr:.2%} FPR** in the later block. The retrospective cutoffs carry no deployment or selection authority. [Fixed-FPR detail](../outputs/task3/fixed_fpr_comparison.csv) · [Original locked operating benchmark](../outputs/task3/operating_thresholds_evaluation.csv)

## 2. Why the ablation differs

{ablation_table}

The short variant uses lookbacks of 1–20 seconds inclusive. The current + long variant uses the current measurements and lookbacks of 30–60 seconds inclusive. Both include the same {common} one-second variables. Their rolling, lagged and serving-context variables differ. The full set includes both arms and the two 20-second lag predictors, which have a 21-second inclusive lookback. Temporal constants are all spatial or serving-context predictors. These are comparisons of feature sets with different dimensions, so they do not isolate window length or identify the contribution of an individual variable.

Every arm used the same {int(full.labelled_fit_rows):,} fit labels and {int(full.labelled_evaluation_rows):,} temporal labels. Independent calculation checked all {int(full.features)} registry entries on {int(full.independent_window_anchors)} observed histories, using explicit trailing windows through the anchor and verifying the source-second linkage. The verification independently matched the {int(full.labelled_evaluation_rows):,} observed labels plus {ev["eligible_unknown_anchor_seconds"]:,} unresolved anchors to timestamps and future outcomes. The chronological role footprints and sessions were disjoint. Near-constant means a nonconstant predictor with at least 99% of its observed values in a single value.

Every variant used the same L2 coefficient `C={full.regularization_C}`, unweighted LBFGS, training-only median imputation and scaling. Independently computed medians and scale moments matched. Independent float32 preprocessing agreed to within an absolute probability difference of {summary.independent_float32_probability_max_abs_error.max():.2g}. Score replay used the original estimator preprocessing. Short AP was {short.raw_average_precision:.6f} before sigmoid and {short.average_precision:.6f} after it, close to the observed prevalence of {full.label_prevalence:.2%} in the temporal block. The missingness, variance and alignment checks expose no failure that explains the short arm. The scores support a much weaker ranking with its short-feature set in this period.

{day_table}

Current + long beat full on aggregate temporal AP by {long.average_precision-full.average_precision:.4f}, while full led by {full.validation_average_precision-long.validation_average_precision:.4f} in the earlier forward benchmark that informed the frozen decision. Window content, covariance among features and performance variation across dates limit an attribution of this reversal. [Ablation audit and predictor profiles](../outputs/task3/ablation_verification.csv)

## 3. Operational warning accounting

Rebuilt episode onsets from consecutive audited UL readings and reconstructed the next 10 seconds for every healthy anchor. Each anchor is credited to the first observed onset in its future window.

| Metric | Numerator / denominator | Recall |
| --- | --- | --- |
| Detected, unconditional | {detected} / {all_events} observed-onset episodes | {ev["detected_fraction"]:.2%} |
| Detected, conditional on opportunity | {detected} / {any_opportunity} episodes with an eligible anchor assigned | {ev["recall_given_opportunity"]:.2%} |
| Exactly 10 seconds, unconditional | {timely} / {all_events} observed-onset episodes | {ev["timely_fraction"]:.2%} |
| Exactly 10 seconds, conditional on opportunity | {timely} / {timely_opportunity} with an eligible anchor assigned at −10 s | {ev["timely_recall_given_opportunity"]:.2%} |

Of the {all_events} episodes, {ev["events_missed_with_opportunity"]} had an assigned opportunity but no alarm. The {ev["events_without_opportunity"]} episodes without an assigned opportunity comprise {ev["events_with_no_eligible_anchor_in_prior_10s"]} with no eligible anchor in the preceding 10 seconds and {ev["events_with_opportunity_assigned_only_to_an_earlier_onset"]} whose eligible anchors were credited to earlier onsets. Of the {timely_opportunity} episodes with an assigned −10 s opportunity, {ev["timely_opportunities_missed"]} had no timely alarm. A further {ev["events_with_exactly_10s_anchor_assigned_to_an_earlier_onset"]} episodes had an eligible −10 s anchor credited to an earlier onset. The published convention credits a forecast once to its first observed event.

A false-alarm cluster is a maximal run of consecutive one-second false alarms within one session. An ineligible second, a negative second without an alarm, a positive second, an unresolved second or a session boundary ends the run. {ev["confirmed_false_alert_seconds"]} false-alarm seconds form **{ev["confirmed_false_alert_runs"]} clusters**. The denominator is {ev["labelled_eligible_anchor_seconds"]:,} eligible labelled session-seconds ({ev["labelled_monitoring_session_hours"]:.6f} session-hours), including both classes and counting concurrent sessions separately. The result is **{ev["false_alert_runs_per_labelled_hour"]:.2f} clusters per labelled session-hour**. Of {ev["all_eligible_anchor_seconds"]:,} eligible session-seconds, {ev["eligible_unknown_anchor_seconds"]} were unresolved, including {ev["alerts_with_unresolved_target"]} that alarmed. They were excluded from that rate. {ev["left_censored_ul_episodes"]} already-low trace starts and {ev["unresolved_loss_sessions"]} documented loss sessions without timely onset evidence are reported separately. [Event reconciliation](../outputs/task3/event_metric_reconciliation.csv)

The episode recall, alarm rate, three-day evaluation and unmeasured end-to-end actuation time limit the evidence to a research benchmark. A timestamp lead of 10 seconds leaves zero measured margin for sensing, transmission, decision or actuation.

## 4. Target and evidence still needed

The frozen probabilities estimate the observed **UL <30 Mbps within (t, t+10 s]** proxy among eligible NR_SA quay-crane anchors. The official composite includes link loss. The session abort marker and missing telemetry do not identify a loss onset or distinguish a verified disconnection from absent monitoring during a particular ten-second interval.

The composite requires synchronized timestamped loss and recovery telemetry linked to session, device and network IDs. The clock convention, offset and timestamp resolution must support second-level matching to UL samples. For each event, retain direct loss detection or a reliable last-confirmed-up/first-confirmed-down interval, plus enough heartbeat coverage to distinguish an observed connected interval from missing monitoring. Classify a loss inside the forecast horizon only when its observed onset or entire admissible onset interval is inside that horizon. Preserve uncertainty for intervals spanning a boundary. A composite negative requires adequate connectivity monitoring over the entire horizon. [Candidate specification](../source/Candidate_Package/Part1_5G_Smart_Port/README_CANDIDATE.md) · [Original target definition](TASK3_TARGET_DEFINITION.md)

## 5. Integrity and reproduction

Checked SHA-256 for {len(snapshot)} paths before and after publication, including the Task 3 manifest itself. Individual baseline scores other than the saved Logistic Regression were not persisted. Reconstructed those scores locally with the exact frozen fit specification, stored tree rounds and calibration mode. Required agreement with previously published AP, Brier and operating-point counts before using the scores. The verifier issues no selection call, writes no model files and runs no official held-out inference.

{hashes}

```powershell
{command}
```

The Task 4 proposal is delivered in `submission/`.
"""
    (ROOT / "docs/TASK3_FINAL_VERIFICATION.md").write_text(text, encoding="utf-8", newline="\n")


def main():
    verify_runtime()
    snapshot = baseline_hashes()
    lock = json.loads((ROOT / LOCK_PATH).read_text(encoding="utf-8"))
    config = lock["hyperparameters"]
    with (ROOT / "configs/project.yaml").open(encoding="utf-8") as handle:
        spec = yaml.safe_load(handle)["pqos"]
    locked = joblib.load(ROOT / MODEL_PATH)
    require(lock["model"] == locked.family == "M2" and lock["feature_set"] == "full"
            and lock["features"] == locked.features and locked.calibration_mode == lock["calibration"]
            and lock["primary_fpr"] == .05, "frozen Logistic Regression lock")
    labels = pd.read_parquet(DATA / "development_labels.parquet")
    features = pd.read_parquet(DATA / "development_features.parquet")
    plan = pd.read_parquet(DATA / "fold_assignments.parquet")
    events = pd.read_parquet(DATA / "event_registry.parquet")
    roster = pd.read_parquet(ROOT / "data/audited/audited_sessions.parquet")
    registry = published_csv("feature_registry")
    require(features.columns.tolist() == ["anchor_id", *registry.feature] and registry.feature.is_unique,
            "full registry mismatch")
    blocks = deployment_indices(labels, features, plan)
    fit = blocks["fit"][labels.iloc[blocks["fit"]].binary_target.notna().to_numpy()]
    temporal = blocks["temporal_evaluation"]
    eval_labels = labels.iloc[temporal]
    known = eval_labels.binary_target.notna().to_numpy()
    known_eval = eval_labels.loc[known]
    truth = known_eval.binary_target.to_numpy(dtype=int)
    onset_map, left_censored, losses, samples = rebuild_observations(eval_labels, features.iloc[temporal], roster, events, spec)
    sampled = verify_windows(samples, features, registry, config)
    print(f"Verified {len(eval_labels)} timestamp-aligned anchors and {sampled} independent rolling-feature windows.", flush=True)

    threshold_rows = published_csv("operating_thresholds")
    original_eval = published_csv("operating_thresholds_evaluation")
    benchmark = published_csv("model_comparison").set_index("model")
    ablations = published_csv("ablation_results").set_index("feature_set")
    subsets = {kind: select_features(registry, "M2", kind) for kind in ablations.index}
    profile = feature_profile(features, subsets, registry, fit, temporal[known])
    roc, ablation_rows = [], []
    pairs = [(model, r.feature_set) for model, r in benchmark.iterrows()]
    pairs.extend(("M2", kind) for kind in ablations.index if kind != "full")
    for model, kind in pairs:
        main_benchmark = kind == benchmark.loc[model,"feature_set"]
        expect = benchmark.loc[model] if main_benchmark else ablations.loc[kind]
        operating = threshold_rows[threshold_rows.model.eq(model) & threshold_rows.feature_set.eq(kind)]
        require(len(operating) == 3 and operating.calibration.nunique() == 1, "missing frozen operating points")
        mode = operating.calibration.iloc[0]
        rounds = int(expect.iterations) if main_benchmark and pd.notna(expect.iterations) else None
        columns = subsets[kind] if model == "M2" else select_features(registry, model, kind)
        require(len(columns) == expect.features, f"replayed feature count {model}/{kind}")
        bundle = replay(model, kind, columns, features, labels, blocks, config, mode, rounds, locked)
        all_p = bundle.predict(features.iloc[temporal])
        evaluation_thresholds = original_eval[original_eval.model.eq(model)] if main_benchmark else operating.iloc[:0]
        verify_existing_scores(model, kind, truth, all_p[known], evaluation_thresholds, expect)
        op_labels = labels.iloc[blocks["operating"]].binary_target
        op_known = op_labels.notna()
        op_p = bundle.predict(features.iloc[blocks["operating"]])
        verify_existing_scores(model, kind, op_labels[op_known].to_numpy(dtype=int), op_p[op_known],
                               operating, operating.iloc[0])
        if main_benchmark:
            roc.extend(dict(model=model, feature_set=kind, calibration=mode, scope="RETROSPECTIVE_TEMPORAL_ROC",
                            **point) for point in empirical_points(truth,all_p[known]))
        if model == "M2":
            fit_checks = verify_logistic(bundle, features, fit, temporal, config)
            raw = bundle.raw(features.iloc[temporal])
            row, days = ablation_record(kind, bundle, known_eval, all_p[known], raw[known], profile, fit,
                                         ablations.loc[kind], sampled, fit_checks)
            ablation_rows.extend([row,*days])
            if kind == "full":
                locked_p = all_p
    same_score = empirical_points(np.array([1,0,0,0]),np.full(4,.2))
    require(all(p["alert_rule"]=="NO_ALERTS" for p in same_score), "ties in an all-equal score vector")
    mixed = empirical_points(np.array([1,0,1,0,0]),np.array([.9,.8,.8,.7,.6]),(1,34))
    require([(r["tp"], r["fp"]) for r in mixed] == [(1,0),(2,1)], "whole tie groups at the cutoff")

    events_frame, operations = reconcile_events(eval_labels, locked_p, lock["cutoff"]["0.05"], onset_map,
                                                 left_censored, losses, lock["model"])
    fixed = pd.DataFrame(roc).sort_values(["model","target_fpr"])
    groups = pd.DataFrame(ablation_rows)
    audit = pd.concat([groups, profile], ignore_index=True)
    require(baseline_hashes() == snapshot, "protected artifacts changed during verification")
    fixed.to_csv(OUT / "fixed_fpr_comparison.csv", index=False, lineterminator="\n")
    audit.to_csv(OUT / "ablation_verification.csv", index=False, lineterminator="\n")
    events_frame.to_csv(OUT / "event_metric_reconciliation.csv", index=False, lineterminator="\n")
    write_report(fixed, groups, operations, snapshot)
    require(baseline_hashes() == snapshot, "protected artifacts changed during publication")
    print(f"Verified {len(snapshot)} existing paths, including all locked deliverables.", flush=True)


if __name__ == "__main__":
    main()
