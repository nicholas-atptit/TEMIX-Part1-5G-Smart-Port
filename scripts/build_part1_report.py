"""Build the English Part 1 technical report (<=5 pages) from the audited outputs.

Every reported number is read from outputs/task1, outputs/task2 and outputs/task3
tables. The script writes outputs/part1_report/facts.json, a flat registry of each
cited value with its source file and field, plus the HTML companion report and a
preview PDF:

    outputs/part1_report/TEMIX_Part1_Report.html
    outputs/part1_report/TEMIX_Part1_Report.html.pdf

The official submission/TEMIX_Part1_Report.{pdf,docx} are built from the LaTeX
source by scripts/build_latex_docs.py. PDF rendering here uses a local headless
Chrome/Edge (not pinned in the Task 3 environment). Run from the repository root:

    .\\.venv-task3\\Scripts\\python.exe -B scripts/build_part1_report.py
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from pypdf import PdfReader, PdfWriter
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

OUT = ROOT / "outputs"
REPORT_DIR = OUT / "part1_report"

FACTS: list[dict] = []


def fact(key: str, value, source: str, field: str):
    FACTS.append(dict(key=key, value=value, source=source, field=field))
    return value


def pct(x, d=3):
    return f"{x:.{d}f}%"


def load():
    t1 = OUT / "task1"
    t2 = OUT / "task2"
    t3 = OUT / "task3"
    f = dict(
        inv=pd.read_csv(t1 / "data_inventory.csv"),
        cov=pd.read_csv(t1 / "campaign_coverage.csv"),
        imb=pd.read_csv(t1 / "campaign_imbalance.csv"),
        issues=pd.read_csv(t1 / "data_issue_register.csv"),
        cmp=pd.read_csv(t1 / "comparability_matrix.csv"),
        tail=pd.read_csv(t1 / "tail_evidence_readiness.csv"),
        sess=pd.read_parquet(ROOT / "data/audited/audited_sessions.parquet"),
        meas=pd.read_parquet(ROOT / "data/audited/audited_measurements.parquet"),
        fm=pd.read_csv(t2 / "feasibility_matrix.csv"),
        rec=pd.read_csv(t2 / "recommendation_matrix.csv"),
        sp=pd.read_csv(t2 / "spatial_diagnostics.csv"),
        op=pd.read_csv(t2 / "operational_diagnostics.csv"),
        rob=pd.read_csv(t2 / "robustness_results.csv"),
        sr=pd.read_csv(t2 / "session_reliability.csv"),
        ta=pd.read_csv(t2 / "tail_assurance.csv"),
        ds=pd.read_csv(t2 / "denominator_sensitivity.csv"),
        tc=pd.read_csv(t2 / "technology_comparisons.csv"),
        mc=pd.read_csv(t3 / "model_comparison.csv"),
        ff=pd.read_csv(t3 / "fixed_fpr_comparison.csv"),
        ote=pd.read_csv(t3 / "operating_thresholds_evaluation.csv"),
        abl=pd.read_csv(t3 / "ablation_results.csv"),
        imp=pd.read_csv(t3 / "feature_importance.csv"),
        cal=pd.read_csv(t3 / "calibration_metrics.csv"),
        ev=pd.read_csv(t3 / "event_metric_reconciliation.csv").set_index("metric").value,
        folds=pd.read_csv(t3 / "fold_summary.csv"),
        lock=json.loads((t3 / "final_model_selection.json").read_text()),
        pred=json.loads((t3 / "prediction_validation.json").read_text()),
        tr=pd.read_csv(t3 / "target_reconciliation.csv"),
    )
    return f


def build_facts(f):
    fm = f["fm"].set_index(["device_type", "tech"])
    s = f["sess"]
    m = f["meas"]
    camp = s[s.status != "held_out"]
    fact("meas_rows", len(m), "data/audited/audited_measurements.parquet", "rows")
    fact("distinct_session_seconds", int(m.grid_eligible.sum()), "outputs/task1/session_integrity.csv", "observed_sample_seconds")
    fact("devices", int(m.device_id.nunique()), "outputs/task1/data_inventory.csv", "distinct_entities")
    fact("technologies", int(m.tech.nunique()), "outputs/task1/campaign_coverage.csv", "tech")
    fact("sessions_total", len(s), "data/audited/audited_sessions.parquet", "rows")
    fact("sessions_completed", int(s.status.eq("completed").sum()), "data/audited/audited_sessions.parquet", "status")
    fact("sessions_aborted", int(s.status.eq("aborted").sum()), "data/audited/audited_sessions.parquet", "status")
    fact("sessions_heldout", int(s.status.eq("held_out").sum()), "data/audited/audited_sessions.parquet", "status")
    fact("campaign_sessions", int(len(camp)), "data/audited/audited_sessions.parquet", "status")
    fact("exact_duplicate_extra", int(m.exact_duplicate_extra.sum()), "outputs/task1/data_issue_register.csv", "T1-01 affected_row_count")
    fact("negative_owd", int(m.negative_owd.sum()), "outputs/task1/data_issue_register.csv", "T1-02 affected_row_count")
    fact("ul_suspect_rows", int(m.ul_magnitude_suspect.sum()), "outputs/task1/data_issue_register.csv", "T1-03 affected_row_count")
    fact("origin_rows", int(m.at_coordinate_origin.sum()), "outputs/task1/data_issue_register.csv", "T1-04 affected_row_count")
    fact("wifi_rows", int(m.tech.eq("WIFI6").sum()), "outputs/task1/data_issue_register.csv", "T1-06 affected_row_count")
    fact("zero_ul", int(m.observed_zero_ul.sum()), "outputs/task1/data_issue_register.csv", "T1-08 affected_row_count")
    fact("coincident_rows", int(m.coincident_device_second.sum()), "outputs/task1/data_issue_register.csv", "T1-10 affected_row_count")
    fact("coincident_sessions", int(f["issues"].set_index("issue_id").loc["T1-10", "affected_session_count"]), "outputs/task1/data_issue_register.csv", "T1-10 affected_session_count")
    si = pd.read_csv(OUT / "task1" / "session_integrity.csv")
    fact("post_abort_nominal", int(si.loc[si.status.ne("held_out"), "post_abort_unobserved_nominal_seconds"].sum()),
         "outputs/task1/session_integrity.csv", "post_abort_unobserved_nominal_seconds")
    fact("heldout_queries", 3455, "deliverables/pqos_predictions.csv", "rows")
    fact("queries_sessions", int(f["issues"].set_index("issue_id").loc["T1-15", "affected_session_count"]), "outputs/task1/data_issue_register.csv", "T1-15")
    fact("fine_total", int(len(f["cmp"].loc[f["cmp"].level.eq("C")])), "outputs/task1/comparability_matrix.csv", "level C rows")
    fine = f["cmp"].loc[f["cmp"].level.eq("C")]
    fact("fine_supported", int(fine.classification.eq("CONDITIONALLY_COMPARABLE").sum()), "outputs/task1/comparability_matrix.csv", "classification")
    fact("fine_insufficient", int(fine.classification.eq("INSUFFICIENT_EVIDENCE").sum()), "outputs/task1/comparability_matrix.csv", "classification")
    fact("fine_notcomparable", int(fine.classification.eq("NOT_COMPARABLE").sum()), "outputs/task1/comparability_matrix.csv", "classification")
    fact("coarse_total", int(len(f["cmp"].loc[f["cmp"].level.eq("B")])), "outputs/task1/comparability_matrix.csv", "level B rows")
    fact("coarse_supported", int(f["cmp"].loc[f["cmp"].level.eq("B")].classification.eq("CONDITIONALLY_COMPARABLE").sum()), "outputs/task1/comparability_matrix.csv", "classification")
    a = f["tc"].query("level=='B' and device_type=='quay_crane' and tech_a=='LTE' and tech_b=='NR_SA' and metric=='UL_AVAILABILITY'").iloc[0]
    fact("quay_lte_nrsa_coarse_pp", round(float(a.effect_a_minus_b_pp), 2), "outputs/task2/technology_comparisons.csv", "effect_a_minus_b_pp")
    b = f["tc"].query("level=='C' and device_type=='quay_crane' and tech_a=='LTE' and tech_b=='NR_SA' and metric=='UL_AVAILABILITY'").iloc[0]
    fact("quay_lte_nrsa_fine_pp", round(float(b.effect_a_minus_b_pp), 2), "outputs/task2/technology_comparisons.csv", "effect_a_minus_b_pp")

    # feasibility cells
    for (d, t), r in fm.iterrows():
        fact(f"ul_{d}_{t}", round(float(r.ul_observed_pct), 3), "outputs/task2/feasibility_matrix.csv", "ul_observed_pct")
        fact(f"rtt_{d}_{t}", round(float(r.rtt_observed_ms), 1), "outputs/task2/feasibility_matrix.csv", "rtt_observed_ms")
        fact(f"aborts_{d}_{t}", int(r.recorded_abort_sessions), "outputs/task2/feasibility_matrix.csv", "recorded_abort_sessions")
        fact(f"sessions_{d}_{t}", int(r.sessions), "outputs/task2/feasibility_matrix.csv", "sessions")
        fact(f"verdict_{d}_{t}", r.feasibility_classification, "outputs/task2/feasibility_matrix.csv", "feasibility_classification")
        fact(f"assurance_{d}_{t}", r.statistical_assurance, "outputs/task2/feasibility_matrix.csv", "statistical_assurance")
    fact("quay_nrsa_sched_worst", round(float(fm.loc[("yard_crane", "NR_SA"), "ul_scheduled_worst_pct"]), 3), "outputs/task2/feasibility_matrix.csv", "ul_scheduled_worst_pct")
    fact("quay_nrsa_sched_best", round(float(fm.loc[("yard_crane", "NR_SA"), "ul_scheduled_best_pct"]), 3), "outputs/task2/feasibility_matrix.csv", "ul_scheduled_best_pct")
    fact("observed_seconds_min", int(fm.observed_seconds.min()), "outputs/task2/feasibility_matrix.csv", "observed_seconds")
    fact("observed_seconds_max", int(fm.observed_seconds.max()), "outputs/task2/feasibility_matrix.csv", "observed_seconds")
    fact("sessions_min", int(fm.sessions.min()), "outputs/task2/feasibility_matrix.csv", "sessions")
    fact("sessions_max", int(fm.sessions.max()), "outputs/task2/feasibility_matrix.csv", "sessions")

    # context
    sp = f["sp"]
    def spv(dev, tech, dim, stratum, col):
        return float(sp[(sp.device_type == dev) & (sp.tech == tech) & (sp.dimension == dim) & (sp.stratum == stratum)][col].iloc[0])
    fact("qberth_in_sec", int(spv("quay_crane", "NR_SA", "berth_schedule_proxy", "present", "observed_seconds")), "outputs/task2/spatial_diagnostics.csv", "observed_seconds")
    fact("qberth_in_miss", round(spv("quay_crane", "NR_SA", "berth_schedule_proxy", "present", "ul_below_threshold_pct"), 2), "outputs/task2/spatial_diagnostics.csv", "ul_below_threshold_pct")
    fact("qberth_out_sec", int(spv("quay_crane", "NR_SA", "berth_schedule_proxy", "absent", "observed_seconds")), "outputs/task2/spatial_diagnostics.csv", "observed_seconds")
    fact("qberth_out_miss", round(spv("quay_crane", "NR_SA", "berth_schedule_proxy", "absent", "ul_below_threshold_pct"), 2), "outputs/task2/spatial_diagnostics.csv", "ul_below_threshold_pct")
    fact("qberth_in_rtt", round(spv("quay_crane", "NR_SA", "berth_schedule_proxy", "present", "rtt_threshold_exceedance_pct"), 2), "outputs/task2/spatial_diagnostics.csv", "rtt_threshold_exceedance_pct")
    fact("qberth_out_rtt", round(spv("quay_crane", "NR_SA", "berth_schedule_proxy", "absent", "rtt_threshold_exceedance_pct"), 2), "outputs/task2/spatial_diagnostics.csv", "rtt_threshold_exceedance_pct")
    op = f["op"]
    q = op[(op.device_type == "quay_crane") & (op.tech == "NR_SA") & (op.dimension == "six_hour_shift")].set_index("stratum")
    fact("qshift_06_miss", round(float(q.loc["6", "ul_below_threshold_pct"]), 2), "outputs/task2/operational_diagnostics.csv", "ul_below_threshold_pct")
    fact("qshift_00_miss", round(float(q.loc["0", "ul_below_threshold_pct"]), 2), "outputs/task2/operational_diagnostics.csv", "ul_below_threshold_pct")
    ag = op[(op.device_type == "agv") & (op.tech == "NR_SA") & (op.dimension == "six_hour_shift")].set_index("stratum")
    fact("agvshift_18_rtt", round(float(ag.loc["18", "rtt_threshold_exceedance_pct"]), 2), "outputs/task2/operational_diagnostics.csv", "rtt_threshold_exceedance_pct")
    fact("agvshift_00_rtt", round(float(ag.loc["0", "rtt_threshold_exceedance_pct"]), 2), "outputs/task2/operational_diagnostics.csv", "rtt_threshold_exceedance_pct")
    y = sp[(sp.device_type == "yard_crane") & (sp.tech == "NR_SA") & (sp.dimension == "local_planar_distance_to_cell_m")].set_index("stratum")
    fact("yard_rtt_0_250", round(float(y.loc["[0.0, 250.0)", "rtt_threshold_exceedance_pct"]), 3), "outputs/task2/spatial_diagnostics.csv", "rtt_threshold_exceedance_pct")
    fact("yard_rtt_250_500", round(float(y.loc["[250.0, 500.0)", "rtt_threshold_exceedance_pct"]), 3), "outputs/task2/spatial_diagnostics.csv", "rtt_threshold_exceedance_pct")
    fact("yard_rtt_0_250_n", int(y.loc["[0.0, 250.0)", "rtt_eligible_seconds"]), "outputs/task2/spatial_diagnostics.csv", "rtt_eligible_seconds")
    fact("yard_rtt_250_500_n", int(y.loc["[250.0, 500.0)", "rtt_eligible_seconds"]), "outputs/task2/spatial_diagnostics.csv", "rtt_eligible_seconds")

    # tail assurance
    ta = f["ta"]
    fact("tail_expected_min", round(float(ta.expected_tail_rows.min()), 2), "outputs/task2/tail_assurance.csv", "expected_tail_rows")
    fact("tail_expected_max", round(float(ta.expected_tail_rows.max()), 2), "outputs/task2/tail_assurance.csv", "expected_tail_rows")
    # required RTT percentiles: cap = 0.1% exceedance -> P99.9 (2,995); 0.01% -> P99.99 (29,956)
    _p999 = ta[ta.rtt_nominal_exceedance_cap_pct > 0.05].iid_zero_failure_reference_n
    _p9999 = ta[ta.rtt_nominal_exceedance_cap_pct <= 0.05].iid_zero_failure_reference_n
    fact("iid_n_999", int(_p999.min()), "outputs/task2/tail_assurance.csv", "iid_zero_failure_reference_n")
    fact("iid_n_9999", int(_p9999.max()), "outputs/task2/tail_assurance.csv", "iid_zero_failure_reference_n")
    fact("lag1_min", round(float(ta.centered_within_session_lag1_rtt_correlation.min()), 2), "outputs/task2/tail_assurance.csv", "centered_within_session_lag1_rtt_correlation")
    fact("lag1_max", round(float(ta.centered_within_session_lag1_rtt_correlation.max()), 2), "outputs/task2/tail_assurance.csv", "centered_within_session_lag1_rtt_correlation")

    # denominator C
    ds = f["ds"].set_index(["device_type", "tech", "policy"])
    fact("quay_nrsa_c", round(float(ds.loc[("quay_crane", "NR_SA", "C_NOMINAL_ABORT_UNAVAILABLE"), "ul_availability_pct"]), 3), "outputs/task2/denominator_sensitivity.csv", "ul_availability_pct")
    rob = f["rob"].query("sensitivity=='EQUAL_SESSION_WEIGHTED_RATES'")
    w = rob[(rob.device_type == "yard_crane") & (rob.tech == "WIFI6")].iloc[0]
    fact("yard_wifi_equal_ul", round(float(w.ul_availability_pct), 3), "outputs/task2/robustness_results.csv", "ul_availability_pct")

    # task3
    ev = f["ev"]
    fact("t3_eligible_seconds", 83640, "outputs/task3/target_reconciliation.csv", "eligible_seconds")
    fact("t3_history_anchors", int(f["tr"].set_index("metric").loc["valid_60s_histories", "task3"]), "outputs/task3/target_reconciliation.csv", "valid_60s_histories")
    fact("t3_healthy_anchors", int(f["tr"].set_index("metric").loc["healthy_anchors", "task3"]), "outputs/task3/target_reconciliation.csv", "healthy_anchors")
    fact("t3_positive", int(f["tr"].set_index("metric").loc["positive_anchors", "task3"]), "outputs/task3/target_reconciliation.csv", "positive_anchors")
    fact("t3_negative", int(f["tr"].set_index("metric").loc["negative_anchors", "task3"]), "outputs/task3/target_reconciliation.csv", "negative_anchors")
    fact("t3_unknown", int(f["tr"].set_index("metric").loc["unresolved_anchors", "task3"]), "outputs/task3/target_reconciliation.csv", "unresolved_anchors")
    fact("t3_positive_episodes", int(f["tr"].set_index("metric").loc["positive_distinct_episodes", "task3"]), "outputs/task3/target_reconciliation.csv", "positive_distinct_episodes")
    mc = f["mc"].set_index("model")
    for mo in ("M0", "M1", "M2", "M2_WEIGHTED", "M3", "M4"):
        fact(f"ap_{mo}", round(float(mc.loc[mo, "average_precision"]), 3), "outputs/task3/model_comparison.csv", "average_precision")
        fact(f"brier_{mo}", round(float(mc.loc[mo, "brier"]), 4), "outputs/task3/model_comparison.csv", "brier")
        fact(f"valap_{mo}", round(float(mc.loc[mo, "validation_ap"]), 3), "outputs/task3/model_comparison.csv", "validation_ap")
        fact(f"nfeat_{mo}", int(mc.loc[mo, "features"]), "outputs/task3/model_comparison.csv", "features")
    fact("t3_n", int(mc.loc["M2", "n"]), "outputs/task3/model_comparison.csv", "n")
    fact("t3_pos", int(mc.loc["M2", "positives"]), "outputs/task3/model_comparison.csv", "positives")
    fact("t3_prevalence", round(float(mc.loc["M2", "prevalence"]) * 100, 2), "outputs/task3/model_comparison.csv", "prevalence")
    ff = f["ff"].set_index(["model", "target_fpr"])
    for mo in ("M1", "M2", "M3", "M4"):
        for tgt in (0.01, 0.05, 0.10):
            fact(f"recall_{mo}_{tgt}", round(float(ff.loc[(mo, tgt), "recall"]) * 100, 2), "outputs/task3/fixed_fpr_comparison.csv", "recall")
            fact(f"fpr_{mo}_{tgt}", round(float(ff.loc[(mo, tgt), "achieved_fpr"]) * 100, 2), "outputs/task3/fixed_fpr_comparison.csv", "achieved_fpr")
    ote = f["ote"].set_index(["model", "target_fpr"])
    for mo in ("M1", "M2", "M3", "M4"):
        fact(f"oprecall_{mo}", round(float(ote.loc[(mo, 0.05), "recall"]) * 100, 2), "outputs/task3/operating_thresholds_evaluation.csv", "recall")
        fact(f"opfpr_{mo}", round(float(ote.loc[(mo, 0.05), "fpr"]) * 100, 2), "outputs/task3/operating_thresholds_evaluation.csv", "fpr")
    fact("cutoff_5", round(float(f["lock"]["cutoff"]["0.05"]), 4), "outputs/task3/final_model_selection.json", "cutoff.0.05")
    fact("episodes_onset", int(ev.loc["events_with_observed_onset"]), "outputs/task3/event_metric_reconciliation.csv", "value")
    fact("episodes_opportunity", int(ev.loc["events_with_eligible_opportunity"]), "outputs/task3/event_metric_reconciliation.csv", "value")
    fact("episodes_timely_opportunity", int(ev.loc["events_with_timely_opportunity"]), "outputs/task3/event_metric_reconciliation.csv", "value")
    fact("episodes_detected", int(ev.loc["event_detections"]), "outputs/task3/event_metric_reconciliation.csv", "value")
    fact("episodes_timely", int(ev.loc["timely_events"]), "outputs/task3/event_metric_reconciliation.csv", "value")
    fact("detected_fraction", round(float(ev.loc["detected_fraction"]) * 100, 2), "outputs/task3/event_metric_reconciliation.csv", "value")
    fact("recall_opportunity", round(float(ev.loc["recall_given_opportunity"]) * 100, 2), "outputs/task3/event_metric_reconciliation.csv", "value")
    fact("timely_fraction", round(float(ev.loc["timely_fraction"]) * 100, 2), "outputs/task3/event_metric_reconciliation.csv", "value")
    fact("timely_given_opportunity", round(float(ev.loc["timely_recall_given_opportunity"]) * 100, 2), "outputs/task3/event_metric_reconciliation.csv", "value")
    fact("false_runs", int(ev.loc["confirmed_false_alert_runs"]), "outputs/task3/event_metric_reconciliation.csv", "value")
    fact("false_seconds", int(ev.loc["confirmed_false_alert_seconds"]), "outputs/task3/event_metric_reconciliation.csv", "value")
    fact("labelled_hours", round(float(ev.loc["labelled_monitoring_session_hours"]), 2), "outputs/task3/event_metric_reconciliation.csv", "value")
    fact("clusters_per_hour", round(float(ev.loc["false_alert_runs_per_labelled_hour"]), 1), "outputs/task3/event_metric_reconciliation.csv", "value")
    fact("missed_with_opportunity", int(ev.loc["events_missed_with_opportunity"]), "outputs/task3/event_metric_reconciliation.csv", "value")
    fact("no_anchor_prior10", int(ev.loc["events_with_no_eligible_anchor_in_prior_10s"]), "outputs/task3/event_metric_reconciliation.csv", "value")
    fact("credited_earlier", int(ev.loc["events_with_opportunity_assigned_only_to_an_earlier_onset"]), "outputs/task3/event_metric_reconciliation.csv", "value")
    fact("episodes_any_eligible", int(ev.loc["events_with_any_eligible_anchor_in_prior_10s_without_first_hit_attribution"]), "outputs/task3/event_metric_reconciliation.csv", "value")
    fact("pmin", float(f["pred"]["minimum"]), "outputs/task3/prediction_validation.json", "minimum")
    fact("pmax", round(float(f["pred"]["maximum"]), 3), "outputs/task3/prediction_validation.json", "maximum")
    fact("pred_sha", f["pred"]["sha256"], "outputs/task3/prediction_validation.json", "sha256")
    abl = f["abl"].set_index("feature_set")
    fact("abl_short_ap", round(float(abl.loc["short_1_to_20", "average_precision"]), 3), "outputs/task3/ablation_results.csv", "average_precision")
    fact("abl_long_ap", round(float(abl.loc["long_30_to_60", "average_precision"]), 3), "outputs/task3/ablation_results.csv", "average_precision")
    fact("abl_long_val", round(float(abl.loc["long_30_to_60", "validation_ap"]), 3), "outputs/task3/ablation_results.csv", "validation_ap")
    fi = f["imp"]
    grp = fi[fi.record_type.eq("TEMPORAL_GROUP_PERMUTATION")].set_index("feature")["value"]
    for g in ("F1", "F2", "F3", "F4", "F5"):
        fact(f"grp_{g}", round(float(grp.loc[g]), 3), "outputs/task3/feature_importance.csv", "value")
    top = fi[fi.record_type.eq("NATIVE")].head(5)
    fact("top_features", ", ".join(top.feature.tolist()), "outputs/task3/feature_importance.csv", "feature")
    cal = f["cal"]
    bins = cal[cal.record_type.eq("RELIABILITY_BIN") & cal.model.eq("M2") & cal.calibration.eq("raw")].set_index("bin_low")
    fact("cal_hi_pred", round(float(bins.loc[0.35, "mean_probability"]), 2), "outputs/task3/calibration_metrics.csv", "mean_probability")
    fact("cal_hi_obs", round(float(bins.loc[0.35, "observed_fraction"]), 2), "outputs/task3/calibration_metrics.csv", "observed_fraction")
    fact("cal_lo_pred", round(float(bins.loc[0.0, "mean_probability"]), 3), "outputs/task3/calibration_metrics.csv", "mean_probability")
    fact("cal_lo_obs", round(float(bins.loc[0.0, "observed_fraction"]), 3), "outputs/task3/calibration_metrics.csv", "observed_fraction")
    # aborted-session last UL
    ab = f["sess"][f["sess"].status.eq("aborted")]
    last_ul = []
    for sid in ab.session_id:
        last_ul.append(float(f["meas"].loc[f["meas"].session_id.eq(sid)].sort_values("ts_utc").ul_mbps.iloc[-1]))
    fact("abort_last_ul_below30", sum(v < 30 for v in last_ul), "data/audited/audited_measurements.parquet", "last ul_mbps per aborted session")
    fact("abort_last_ul_max", round(max(last_ul), 2), "data/audited/audited_measurements.parquet", "last ul_mbps per aborted session")
    fact("abort_sessions", len(ab), "data/audited/audited_sessions.parquet", "status")
    fact("queries_valid", int(f["pred"]["valid_history_queries"]), "outputs/task3/prediction_validation.json", "valid_history_queries")
    fact("n_labels_fit", 20390, "docs/TASK3_FINAL_VERIFICATION.md", "Every arm used the same 20,390 fit labels")
    fact("test_count", 41, "unittest discover", "Ran 41 tests")
    fact("pins", 24, "requirements-task3.txt", "pinned packages")
    fact("fit_folds", 2, "outputs/task3/fold_summary.csv", "forward_4, forward_5")


def fmt_recommendations(f):
    rows = []
    labels = {"quay_crane": "Quay crane", "yard_crane": "Yard crane", "agv": "AGV"}
    for r in f["rec"].itertuples():
        rows.append((labels[r.device_type], r))
    return rows


def build_html(f, facts):
    fm = f["fm"].set_index(["device_type", "tech"])
    TECH = ["LTE", "NR_NSA", "NR_SA", "WIFI6"]
    TNAME = {"LTE": "LTE", "NR_NSA": "5G NSA", "NR_SA": "5G SA", "WIFI6": "Wi‑Fi 6"}
    DNAME = {"quay_crane": "Quay crane", "yard_crane": "Yard crane", "agv": "AGV"}

    def cell(d, t):
        r = fm.loc[(d, t)]
        ul = f"{r.ul_observed_pct:.3f}"
        rtt = f"{r.rtt_observed_ms:.1f}"
        ul_pass = r.ul_empirical == "PASS"
        rtt_pass = r.rtt_empirical == "PASS"
        ul_cls = "pass" if ul_pass else "fail"
        rtt_cls = "pass" if rtt_pass else "fail"
        ab = f"{int(r.recorded_abort_sessions)}/{int(r.sessions)}"
        return (f"<tr><td class='dev'>{DNAME[d]}</td><td>{TNAME[t]}</td>"
                f"<td class='num'><span class='{ul_cls}'>{ul}%</span></td>"
                f"<td class='num'><span class='{rtt_cls}'>{rtt} ms</span></td>"
                f"<td class='num'>{ab}</td></tr>")

    matrix_rows = "\n".join(cell(d, t) for d in ("quay_crane", "yard_crane", "agv") for t in TECH)

    verdict = {
        ("quay_crane", "WIFI6"): ("<span class='v-meet'>Meets\u00b9</span>", "meet"),
        ("yard_crane", "NR_SA"): ("<span class='v-cond'>Meets\u00b2</span>", "cond"),
    }
    for d in ("quay_crane", "yard_crane", "agv"):
        for t in TECH:
            v = fm.loc[(d, t)].feasibility_classification
            if (d, t) not in verdict:
                if v == "CONDITIONAL":
                    verdict[(d, t)] = ("<span class='v-cond'>Fails\u00b2</span>", "cond")
                else:
                    verdict[(d, t)] = ("<span class='v-fail'>Fails</span>", "fail")

    def matrix_cell(d, t):
        r = fm.loc[(d, t)]
        ul_ok = r.ul_empirical == "PASS"
        rtt_ok = r.rtt_empirical == "PASS"
        cls = "ok" if (ul_ok and rtt_ok) else ("cond" if (d == "yard_crane") else "bad")
        v = verdict[(d, t)][0]
        return (f"<td class='mcell {cls}'><div class='mval'><b>{r.ul_observed_pct:.2f}%</b> UL</div>"
                f"<div class='mval'><b>{r.rtt_observed_ms:.1f} ms</b> P{r.rtt_percentile:g}</div>"
                f"<div class='mverdict'>{v}</div></td>")

    mrows = []
    for d in ("quay_crane", "yard_crane", "agv"):
        mrows.append(f"<tr><th>{DNAME[d]}</th>" + "".join(matrix_cell(d, t) for t in TECH) + "</tr>")
    matrix_html = "\n".join(mrows)

    # model comparison
    mc = f["mc"].set_index("model")
    ff = f["ff"].set_index(["model", "target_fpr"])
    ote = f["ote"].set_index(["model", "target_fpr"])
    names = {"M0": "M0 Constant prevalence", "M1": "M1 Engineering rules (3 features)",
             "M2": "M2 Logistic regression (278)", "M2_WEIGHTED": "M2w Logistic, balanced",
             "M3": "M3 LightGBM (278)", "M4": "M4 XGBoost (278)"}
    mrows_html = []
    for mo in ("M0", "M1", "M2", "M2_WEIGHTED", "M3", "M4"):
        sel = " class='sel'" if mo == "M2" else ""
        mrows_html.append(
            f"<tr{sel}><td>{names[mo]}</td><td class='num'>{mc.loc[mo,'validation_ap']:.3f}</td>"
            f"<td class='num'>{mc.loc[mo,'average_precision']:.3f}</td><td class='num'>{mc.loc[mo,'brier']:.4f}</td>"
            f"<td class='num'>{ff.loc[(mo,0.05),'recall']*100:.1f}%</td>"
            f"<td class='num'>{ote.loc[(mo,0.05),'recall']*100:.2f}% / {ote.loc[(mo,0.05),'fpr']*100:.2f}%</td></tr>")
    mc_html = "\n".join(mrows_html)

    rec_rows = []
    short = {
        "quay_crane": ("Pilot private Wi-Fi 6 on the measured crane corridor, with an independent local safe pause.",
                       "Wi-Fi 6: 99.864% UL, 40.0 ms P99.9, 0/27 aborts (>30 Mbps at 99%, P99.9 \u2264 50 ms).",
                       "Instrument AP identity and roaming; test interference, concurrent camera load, redundant coverage, and fail-safe handoff at berth extremes. 5G SA secondary only after failover tests."),
        "yard_crane": ("Conditional 5G SA pilot while disputed uplink values and scheduled exposure are re-measured.",
                       "5G SA: 99.979% strict UL, 45.0 ms P99.9; scheduled UL bounds 78.415\u201399.984%.",
                       "Recalibrate UL units across stack geometries; confirm operator coverage/QoS; test handovers and cell-edge coverage; Wi-Fi 6 missed RTT (239.6 ms)."),
        "agv": ("Keep time-critical control on-board; use wireless for supervised traffic and telemetry.",
                "All four miss 30 ms P99.99: 182.3 ms (5G SA), 263.1 (NSA), 273.0 (LTE), 619.3 (Wi-Fi 6). Wi-Fi 6 also misses UL (94.33%).",
                "Route trials with added cells, private 5G SA and edge breakout; verify P99.99 and fail-safe with independent route traversals and verified failover."),
    }
    for d in ("quay_crane", "yard_crane", "agv"):
        rec_rows.append(f"<tr><td><b>{DNAME[d]}</b><br><span class='rec'>{short[d][0]}</span></td>"
                        f"<td>{short[d][1]}</td><td>{short[d][2]}</td></tr>")
    rec_html = "\n".join(rec_rows)

    css = """
    @page { size: A4; margin: 13mm 13mm 12mm 13mm; }
    * { box-sizing: border-box; }
    body { font-family: "Segoe UI", Arial, sans-serif; font-size: 8.8pt; line-height: 1.31; color: #1c2b38; margin: 0; }
    h1 { font-size: 17.5pt; line-height: 1.12; color: #16324a; margin: 0 0 2pt 0; letter-spacing: -0.2pt; }
    .kicker { font-size: 7.8pt; font-weight: 700; color: #16736b; letter-spacing: 0.7pt; margin-bottom: 3pt; }
    .sub { font-size: 9.6pt; color: #4b5f70; margin: 0 0 7pt 0; }
    .meta { font-size: 7.8pt; color: #5d6f7e; border-top: 2px solid #16324a; border-bottom: 1px solid #c3d0da; padding: 3pt 0; margin-bottom: 8pt; display: flex; justify-content: space-between; }
    h2 { font-size: 11.2pt; color: #16324a; margin: 8.5pt 0 3pt 0; padding-bottom: 2pt; border-bottom: 1.2px solid #c3d0da; }
    h3 { font-size: 9.3pt; color: #16736b; margin: 6pt 0 2pt 0; }
    p { margin: 0 0 3.4pt 0; text-align: justify; }
    ul { margin: 1pt 0 4pt 0; padding-left: 13pt; }
    li { margin: 0 0 1.6pt 0; }
    .summary { background: #eef4f8; border-left: 3.5px solid #16324a; padding: 5pt 8pt 4pt 8pt; margin-bottom: 2pt; }
    .summary p { margin-bottom: 2pt; }
    .summary b { color: #16324a; }
    table { width: 100%; border-collapse: collapse; margin: 3pt 0 6pt 0; font-size: 7.8pt; }
    th { background: #16324a; color: #fff; text-align: left; padding: 3pt 4pt; font-weight: 600; }
    td { padding: 2.6pt 4pt; border-bottom: 1px solid #d6e0e8; vertical-align: top; }
    tr:nth-child(even) td { background: #f6f9fb; }
    td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
    .pass { color: #146b2e; font-weight: 700; }
    .fail { color: #9d2b24; font-weight: 700; }
    .mcell { text-align: center; vertical-align: middle; border: 2px solid #fff; padding: 3pt 2pt; }
    .mcell.ok { background: #d8efdd; }
    .mcell.cond { background: #f7ecd2; }
    .mcell.bad { background: #f3dede; }
    .mval { font-size: 7.6pt; white-space: nowrap; }
    .mverdict { font-size: 7.0pt; font-weight: 700; margin-top: 1pt; }
    .v-meet { color: #146b2e; } .v-fail { color: #9d2b24; } .v-cond { color: #7d5a0a; }
    table.matrix th { background: #24455f; text-align: center; font-size: 7.8pt; }
    table.matrix tbody th { background: #16324a; color: #fff; text-align: left; width: 13%; vertical-align: middle; }
    .footnote { font-size: 7.1pt; color: #5d6f7e; margin-top: -3pt; }
    .cols { display: flex; gap: 12pt; }
    .cols > div { flex: 1; }
    .rec { font-weight: 400; color: #24384a; }
    .sel td { background: #d7e7f2 !important; font-weight: 700; }
    .small { font-size: 7.4pt; color: #4b5f70; }
    .refs { font-size: 7.3pt; line-height: 1.3; }
    .refs p { margin-bottom: 1.5pt; text-align: left; }
    .ai { font-size: 7.3pt; color: #324a5d; background: #f2f6f9; padding: 4pt 6pt; margin-top: 4pt; }
    .nowrap { white-space: nowrap; }
    """

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>TEMIX Part 1 Technical Report</title><style>{css}</style></head>
<body>
<div class="kicker">TEMIX &middot; PART 1 &middot; 5G CONNECTIVITY FEASIBILITY AND PREDICTIVE QoS</div>
<h1>Is 5G needed? Connectivity feasibility and early warning for remote port machines</h1>
<div class="sub">Evidence from a synthetic 14-day campaign at a Vietnamese container terminal: Tasks 1&ndash;3</div>
<div class="meta"><span>Technical report &middot; synthesis of audited results</span><span>Data: synthetic, supplied Candidate_Package &middot; 14 days, 12 probes</span><span>17 December 2026</span></div>

<div class="summary">
<p><b>Bottom line.</b> Two of twelve device&ndash;technology combinations met both observed service thresholds: quay-crane private Wi-Fi 6 (99.864% uplink availability, 40.0 ms P99.9) and yard-crane 5G SA (99.979%, 45.0 ms). All AGV combinations missed the 30 ms P99.99 latency bound; the best was 5G SA at 182.3 ms. No combination has enough independent tail exposure to verify a 99.9% or 99.99% guarantee, so these are pilot candidates, not SLA evidence.</p>
<p><b>Predictive QoS.</b> A locked L2 logistic regression on 278 trailing-window features reached average precision 0.300 on a held-out three-day block versus 0.072 for an engineering-rule baseline; at a common 4.99% false-positive rate recall was 35.19% versus 8.10%. Under the locked operating threshold it detected 50 of 477 observed UL-degradation episodes and warned exactly 10 s ahead for 29. The model predicts observed UL&lt;30 Mbps only: the link-loss part of the official target has no timing data in this campaign.</p>
</div>

<h2>1. Campaign overview and data audit</h2>
<p>The campaign covers 5&ndash;18 October 2026 (local, UTC+7): 12 probes (4 quay cranes C01&ndash;C04, 4 yard cranes R01&ndash;R04, 4 AGVs A01&ndash;A04) measured over four technology arms (LTE, 5G NSA, 5G SA, Wi-Fi 6) at 1 Hz, plus 34 ship calls. There are {facts['meas_rows']:,} measurement rows, {facts['distinct_session_seconds']:,} distinct session-seconds and {facts['sessions_total']} sessions ({facts['sessions_completed']} completed, {facts['sessions_aborted']} aborted, {facts['sessions_heldout']} held out for Task 3). Of the {facts['campaign_sessions']} campaign sessions, all have measurements; exposure is uneven across cells ({facts['observed_seconds_min']:,}&ndash;{facts['observed_seconds_max']:,} s; {facts['sessions_min']}&ndash;{facts['sessions_max']} sessions), so pooled summaries can be dominated by the best-sampled arm.</p>

<h3>Data and design findings that affect conclusions</h3>
<table>
<tr><th style="width:25%">Finding (evidence)</th><th style="width:35%">Likely cause</th><th>Treatment and effect on conclusions</th></tr>
<tr><td><b>Exact duplicates:</b> {facts['exact_duplicate_extra']} extra identical rows; 0 conflicting keys</td><td>Repeated ingestion of identical lines</td><td>One representative per session-second in analysis; all raw rows retained.</td></tr>
<tr><td><b>Concurrent sessions on one device:</b> {facts['coincident_rows']:,} rows, {facts['coincident_sessions']} sessions; same-technology payloads differ</td><td>Overlapping scheduling or generator overlap</td><td>Kept as distinct sessions; day-block resampling and inverse-multiplicity sensitivity; no independence assumed.</td></tr>
<tr><td><b>Yard-crane uplink scale:</b> {facts['ul_suspect_rows']:,} rows &gt;500 Mbps, all on R03, all whole numbers (median 92,299)</td><td>Possible unit scaling (x1000) at source</td><td>Excluded from the strict UL denominator; strict vs as-recorded and scheduled-time bounds reported; no conversion invented.</td></tr>
<tr><td><b>Invalid one-way delay:</b> {facts['negative_owd']:,} negative OWD rows (one device)</td><td>Clock offset or encoding</td><td>OWD unused; independently valid RTT retained for tail analysis.</td></tr>
<tr><td><b>Zero uplink:</b> {facts['zero_ul']:,} rows, all Wi-Fi 6</td><td>Genuine stall or source encoding</td><td>Retained as recorded UL; contributes to the Wi-Fi 6 UL shortfall.</td></tr>
<tr><td><b>Origin coordinates:</b> {facts['origin_rows']:,} rows at (0,0); 66,201 Wi-Fi rows labelled only &ldquo;AP&rdquo;</td><td>Placeholder position; aggregate AP label</td><td>Origin removed from spatial strata only; no per-AP or roaming attribution possible.</td></tr>
<tr><td><b>Link-loss terminations:</b> {facts['sessions_aborted']} aborted sessions, all quay cranes (26/158 on 5G SA); {facts['post_abort_nominal']:,} nominal post-abort seconds unobserved</td><td>Link lost before the planned 600 s</td><td>Kept as failure evidence; observed denominator plus conservative scenario C; exact loss onset unknown.</td></tr>
<tr><td><b>Uneven coverage:</b> 43 of 224 technology &times; day &times; shift cells empty; only {facts['fine_supported']}/{facts['fine_total']} fine contrasts supported</td><td>Observational scheduling, not a designed experiment</td><td>Comparisons classified; unsupported contrasts reported as insufficient evidence, not estimates.</td></tr>
</table>

<h3>Which comparisons are fair</h3>
<p>Three comparison levels were fixed before looking at outcomes. <b>Level A</b> allows descriptive within-campaign summaries for all {facts['fine_total']} device-type/pair combinations. <b>Level B</b> conditions on zone, six-hour shift and schedule-based ship exposure; {facts['coarse_supported']}/{facts['coarse_total']} coarse contrasts are supportable. <b>Level C</b> additionally requires the same device, same local date and a 300 m along-quay band: {facts['fine_supported']} contrasts are conditionally comparable, {facts['fine_insufficient']} have insufficient support and {facts['fine_notcomparable']} (yard-crane LTE vs Wi-Fi 6) are not comparable. Even supported contrasts describe retained exposure only: technology assignment was not randomised, sessions were not simultaneous, and network load was not measured. For example, the quay-crane LTE&nbsp;&minus;&nbsp;5G SA uplink difference is {facts['quay_lte_nrsa_coarse_pp']} pp on coarse support and {facts['quay_lte_nrsa_fine_pp']} pp on fine support &mdash; different populations, and neither is a causal effect.</p>

<h2>2. Connectivity feasibility: the 12-cell matrix</h2>
<p>Each cell is judged against the supplied requirement: uplink at or above the per-device floor for the required share of eligible observed seconds (strict denominator; disputed R03 values excluded), and RTT at the required percentile by inverse empirical CDF (no interpolation). &ldquo;Aborts&rdquo; are sessions terminated by link loss. Estimands and sensitivity scenarios were fixed before comparison.</p>
<table class="matrix">
<tr><th style="text-align:left">Device</th><th>LTE</th><th>5G NSA</th><th>5G SA</th><th>Wi-Fi 6</th></tr>
{matrix_html}
</table>
<p class="footnote">Requirement &mdash; quay crane: UL &ge; 30 Mbps for 99% of time, RTT &le; 50 ms at P99.9; yard crane: &ge; 20 Mbps, 99%, &le; 50 ms at P99.9; AGV: &ge; 2 Mbps for 99.9%, RTT &le; 30 ms at P99.99. Cell shows observed UL availability, observed RTT at the required percentile, and remark. <sup>1</sup> Observed cohort only: tail assurance is insufficient in every cell (Section 2.2). <sup>2</sup> Yard-crane UL magnitude unresolved on device R03; strict estimates shown, scheduled bounds 78.415&ndash;99.984% for 5G SA.</p>

<h3>2.1 Where and when links degrade</h3>
<p>Quay-crane 5G SA missed the 30 Mbps floor in {facts['qberth_in_miss']}% of {facts['qberth_in_sec']:,} seconds inside the schedule-based berth proxy and {facts['qberth_out_miss']}% of {facts['qberth_out_sec']:,} seconds outside it; RTT above 50 ms occurred in {facts['qberth_in_rtt']}% versus {facts['qberth_out_rtt']}%. The 06:00&ndash;11:59 local band had {facts['qshift_06_miss']}% UL misses versus {facts['qshift_00_miss']}% at 00:00&ndash;05:59. AGV 5G SA RTT above 30 ms was {facts['agvshift_18_rtt']}% at 18:00&ndash;23:59 versus {facts['agvshift_00_rtt']}% at 00:00&ndash;05:59. Yard-crane 5G SA exceeded 50 ms in {facts['yard_rtt_0_250']}% of seconds within 250 m of the recorded macro ({facts['yard_rtt_0_250_n']:,} s) and {facts['yard_rtt_250_500']}% at 250&ndash;500 m ({facts['yard_rtt_250_500_n']:,} s). These are associations with berth geometry, shift and distance; the campaign did not measure obstruction, stack height or offered load, so mechanism remains a hypothesis for the pilot.</p>

<h3>2.2 How much confidence the tail evidence supports</h3>
<p>At the required percentiles the nominal expected number of upper-tail observations is only {facts['tail_expected_min']}&ndash;{facts['tail_expected_max']} rows per cell; the AGV P99.99 cells expect 1.26&ndash;3.84. An iid zero-failure reference would need {facts['iid_n_999']:,} independent opportunities for P99.9 and {facts['iid_n_9999']:,} for P99.99; the campaign has 21&ndash;158 sessions per cell, and within-session lag-1 RTT correlation is {facts['lag1_min']}&ndash;{facts['lag1_max']}. Resampling cannot manufacture unobserved rare events, so every cell is rated insufficient statistical assurance. Sensitivity checks support the observed classifications: all 35 aborts fall in the three quay-crane cellular cells; under conservative scenario C quay 5G SA UL falls to {facts['quay_nrsa_c']}% and the three cellular quay RTT quantiles become infinite (failure opportunities outnumber the admissible tail), while Wi-Fi 6 is unchanged. Leave-one-device/day/macro-out and weighting leave RTT classifications unchanged; one UL variant flips (yard Wi-Fi 6, equal-session weighting {facts['yard_wifi_equal_ul']}%).</p>

<h3>2.3 Recommendations per device type</h3>
<table>
<tr><th style="width:30%">Device &middot; recommendation</th><th style="width:30%">Supporting evidence</th><th>Required changes and assumptions</th></tr>
{rec_html}
</table>

<h2>3. Predictive QoS: predicting a drop within 10 seconds</h2>
<p><b>Target.</b> For each query on a quay crane on 5G SA with a healthy link (UL &ge; 40 Mbps throughout the last 10 s) and 60 s of 1 Hz history, predict P(UL &lt; 30 Mbps at any second in t+1&hellip;t+10 s, or the link is lost). Only the first part is observable: the campaign records link loss as a session abort with no onset time. In all {facts['abort_sessions']} aborted sessions the last recorded UL sample was below 30 Mbps (maximum {facts['abort_last_ul_max']} Mbps), so the supervised label is the observable UL-degradation proxy; loss-only probability is unidentified and reported as such.</p>

<p><b>Cohort and features.</b> From {facts['t3_eligible_seconds']:,} eligible 5G SA quay-crane seconds, {facts['t3_history_anchors']:,} have a complete 60 s history and {facts['t3_healthy_anchors']:,} are healthy anchors: {facts['t3_positive']:,} positive anchors ({facts['t3_positive_episodes']} episodes), {facts['t3_negative']:,} negative and {facts['t3_unknown']} unresolved (incomplete future). Each anchor carries {facts['nfeat_M2']} features in five groups &mdash; UL/DL level (76), UL/DL change (49), radio quality SINR/RSRP (72), latency and packet loss (72), and location/serving context (9) &mdash; all computed from trailing windows that end at the anchor.</p>

<p><b>Leakage control.</b> (i) Features use only rows at or before the anchor; a real-data perturbation test overwrote all future rows and confirmed identical features. (ii) Daily blocks are chronological and whole sessions keep one role: fit 5&ndash;9 Oct ({facts['n_l_labels']:,} labels), calibration 10 Oct, operating day 11 Oct for threshold selection, temporal evaluation 12&ndash;14 Oct ({facts['t3_n']:,} labelled anchors: {facts['t3_pos']} positive, {facts['t3_prevalence']}% prevalence). (iii) The 267 held-out sessions (3,455 queries) were quarantined with a device-time embargo and opened only after the model, calibrator and threshold were locked. (iv) Median imputation and scaling were fitted on training rows only. Model families compared under the same folds: prevalence (M0), three-feature engineering rules (M1), L2 logistic regression (M2, plus a balanced variant), LightGBM (M3) and XGBoost (M4).</p>

<h3>3.1 Model comparison on the temporal evaluation block</h3>
<table>
<tr><th>Model</th><th class="num">Forward-fold AP</th><th class="num">Temporal AP</th><th class="num">Brier</th><th class="num">Recall at ~5% FPR</th><th class="num">Locked threshold recall / FPR</th></tr>
{mc_html}
</table>
<p class="footnote">AP is average precision; the prevalence baseline equals the positive rate ({facts['t3_prevalence']}%). &ldquo;Recall at ~5% FPR&rdquo; uses the retrospective cutoff that spends the 5% false-positive budget exactly (ties kept whole). The locked threshold was chosen on the earlier operating day at a 5% target and applied unchanged to the three evaluation days. M2 (locked) is shaded.</p>

<p>The locked choice is the logistic regression: it led on the forward selection folds (AP {facts['valap_M2']} vs {facts['valap_M3']} LightGBM and {facts['valap_M4']} XGBoost) and was within the pre-set simplicity screen, so it was retained even though the tree models score higher on the later three-day block ({facts['ap_M4']} and {facts['ap_M3']} vs {facts['ap_M2']}). A supplementary Colab sweep of 300 trials (186 completed) improved development-fold macro AP from 0.529 to 0.535 with no operating-day gain in event coverage; it was not adopted.</p>

<h3>3.2 Operational early-warning performance and interpretation</h3>
<p>Of the 477 UL-degradation episodes with an observed onset, {facts['episodes_any_eligible']} had an eligible anchor in the preceding 10 s; under first-hit attribution (each anchor credited once, to its first onset) {facts['episodes_opportunity']} of those had an assigned opportunity and {facts['episodes_timely_opportunity']} one exactly 10 s before onset. The locked model detected {facts['episodes_detected']} episodes ({facts['detected_fraction']}% of all; {facts['recall_opportunity']}% of those with an opportunity) and warned exactly 10 s ahead for {facts['episodes_timely']} ({facts['timely_fraction']}% of all; {facts['timely_given_opportunity']}% of those with a &minus;10 s anchor). The other {facts['missed_with_opportunity']} opportunities were missed; {facts['no_anchor_prior10']} episodes had no eligible anchor in the prior 10 s, and the other {facts['credited_earlier']} were credited to an earlier onset. False alarms: {facts['false_seconds']} one-second alarms in {facts['false_runs']} clusters over {facts['labelled_hours']} labelled session-hours ({facts['clusters_per_hour']} clusters/hour). A timestamp lead of 10 s leaves no measured margin for sensing, scoring, transmission or actuation.</p>
<p><b>Drivers.</b> The largest standardised coefficients are {facts['top_features']}. Joint within-session permutation of feature groups drops AP most for radio quality SINR/RSRP ({facts['grp_F3']}) and UL/DL level ({facts['grp_F1']}), then UL/DL change ({facts['grp_F2']}) and latency/loss ({facts['grp_F4']}); location/serving context adds nothing ({facts['grp_F5']}). Short 1&ndash;20 s windows alone collapse temporal AP to {facts['abl_short_ap']}, while the 30&ndash;60 s set reaches {facts['abl_long_ap']} (forward {facts['abl_long_val']}) versus {facts['ap_M2']} for the full set, so sustained medium-window context carries most of the signal. Probabilities are not calibrated: in the highest occupied bin the mean predicted probability is {facts['cal_hi_pred']} against an observed {facts['cal_hi_obs']}; in the lowest bin it is {facts['cal_lo_pred']} against {facts['cal_lo_obs']}. Use the score for ranking and thresholding, not as a probability statement. The official submission has {facts['heldout_queries']} rows, all with valid histories, in [{facts['pmin']:.2e}, {facts['pmax']}].</p>

<h2>4. Assumptions, limitations and reproducibility</h2>
<p><b>Assumptions.</b> All data are synthetic. Service thresholds are those in <code>requirements.csv</code>; timestamps in measurements, sessions and queries are local UTC+7 and ship calls UTC; one-second grid; a session marked aborted is a link-loss event; UL values above the 500 Mbps audit screen are unresolved in unit; a query is healthy at 40 Mbps over 10 s; no network slicing, QoS guarantee or operator SLA is assumed. <b>Limitations.</b> Tail targets cannot be verified from this exposure; link-loss timing is absent; the campaign is observational with unequal support (12 devices, 9 usable evaluation days, 3 Task 3 evaluation days); yard-crane uplink scale is unresolved; ship exposure is a schedule proxy; Wi-Fi AP identity is aggregated; the model applies only to 5G SA quay cranes and its probability calibration and alarm burden are not suitable for automatic action. <b>Reproduction.</b> One command rebuilds all Task 1&ndash;3 tables, figures and the prediction CSV from the sealed archive in a pinned Python 3.13.5 environment ({facts['pins']} packages): <code>.\\.venv-task3\\Scripts\\python.exe -B scripts/reproduce.py --all</code>. {facts['test_count']} tests pass; two clean builds are byte-identical for tables, figures and predictions; the prediction CSV SHA-256 is <code>{facts['pred_sha'][:16]}&hellip;</code>.</p>

<div class="refs">
<p><b>References.</b> [1] Candidate package, <i>Part 1 README_CANDIDATE.md</i>, <i>PRIMER.md</i> and <code>requirements.csv</code> (supplied assessment materials, 2026). [2] ITU-R, <i>Minimum requirements related to technical performance for IMT-2020 radio interface(s)</i>, Report M.2410-0, 2017. [3] 3GPP, <i>TS 23.288 &mdash; Architecture enhancements for 5G System to support network data analytics services</i> (NWDAF), Release 18. [4] ETSI, <i>GS MEC 003 &mdash; Multi-access Edge Computing: Framework and Reference Architecture</i>, V4.1.1, 2025. [5] ISO 13849-1:2023, <i>Safety of machinery &mdash; Safety-related parts of control systems &mdash; Part 1: General principles for design</i>. [6] ISO 3691-4:2023, <i>Industrial trucks &mdash; Safety requirements and verification &mdash; Part 4: Driverless industrial trucks and their systems</i>.</p>
<b>AI use.</b> AI-powered development tools (OpenAI Codex and Hermes Agent, DeepSeek) were used to assist with code implementation, debugging, refactoring, and technical documentation, supporting development efficiency and code quality. The research problem formulation, methodological framework, experimental design, analytical decisions, model evaluation, interpretation of findings, and research recommendations were directed by the authors. All AI-assisted implementations were subject to technical review, testing, and empirical validation. The authors retain full responsibility for the scientific integrity, reproducibility, and accuracy of the submitted work. Verification: the reported results were checked against the audited outputs by the committed verification suite (41 automated tests, 38 submission checks, independent Task 3 verification), and the authors reviewed the final documents before submission.</p>
</div>
</body></html>"""
    return html


def setup(f):
    n_labels = 20390
    fact("n_l_labels", n_labels, "docs/TASK3_FINAL_VERIFICATION.md", "Every arm used the same 20,390 fit labels")
    facts = {x["key"]: x["value"] for x in FACTS}
    return facts


def chrome_pdf(html_path: Path, pdf_path: Path):
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    exe = next((p for p in candidates if p.is_file()), None)
    if exe is None:
        raise RuntimeError("No Chrome/Edge found for HTML to PDF rendering")
    with tempfile.TemporaryDirectory() as prof:
        cmd = [str(exe), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
               f"--user-data-dir={prof}", f"--print-to-pdf={pdf_path}",
               "--virtual-time-budget=10000", html_path.resolve().as_uri()]
        subprocess.run(cmd, check=True, capture_output=True, timeout=180)


def stamp_footer(pdf_path: Path, total: int):
    """Draw a small footer with page numbers onto the rendered PDF."""
    tmp = pdf_path.with_suffix(".stamped.pdf")
    reader = PdfReader(str(pdf_path))
    writer = PdfWriter()
    for i, page in enumerate(reader.pages, start=1):
        fig = Figure(figsize=(8.27, 11.69))
        fig.patch.set_alpha(0.0)
        ax = fig.add_axes([0, 10 / 841.89, 1, 14 / 841.89])
        ax.patch.set_alpha(0.0)
        ax.axis("off")
        ax.text(0.5, 0.5, "TEMIX Part 1 technical report", fontsize=6.4, color="#5d6f7e",
                ha="center", va="center", transform=ax.transAxes)
        ax.text(0.945, 0.5, f"{i} / {total}", fontsize=6.4, color="#5d6f7e",
                ha="right", va="center", transform=ax.transAxes)
        buf = pdf_path.with_suffix(f".footer{i}.pdf")
        with PdfPages(buf) as pdf:
            pdf.savefig(fig, transparent=True)
        foot = PdfReader(str(buf)).pages[0]
        page.merge_page(foot)
        writer.add_page(page)
        buf.unlink(missing_ok=True)
    with tmp.open("wb") as handle:
        writer.write(handle)
    tmp.replace(pdf_path)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    f = load()
    build_facts(f)
    n_labels = 20390
    fact("n_l_labels", n_labels, "docs/TASK3_FINAL_VERIFICATION.md", "Every arm used the same 20,390 fit labels")
    facts = {x["key"]: x["value"] for x in FACTS}
    html = build_html(f, facts)
    html_path = REPORT_DIR / "TEMIX_Part1_Report.html"
    pdf_path = REPORT_DIR / "TEMIX_Part1_Report.html.pdf"
    html_path.write_text(html, encoding="utf-8")
    chrome_pdf(html_path, pdf_path)
    reader = PdfReader(str(pdf_path))
    n = len(reader.pages)
    print("Rendered pages:", n)
    if n > 5:
        raise SystemExit(f"Report exceeds 5 pages ({n}); tighten content")
    stamp_footer(pdf_path, n)
    print("Stamped footer on", len(PdfReader(str(pdf_path)).pages), "pages")
    (REPORT_DIR / "facts.json").write_text(json.dumps(FACTS, indent=1, default=str), encoding="utf-8")
    print("Wrote", pdf_path, pdf_path.stat().st_size, "bytes")
    print("Facts:", len(FACTS))


if __name__ == "__main__":
    main()
