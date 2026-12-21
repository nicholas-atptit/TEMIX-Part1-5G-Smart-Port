"""Locked common support, descriptive diagnostics and focused sensitivity analyses."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.task1_campaign import B_STRATA, C_STRATA
from src.task1_data import DEVICE_TYPES, TECH
from src.task2_stats import (circular_block_weights, cluster_interval, draw_intervals,
                             empirical_quantile, passes_count, pass_label, percent)


COMPARISON_METRICS = {
    "UL_AVAILABILITY": ("throughput_eligible", "ul_strict_hit"),
    "RTT_THRESHOLD_EXCEEDANCE": ("latency_eligible", "rtt_bad"),
}


def shared_stratum_records(arm_a, arm_b, locked, keys):
    """Map only Phase 1 shared context keys to a compact identifier."""
    if not keys:
        return arm_a.assign(stratum_id=0), arm_b.assign(stratum_id=0), np.array([len(arm_a)+len(arm_b)])
    shared = locked.loc[locked.shared, [*keys, "observations_a", "observations_b"]].reset_index(drop=True)
    shared["stratum_id"] = np.arange(len(shared))
    if shared.duplicated(keys).any():
        raise ValueError("Locked comparison has duplicate stratum keys")
    strata = shared[[*keys, "stratum_id"]]
    a = arm_a.loc[arm_a.fair_comparison_context_eligible].merge(strata, how="inner", on=keys, validate="many_to_one")
    b = arm_b.loc[arm_b.fair_comparison_context_eligible].merge(strata, how="inner", on=keys, validate="many_to_one")
    actual_a = a.groupby("stratum_id").size().reindex(shared.stratum_id, fill_value=0).to_numpy()
    actual_b = b.groupby("stratum_id").size().reindex(shared.stratum_id, fill_value=0).to_numpy()
    if not (np.array_equal(actual_a, shared.observations_a.to_numpy()) and np.array_equal(actual_b, shared.observations_b.to_numpy())):
        raise ValueError("Phase 1 shared-stratum counts did not reconcile")
    return a, b, (shared.observations_a+shared.observations_b).to_numpy()


def metric_scope(a, b, weights, denominator, source_a, source_b, locked_status, level, support):
    total_a, total_b = int(source_a[denominator].sum()), int(source_b[denominator].sum())
    a, b = a.loc[a[denominator]], b.loc[b[denominator]]
    common = np.intersect1d(a.stratum_id.unique(), b.stratum_id.unique())
    shared_before = len(weights)
    a, b = a.loc[a.stratum_id.isin(common)], b.loc[b.stratum_id.isin(common)]
    share_a, share_b = (len(a)/total_a if total_a else 0, len(b)/total_b if total_b else 0)
    allowed = locked_status in ("COMPARABLE","CONDITIONALLY_COMPARABLE")
    if not allowed:
        status = f"LOCKED_{locked_status}"
    elif not len(common):
        status = "NO_METRIC_ELIGIBLE_SHARED_STRATA"
    elif level != "A" and (
        len(common) < support["min_shared_strata"] or
        min(a.session_id.nunique(),b.session_id.nunique()) < support["min_sessions_per_arm"] or
        min(a.local_date.nunique(),b.local_date.nunique()) < support["min_days_per_arm"] or
        min(share_a,share_b) < support["min_observation_share_per_arm"]
    ):
        status = "METRIC_ELIGIBILITY_WEAKENS_SUPPORT"
    else:
        status = "DESCRIPTIVE_ONLY" if level=="A" else "CONDITIONALLY_COMPARABLE"
    footprint = dict(metric_total_a=total_a, metric_total_b=total_b, metric_observations_a=len(a), metric_observations_b=len(b),
        metric_sessions_a=a.session_id.nunique(), metric_sessions_b=b.session_id.nunique(),
        metric_excluded_observations_a=total_a-len(a), metric_excluded_observations_b=total_b-len(b),
        metric_excluded_sessions_a=source_a.loc[source_a[denominator],"session_id"].nunique()-a.session_id.nunique(),
        metric_excluded_sessions_b=source_b.loc[source_b[denominator],"session_id"].nunique()-b.session_id.nunique(),
        metric_retained_share_a=share_a, metric_retained_share_b=share_b, metric_shared_strata=len(common),
        metric_strata_lost=shared_before-len(common), metric_comparison_status=status,
        paired_calendar_days=len(set(a.local_date) & set(b.local_date)))
    return a, b, common, weights[common], footprint


def standardized_draws(frame, dates, strata, weight, outcome, block_draws):
    bounds = pd.MultiIndex.from_product([dates,strata], names=["local_date","stratum_id"])
    counts = frame.groupby(["local_date","stratum_id"])[outcome].agg(["sum","size"]).reindex(bounds,fill_value=0)
    sums, n = (block_draws @ counts[col].to_numpy(dtype=int).reshape(len(dates),len(strata)) for col in ("sum","size"))
    rate = np.divide(sums,n,out=np.full(sums.shape,np.nan,dtype=float),where=n>0)
    return 100*(rate @ weight)


def comparison_analysis(data, locked, per_stratum, dates, draw, phase1_rule, policy):
    comparisons, effects = [], []
    for row in locked.to_dict("records"):
        key = {field:row[field] for field in ("device_type","tech_a","tech_b","level")}
        device, tech_a, tech_b, level = key.values()
        a = data.loc[data.device_type.eq(device)&data.tech.eq(tech_a)]
        b = data.loc[data.device_type.eq(device)&data.tech.eq(tech_b)]
        keys = [] if level=="A" else B_STRATA if level=="B" else C_STRATA
        subset = per_stratum.loc[(per_stratum.device_type==device)&(per_stratum.tech_a==tech_a)
                                 &(per_stratum.tech_b==tech_b)&(per_stratum.level==level)]
        shared_a, shared_b, weights = shared_stratum_records(a,b,subset,keys)
        if len(shared_a)!=row["supported_observations_a"] or len(shared_b)!=row["supported_observations_b"]:
            raise ValueError(f"Locked support no longer reconciles for {key}")
        for metric,(denominator,outcome) in COMPARISON_METRICS.items():
            x,y,strata,pooled_counts,foot = metric_scope(shared_a, shared_b, weights, denominator, a,b,
                                                         row["classification"], level, phase1_rule)
            status = foot["metric_comparison_status"]
            arm_a=arm_b=delta=lower=upper=math.nan
            valid=0
            interval_status="WITHHELD_UNSUPPORTED_PAIR"
            if status in ("DESCRIPTIVE_ONLY","CONDITIONALLY_COMPARABLE"):
                weights_normalized = pooled_counts/pooled_counts.sum()
                arm_a,arm_b = [100*float(frame.groupby("stratum_id")[outcome].mean().reindex(strata).to_numpy() @ weights_normalized)
                               for frame in (x,y)]
                delta=arm_a-arm_b
                interval_status="INSUFFICIENT_SHARED_CALENDAR_DAYS"
                if foot["paired_calendar_days"] >= policy["min_paired_days_for_contrast_interval"]:
                    draws_x, draws_y = [standardized_draws(frame, dates,strata,weights_normalized,outcome,draw) for frame in (x,y)]
                    lower,upper,valid,interval_status=draw_intervals(draws_x-draws_y,policy["confidence_level"],policy["min_valid_replication_fraction"])
                if level in ("B","C"):
                    actual_strata=subset.loc[subset.shared,keys].reset_index(drop=True)
                    for index, frac in zip(strata,weights_normalized):
                        ax,bx = x.loc[x.stratum_id.eq(index)],y.loc[y.stratum_id.eq(index)]
                        rate_a,rate_b=100*ax[outcome].mean(),100*bx[outcome].mean()
                        effects.append(dict(**key,metric=metric,**actual_strata.iloc[index].to_dict(),
                            eligible_a=len(ax),eligible_b=len(bx), sessions_a=ax.session_id.nunique(),sessions_b=bx.session_id.nunique(),
                            stratum_weight=float(frac),rate_a_pct=float(rate_a),rate_b_pct=float(rate_b),difference_a_minus_b_pp=float(rate_a-rate_b)))
            comparisons.append(dict(**row, **foot, metric=metric, arm_a_rate_pct=arm_a,arm_b_rate_pct=arm_b,
                                    effect_a_minus_b_pp=delta, conditional_lower_pp=lower,conditional_upper_pp=upper,
                                    valid_paired_block_draws=valid, interval_status=interval_status,
                                    estimand="Unadjusted arm difference" if level=="A" else "Fixed pooled structural-exposure weights across metric-shared strata"))
    return pd.DataFrame(comparisons), pd.DataFrame(effects)


def _diagnostic_groups(data, dimensions, policy):
    rows=[]
    for label,column,note in dimensions:
        for (device,tech,value),group in data.groupby(["device_type","tech",column],dropna=False,observed=True):
            sessions=group.session_id.nunique()
            ul_n=int(group.throughput_eligible.sum())
            rtt_n=int(group.latency_eligible.sum())
            enough=sessions>=policy["min_sessions_per_diagnostic_stratum"] and len(group)>=policy["min_observations_per_diagnostic_stratum"]
            rows.append(dict(device_type=device,tech=tech,dimension=label,stratum=value,observed_seconds=len(group),
                sessions=sessions,unique_devices=group.device_id.nunique(),ul_eligible_seconds=ul_n,
                ul_below_threshold_seconds=ul_n-int(group.ul_strict_hit.sum()),ul_below_threshold_pct=percent(ul_n-int(group.ul_strict_hit.sum()),ul_n),
                rtt_eligible_seconds=rtt_n,rtt_threshold_exceedances=int(group.rtt_bad.sum()),
                rtt_threshold_exceedance_pct=percent(int(group.rtt_bad.sum()),rtt_n),
                packet_loss_median_pct=group.loc[group.loss_valid,"pkt_loss_pct"].median(),
                screen_flag_seconds=int(group.ul_magnitude_suspect.sum()),comparison_quality="DESCRIPTIVE" if enough else "SPARSE_DESCRIPTIVE_ONLY",
                scope=note))
    return pd.DataFrame(rows)


def diagnostics(data, roster, sites, policy):
    frame=data.copy()
    frame["local_hour"]=pd.to_datetime(frame.ts_local,format="%Y-%m-%d %H:%M:%S").dt.hour
    cellular=frame.tech.ne("WIFI6") & frame.serving_site_status.eq("compatible_site_id")
    site=sites.set_index("site_id")
    frame["site_distance_m"]=np.hypot(frame.x_m-frame.serving.map(site.x_m),frame.y_m-frame.serving.map(site.y_m)).where(cellular&frame.spatial_valid)
    frame["distance_band_m"]=pd.cut(frame.site_distance_m,bins=[*policy["distance_bins_m"],np.inf],right=False).astype("string")
    frame["rsrp_band"]=pd.cut(frame.rsrp_dbm.where(cellular),bins=policy["rsrp_bins_dbm"],right=False).astype("string")
    frame["sinr_band"]=pd.cut(frame.sinr_db.where(cellular),bins=policy["sinr_bins_db"],right=False).astype("string")
    frame["transition_proxy"]=np.where(~cellular,"unobserved_AP",np.where(frame.serving_transition_contiguous,"serving_ID_changed","no_contiguous_change_flag"))
    ops=_diagnostic_groups(frame,[
        ("local_date","local_date","Local UTC+7 campaign date"),
        ("six_hour_shift","shift_start_hour","Local UTC+7 starting hour; no verified shift or load telemetry"),
        ("local_hour","local_hour","Local UTC+7 hour; association only"),
        ("mobility_proxy","mobility_proxy","Adjacent reported coordinate change; no operating mode observed"),
        ("cell_change_proxy","transition_proxy","Contiguous serving ID change for cellular only; no verified handover event"),
        ("cellular_RSRP_dBm","rsrp_band","Cellular signal measurement; verify same technology/configuration for interpretation"),
        ("cellular_SINR_dB","sinr_band","Cellular signal measurement; Wi-Fi field excluded"),
        ("session_status","status","Retrospective status; within-window data only"),
    ],policy)
    spatial=_diagnostic_groups(frame,[
        ("zone","zone","Task 1 region proxy"),
        ("x_band_m","x_band_start_m","Task 1 300 m band beginning at the displayed x coordinate"),
        ("serving_label","serving","Recorded macro ID for cellular; Wi-Fi AP is generic"),
        ("local_planar_distance_to_cell_m","distance_band_m","Euclidean horizontal distance to recorded serving macro; Wi-Fi distance unknown"),
        ("berth_schedule_proxy","ship_exposure_proxy","UTC berth window and quay-span overlap; no verified obstruction"),
    ],policy)
    endpoints=frame.sort_values(["session_id","ts_utc"]).drop_duplicates("session_id",keep="last")
    endpoints=endpoints[["session_id","zone","ship_exposure_proxy","shift_start_hour","serving"]].merge(
        roster[["session_id","device_type","tech","status"]],on="session_id",validate="one_to_one")
    endpoint_rows=[]
    for col in ("zone","ship_exposure_proxy","shift_start_hour","serving"):
        for (device,tech,value),g in endpoints.groupby(["device_type","tech",col],dropna=False):
            aborts=int(g.status.eq("aborted").sum())
            endpoint_rows.append(dict(device_type=device,tech=tech,dimension=f"session_endpoint_{col}",stratum=value,
                sessions=len(g),aborted_sessions=aborts,abort_share_pct=percent(aborts,len(g)),
                comparison_quality="DESCRIPTIVE" if len(g)>=policy["min_sessions_per_diagnostic_stratum"] else "SPARSE_DESCRIPTIVE_ONLY",
                scope="Context at last observed sample; endpoint is selected and loss onset unknown"))
    return pd.concat([ops,pd.DataFrame(endpoint_rows)],ignore_index=True),spatial


def overlap_evidence(data):
    overlap=data.loc[data.coincident_device_second]
    same=data.loc[data.coincident_same_tech_device_second]
    group=["device_id","tech","ts_utc"]
    payload=["ul_mbps","rtt_ms","pkt_loss_pct","serving","x_m","y_m"]
    differences=same.groupby(group)[payload].nunique(dropna=False).gt(1).any(axis=1)
    return dict(overlap_rows=len(overlap), overlap_sessions=overlap.session_id.nunique(),
        overlap_devices=overlap.device_id.nunique(), device_time_groups=len(overlap[["device_id","ts_utc"]].drop_duplicates()),
        same_tech_rows=len(same),same_tech_groups=len(differences),
        same_tech_groups_with_different_payload=int(differences.sum()),
        same_tech_groups_with_equal_payload=int((~differences).sum()))


def robustness(data, req, dates, policy):
    rows=[]
    blocks=[policy["primary_calendar_block_days"],*policy["robustness_calendar_block_days"]]
    block_draws={length:circular_block_weights(dates,length,policy["bootstrap_replications"],policy["seed"]) for length in blocks}
    for (device, tech),cell in data.groupby(["device_type","tech"],sort=True):
        target=req.loc[device]
        base_ul=cell.throughput_eligible
        base_rtt=cell.latency_eligible
        identity=dict(device_type=device,tech=tech)
        def add(name, exclusion, current, alternate=None):
            n=int(current.throughput_eligible.sum())
            hits=int(current.ul_strict_hit.sum())
            rtt=current.loc[current.latency_eligible,"rtt_ms"].to_numpy(dtype=float)
            violation=int(current.rtt_bad.sum())
            estimate=dict(ul_eligible=n,rtt_eligible=len(rtt),ul_availability_pct=percent(hits,n),rtt_exceedance_pct=percent(violation,len(rtt)),
                rtt_quantile_ms=empirical_quantile(rtt,target.rtt_percentile),
                ul_empirical=pass_label(passes_count(hits,n,target.ul_availability_pct)),
                rtt_empirical=pass_label(passes_count(len(rtt)-violation,len(rtt),target.rtt_percentile)))
            estimate.update(alternate or {})
            rows.append(dict(**identity,sensitivity=name,exclusion=exclusion,observed_seconds=len(current),sessions=current.session_id.nunique(),
                **estimate))
        add("PRIMARY_OBSERVED","",cell)
        for column,name in (("device_id","LEAVE_ONE_DEVICE_OUT"),("local_date","LEAVE_ONE_DAY_OUT"),("serving","LEAVE_ONE_MACRO_OUT")):
            if column=="serving" and tech=="WIFI6":
                continue
            for exclude in sorted(cell[column].dropna().unique()):
                add(name,str(exclude),cell.loc[cell[column].ne(exclude)])
        add("COINCIDENT_LINK_ROWS_OMITTED_SENSITIVITY","same device, technology and timestamp",cell.loc[~cell.coincident_same_tech_device_second])
        add("ORIGIN_COORDINATE_ROWS_OMITTED_SENSITIVITY","origin coordinate",cell.loc[~cell.at_coordinate_origin])
        flagged_sessions=cell.loc[cell.ul_magnitude_suspect,"session_id"].unique()
        if len(flagged_sessions):
            add("FLAGGED_UL_SESSIONS_OMITTED_SENSITIVITY",f"{len(flagged_sessions)} sessions with disputed UL",
                cell.loc[~cell.session_id.isin(flagged_sessions)])
        su=cell.groupby("session_id")[["ul_strict_hit","throughput_eligible","rtt_bad","latency_eligible"]].sum()
        equal_ul=100*su.ul_strict_hit.div(su.throughput_eligible.replace(0,np.nan)).mean()
        equal_rtt=100*su.rtt_bad.div(su.latency_eligible.replace(0,np.nan)).mean()
        add("EQUAL_SESSION_WEIGHTED_RATES","",cell,dict(ul_availability_pct=equal_ul,rtt_exceedance_pct=equal_rtt,rtt_quantile_ms=math.nan,
            ul_empirical=pass_label(bool(equal_ul>=target.ul_availability_pct)),rtt_empirical=pass_label(bool(equal_rtt<=100-target.rtt_percentile))))
        w=cell.same_link_second_weight
        weighted_ul=percent(w[cell.ul_strict_hit].sum(),w[base_ul].sum())
        weighted_rtt=percent(w[cell.rtt_bad].sum(),w[base_rtt].sum())
        add("SAME_LINK_SECOND_REWEIGHTED_RATES","inverse multiplicity within device × technology × second",cell,
            dict(ul_availability_pct=weighted_ul,rtt_exceedance_pct=weighted_rtt,rtt_quantile_ms=math.nan,
                 ul_empirical=pass_label(bool(weighted_ul>=target.ul_availability_pct)),rtt_empirical=pass_label(bool(weighted_rtt<=100-target.rtt_percentile))))
        rtt=cell.loc[base_rtt,"rtt_ms"]
        estimate=float(rtt.quantile(target.rtt_percentile/100,interpolation="linear"))
        add("LINEAR_RTT_INTERPOLATION","observed RTT only",cell,dict(rtt_quantile_ms=estimate,rtt_empirical=pass_label(bool(estimate<=target.rtt_max_ms))))
        raw_n=int(cell.ul_raw_valid.sum())
        raw_hits=int(cell.ul_hit.sum())
        add("AS_RECORDED_UL","retain unresolved high values",cell,dict(ul_availability_pct=percent(raw_hits,raw_n),
            ul_eligible=raw_n,ul_empirical=pass_label(passes_count(raw_hits,raw_n,target.ul_availability_pct))))
        for length,draw in block_draws.items():
            ul=cluster_interval(cell,dates,draw,"ul_strict_hit","throughput_eligible",policy)
            rtt_stats=cluster_interval(cell,dates,draw,"rtt_bad","latency_eligible",policy)
            add(f"DAY_BLOCK_{length}","",cell,dict(ul_conditional_lower_pct=ul[0],ul_conditional_upper_pct=ul[1],
                rtt_conditional_lower_pct=rtt_stats[0],rtt_conditional_upper_pct=rtt_stats[1],
                ul_interval_status=ul[3],rtt_interval_status=rtt_stats[3]))
    return pd.DataFrame(rows)
