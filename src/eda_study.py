"""Retrospective pre-failure pairing, contextual diagnostics and warning opportunities."""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src.task2_stats import circular_block_weights


FIELDS=("ul_mbps","dl_mbps","sinr_db","rsrp_dbm","rtt_ms","pkt_loss_pct","ul_rolling_std_5",
        "serving_transition_contiguous","position_changed")
LEAD_BANDS=(("30–60 s",-60,-30),("20–29 s",-29,-20),("10–19 s",-19,-10),
            ("5–9 s",-9,-5),("1–4 s",-4,-1))
MARGINS={"ul_mbps":3,"dl_mbps":5,"sinr_db":1,"rsrp_dbm":1,"rtt_ms":3,"pkt_loss_pct":.1,"ul_rolling_std_5":1}


def compatible_start(u,onset,spec):
    """Anchor at t0-10: complete prior history and last ten healthy up to the anchor."""
    h,healthy,horizon=(spec[k] for k in ("history_seconds","healthy_history_seconds","horizon_seconds"))
    cutoff=onset-horizon
    return cutoff>=h-1 and np.min(u[cutoff-healthy+1:cutoff+1])>=spec["healthy_ul_min_mbps"]


def paired_windows(traces, events, spec, policy):
    """Choose up to one pair per session, with no overlapping device-time footprints."""
    compatible=[]
    used={}
    used_sessions=set()
    pairs=[]
    samples=[]
    n=policy["pre_failure_seconds"]
    observed=events.loc[events.record_type.eq("UL_DEGRADATION") & ~events.left_censored.eq(True)]
    for trace_id, trace in traces.items():
        u=trace.ul_mbps.to_numpy(dtype=float)
        f=trace.copy()
        f["ul_rolling_std_5"]=pd.Series(u).rolling(5,min_periods=5).std(ddof=0)
        f["position_changed"]=trace.mobility_proxy.map({"reported_position_changed":1,"reported_position_unchanged":0})
        t=trace.ts_utc.to_list()
        checks=observed.loc[observed.trace_id.eq(trace_id)]
        valid_controls=[i for i in range(69,len(u)-9) if compatible_start(u,i,spec) and
                        np.min(u[i-n:i+10])>=spec["drop_ul_below_mbps"]]
        for row in checks.itertuples():
            i=int(row.onset_index)
            if i<n or not compatible_start(u,i,spec) or np.min(u[i-n:i])<spec["drop_ul_below_mbps"]:
                continue
            compatible.append(row.event_id)
            if row.session_id in used_sessions:
                continue
            baseline=trace.iloc[i-n]
            if not baseline.spatial_valid:
                continue
            mean0=np.median(u[i-n:i-n+10])
            candidates=[]
            used_spans=used.get(row.device_id,[])
            event_span=(t[i-69],t[i])
            if any(max(a,event_span[0])<=min(b,event_span[1]) for a,b in used_spans):
                continue
            for j in valid_controls:
                control_span=(t[j-69],t[j+9])
                if any(max(a,control_span[0])<=min(b,control_span[1]) for a,b in [event_span,*used_spans]):
                    continue
                ctrl=trace.iloc[j-n]
                fields=("zone","x_band_start_m","shift_start_hour","ship_exposure_proxy","serving")
                if not ctrl.spatial_valid or not all(ctrl[k]==baseline[k] for k in fields):
                    continue
                gap=abs(np.median(u[j-n:j-n+10])-mean0)
                if gap<=policy["initial_throughput_tolerance_mbps"]:
                    candidates.append((gap,abs(i-j),j))
            if not candidates:
                continue
            gap,_,j=min(candidates)
            used.setdefault(row.device_id,[]).extend([event_span,(t[j-69],t[j+9])])
            used_sessions.add(row.session_id)
            identifier=f"P{len(pairs)+1:03d}"
            pairs.append(dict(record_type="PAIR_MEMBERSHIP",pair_id=identifier,event_id=row.event_id,session_id=row.session_id,
                device_id=row.device_id,local_date=row.local_date,event_onset_utc=t[i],control_pseudo_onset_utc=t[j],
                event_first_pre_source_row=int(trace.iloc[i-n].source_row),control_first_pre_source_row=int(trace.iloc[j-n].source_row),
                baseline_ul_absolute_difference_mbps=gap,baseline_x_band_m=baseline.x_band_start_m,
                baseline_shift=baseline.shift_start_hour,baseline_berth_proxy=baseline.ship_exposure_proxy,
                baseline_serving=baseline.serving,timing_category=row.timing_category,
                event_footprint_start_utc=t[i-69],event_footprint_end_utc=t[i],
                control_footprint_start_utc=t[j-69],control_footprint_end_utc=t[j+9]))
            for kind,end in (("event",i),("control",j)):
                window=f.iloc[end-n:end][list(FIELDS)].copy().astype(float)
                window["relative_second"]=np.arange(-n,0)
                samples.append(window.assign(pair_id=identifier,arm=kind))
    if not pairs:
        raise ValueError("No eligible matched windows; revise the report to record unsupported paired evidence")
    return pd.DataFrame(pairs),pd.concat(samples,ignore_index=True),set(compatible)


def interval_by_calendar(values,dates,policy):
    """Resample whole local-date cohorts and keep paired event/control contrasts together."""
    valid=np.isfinite(values)
    values=np.asarray(values)[valid]
    dates=np.asarray(dates)[valid]
    if len(set(dates))<policy["minimum_days_for_interval"]:
        return np.nan,np.nan,"INSUFFICIENT_CALENDAR_DAYS"
    calendar=pd.date_range(min(dates),max(dates)).strftime("%Y-%m-%d").tolist()
    weights=circular_block_weights(calendar,policy["date_block_days"],policy["bootstrap_replications"],policy["seed"])
    day_index=np.array([calendar.index(d) for d in dates])
    order=np.argsort(values)
    cumulative=weights[:,day_index[order]].cumsum(axis=1)
    n=cumulative[:,-1]
    lower=np.argmax(cumulative>=((n+1)//2)[:,None],axis=1)
    upper=np.argmax(cumulative>=(n//2+1)[:,None],axis=1)
    estimates=(values[order][lower[n>0]]+values[order][upper[n>0]])/2
    if len(estimates)<.9*len(weights) or np.ptp(estimates)<=1e-12:
        return np.nan,np.nan,"DEGENERATE_OR_SPARSE"
    return *np.quantile(estimates,[.025,.975]),"EXPLORATORY_DATE_BLOCK_INTERVAL"


def event_study(pairs, windows, policy):
    trajectories, comparisons=[],[]
    pairs_ix=pairs.set_index("pair_id")
    for field in FIELDS:
        wide=windows.pivot(index=["pair_id","relative_second"],columns="arm",values=field).dropna()
        for key,part in wide.groupby(level="relative_second"):
            delta=part.event-part.control
            dates=part.index.get_level_values("pair_id").map(pairs_ix.local_date)
            lo,hi,status=interval_by_calendar(delta.to_numpy(),dates.to_numpy(),policy)
            trajectories.append(dict(metric=field,relative_second=key,matched_pairs=len(delta),
                event_median=part.event.median(),event_p25=part.event.quantile(.25),event_p75=part.event.quantile(.75),
                control_median=part.control.median(),control_p25=part.control.quantile(.25),control_p75=part.control.quantile(.75),
                paired_median_difference=delta.median(),paired_lower_95=lo,paired_upper_95=hi,interval_status=status))
        for band,lo,hi in LEAD_BANDS:
            relative=wide.index.get_level_values("relative_second")
            means=wide.loc[(relative>=lo)&(relative<=hi)]
            features=means.groupby(level="pair_id").median()
            features=features.join(pairs_ix[["device_id","local_date","timing_category"]])
            groups=[("overall","all",features)]
            for label,col in (("device","device_id"),("timing_category","timing_category"),("date","local_date")):
                groups.extend((label,name,g) for name,g in features.groupby(col))
            for scope,name,g in groups:
                diff=g.event-g.control
                low,high,status=interval_by_calendar(diff.to_numpy(),g.local_date.to_numpy(),policy)
                comparisons.append(dict(record_type="LEAD_BAND_SUMMARY",metric=field,lead_band=band,first_relative_s=lo,
                    last_relative_s=hi,scope=scope,group=name,matched_pairs=len(g),devices=g.device_id.nunique(),dates=g.local_date.nunique(),
                    event_median=g.event.median(),control_median=g.control.median(),paired_median_difference=diff.median(),
                    paired_p25=diff.quantile(.25),paired_p75=diff.quantile(.75),paired_lower_95=low,paired_upper_95=high,interval_status=status))
    return pd.DataFrame(trajectories),pd.concat([pairs,pd.DataFrame(comparisons)],ignore_index=True)


def precursor_signal(window, policy):
    """First time the third consecutive low-relative reading is observable."""
    u=window.ul_mbps.to_numpy(dtype=float)
    baseline=np.median(u[:10])
    flag=u[10:]<=baseline-policy["warning_ul_fall_mbps"]
    n=policy["warning_min_consecutive_seconds"]
    hits=np.flatnonzero(sliding_window_view(flag,n).all(axis=1))
    return int(window.relative_second.iloc[10+hits[0]+n-1]) if len(hits) else None


def warning_diagnostics(pairs,windows,anchors,events,clean_compatible,policy):
    positives=anchors.loc[anchors.observed_positive]
    ul=events.loc[events.record_type.eq("UL_DEGRADATION")].copy()
    rows=[]
    for lead,g in positives.groupby("first_observed_failure_lead_s"):
        rows.append(dict(record_type="OFFICIAL_HORIZON_LEAD",relative_or_lead_seconds=int(lead),
            positive_anchors=len(g),distinct_episodes=g.first_observed_failure_event_id.nunique(),
            sessions=g.session_id.nunique(),devices=g.device_id.nunique(),
            result="Only the +10 endpoint can meet a full 10 seconds at this single anchor" if lead==10 else "Less than ten seconds from anchor"))
    for name,g in ul.groupby("timing_category"):
        e10=set(positives.loc[positives.first_observed_failure_lead_s.eq(10),"first_observed_failure_event_id"])
        rows.append(dict(record_type="TAXONOMY_WARNING_OPPORTUNITY",timing_category=name,
            distinct_episodes=len(g),episodes_with_exact_10s_healthy_anchor=int(g.event_id.isin(e10).sum()),
            episodes_with_clean_pre_window_eligible_at_minus_10=int(g.event_id.isin(clean_compatible).sum()),
            result="Retrospective structural opportunity; detection and intervention not tested"))
    for (pair,arm),g in windows.groupby(["pair_id","arm"],sort=True):
        trigger=precursor_signal(g.sort_values("relative_second"),policy)
        rows.append(dict(record_type="MATCHED_PRECURSOR_DIAGNOSTIC",pair_id=pair,arm=arm,
            relative_or_lead_seconds=trigger,trigger_by_minus_10=trigger is not None and trigger<=-10,
            result="Retrospective UL fall relative to the first ten seconds of this window"))
    return pd.DataFrame(rows)


def berth_diagnostics(focus, sites, task2_spatial, req):
    f=focus.copy()
    mapped=sites.set_index("site_id")
    f["macro_distance_m"]=np.hypot(f.x_m-f.serving.map(mapped.x_m),f.y_m-f.serving.map(mapped.y_m)).where(f.spatial_valid)
    f["distance_band_m"]=pd.cut(f.macro_distance_m,[0,250,500,750,np.inf],right=False).astype("string")
    f["low_ul"]=f.ul_mbps.lt(req["drop_ul_below_mbps"])
    rows=[]
    base=f.loc[f.ship_exposure_proxy.isin(["present","absent"])]
    for scope,col in (("overall",None),("device","device_id"),("date","local_date"),("shift","shift_start_hour"),
                      ("x_band","x_band_start_m"),("macro","serving"),("distance","distance_band_m"),
                      ("mobility_proxy","mobility_proxy"),("cell_change_proxy","serving_transition_contiguous"),
                      ("retrospective_session_status","status")):
        groups=[("all",base)] if col is None else base.groupby(col,dropna=False)
        for level,g in groups:
            a,b=(g.loc[g.ship_exposure_proxy.eq(key)] for key in ("present","absent"))
            if not len(g):
                continue
            rows.append(compare_proxy("BERTH_STRATIFIED",scope,level,a,b))
    for label, keys in (
        ("device_shift_x_band",["device_id","shift_start_hour","x_band_start_m"]),
        ("device_date_shift_x_band",["device_id","local_date","shift_start_hour","x_band_start_m"]),
    ):
        contexts=[]
        for values,g in base.groupby(keys,dropna=False):
            a,b=(g.loc[g.ship_exposure_proxy.eq(key)] for key in ("present","absent"))
            result=compare_proxy("SHARED_CONTEXT_DETAIL",label,"|".join(map(str,values)),a,b)
            result["supported_stratum"]=min(len(a),len(b))>=100 and min(a.session_id.nunique(),b.session_id.nunique())>=2
            rows.append(result)
            if result["supported_stratum"]:
                contexts.append(result)
        if not contexts:
            rows.append(dict(record_type="POOLED_SHARED_CONTEXT",scope=label,stratum="insufficient",retained_strata=0))
            continue
        context=pd.DataFrame(contexts)
        weight=context.n_inside+context.n_outside
        rows.append(dict(record_type="POOLED_SHARED_CONTEXT",scope=label,stratum="supported",
            retained_strata=len(context),n_inside=int(context.n_inside.sum()),n_outside=int(context.n_outside.sum()),
            failures_inside=int(context.failures_inside.sum()),failures_outside=int(context.failures_outside.sum()),
            ul_failure_pct_inside=float(np.average(context.ul_failure_pct_inside,weights=weight)),
            ul_failure_pct_outside=float(np.average(context.ul_failure_pct_outside,weights=weight)),
            difference_inside_minus_outside_pp=float(np.average(context.difference_inside_minus_outside_pp,weights=weight)),
            supported_stratum=True))
    note=task2_spatial[(task2_spatial.device_type=="quay_crane") & (task2_spatial.tech=="NR_SA") &
                       (task2_spatial.dimension=="berth_schedule_proxy")].set_index("stratum")
    overall=rows[0]
    for key,src in (("inside","present"),("outside","absent")):
        if overall[f"n_{key}"]!=note.loc[src,"observed_seconds"] or overall[f"failures_{key}"]!=note.loc[src,"ul_below_threshold_seconds"]:
            raise ValueError("Development berth counts did not reproduce the Task 2 association")
    return pd.DataFrame(rows)


def compare_proxy(record_type,scope,level,a,b):
    rates=[100*g.low_ul.mean() if len(g) else np.nan for g in (a,b)]
    return dict(record_type=record_type,scope=scope,stratum=level,n_inside=len(a),n_outside=len(b),
        failures_inside=int(a.low_ul.sum()),failures_outside=int(b.low_ul.sum()),
        sessions_inside=a.session_id.nunique(),sessions_outside=b.session_id.nunique(),
        ul_failure_pct_inside=rates[0],ul_failure_pct_outside=rates[1],difference_inside_minus_outside_pp=rates[0]-rates[1])
