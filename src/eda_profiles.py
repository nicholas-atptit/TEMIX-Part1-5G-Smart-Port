"""Distribution profiles, within-trace dependence, and descriptive information audit."""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import rankdata, skew

from src.eda_study import FIELDS, MARGINS


KPI=("ul_mbps","dl_mbps","rtt_ms","rsrp_dbm","sinr_db","pkt_loss_pct","owd_ul_ms")
UNITS=dict(ul_mbps="Mbps",dl_mbps="Mbps",rtt_ms="ms",rsrp_dbm="dBm",sinr_db="dB",pkt_loss_pct="%",owd_ul_ms="ms")


def validated_values(data,field):
    flags={
        "ul_mbps":data.throughput_eligible,
        "dl_mbps":~data.missing_or_nonfinite_dl_mbps & ~data.negative_dl,
        "rtt_ms":data.latency_eligible,
        "pkt_loss_pct":data.availability_observation_eligible,
        "owd_ul_ms":~data.missing_or_nonfinite_owd_ul_ms & ~data.negative_owd & ~data.owd_exceeds_rtt,
    }
    eligible=flags.get(field,data[field].notna())
    return data[field].where(eligible).to_numpy(dtype=float)


def distributions(measurements,focus,requirements):
    campaign=measurements.loc[measurements.descriptive_eligible & ~measurements.held_out_record]
    groups=[]
    for (kind,tech),g in campaign.groupby(["device_type","tech"]):
        groups.append(("campaign_device_technology","all",kind,tech,g))
    groups.append(("development_overall","all","quay_crane","NR_SA",focus))
    for col in ("device_id","session_id","local_date","shift_start_hour","ship_exposure_proxy","status"):
        groups.extend(("development_"+col,key,"quay_crane","NR_SA",g) for key,g in focus.groupby(col,dropna=False))
    rows=[]
    for scope,key,kind,tech,g in groups:
        for field in KPI:
            versions=[("strict_valid",validated_values(g,field))]
            if scope=="campaign_device_technology" and field=="ul_mbps":
                raw=g.ul_mbps.where(~g.missing_or_nonfinite_ul_mbps & ~g.negative_ul).to_numpy(dtype=float)
                versions.append(("AS_RECORDED_UNIT_DISPUTE_SENSITIVITY",raw))
            for policy,values in versions:
                x=values[np.isfinite(values)]
                if not len(x):
                    continue
                p01,p05,p25,p50,p75,p95,p99=np.quantile(x,[.01,.05,.25,.5,.75,.95,.99])
                threshold=requirements.loc[kind,"ul_min_mbps" if field=="ul_mbps" else "rtt_max_ms"] if field in ("ul_mbps","rtt_ms") else None
                violation=int((x<threshold).sum() if field=="ul_mbps" else (x>threshold).sum()) if threshold is not None else None
                peak=None
                if len(x)>=100 and p99>p01:
                    histogram,_=np.histogram(x[(x>=p01)&(x<=p99)],bins=24,range=(p01,p99))
                    peak=int(((histogram[1:-1]>histogram[:-2])&(histogram[1:-1]>=histogram[2:])&(histogram[1:-1]>=.04*len(x))).sum())
                rows.append(dict(scope=scope,stratum=key,device_type=kind,tech=tech,metric=field,units=UNITS[field],policy=policy,
                    observed_rows=len(g),eligible=len(x),sessions=g.session_id.nunique(),devices=g.device_id.nunique(),
                    invalid_or_ineligible=len(g)-len(x),zero_count=int((x==0).sum()),mean=x.mean(),
                    std=x.std(),skewness=skew(x) if len(x)>2 and np.ptp(x)>1e-10 else np.nan,
                    min=x.min(),p01=p01,p05=p05,p25=p25,median=p50,p75=p75,p95=p95,p99=p99,max=x.max(),iqr=p75-p25,
                    descriptive_central_histogram_peaks=peak,threshold=threshold,threshold_violation_count=violation,
                    threshold_violation_pct=100*violation/len(x) if violation is not None else None,
                    limitations="Wi-Fi RSRP encoding unverified" if tech=="WIFI6" and field=="rsrp_dbm"
                    else "Histogram peaks are diagnostic only; tails retained"))
    return pd.DataFrame(rows)


def spearman(a,b):
    valid=np.isfinite(a)&np.isfinite(b)
    x,y=a[valid],b[valid]
    if len(x)<20 or not np.ptp(x) or not np.ptp(y):
        return np.nan,int(valid.sum())
    return float(np.corrcoef(rankdata(x),rankdata(y))[0,1]),int(valid.sum())


def temporal_relationships(traces,policy):
    serial_rows,lag_rows=[],[]
    driver_pairs=[(field,"ul_mbps") for field in KPI if field!="ul_mbps"]
    driver_pairs += [("sinr_db","rsrp_dbm"),("rtt_ms","pkt_loss_pct")]
    for trace_id,group in traces.items():
        data={metric:validated_values(group,metric) for metric in KPI}
        name=group.iloc[0]
        for metric,x in data.items():
            for scale in policy["lags_seconds"]:
                if len(x)<=scale:
                    continue
                value,n=spearman(x[:-scale],x[scale:])
                delay=np.abs(x[scale:]-x[:-scale])
                w=sliding_window_view(x,scale)
                finite_windows=np.isfinite(w).all(axis=1)
                rolling_std=w[finite_windows].std(axis=1)
                serial_rows.append(dict(record_type="TRACE",trace_id=trace_id,session_id=name.session_id,device_id=name.device_id,
                    local_date=name.local_date,metric=metric,scale_s=scale,rank_autocorrelation=value,pairs=n,
                    median_absolute_change=np.nanmedian(delay),median_rolling_std=np.nanmedian(rolling_std) if len(rolling_std) else np.nan,
                    rolling_window_count=len(rolling_std),first_third_median=np.nanmedian(x[:max(1,len(x)//3)]),
                    last_third_median=np.nanmedian(x[-max(1,len(x)//3):])))
        for feature,target in driver_pairs:
            for lag in (0,*policy["lags_seconds"]):
                if len(group)<=lag:
                    continue
                a,b=data[feature],data[target]
                value,n=spearman(a[:-lag] if lag else a,b[lag:] if lag else b)
                lag_rows.append(dict(record_type="TRACE",trace_id=trace_id,session_id=name.session_id,device_id=name.device_id,
                    local_date=name.local_date,signal=feature,outcome=target,lag_s=lag,rank_correlation=value,pairs=n))
    serial=pd.DataFrame(serial_rows)
    serial_summary=[]
    for (metric,scale),g in serial.groupby(["metric","scale_s"]):
        values=g.rank_autocorrelation.dropna()
        serial_summary.append(dict(record_type="SUMMARY",metric=metric,scale_s=scale,rank_autocorrelation=values.median(),
            rank_autocorrelation_p25=values.quantile(.25),rank_autocorrelation_p75=values.quantile(.75),
            pairs=int(g.pairs.sum()),distinct_sessions=g.loc[g.rank_autocorrelation.notna(),"session_id"].nunique(),
            median_absolute_change=g.median_absolute_change.median(),median_rolling_std=g.median_rolling_std.median(),
            median_last_minus_first_third=(g.last_third_median-g.first_third_median).median()))
    lag=pd.DataFrame(lag_rows)
    lag_summary=[]
    for (signal,outcome,lag_s),g in lag.groupby(["signal","outcome","lag_s"]):
        x=g.rank_correlation.dropna()
        lag_summary.append(dict(record_type="SUMMARY",signal=signal,outcome=outcome,lag_s=lag_s,rank_correlation=x.median(),
            correlation_p25=x.quantile(.25),correlation_p75=x.quantile(.75),pairs=int(g.pairs.sum()),
            distinct_sessions=g.loc[g.rank_correlation.notna(),"session_id"].nunique(),
            devices=g.loc[g.rank_correlation.notna(),"device_id"].nunique(),
            interpretation="Signal at t, outcome at t+lag. Median within-trace Spearman; dependence retained."))
    lag_all=pd.concat([pd.DataFrame(lag_summary),lag],ignore_index=True)
    combined=pd.concat([pd.DataFrame(serial_summary),serial],ignore_index=True)
    return combined,lag_all.loc[lag_all.lag_s.eq(0)].copy(),lag_all.loc[lag_all.lag_s.gt(0)].copy()


def fixed_cutoff_sensitivity(traces,events,pairs,policy):
    rows=[]
    event_map=events.set_index("event_id")
    for row in pairs.itertuples():
        e=event_map.loc[row.event_id]
        trace=traces[e.trace_id]
        event_index=int(e.onset_index)
        control_index=int(np.flatnonzero(trace.ts_utc.eq(row.control_pseudo_onset_utc))[0])
        fields=["ul_mbps","dl_mbps","sinr_db","rsrp_dbm","rtt_ms","pkt_loss_pct"]
        for history in policy["lags_seconds"]:
            for field in fields + ["ul_std"]:
                series=trace.ul_mbps if field=="ul_std" else trace[field]
                transform=np.std if field=="ul_std" else np.median
                event=transform(series.iloc[event_index-9-history:event_index-9].to_numpy(dtype=float))
                ctrl=transform(series.iloc[control_index-9-history:control_index-9].to_numpy(dtype=float))
                rows.append(dict(record_type="FIXED_CUTOFF_HISTORY_SENSITIVITY",pair_id=row.pair_id,metric=field,
                    history_length_s=history,sample_cutoff_relative_s=-10,device_id=row.device_id,
                    local_date=row.local_date,event_value=event,control_value=ctrl,paired_difference=event-ctrl))
    result=pd.DataFrame(rows)
    summary=result.groupby(["metric","history_length_s"]).paired_difference.agg(
        paired_median_difference="median",matched_pairs="size",paired_p25=lambda x:x.quantile(.25),
        paired_p75=lambda x:x.quantile(.75)).reset_index()
    summary=summary.assign(record_type="FIXED_CUTOFF_SUMMARY",sample_cutoff_relative_s=-10)
    return pd.concat([summary,result],ignore_index=True)


def predictor_audit(comparisons):
    lead="10–19 s"
    all_lead=comparisons.loc[comparisons.record_type.eq("LEAD_BAND_SUMMARY")&comparisons.scope.eq("overall") & comparisons.lead_band.eq(lead)]
    sub=comparisons.loc[comparisons.record_type.eq("LEAD_BAND_SUMMARY")&comparisons.scope.eq("device") & comparisons.lead_band.eq(lead)]
    rows=[]
    for _, r in all_lead.iterrows():
        g=sub.loc[(sub.metric==r.metric)&sub.matched_pairs.ge(3)]
        delta=r.paired_median_difference
        aligned=int((np.sign(g.paired_median_difference)==np.sign(delta)).sum())
        margin=MARGINS.get(r.metric)
        directional_interval=(r.paired_lower_95>0 or r.paired_upper_95<0)
        passed=(margin is not None and r.matched_pairs>=20 and r.devices>=3 and aligned>=3 and abs(delta)>=margin
                and directional_interval)
        status="SUPPORTED_CANDIDATE_PREDICTOR" if passed else "WEAK_OR_UNSTABLE_CANDIDATE_PREDICTOR"
        if len(g)<3 or r.matched_pairs<12 or r.metric in ("serving_transition_contiguous","position_changed"):
            status="INSUFFICIENT_EVIDENCE"
        rows.append(dict(signal=r.metric,classification=status,available_at_query=True,
            required_input="Measured history ending at the query. Rolling variability uses observed past only.",
            lead_band=lead,matched_pairs=int(r.matched_pairs),devices=int(r.devices),devices_same_median_direction=aligned,
            paired_median_difference=delta,display_margin=margin,
            paired_lower_95=r.paired_lower_95,paired_upper_95=r.paired_upper_95,
            limitation="Retrospective margin and direction screen, no prospective performance"))
    for signal,status,availability,reason in [
        ("UL levels at several adjacent lags","REDUNDANT_INFORMATION",True,"Serial dependence documented. Test a compact representation before retaining adjacent lags."),
        ("RSRP versus SINR joint use","WEAK_OR_UNSTABLE_CANDIDATE_PREDICTOR",True,"Quantify incremental value later; marginal radio correlations do not establish independent information."),
        ("berth schedule exposure","UNAVAILABLE_AT_PREDICTION_TIME",False,"As-of publication history unavailable. Keep retrospective."),
        ("aborted session status or final duration","UNAVAILABLE_AT_PREDICTION_TIME",False,"Future outcome and administrative labels. Exclude from predictors."),
        ("future UL/RTT and recovery","UNAVAILABLE_AT_PREDICTION_TIME",False,"Outcome or post-anchor values only."),
        ("reported position, macro geometry and local hour","WEAK_OR_UNSTABLE_CANDIDATE_PREDICTOR",True,"Location and time are potentially available. Four devices and sparse common conditions limit portability."),
        ("multi-device or operator load","INSUFFICIENT_EVIDENCE",False,"No verified load or scheduler metadata."),
    ]:
        rows.append(dict(signal=signal,classification=status,available_at_query=availability,limitation=reason))
    return pd.DataFrame(rows)
