"""Anchor-level and episode-level scoring with fixed validation operating points."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss


def fixed_pmax_threshold(y, scores, target_fpr):
    """Highest achievable alert coverage without splitting tied scores or exceeding the budget."""
    negative=np.sort(np.asarray(scores,dtype=float)[np.asarray(y)==0])[::-1]
    if len(negative)==0 or not 0<=target_fpr<1:
        raise ValueError("False-positive budget needs observed negatives and a valid target")
    count=int(np.floor(len(negative)*target_fpr+1e-12))
    return float(np.nextafter(negative[count],np.inf))


def anchor_metrics(y,score,threshold=None):
    y=np.asarray(y,dtype=int)
    p=np.asarray(score,dtype=float)
    if len(y)!=len(p) or ((p<0)|(p>1)|~np.isfinite(p)).any():
        raise ValueError("Invalid score vector")
    n=len(y)
    positive=int(y.sum())
    negative=n-positive
    result=dict(n=n,positives=positive,negatives=negative,prevalence=positive/n if n else np.nan,
        average_precision=average_precision_score(y,p) if positive and negative else np.nan,
        brier=brier_score_loss(y,p) if n else np.nan)
    if threshold is not None:
        warn=p>=threshold
        tp=int((warn&(y==1)).sum()); fp=int((warn&(y==0)).sum())
        result.update(threshold=threshold,tp=tp,fp=fp,fn=positive-tp,tn=negative-fp,
                      recall=tp/positive if positive else np.nan,fpr=fp/negative if negative else np.nan,
                      precision=tp/(tp+fp) if tp+fp else np.nan)
    return result


def events_in_period(events,roster,from_day,to_day):
    start=pd.Timestamp(from_day,tz="UTC")-pd.Timedelta(hours=7)
    stop=pd.Timestamp(to_day,tz="UTC")+pd.Timedelta(hours=17)
    starts=events.session_id.map(roster.start_utc)
    ends=events.session_id.map(roster.end_utc)
    return events.loc[starts.ge(start)&ends.le(stop)].copy()


def episode_scores(labels,p,events,threshold,horizon=10):
    observed=labels[["anchor_id","session_id","device_id","ts_utc","binary_target","episode_id",
                     "first_observed_failure_lead_s"]].copy()
    observed["alert"]=np.asarray(p)>=threshold
    eligible=observed.loc[observed.binary_target.eq(1)&observed.episode_id.notna()]
    groups={name:g for name,g in eligible.groupby("episode_id",sort=False)}
    rows=[]
    for e in events.itertuples():
        if e.record_type!="UL_DEGRADATION" or e.left_censored is True or e.left_censored==True:
            continue
        g=groups.get(e.event_id)
        available=0 if g is None else len(g)
        timely_opportunity=False if g is None else bool(g.first_observed_failure_lead_s.eq(horizon).any())
        alerts=0 if g is None else int(g.alert.sum())
        lead=np.nan if not alerts else float(g.loc[g.alert,"first_observed_failure_lead_s"].max())
        first=None if not alerts else g.loc[g.alert,"ts_utc"].min()
        outcome=("DETECTED_TIMELY" if alerts and lead>=horizon else "DETECTED_LATE" if alerts else
                 "MODEL_MISSED" if available else "NO_HEALTHY_ANCHOR_OPPORTUNITY")
        rows.append(dict(event_id=e.event_id,session_id=e.session_id,device_id=e.device_id,local_date=e.local_date,
            timing_category=e.timing_category,onset_utc=e.onset_utc,eligible_anchors=available,
            timely_opportunity=timely_opportunity,alerting_anchors=alerts,first_alert_utc=first,
            lead_seconds=lead,repeated_alerts=max(0,alerts-1),detected=bool(alerts),
            timely=bool(alerts and lead>=horizon),outcome=outcome))
    details=pd.DataFrame(rows,columns=["event_id","session_id","device_id","local_date","timing_category","onset_utc",
        "eligible_anchors","timely_opportunity","alerting_anchors","first_alert_utc","lead_seconds","repeated_alerts",
        "detected","timely","outcome"])
    false=observed.loc[observed.alert & observed.binary_target.eq(0)].sort_values(["session_id","ts_utc"])
    starts=false.groupby("session_id").ts_utc.diff().dt.total_seconds().ne(1)
    labelled_hours=observed.binary_target.notna().sum()/3600
    all_hours=len(observed)/3600
    n=len(details)
    any_opp=int(details.eligible_anchors.gt(0).sum())
    timely_opp=int(details.timely_opportunity.sum())
    any_det=int(details.detected.sum())
    timely=int(details.timely.sum())
    summary=dict(events_with_observed_onset=n,unresolved_loss_sessions=int(events.record_type.eq("DOCUMENTED_LINK_LOSS").sum()),
        left_censored_ul_episodes=int((events.record_type.eq("UL_DEGRADATION")&events.left_censored.eq(True)).sum()),
        events_with_eligible_opportunity=any_opp,events_without_opportunity=n-any_opp,event_detections=any_det,
        events_missed_with_opportunity=any_opp-any_det,events_with_timely_opportunity=timely_opp,
        events_without_timely_opportunity=n-timely_opp,timely_events=timely,timely_opportunities_missed=timely_opp-timely,
        detected_fraction=any_det/n if n else np.nan,timely_fraction=timely/n if n else np.nan,
        recall_given_opportunity=any_det/any_opp if any_opp else np.nan,
        timely_recall_given_opportunity=timely/timely_opp if timely_opp else np.nan,
        lead_p25_s=details.lead_seconds.quantile(.25),lead_median_s=details.lead_seconds.median(),
        lead_p75_s=details.lead_seconds.quantile(.75),repeated_alert_anchors=int(details.repeated_alerts.sum()),
        all_eligible_monitoring_session_hours=all_hours,labelled_monitoring_session_hours=labelled_hours,
        confirmed_false_alert_seconds=len(false),confirmed_false_alert_runs=int(starts.sum()),
        false_alert_seconds_per_labelled_hour=len(false)/labelled_hours if labelled_hours else np.nan,
        false_alert_runs_per_labelled_hour=int(starts.sum())/labelled_hours if labelled_hours else np.nan,
        alerts_with_unresolved_target=int((observed.alert&observed.binary_target.isna()).sum()))
    return summary,details


def flatten_scores(frame,p):
    keep=frame.binary_target.notna().to_numpy()
    return frame.loc[keep,"binary_target"].to_numpy(dtype=int),np.asarray(p)[keep]


def reliability_rows(y,p,model,mode,split):
    edges=[0,.01,.025,.05,.10,.20,.35,.50,.75,1.0000001]
    bin_id=np.searchsorted(edges,p,side="right")-1
    out=[]
    for i,(lo,hi) in enumerate(zip(edges,edges[1:])):
        match=bin_id==i
        if match.any():
            out.append(dict(record_type="RELIABILITY_BIN",model=model,calibration=mode,split=split,
                bin_low=lo,bin_high=min(hi,1),n=int(match.sum()),mean_probability=float(p[match].mean()),
                observed_fraction=float(y[match].mean())))
    return out
