"""Contiguous NR_SA quay-crane traces, descriptive episodes and anchor accounting."""
from __future__ import annotations

from itertools import groupby

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def development_traces(measurements, sessions, spec):
    scoped = measurements.loc[measurements.pqos_development_sample_eligible & ~measurements.held_out_record].copy()
    roster = sessions.loc[sessions.status.isin(("completed", "aborted"))].set_index("session_id")
    if (scoped.duplicated(["session_id","ts_utc"]).any() or not scoped.session_id.isin(roster.index).all()
            or not scoped.tech.eq(spec["technology"]).all() or not scoped.device_type.eq(spec["device_type"]).all()
            or scoped.heldout_device_time_embargo.any()
            or not scoped.throughput_eligible.all()):
        raise ValueError("Development data violates the audited cohort boundary")
    traces = {}
    for session, values in scoped.groupby("session_id", sort=True):
        ordered = values.sort_values("ts_utc").reset_index(drop=True)
        split = ordered.ts_utc.diff().dt.total_seconds().ne(1).cumsum()
        for segment, trace in ordered.groupby(split, sort=True):
            trace = trace.reset_index(drop=True)
            if not trace.ul_mbps.notna().all():
                raise ValueError("A development UL sample is missing")
            name = f"{session}/{segment}"
            traces[name] = trace
    return scoped, roster, traces


def intervals(mask, gap=0):
    """Return inclusive first/last true indices; bridge only observed gaps."""
    bad = np.flatnonzero(mask)
    if not len(bad):
        return []
    starts = np.r_[0, np.flatnonzero(np.diff(bad)>gap+1)+1]
    ends = np.r_[starts[1:]-1,len(bad)-1]
    return [(int(bad[a]),int(bad[b])) for a,b in zip(starts,ends)]


def complete_anchors(trace, spec, roster_session, trace_id):
    """Use +1…+10 for outcomes and -59…0 for inputs. Absence is unknown."""
    u = trace.ul_mbps.to_numpy(dtype=float)
    h, healthy, horizon = (spec[name] for name in ("history_seconds","healthy_history_seconds","horizon_seconds"))
    idx = np.arange(len(trace))
    history = idx>=h-1
    is_healthy = np.zeros(len(trace),dtype=bool)
    if len(trace)>=healthy:
        is_healthy[healthy-1:] = sliding_window_view(u,healthy).min(axis=1)>=spec["healthy_ul_min_mbps"]
    healthy_anchor = history & is_healthy
    bad = np.flatnonzero(u<spec["drop_ul_below_mbps"])
    offsets = np.searchsorted(bad,idx,side="right")
    next_bad = np.r_[bad,len(trace)+horizon][offsets]
    lead = next_bad-idx
    positive = healthy_anchor & (lead<=horizon)
    full = idx+horizon<len(trace)
    negative = healthy_anchor & full & ~positive
    unknown = healthy_anchor & ~positive & ~negative
    to_boundary = (roster_session.end_utc-trace.ts_utc).dt.total_seconds().to_numpy()
    abort_boundary = bool(roster_session.status=="aborted") & (to_boundary>0) & (to_boundary<=horizon)
    # A discrete boundary marker is an explicitly separate sensitivity, never a timed observation.
    sensitivity = unknown & abort_boundary
    result = trace[["session_id","device_id","ts_utc","local_date","source_row"]].copy()
    result = result.assign(trace_id=trace_id, index_in_trace=idx, complete_history=history, healthy_anchor=healthy_anchor,
        full_future_10s=healthy_anchor & full, observed_positive=positive, observed_negative=negative, unresolved=unknown,
        boundary_marker_additional_positive=sensitivity, positive_partial_future=positive & ~full,
        first_observed_failure_index=np.where(positive,next_bad,-1),
        first_observed_failure_lead_s=np.where(positive,lead,np.nan))
    return result


def taxonomy(u, trace, onset, end, bad_seconds, follow_crossings, policy):
    previous = u[onset-1] if onset>0 else np.nan
    abrupt = bool(onset>0 and previous>=40 and previous-u[onset]>=policy["abrupt_step_mbps"])
    pre60 = onset>=60
    early, late = slice(onset-60,onset-50),slice(onset-10,onset)
    gradual = bool(pre60 and not abrupt and np.median(u[early])-np.median(u[late])>=policy["gradual_drop_mbps"])
    radio = latency_loss = None
    if pre60:
        def delta(field):
            series=trace[field].to_numpy(dtype=float)
            return np.median(series[late])-np.median(series[early])
        radio=bool(delta("sinr_db")<=-policy["sinr_deterioration_db"]
                   or delta("rsrp_dbm")<=-policy["rsrp_deterioration_db"])
        latency_loss=bool(delta("rtt_ms")>=policy["rtt_rise_ms"]
                          or delta("pkt_loss_pct")>=policy["loss_rise_percentage_points"])
    return dict(abrupt_observed_ul_step=abrupt, gradual_ul_deterioration=gradual if pre60 else None,
                sustained_low_run=bad_seconds>=policy["sustained_bad_seconds"],
                persistent_low_run=bad_seconds>=policy["persistent_bad_seconds"],
                intermittent_next_30s=follow_crossings>=2,
                radio_deterioration=radio, latency_or_loss_deterioration=latency_loss,
                timing_category=("abrupt_observed_step" if abrupt else "gradual_observed_decline" if gradual
                                 else "ambiguous_pattern" if pre60 else "insufficient_pre_history"))


def account_events(traces, roster, spec, policy):
    episodes, accounting, anchors = [], [], []
    exposure_sessions=set()
    for trace_id, trace in traces.items():
        first = trace.iloc[0]
        session = roster.loc[first.session_id]
        exposure_sessions.add(first.session_id)
        u = trace.ul_mbps.to_numpy(dtype=float)
        bad = u<spec["drop_ul_below_mbps"]
        low_runs = intervals(bad)
        a = complete_anchors(trace,spec,session,trace_id)
        event_by_index={}
        previous_onset=None
        for pos,(start,end) in enumerate(low_runs):
            eid=f"{trace_id}/E{pos+1:03d}"
            event_by_index[start]=eid
            # Recovery is observed only before the next low run, within this contiguous trace.
            next_onset=low_runs[pos+1][0] if pos+1<len(low_runs) else len(trace)
            eligible=u[end+1:next_onset]>=spec["healthy_ul_min_mbps"]
            healthy_runs=intervals(eligible)
            recovery=next((a0 for a0,b0 in healthy_runs if b0-a0+1>=policy["recovery_consecutive_healthy_seconds"]),None)
            left=start==0
            right=end==len(trace)-1
            recovery_state=("OBSERVED" if recovery is not None else
                "RE_DEGRADATION_BEFORE_CONFIRMED_RECOVERY" if next_onset<len(trace) else "CENSORED_AT_TRACE_END")
            here=trace.iloc[start]
            subsequent=sum(start<=x<=start+30 for x,_ in low_runs[pos:])
            rec=dict(event_id=eid,record_type="UL_DEGRADATION",trace_id=trace_id,session_id=first.session_id,
                device_id=first.device_id,local_date=here.local_date,session_status=session.status,
                onset_utc=here.ts_utc,first_low_source_row=int(here.source_row),
                last_low_utc=trace.iloc[end].ts_utc,last_low_source_row=int(trace.iloc[end].source_row),
                onset_index=start,end_index=end,observed_low_seconds=end-start+1,
                observed_duration_lower_bound=left or right,
                elapsed_since_prior_onset_s=start-previous_onset if previous_onset is not None else None,
                recovery_start_utc=trace.iloc[end+1+recovery].ts_utc if recovery is not None else None,
                recovery_wait_s=1+recovery if recovery is not None else None,
                recovery_confirmation_wait_s=recovery+policy["recovery_consecutive_healthy_seconds"] if recovery is not None else None,
                recovery_state=recovery_state,left_censored=left,right_censored=right,
                minimum_ul_mbps=float(u[start:end+1].min()),serving_at_onset=here.serving, x_m_at_onset=here.x_m,
                berth_proxy_at_onset=here.ship_exposure_proxy,shift_at_onset=here.shift_start_hour,
                within_trace_future_30s_observed=(start+30<len(trace)),
                **taxonomy(u,trace,start,end,end-start+1,subsequent,policy))
            episodes.append(rec)
            previous_onset=start
        a["first_observed_failure_event_id"]=a.first_observed_failure_index.map(event_by_index)
        if a.loc[a.observed_positive,"first_observed_failure_event_id"].isna().any():
            raise ValueError("Positive anchor has no episode onset")
        anchors.append(a)
        for gap in policy["event_gap_sensitivity_seconds"]:
            blocks=intervals(bad,gap)
            accounting.append(dict(record_type="TRACE_EVENT_COUNTS",trace_id=trace_id,session_id=first.session_id,
                device_id=first.device_id,local_date=first.local_date,session_status=session.status,merge_gap_seconds=gap,
                observed_seconds=len(trace),failed_ul_seconds=int(bad.sum()),episode_count=len(blocks),
                sustained_episode_count=sum(bad[x:y+1].sum()>=policy["sustained_bad_seconds"] for x,y in blocks),
                median_observed_span_s=np.median([y-x+1 for x,y in blocks]) if blocks else np.nan,
                left_censored_episodes=sum(x==0 for x,y in blocks),right_censored_episodes=sum(y==len(trace)-1 for x,y in blocks)))
    for session_id in sorted(exposure_sessions):
        session=roster.loc[session_id]
        if session.status!="aborted":
            continue
        episodes.append(dict(event_id=f"{session_id}/LINK_LOSS",record_type="DOCUMENTED_LINK_LOSS",
            session_id=session_id,device_id=session.device_id,local_date=str(session.start_local)[:10],
            session_status=session.status,recorded_boundary_utc=session.end_utc,
            last_observed_before_boundary_utc=session.last_observed_utc,
            recovery_state="UNOBSERVED_AFTER_ABORT",timing_category="documented_termination_onset_unknown"))
    ep=pd.DataFrame(episodes)
    anchor=pd.concat(anchors,ignore_index=True)
    reached=anchor.loc[anchor.observed_positive].first_observed_failure_event_id.value_counts()
    ep["positive_anchors_linked"]=ep.event_id.map(reached).fillna(0).astype(int)
    return ep,pd.DataFrame(accounting),anchor


def calendar_sufficiency(anchors, events, focus, sessions, policy):
    frame=anchors.copy()
    dates=pd.date_range(frame.local_date.min(),frame.local_date.max()).strftime("%Y-%m-%d").tolist()
    dev=policy["chronological_development_days"]
    cal=dev+policy["chronological_calibration_days"]
    # Keep intact half-open roster sessions within one partition, even when traces are shorter.
    offset = pd.Timedelta(hours=7)
    cut_a,cut_b=[pd.Timestamp(d,tz="UTC")-offset for d in (dates[dev],dates[cal])]
    eligible=sessions.loc[frame.session_id.unique()]
    split={}
    for row in eligible.itertuples():
        if row.end_utc<=cut_a:
            label="early_development"
        elif row.start_utc>=cut_a and row.end_utc<=cut_b:
            label="middle_calibration"
        elif row.start_utc>=cut_b:
            label="late_evaluation"
        else:
            label="purged_crossing_session"
        split[row.Index]=label
    frame["partition"]=frame.session_id.map(split)
    summary=[]
    def add(level,key,group):
        selected=group.loc[group.observed_positive]
        healthy=group.loc[group.healthy_anchor]
        counts=selected.first_observed_failure_event_id.value_counts()
        counts_sessions=selected.session_id.value_counts()
        # Interval union counts represent anchor footprints, not independent samples.
        overlaps, islands=0,0
        for _, g in healthy.groupby("trace_id"):
            ordered=np.sort(g.index_in_trace.to_numpy())
            steps=np.diff(ordered)
            overlaps+=int((steps<=69).sum())
            islands+=1+int((steps>69).sum())
        summary.append(dict(scope=level,value=key,eligible_seconds=len(group),
            valid_60s_histories=int(group.complete_history.sum()),healthy_anchors=len(healthy),
            full_observed_future_windows=int(group.full_future_10s.sum()),positive_anchors=len(selected),
            negative_anchors=int(group.observed_negative.sum()),unresolved_anchors=int(group.unresolved.sum()),
            abort_boundary_sensitivity_additional_positives=int(group.boundary_marker_additional_positive.sum()),
            positive_partial_future_windows=int(group.positive_partial_future.sum()),
            positive_distinct_episodes=selected.first_observed_failure_event_id.nunique(),
            devices=group.device_id.nunique(),sessions=group.session_id.nunique(),dates=group.local_date.nunique(),
            positive_devices=selected.device_id.nunique(),positive_sessions=selected.session_id.nunique(),
            positive_dates=selected.local_date.nunique(),largest_episode_positive_anchors=counts.max() if len(counts) else 0,
            largest_session_positive_anchors=counts_sessions.max() if len(counts_sessions) else 0,
            adjacent_anchor_pairs_overlapping_70s_footprint=overlaps,within_trace_footprint_islands=islands))
    add("overall","all",frame)
    for column in ("device_id","session_id","local_date","partition"):
        for key,group in frame.groupby(column,sort=True):
            add(column,key,group)
    return pd.DataFrame(summary),frame,(str(cut_a),str(cut_b))
