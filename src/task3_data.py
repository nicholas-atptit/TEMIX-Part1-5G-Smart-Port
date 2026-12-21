"""Causal feature construction, episode labels and chronological isolation for Task 3."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src.eda_events import complete_anchors, development_traces
from src.task1_data import parse_timestamp


FEATURE_GROUPS = ("F1", "F2", "F3", "F4", "F5")


def encode_history(trace, ends, sites, policy):
    """Encode exactly the trailing windows ending at each supplied row index."""
    ends = np.asarray(ends, dtype=int)
    if (ends < 59).any() or (ends >= len(trace)).any():
        raise ValueError("Invalid 60-second history endpoints")
    data = {}
    registry = []

    def put(name, group, source, width, values, formula, missing="train median; all-missing columns kept"):
        data[name] = np.asarray(values, dtype=np.float32)
        registry.append(dict(feature=name, group=group, source=source, lookback_seconds=width,
                             formula=formula, availability="at or before query cutoff", missing_handling=missing))

    signals = {
        "ul": ("ul_mbps", "F1", 0, 500), "dl": ("dl_mbps", "F1", 0, np.inf),
        "sinr": ("sinr_db", "F3", -np.inf, np.inf), "rsrp": ("rsrp_dbm", "F3", -np.inf, np.inf),
        "rtt": ("rtt_ms", "F4", np.nextafter(0., 1.), np.inf), "loss": ("pkt_loss_pct", "F4", 0, 100),
    }
    for prefix, (field, group, low, high) in signals.items():
        x = trace[field].to_numpy(dtype=float)
        x = np.where(np.isfinite(x) & (x >= low) & (x <= high), x, np.nan)
        put(f"{prefix}_now", group, field, 1, x[ends], "latest observed value")
        if prefix in ("ul","dl"):
            for lag in policy["lags_s"]:
                put(f"{prefix}_lag_{lag}", "F1", field, lag+1, x[ends-lag], f"value at t-{lag}s")
        for width in policy["windows"]:
            w = sliding_window_view(x,width)[ends-width+1]
            t = np.arange(width)-(width-1)/2
            vol_group = "F2" if group=="F1" else group
            for key, raw in (("mean",w.mean(axis=1)),("median",np.median(w,axis=1)),
                             ("min",w.min(axis=1)),("max",w.max(axis=1))):
                if group=="F1" or key!="max":
                    put(f"{prefix}_{key}_{width}",group,field,width,raw,f"trailing {key} over {width}s including t")
            if group=="F1":
                for q, raw in zip((10,90),np.quantile(w,[.1,.9],axis=1)):
                    put(f"{prefix}_p{q}_{width}",group,field,width,raw,f"trailing percentile {q}")
            for key, raw, formula in (
                    ("slope",np.einsum("ij,j->i",w,t)/(t@t),"least-squares slope per second"),
                    ("std",w.std(axis=1),"population standard deviation"),
                    ("range",np.ptp(w,axis=1),"max minus min"),
                    ("delta",w[:,-1]-w[:,0],"latest minus oldest")):
                put(f"{prefix}_{key}_{width}",vol_group,field,width,raw,formula)
        if group=="F1":
            put(f"{prefix}_first_diff","F2",field,2,x[ends]-x[ends-1],"value at t minus value at t-1")
            for short,long in ((5,20),(10,60)):
                put(f"{prefix}_mean_{short}_minus_{long}","F2",field,long,
                    data[f"{prefix}_mean_{short}"]-data[f"{prefix}_mean_{long}"],"short mean minus long mean")
            window = sliding_window_view(x,10)[ends-9]
            consecutive = np.cumprod((np.diff(window,axis=1)[:,::-1]<0).astype(int),axis=1).sum(axis=1)
            put(f"{prefix}_declining_run_10","F2",field,10,consecutive,"consecutive observed declines ending at t",
                "missing comparison ends the run")
    for threshold in (30,40):
        put(f"ul_margin_{threshold}","F1","ul_mbps",1,data["ul_now"]-threshold,f"current UL minus {threshold} Mbps")
    put("ul_falling_5","F2","ul_mbps",5,np.where(np.isfinite(data["ul_slope_5"]),data["ul_slope_5"]<0,np.nan),
        "indicator of a negative 5-second slope")
    current = trace.iloc[ends]
    x,y = current.x_m.to_numpy(dtype=float),current.y_m.to_numpy(dtype=float)
    valid = np.isfinite(x) & np.isfinite(y) & ~((x==0)&(y==0))
    for field, values in (("x_m",x),("y_m",y)):
        put(field,"F5",field,1,np.where(valid,values,np.nan),"current reported coordinate; origin suspect")
    coords = sites.set_index("site_id")
    dx = x-current.serving.map(coords.x_m).to_numpy(dtype=float)
    dy = y-current.serving.map(coords.y_m).to_numpy(dtype=float)
    put("serving_site_distance_m","F5","x_m,y_m,serving,sites.csv",1,np.where(valid,np.hypot(dx,dy),np.nan),
        "horizontal Euclidean distance to recorded serving macro")
    authority=trace.serving.fillna("").astype(str).to_numpy()
    known=sliding_window_view(authority,60)[ends-59]
    observed_change=(known[:,1:]!=known[:,:-1]) & (known[:,1:]!="") & (known[:,:-1]!="")
    for width in (5,10,60):
        put(f"serving_changes_{width}","F5","serving",width,observed_change[:,-(width-1):].sum(axis=1),
            "count of observed adjacent serving-ID changes","unknown comparison ignored")
    recency=np.where(observed_change.any(axis=1),np.argmax(observed_change[:,::-1],axis=1),59)
    put("serving_change_age_capped_59","F5","serving",60,recency,"seconds since last observed change within history, 59 if none")
    local = current.ts_utc + pd.Timedelta(hours=7)
    angle = 2*np.pi*(local.dt.hour*3600+local.dt.minute*60+local.dt.second)/86400
    put("local_time_sin","F5","measurement timestamp",1,np.sin(angle),"sine of time-of-day angle in UTC+7")
    put("local_time_cos","F5","measurement timestamp",1,np.cos(angle),"cosine of time-of-day angle in UTC+7")
    return pd.DataFrame(data),pd.DataFrame(registry)


def build_development(measurements,sessions,events,reference,spec,sites,policy):
    focus,roster,traces = development_traces(measurements,sessions,spec)
    labels,features,eligibility = [],[],[]
    events = events.copy()
    events["onset_utc"] = pd.to_datetime(events.onset_utc,utc=True,format="mixed",errors="coerce")
    event_key=events.loc[events.record_type.eq("UL_DEGRADATION")].set_index(["session_id","onset_utc"]).event_id
    if not event_key.index.is_unique:
        raise ValueError("EDA episode boundaries are not unique")
    for name,trace in traces.items():
        session=roster.loc[trace.session_id.iloc[0]]
        a=complete_anchors(trace,spec,session,name)
        eligible=a.healthy_anchor
        eligibility.append(dict(trace_id=name,session_id=session.name,device_id=session.device_id,local_date=trace.local_date.iloc[0],
            development_seconds=len(a),complete_history=int(a.complete_history.sum()),healthy_anchors=int(eligible.sum()),
            observed_positive=int(a.observed_positive.sum()),observed_negative=int(a.observed_negative.sum()),
            unknown=int(a.unresolved.sum()),complete_future=int(a.full_future_10s.sum())))
        if not eligible.any():
            continue
        selected=a.loc[eligible].copy()
        selected["anchor_id"]=selected.source_row
        numeric=np.select([selected.observed_positive,selected.observed_negative],[1,0],default=-1)
        selected["binary_target"]=pd.Series(numeric,index=selected.index,dtype="Int8").mask(numeric<0)
        selected["label_state"]=np.select([selected.observed_positive,selected.observed_negative],
            ["OBSERVED_UL_DEGRADATION","OBSERVED_NO_TARGET_EVENT"],default="UNKNOWN_INCOMPLETE_FUTURE")
        selected["label_end_utc"]=selected.ts_utc+pd.Timedelta(seconds=spec["horizon_seconds"])
        selected["history_start_utc"]=selected.ts_utc-pd.Timedelta(seconds=spec["history_seconds"]-1)
        selected["recorded_end_utc"]=session.end_utc
        selected["session_status"]=session.status
        selected["boundary_marker_target"]=selected.binary_target.mask(selected.boundary_marker_additional_positive,1)
        selected["abort_near_boundary_guard"]=(session.status=="aborted") & (
            (session.end_utc-selected.label_end_utc).dt.total_seconds()<=10)
        positive=selected.observed_positive
        onset=trace.ts_utc.iloc[selected.loc[positive,"first_observed_failure_index"].to_numpy()].to_numpy()
        keys=pd.MultiIndex.from_arrays([selected.loc[positive,"session_id"],pd.to_datetime(onset,utc=True)])
        selected["episode_id"]=pd.Series(pd.NA,index=selected.index,dtype="string")
        selected.loc[positive,"episode_id"]=event_key.reindex(keys).to_numpy()
        if selected.loc[positive,"episode_id"].isna().any():
            raise ValueError("A validated positive anchor lacks a matching EDA onset")
        selected["x_band_start_m"]=trace.x_band_start_m.iloc[selected.index_in_trace.to_numpy()].to_numpy()
        x,registry=encode_history(trace,selected.index_in_trace.to_numpy(),sites,policy)
        x.insert(0,"anchor_id",selected.anchor_id.to_numpy())
        labels.append(selected)
        features.append(x)
    labels=pd.concat(labels,ignore_index=True)
    features=pd.concat(features,ignore_index=True)
    elig=pd.DataFrame(eligibility)
    keys={"eligible_seconds":len(focus),"valid_60s_histories":int(elig.complete_history.sum()),
        "healthy_anchors":len(labels),"positive_anchors":int(labels.observed_positive.sum()),
        "negative_anchors":int(labels.observed_negative.sum()),"unresolved_anchors":int(labels.unresolved.sum()),
        "positive_distinct_episodes":labels.episode_id.nunique()}
    reconcile=pd.DataFrame([dict(metric=k,task3=v,eda_reference=int(reference[k]),difference=v-int(reference[k])) for k,v in keys.items()])
    if reconcile.difference.ne(0).any() or not features.anchor_id.equals(labels.anchor_id) or labels.anchor_id.duplicated().any():
        raise ValueError(f"Stage A reconciliation differs: {reconcile.to_dict('records')}")
    independent={"positive":0,"negative":0,"unknown":0,"history":0}
    for g in traces.values():
        arr=g.ul_mbps.tolist()
        independent["history"]+=max(0,len(arr)-59)
        for t in range(59,len(arr)):
            if min(arr[t-9:t+1])>=40:
                future=arr[t+1:t+11]
                independent["positive" if any(y<30 for y in future) else "negative" if len(future)==10 else "unknown"]+=1
    expected={"history":keys["valid_60s_histories"],"positive":keys["positive_anchors"],
              "negative":keys["negative_anchors"],"unknown":keys["unresolved_anchors"]}
    if independent!=expected:
        raise ValueError("Independent list-slice labels do not reconcile")
    return labels,features,registry,elig,reconcile,events,roster


def split_calendar(labels,roster,policy):
    days=pd.date_range(labels.local_date.min(),labels.local_date.max(),freq="D").strftime("%Y-%m-%d").tolist()
    local=pd.date_range(days[0],periods=len(days)+1,tz="UTC",freq="D")-pd.Timedelta(hours=7)
    plans={f"forward_{day+1}":dict(fit=(0,day),validation=(day,day+1))
           for day in policy["tuning_validation_days"]}
    plans["deployment_development"]=dict(fit=(0,policy["calibration_day"]),
         calibration=(policy["calibration_day"],policy["calibration_day"]+1),
         operating=(policy["operating_day"],policy["operating_day"]+1),
         temporal_evaluation=(policy["evaluation_start_day"],len(days)))
    for day in (*policy["tuning_validation_days"],policy["calibration_day"]):
        plans[f"tree_rounds_before_{day+1}"]=dict(fit=(0,day-1),early_stop=(day-1,day))
    frames,summary,audit,splits=[],[],[],{}
    session_start=labels.session_id.map(roster.start_utc)
    session_end=labels.session_id.map(roster.end_utc)
    for name,plan in plans.items():
        memberships={}
        for role,(start,end) in plan.items():
            inside=labels.ts_utc.ge(local[start]) & labels.ts_utc.lt(local[end])
            safe=(session_start.ge(local[start]) & session_end.le(local[end]) &
                  labels.history_start_utc.ge(local[start]) & labels.label_end_utc.lt(local[end]))
            accepted=labels.loc[inside&safe]
            if not len(accepted) or accepted.binary_target.nunique()!=2:
                raise ValueError(f"Insufficient class evidence after purging {name}/{role}")
            memberships[role]=accepted.index.to_numpy()
            frames.append(accepted[["anchor_id","session_id","device_id"]].assign(fold=name,role=role))
            purged=labels.loc[inside&~safe,["anchor_id","session_id","device_id"]]
            frames.append(purged.assign(fold=name,role=f"purged_{role}"))
            summary.append(dict(fold=name,role=role,start_local=days[start],end_local=days[end-1],
                first_anchor_utc=accepted.ts_utc.min(),last_anchor_utc=accepted.ts_utc.max(),
                sessions=accepted.session_id.nunique(),devices=accepted.device_id.nunique(),
                positives=int(accepted.observed_positive.sum()),negatives=int(accepted.observed_negative.sum()),
                unknown=int(accepted.unresolved.sum()),positive_episodes=accepted.episode_id.nunique(),
                prevalence=float(accepted.binary_target.mean()),purged_observations=len(purged),
                purged_sessions=purged.session_id.nunique()))
        for (early,j),(late,k) in itertools.combinations(memberships.items(),2):
            a,b=labels.loc[j],labels.loc[k]
            overlaps=set(a.session_id)&set(b.session_id)
            flags_bad=not a.label_end_utc.max()<b.history_start_utc.min()
            # Global disjointness of complete windows is stronger than per-device checks.
            item=dict(check="session_and_device_time_footprint",fold=name,earlier=early,later=late,
                      overlapping_session_ids=len(overlaps),temporal_footprint_overlap=bool(flags_bad),
                      latest_prior_label_end_utc=a.label_end_utc.max(),earliest_later_history_utc=b.history_start_utc.min(),
                      status="PASS" if not flags_bad and not overlaps else "FAIL")
            audit.append(item)
            if item["status"]!="PASS":
                raise ValueError(f"Leakage detected: {item}")
        splits[name]=memberships
    return splits,pd.concat(frames,ignore_index=True),pd.DataFrame(summary),pd.DataFrame(audit)


def official_features(part,sites,policy,spec,sessions,registry):
    """Open official query inputs only after the frozen configuration exists."""
    queries=pd.read_csv(part/"pqos_queries.csv",dtype={"query_id":"string","device_id":"string","session_id":"string"})
    history=pd.read_csv(part/"pqos_history.csv.gz",dtype={"query_id":"string","device_id":"string"})
    if len(queries)!=3455 or queries.query_id.isna().any() or queries.query_id.duplicated().any():
        raise ValueError("Invalid official query inventory")
    if set(history.query_id)-set(queries.query_id):
        raise ValueError("History contains an unregistered query")
    queries["anchor_utc"]=parse_timestamp(queries.t_query_local,7)
    history["ts_utc"]=parse_timestamp(history.ts_local,7)
    groups=history.groupby("query_id",sort=False)
    held=sessions.loc[sessions.status.eq("held_out")].set_index("session_id")
    registry_names=registry.feature.tolist()
    accepted,valid_rows,audit=[],[],[]
    for row in queries.itertuples(index=False):
        group=groups.get_group(row.query_id).sort_values("rel_s").reset_index(drop=True) if row.query_id in groups.indices else history.iloc[0:0].copy()
        correct=len(group)==60 and group.rel_s.tolist()==list(range(-59,1))
        aligned=correct and pd.notna(row.anchor_utc) and group.ts_utc.eq(row.anchor_utc+pd.to_timedelta(group.rel_s,unit="s")).all()
        identity=(row.session_id in held.index and held.loc[row.session_id,"device_id"]==row.device_id and
                  held.loc[row.session_id,"device_type"]==spec["device_type"] and
                  held.loc[row.session_id,"tech"]==spec["technology"] and
                  group.device_id.eq(row.device_id).all() and group.tech.eq(spec["technology"]).all())
        after_start=bool(identity and aligned and group.ts_utc.iloc[0]>=held.loc[row.session_id,"start_utc"])
        recorded_end=held.loc[row.session_id,"end_utc"] if identity else pd.NaT
        before_end=bool(row.anchor_utc<recorded_end) if pd.notna(recorded_end) else None
        inside=after_start and before_end is not False
        healthy=correct and group.ul_mbps.iloc[-10:].ge(40).all()
        valid=bool(correct and aligned and identity and healthy and inside)
        if valid:
            accepted.append(group)
            valid_rows.append(len(audit))
        audit.append(dict(query_id=row.query_id,history_rows=len(group),complete_relative_grid=bool(correct),
            timestamp_alignment=bool(aligned),identity_and_holdout=bool(identity),history_at_or_after_session_start=after_start,
            session_end_supplied=bool(pd.notna(recorded_end)),query_before_reported_end=before_end,
            history_respects_recorded_bounds=inside,
            healthy_last_10=bool(healthy),valid=valid,action="LOCKED_MODEL" if valid else "FIT_PREVALENCE_FALLBACK"))
    features=np.full((len(queries),len(registry_names)),np.nan,dtype=np.float32)
    if accepted:
        val,feature_registry=encode_history(pd.concat(accepted,ignore_index=True),np.arange(len(accepted))*60+59,sites,policy)
        if registry_names!=val.columns.tolist() or not feature_registry.equals(registry):
            raise ValueError("Train/inference feature registry mismatch")
        features[valid_rows]=val.to_numpy()
    predictors=pd.DataFrame(features,columns=registry_names)
    predictors.insert(0,"query_id",queries.query_id)
    return predictors,pd.DataFrame(audit)
