"""Independent original-campaign reconciliation without using held-out query files."""
from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
import gzip
from statistics import median


def independent_checks(part, focus, episodes, anchors, pairs, spatial):
    """Use Python dictionaries and second-based timestamp lookup rather than array windows."""
    clock=timezone(timedelta(hours=7))
    scope=set(focus.session_id)
    with (part/"sessions.csv").open(encoding="utf-8",newline="") as handle:
        sessions={r["session_id"]:r for r in csv.DictReader(handle) if r["session_id"] in scope}
    assert set(sessions)==scope and all(r["status"] in ("aborted","completed") for r in sessions.values())
    with (part/"ship_calls.csv").open(encoding="utf-8",newline="") as handle:
        ships=[(datetime.fromisoformat(r["berth_start_utc"]),datetime.fromisoformat(r["berth_end_utc"]),
                float(r["quay_x_from_m"]),float(r["quay_x_to_m"])) for r in csv.DictReader(handle)]
    raw=defaultdict(dict)
    with gzip.open(part/"measurements.csv.gz","rt",encoding="utf-8",newline="") as handle:
        for r in csv.DictReader(handle):
            sid=r["session_id"]
            if sid not in scope:
                continue
            assert r["tech"]=="NR_SA" and r["device_id"]==sessions[sid]["device_id"]
            ts=datetime.fromisoformat(r["ts_local"]).replace(tzinfo=clock)
            sample=tuple(float(r[k]) for k in ("ul_mbps","x_m","y_m"))
            if ts in raw[sid]:
                assert raw[sid][ts]==sample
            raw[sid][ts]=sample
    counts=defaultdict(int)
    for sid,samples in raw.items():
        ordered=sorted(samples)
        # This fixed cohort has no additional exclusions or gaps after source reconciliation.
        assert len(ordered)==(ordered[-1]-ordered[0]).total_seconds()+1
        assert all(0<=u<=500 for u,x,y in samples.values())
        counts["samples"]+=len(ordered)
        last_bad=False
        healthy_run=0
        for i,t in enumerate(ordered):
            u,x,y=samples[t]
            bad=u<30
            counts["failed_seconds"]+=bad
            counts["episodes"]+=bad and not last_bad
            last_bad=bad
            if (x!=0 or y!=0) and 0<=y<=40:
                inside=any(a<=t<b and lo<=x<=hi for a,b,lo,hi in ships)
                side="inside" if inside else "outside"
                counts[f"berth_{side}"]+=1
                counts[f"berth_{side}_failed"]+=bad
            healthy_run=healthy_run+1 if u>=40 else 0
            if i<59:
                continue
            counts["histories"]+=1
            if healthy_run<10:
                continue
            counts["healthy"]+=1
            future=ordered[i+1:i+11]
            counts["full"]+=len(future)==10
            crossing=any(samples[j][0]<30 for j in future)
            counts["positive" if crossing else "negative" if len(future)==10 else "unresolved"]+=1
    failed=episodes.loc[episodes.record_type.eq("UL_DEGRADATION")]
    status={
        "samples":len(focus),"failed_seconds":int(failed.observed_low_seconds.sum()),"episodes":len(failed),
        **{name:int(anchors[col].sum()) for name,col in (("histories","complete_history"),("healthy","healthy_anchor"),
           ("full","full_future_10s"),("positive","observed_positive"),("negative","observed_negative"),("unresolved","unresolved"))},
    }
    berth=spatial.loc[spatial.record_type.eq("BERTH_STRATIFIED")&spatial.scope.eq("overall")].iloc[0]
    status.update(berth_inside=int(berth.n_inside),berth_outside=int(berth.n_outside),
                  berth_inside_failed=int(berth.failures_inside),berth_outside_failed=int(berth.failures_outside))
    if status!=dict(counts):
        raise ValueError(f"Independent raw reconciliation differs: {status} / {dict(counts)}")
    aborts=sum(r["status"]=="aborted" for r in sessions.values())
    assert aborts==episodes.record_type.eq("DOCUMENTED_LINK_LOSS").sum()
    used=defaultdict(list)
    for r in pairs.itertuples():
        source=raw[r.session_id]
        e,c=r.event_onset_utc.to_pydatetime(),r.control_pseudo_onset_utc.to_pydatetime()
        assert source[e][0]<30
        assert all(source[c+timedelta(seconds=i)][0]>=30 for i in range(-60,10))
        assert all(source[e+timedelta(seconds=i)][0]>=30 for i in range(-60,0))
        assert all(source[x+timedelta(seconds=i)][0]>=40 for x in (e,c) for i in range(-19,-9))
        initial=lambda x:median(source[x+timedelta(seconds=i)][0] for i in range(-60,-50))
        assert abs(initial(e)-initial(c))==r.baseline_ul_absolute_difference_mbps
        for start,end in ((r.event_footprint_start_utc,r.event_footprint_end_utc),
                          (r.control_footprint_start_utc,r.control_footprint_end_utc)):
            assert not any(max(start,a)<=min(end,b) for a,b in used[r.device_id])
            used[r.device_id].append((start,end))
    return {**status,"documented_loss_sessions":aborts,"verified_control_pairs":len(pairs)}
