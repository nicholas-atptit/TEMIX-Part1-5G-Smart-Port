"""Task 3 selection lock, bounded final fits and development-only evaluation."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.task3_eval import (anchor_metrics, episode_scores, events_in_period, fixed_pmax_threshold,
                            flatten_scores, reliability_rows)
from src.task3_models import (FAMILIES, FAMILY_NAMES, calibrated, fit_calibration_modes, model_with_inner_stop,
                               select_features, selected_experiments)


def fit_all(stage,x,y,registry,splits,summary,events,roster,policy):
    dev=splits["deployment_development"]
    fold,modes_summary,ablations,family,feature_set,ablation_family=selected_experiments(
        x,y,splits,summary,events,roster,registry,policy)
    print(f"Validation selection: {family} with {feature_set}",flush=True)
    bundles,thresholds={},[]
    def fit_one(model,kind):
        key=(model,kind)
        if key in bundles:
            return bundles[key]
        cols=select_features(registry,model,kind)
        bundle=model_with_inner_stop(model,cols,x,y,splits,dev["fit"],policy["calibration_day"],policy)
        modes,withheld,n_cal_pos_episodes,brier=fit_calibration_modes(bundle,x,y,dev["calibration"],dev["operating"],policy)
        op_true,op_prob=flatten_scores(y.iloc[dev["operating"]],bundle.predict(x.iloc[dev["operating"]]))
        cutoff={}
        for fpr in policy["false_positive_rates"]:
            t=fixed_pmax_threshold(op_true,op_prob,fpr)
            cutoff[fpr]=t
            thresholds.append(dict(model=model,feature_set=kind,calibration=bundle.calibration_mode,selection_block="operating_day",
                                  target_fpr=fpr,**anchor_metrics(op_true,op_prob,t)))
        result=(bundle,modes,withheld,n_cal_pos_episodes,brier,cutoff)
        bundles[key]=result
        return result

    # Family and feature set are already chosen; calibrate and set thresholds on their disjoint days.
    chosen=fit_one(family,feature_set)
    model,modes,withheld,n_episodes,brier,cutoff=chosen
    leader=modes_summary.loc[modes_summary.validation_ap.idxmax()]
    selected=modes_summary.loc[modes_summary.model.eq(family)].iloc[0]
    chosen_ablation=ablations.loc[ablations.model.eq(family)&ablations.feature_set.eq(feature_set)]
    lock=dict(model=family,model_name=FAMILY_NAMES[family],feature_set=feature_set,features=model.features,
         fit_rounds=model.rounds,calibration=model.calibration_mode,calibration_validation_brier=brier,
         calibration_positive_episodes=n_episodes,cutoff={f"{k:.2f}":v for k,v in cutoff.items()},
         primary_fpr=policy["primary_false_positive_rate"],seed=policy["seed"],backend=policy["backend"],
         fit_positive_prevalence=model.prevalence,hyperparameters=policy,
         family_validation_ap=float(selected.validation_ap),best_full_family_validation_ap=float(leader.validation_ap),
         best_full_validation_family=leader.model,
         chosen_variant_validation_ap=float(chosen_ablation.iloc[0].validation_ap) if len(chosen_ablation) else float(selected.validation_ap),
         selection_rule="Macro forward AP, recall and timely near-best screens, simplicity and Brier/stability tie break. Calibration chosen on the operating day.",
         inference_estimand="Observed UL-drop proxy. Loss-only probability is unidentified.",
         selection_policy="Frozen before inspecting temporal evaluation outcomes or opening official held-out query input in the fit process",
         validation_alternatives=modes_summary.to_dict("records"),feature_group_alternatives=ablations.to_dict("records"))
    stage["lock"].write_text(json.dumps(lock,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    joblib.dump(model,stage["model"],compress=3)
    joblib.dump({"features":model.features,"imputer":model.imputer,"scaler":model.scaler},stage["preprocess"],compress=3)
    joblib.dump({"method":model.calibration_mode,"calibrator":model.calibrator},stage["calibration"],compress=3)
    print(f"Model lock written with {len(model.features)} features, calibration {model.calibration_mode}",flush=True)
    for name in FAMILIES:
        fit_one(name,feature_set if name==family else "full")
    for kind in ablations.feature_set:
        fit_one(ablation_family,kind)
    return lock,bundles,pd.DataFrame(thresholds),fold,modes_summary,ablations


def evaluate_all(x,y,registry,splits,summary,events,roster,lock,bundles,families,ablations,policy):
    family,variant=lock["model"],lock["feature_set"]
    key=family,variant
    dev=splits["deployment_development"]
    idx=dev["temporal_evaluation"]
    actual=y.iloc[idx]
    design=summary.loc[summary.fold.eq("deployment_development") & summary.role.eq("temporal_evaluation")].iloc[0]
    scope=events_in_period(events,roster,design.start_local,design.end_local)
    models,anchor,calibration,event_metrics,leads,validation_visual=[],[],[],[],[],{}
    ablation_rows=[]
    primary=policy["primary_false_positive_rate"]
    for (name,kind),(bundle,modes,withheld,support,briers,thresholds) in bundles.items():
        main=kind==(variant if name==family else "full")
        p=bundle.predict(x.iloc[idx])
        yt,pt=flatten_scores(actual,p)
        row=dict(model=name,model_name=FAMILY_NAMES[name],feature_set=kind,features=len(bundle.features),
                 calibration=bundle.calibration_mode,iterations=bundle.rounds,selected=(name,kind)==key,
                 positive_episodes=actual.episode_id.nunique(),**anchor_metrics(yt,pt,thresholds[primary]))
        if main:
            models.append(row)
            validation_visual[name]=(yt,pt)
            for target,t in thresholds.items():
                anchor.append(dict(model=name,feature_set=kind,calibration=bundle.calibration_mode,target_fpr=target,
                                  split="temporal_evaluation",**anchor_metrics(yt,pt,t)))
                ev,detail=episode_scores(actual,p,scope,t)
                event_metrics.append(dict(model=name,feature_set=kind,target_fpr=target,split="temporal_evaluation",**ev))
                leads.append(detail.assign(model=name,feature_set=kind,target_fpr=target))
            raw=bundle.raw(x.iloc[idx])
            for mode,estimate in modes.items():
                val=calibrated(raw,mode,estimate)
                gy,gp=flatten_scores(actual,val)
                calibration.append(dict(record_type="METRICS",model=name,calibration=mode,mode_selected=mode==bundle.calibration_mode,
                    split="temporal_evaluation",calibration_distinct_positive_episodes=support,retained_reason="fit or raw reference",
                    operating_day_brier=briers[mode],**anchor_metrics(gy,gp)))
                calibration.extend(reliability_rows(gy,gp,name,mode,"temporal_evaluation"))
            for mode,reason in withheld:
                calibration.append(dict(record_type="WITHHELD",model=name,calibration=mode,mode_selected=False,
                    calibration_distinct_positive_episodes=support,retained_reason=reason))
        if len(ablations.loc[ablations.model.eq(name)&ablations.feature_set.eq(kind)]):
            ablation_rows.append(row)
    comparison=pd.DataFrame(models).merge(families.drop(columns=["feature_set","features"]),on="model",validate="one_to_one")
    ablation_table=ablations.merge(pd.DataFrame(ablation_rows)[["model","feature_set","average_precision","recall","fpr","precision","brier","threshold"]],
                                  on=["model","feature_set"],validate="one_to_one")
    bundle=bundles[key][0]
    score=bundle.predict(x.iloc[idx])
    fixed=lock["cutoff"][f"{primary:.2f}"]
    robust=[]
    for field,scope_name in (("device_id","device"),("local_date","day"),("x_band_start_m","spatial_300m_band")):
        for value,group in actual.groupby(field,dropna=False,sort=True):
            loc=actual.index.get_indexer(group.index)
            gy,gp=flatten_scores(group,score[loc])
            enough=group.episode_id.nunique()>=10 and group.session_id.nunique()>=5
            robust.append(dict(scope=scope_name,stratum=value,positive_episodes=group.episode_id.nunique(),
                sessions=group.session_id.nunique(),calendar_days=group.local_date.nunique(),
                uncertainty="descriptive only" if enough else "thin subgroup",**anchor_metrics(gy,gp,fixed)))
    _,details=episode_scores(actual,score,scope,fixed)
    for group,d in details.groupby("timing_category",sort=True):
        robust.append(dict(scope="event_pattern",stratum=group,events=len(d),
            opportunity_events=int(d.eligible_anchors.gt(0).sum()),detected=int(d.detected.sum()),timely=int(d.timely.sum()),
            lead_median_s=d.lead_seconds.median(),calendar_days=d.local_date.nunique(),
            uncertainty="descriptive only; episode dependence and subtype support"))
    for mode in ("primary_observed","abort_boundary_marker","exclude_near_aborted_boundary"):
        group=actual.copy()
        ps=score
        if mode=="abort_boundary_marker":
            group["binary_target"]=group.boundary_marker_target
        if mode=="exclude_near_aborted_boundary":
            keep=~group.abort_near_boundary_guard
            ps=score[keep.to_numpy()]
            group=group.loc[keep]
        gy,gp=flatten_scores(group,ps)
        robust.append(dict(scope="censoring_sensitivity",stratum=mode,positive_episodes=group.episode_id.nunique(),
                           sessions=group.session_id.nunique(),unknown=int(group.binary_target.isna().sum()),
                           retained_anchor_rows=len(group),calendar_days=group.local_date.nunique(),
                           uncertainty="descriptive only; boundary scenario does not assign an exact link-loss onset",
                           **anchor_metrics(gy,gp,fixed)))
    robust.append(dict(scope="uncertainty",stratum="temporal_evaluation",calendar_days=actual.local_date.nunique(),
                       uncertainty="Day-block confidence intervals withheld: three dates and overlapping device/session exposure"))
    importance=temporal_importance(bundle,x.iloc[idx],actual,registry,policy)
    return dict(model_comparison=comparison,operating_thresholds_evaluation=pd.DataFrame(anchor),
        calibration_metrics=pd.DataFrame(calibration),event_level_metrics=pd.DataFrame(event_metrics),
        warning_lead_time=pd.concat(leads,ignore_index=True),robustness_results=pd.DataFrame(robust),
        ablation_results=ablation_table,feature_importance=importance),validation_visual,(actual,score,scope,details)


def temporal_importance(model,x,y,registry,policy):
    rows=[]
    if model.family.startswith("M2"):
        weight=np.abs(model.estimator.coef_[0])
        importance_type="absolute scaled logistic coefficient"
    elif model.family=="M3":
        weight=model.estimator.booster_.feature_importance(importance_type="gain")
        importance_type="LightGBM split gain"
    elif model.family=="M4":
        weight=model.estimator.feature_importances_
        importance_type="XGBoost normalized gain"
    else:
        weight=np.ones(len(model.features))
        importance_type="engineering input; equal display weights"
    for name,value in sorted(zip(model.features,weight),key=lambda item:(-item[1],item[0])):
        rows.append(dict(record_type="NATIVE",feature=name,method=importance_type,value=float(value)))
    keep=y.binary_target.notna().to_numpy()
    actual=y.loc[keep,"binary_target"].to_numpy(dtype=int)
    base=anchor_metrics(actual,model.predict(x)[keep])["average_precision"]
    by_group=registry.loc[registry.feature.isin(model.features)].groupby("group")
    rng=np.random.default_rng(policy["seed"])
    groups=[x.index.get_indexer(group.sort_values("ts_utc").index) for _,group in y.groupby("session_id")]
    for name,group in by_group:
        columns=group.feature.tolist()
        values=[]
        for _ in range(3):
            altered=x.copy()
            block=x[columns].to_numpy()
            moved=block.copy()
            for indices in groups:
                if len(indices)>=10:
                    shift=int(rng.integers(max(1,len(indices)//4),max(2,3*len(indices)//4)))
                    moved[indices]=block[np.roll(indices,shift)]
            altered[columns]=moved
            values.append(base-anchor_metrics(actual,model.predict(altered)[keep])["average_precision"])
        rows.append(dict(record_type="TEMPORAL_GROUP_PERMUTATION",feature=name,
            method="joint within-session circular shift on temporal evaluation; AP drop",value=float(np.mean(values)),
            min_ap_drop=float(np.min(values)),max_ap_drop=float(np.max(values)),features=len(columns)))
    return pd.DataFrame(rows,columns=["record_type","feature","method","value","min_ap_drop","max_ap_drop","features"])
