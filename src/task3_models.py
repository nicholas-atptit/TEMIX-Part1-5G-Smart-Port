"""Bounded CPU experiments, validation-only selection and probability calibration."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from xgboost import XGBClassifier

from src.task3_eval import anchor_metrics, episode_scores, events_in_period, fixed_pmax_threshold, flatten_scores


FAMILIES=("M0","M1","M2","M2_WEIGHTED","M3","M4")
FAMILY_NAMES={"M0":"Constant prevalence","M1":"Engineering rules","M2":"Logistic regression",
              "M2_WEIGHTED":"Logistic regression, balanced weighting","M3":"LightGBM","M4":"XGBoost"}
ENGINEERING_FEATURES=("ul_margin_30","ul_slope_10","dl_mean_5_minus_20")
FEATURE_SETS=("full","throughput","short_1_to_20","long_30_to_60","no_spatial")


def select_features(registry,family,kind):
    if family=="M0":
        return []
    if family=="M1":
        return list(ENGINEERING_FEATURES)
    allowed={
        "full":registry.feature.notna(),
        "throughput":registry.group.isin(["F1","F2"]),
        "short_1_to_20":registry.lookback_seconds.le(20),
        "long_30_to_60":registry.lookback_seconds.ge(30)|registry.lookback_seconds.eq(1),
        "no_spatial":registry.group.ne("F5"),
    }[kind]
    return registry.loc[allowed,"feature"].tolist()


def probability_logit(p):
    return logit(np.clip(np.asarray(p,dtype=float),1e-8,1-1e-8)).reshape(-1,1)


@dataclass
class ModelBundle:
    family: str
    features: list[str]
    prevalence: float
    estimator: object = None
    imputer: object = None
    scaler: object = None
    rounds: int | None = None
    calibration_mode: str = "raw"
    calibrator: object = None

    def raw(self,x):
        if self.family=="M0":
            return np.full(len(x),self.prevalence)
        a=x[self.features].to_numpy(dtype=np.float32)
        if self.family=="M1":
            # Current UL enters through its margin to 30; these coefficients are fixed engineering scales.
            margin,slope,dl=a.T
            margin=np.where(np.isfinite(margin),margin,20)
            score=logit(np.clip(self.prevalence,1e-8,1-1e-8))-(margin-20)/12
            score+=np.clip(np.nan_to_num(-slope)/2,-2,2)+np.clip(np.nan_to_num(-dl)/50,-2,2)
            return expit(score)
        a=self.imputer.transform(a)
        if self.scaler is not None:
            a=self.scaler.transform(a)
        if self.family=="M3":
            return self.estimator.booster_.predict(a,num_threads=1)
        return np.asarray(self.estimator.predict_proba(a)[:,1],dtype=float)

    def predict(self,x):
        return calibrated(self.raw(x),self.calibration_mode,self.calibrator)


def labelled_indices(labels,idx):
    return idx[labels.binary_target.iloc[idx].notna().to_numpy()]


def fit_model(family,columns,x,labels,fit_idx,policy,rounds=None,stop_idx=None):
    fit=labelled_indices(labels,fit_idx)
    y=labels.binary_target.iloc[fit].to_numpy(dtype=int)
    bundle=ModelBundle(family,columns,float(y.mean()))
    if family in ("M0","M1"):
        return bundle
    imp=SimpleImputer(strategy="median",keep_empty_features=True)
    X=imp.fit_transform(x.iloc[fit][columns].to_numpy(dtype=np.float32))
    bundle.imputer=imp
    seed=policy["seed"]
    if family.startswith("M2"):
        scaler=StandardScaler()
        X=scaler.fit_transform(X)
        est=LogisticRegression(C=policy["logistic_c"],solver="lbfgs",max_iter=600,
                               class_weight="balanced" if family=="M2_WEIGHTED" else None,random_state=seed)
        est.fit(X,y)
        bundle.estimator,bundle.scaler=est,scaler
        return bundle
    args=dict(n_estimators=rounds or policy["tree_budget"],learning_rate=policy["learning_rate"],
              random_state=seed,n_jobs=policy["threads"],subsample=.85,colsample_bytree=.75)
    extra={}
    if stop_idx is not None:
        stop=labelled_indices(labels,stop_idx)
        X_stop=imp.transform(x.iloc[stop][columns].to_numpy(dtype=np.float32))
        y_stop=labels.binary_target.iloc[stop].to_numpy(dtype=int)
        extra["eval_set"]=[(X_stop,y_stop)]
    if family=="M3":
        est=LGBMClassifier(**args,**policy["lightgbm"],subsample_freq=1,verbosity=-1,
                           deterministic=True,force_col_wise=True)
        if stop_idx is not None:
            extra.update(eval_metric="binary_logloss",callbacks=[early_stopping(policy["tree_early_stopping_rounds"],
                         verbose=False),log_evaluation(0)])
        est.fit(X,y,**extra)
        bundle.rounds=int(est.best_iteration_ if stop_idx is not None else args["n_estimators"])
    else:
        early=dict(early_stopping_rounds=policy["tree_early_stopping_rounds"]) if stop_idx is not None else {}
        est=XGBClassifier(**args,**policy["xgboost"],**early,tree_method="hist",eval_metric="logloss",verbosity=0)
        est.fit(X,y,verbose=False,**extra)
        bundle.rounds=int(est.best_iteration+1 if stop_idx is not None else args["n_estimators"])
    bundle.estimator=est
    return bundle


def model_with_inner_stop(family,cols,x,labels,splits,fit,day,policy):
    rounds=None
    if family in ("M3","M4"):
        inner=splits[f"tree_rounds_before_{day+1}"]
        rounds=fit_model(family,cols,x,labels,inner["fit"],policy,stop_idx=inner["early_stop"]).rounds
    return fit_model(family,cols,x,labels,fit,policy,rounds=rounds)


def fit_calibration_modes(model,x,labels,cal_idx,op_idx,policy):
    p_cal=model.raw(x.iloc[cal_idx])
    cal=labels.iloc[cal_idx]
    y,p=flatten_scores(cal,p_cal)
    cal_ops=cal.loc[cal.binary_target.eq(1),"episode_id"].nunique()
    modes={"raw":None}
    withheld=[]
    if np.unique(p).size>=2:
        modes["sigmoid"]=LogisticRegression(C=1000,solver="lbfgs",max_iter=400,random_state=policy["seed"]).fit(probability_logit(p),y)
    else:
        withheld.append(("sigmoid","constant scores"))
    if (cal_ops>=policy["isotonic_min_positive_episodes"] and cal.local_date.nunique()>=policy["isotonic_min_calendar_days"]
            and np.unique(p).size>=2):
        modes["isotonic"]=IsotonicRegression(out_of_bounds="clip").fit(p,y)
    else:
        withheld.append(("isotonic",f"calibration support {cal_ops} distinct positive episodes across {cal.local_date.nunique()} date(s)"))
    op_data=labels.iloc[op_idx]
    op_raw=model.raw(x.iloc[op_idx])
    brier={}
    for mode,calibrator in modes.items():
        ty,tp=flatten_scores(op_data,calibrated(op_raw,mode,calibrator))
        brier[mode]=anchor_metrics(ty,tp)["brier"]
    selected=min(brier,key=lambda name:(brier[name],name))
    if brier["raw"]-brier[selected]<policy["calibration_min_brier_improvement"]:
        selected="raw"
    model.calibration_mode,model.calibrator=selected,modes[selected]
    return modes,withheld,cal_ops,brier


def calibrated(p,mode,estimator):
    if mode=="sigmoid":
        return estimator.predict_proba(probability_logit(p))[:,1]
    if mode=="isotonic":
        return estimator.predict(p)
    return np.asarray(p,dtype=float)


def validation_rows(family,feature_set,columns,x,labels,splits,summary,events,roster,policy):
    rows=[]
    for day in policy["tuning_validation_days"]:
        fold=f"forward_{day+1}"
        block=splits[fold]
        m=model_with_inner_stop(family,columns,x,labels,splits,block["fit"],day,policy)
        selection=labels.iloc[block["validation"]]
        raw=m.raw(x.iloc[block["validation"]])
        y,p=flatten_scores(selection,raw)
        threshold=fixed_pmax_threshold(y,p,policy["primary_false_positive_rate"])
        date=summary.loc[summary.fold.eq(fold)&summary.role.eq("validation")].iloc[0]
        ev,_=episode_scores(selection,raw,events_in_period(events,roster,date.start_local,date.end_local),threshold)
        rows.append(dict(model=family,model_name=FAMILY_NAMES[family],feature_set=feature_set,features=len(columns),fold=fold,
            validation_date=date.start_local,rounds=m.rounds,positive_episodes=selection.episode_id.nunique(),
            **anchor_metrics(y,p,threshold),validation_timely_share=ev["timely_fraction"],
            validation_event_recall=ev["detected_fraction"],
            threshold_use="within-fold operating point used for selection only"))
    return rows


def aggregate_folds(rows):
    return (rows.groupby(["model","feature_set","features"],as_index=False)
            .agg(validation_ap=("average_precision","mean"),worst_fold_ap=("average_precision","min"),
                 validation_recall_5=("recall","mean"),validation_brier_raw=("brier","mean"),
                 validation_timely_share=("validation_timely_share","mean"),folds=("fold","nunique")))


def select_row(summary,policy,across="model"):
    ordered=summary.sort_values(["validation_ap","validation_recall_5","worst_fold_ap",
                                  "validation_timely_share","validation_brier_raw"],ascending=[False,False,False,False,True])
    leader=ordered.iloc[0]
    plausible=ordered.loc[
        (ordered.validation_ap>=leader.validation_ap-policy["simplicity_ap_margin"])&
        (ordered.validation_recall_5>=leader.validation_recall_5-policy["simplicity_recall_margin"])&
        (ordered.validation_timely_share>=leader.validation_timely_share-policy["simplicity_timely_warning_margin"])].copy()
    if across=="model":
        rank={"M0":0,"M1":1,"M2":2,"M2_WEIGHTED":3,"M3":4,"M4":4}
        plausible["complexity"]=plausible.model.map(rank)
    else:
        plausible["complexity"]=plausible.features
    return plausible.sort_values(["complexity","validation_brier_raw","worst_fold_ap","validation_ap"],
                                 ascending=[True,True,False,False]).iloc[0]


def selected_experiments(x,labels,splits,split_summary,events,roster,registry,policy):
    rows=[]
    for family in FAMILIES:
        columns=select_features(registry,family,"full")
        rows.extend(validation_rows(family,"full",columns,x,labels,splits,split_summary,events,roster,policy))
    primary=pd.DataFrame(rows)
    families=aggregate_folds(primary)
    winning=select_row(families,policy)
    chosen=winning.model
    target_family=chosen if chosen not in ("M0","M1") else select_row(families.loc[~families.model.isin(("M0","M1"))],policy).model
    for kind in ("throughput","short_1_to_20","long_30_to_60","no_spatial"):
        rows.extend(validation_rows(target_family,kind,select_features(registry,target_family,kind),
            x,labels,splits,split_summary,events,roster,policy))
    metrics=pd.DataFrame(rows)
    ablations=aggregate_folds(metrics.loc[metrics.model.eq(target_family)])
    chosen_features=select_row(ablations,policy,across="feature_set").feature_set if target_family==chosen else "full"
    ablations["selected_feature_set"]=ablations.model.eq(chosen)&ablations.feature_set.eq(chosen_features)
    return metrics,families,ablations,chosen,chosen_features,target_family
