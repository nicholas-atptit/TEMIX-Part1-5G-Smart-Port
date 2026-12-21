
"""Train only on an authorized hosted Colab runtime using the frozen TEMIX development bundle."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import tempfile
import threading
import time
from zipfile import ZipFile

for env in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[env] = "2"

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from task3_eval import anchor_metrics, episode_scores, fixed_pmax_threshold

FOLDS = ("forward_4","forward_5")
CAPS = (.01,.05,.10)
SCOPE = "TEMPORAL_DEVELOPMENT_REUSED_FOR_TUNING"
FAMILIES = ("M4","M3","M2")
EARLY_STOP = 20


def sha(content):
    return hashlib.sha256(content).hexdigest()


def save_json(path,value):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    temporary.replace(path)


def save_table(path,frame):
    temporary = path.with_suffix(path.suffix+".tmp")
    frame.to_csv(temporary,index=False,lineterminator="\n")
    temporary.replace(path)


def finite(value):
    return float(value) if np.isfinite(value) else None


def read_bundle(path):
    digest = sha(path.read_bytes())
    with ZipFile(path) as z:
        manifest = json.loads(z.read("SHA256SUMS.json"))
        if set(z.namelist()) != {"SHA256SUMS.json", *manifest}:
            raise ValueError("Unexpected bundle members")
        if any(sha(z.read(name)) != checksum for name,checksum in manifest.items()):
            raise ValueError("Training bundle integrity failed")
        if sha(Path(__file__).read_bytes()) != manifest["run_colab.py"]:
            raise ValueError("Executing script differs from the verified training bundle")
        config_bytes = z.read("protocol.json")
        matrices = [pd.read_parquet(BytesIO(z.read(f"{stem}.parquet"))) for stem in ("features","labels","folds","events")]
    return json.loads(config_bytes), digest, sha(config_bytes), matrices


class BudgetExpired(Exception):
    pass


class Budget:
    """Checkpoint cumulative active runtime, reserving a small allowance for hard interruptions."""
    def __init__(self,folder,limit):
        self.path = folder/"budget_checkpoint.json"
        previous = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.limit = limit
        self.used = previous.get("reserved_active_seconds",0)
        self.started = time.monotonic()
        def alarm(_signal,_frame):
            raise BudgetExpired("Four-hour Colab allowance exhausted")
        signal.signal(signal.SIGALRM,alarm)
        signal.setitimer(signal.ITIMER_REAL,max(.001,self.limit-self.tick()))
        self.checkpoint()

    def tick(self):
        actual = self.used + time.monotonic()-self.started
        if actual >= self.limit:
            raise BudgetExpired("Four-hour Colab allowance exhausted")
        return actual

    def checkpoint(self,closing=False):
        actual = self.used + time.monotonic()-self.started
        recorded = min(self.limit,actual+(0 if closing else 35))
        save_json(self.path,{"reserved_active_seconds":recorded,"limit_seconds":self.limit})


def gpu_sample():
    fields = ("timestamp,index,name,memory.total,memory.used,utilization.gpu,utilization.memory")
    result = subprocess.check_output(["nvidia-smi",f"--query-gpu={fields}","--format=csv,noheader,nounits"],
                                     text=True,timeout=8)
    first = result.splitlines()[0].split(", ")
    return dict(zip(fields.split(","),first))


def gpu_monitor(stop,destination,budget):
    while not stop.is_set():
        try:
            budget.checkpoint()
            with destination.open("a",encoding="utf-8") as f:
                f.write(json.dumps(gpu_sample())+"\n")
        except (OSError,subprocess.SubprocessError,IndexError):
            pass
        stop.wait(5)


def devices():
    hardware = gpu_sample()
    x = np.arange(1024, dtype=np.float32).reshape(256,4)
    y = np.arange(len(x))%3 == 0
    check = xgb.XGBClassifier(device="cuda",tree_method="hist",n_estimators=2,max_depth=2,n_jobs=2)
    check.fit(x,y)
    assert_cuda(check)
    # Try a supported GPU backend before deliberately choosing Colab CPU for LightGBM.
    for mode in ("cuda","gpu","cpu"):
        try:
            check_lgb = lgb.LGBMClassifier(device_type=mode,n_estimators=2,num_leaves=7,verbosity=-1,n_jobs=2)
            check_lgb.fit(x,y)
            if check_lgb.booster_.params.get("device_type") != mode:
                raise RuntimeError("LightGBM device probe differs")
            return hardware, mode
        except lgb.basic.LightGBMError:
            if mode == "cpu":
                raise
    raise RuntimeError("No LightGBM runtime")


def assert_cuda(model):
    backend = json.loads(model.get_booster().save_config())["learner"]["generic_param"]["device"]
    if not backend.startswith("cuda"):
        raise RuntimeError("XGBoost trained without CUDA")


def parameters(family,trial):
    if family == "M4":
        get = trial.suggest_float
        return dict(max_depth=trial.suggest_int("max_depth",2,6),
                    learning_rate=get("learning_rate",.015,.18,log=True),
                    n_estimators=trial.suggest_int("n_estimators",90,390,step=30),
                    min_child_weight=get("min_child_weight",4,40,log=True),
                    subsample=get("subsample",.65,1),colsample_bytree=get("colsample_bytree",.55,1),
                    gamma=get("gamma",.001,2,log=True),reg_alpha=get("reg_alpha",.001,4,log=True),
                    reg_lambda=get("reg_lambda",.1,12,log=True),
                    scale_pos_weight=get("scale_pos_weight",.8,6,log=True),
                    max_bin=trial.suggest_categorical("max_bin",[64,128,256]))
    if family == "M3":
        get = trial.suggest_float
        return dict(num_leaves=trial.suggest_int("num_leaves",7,31),
                    max_depth=trial.suggest_int("max_depth",3,6),
                    min_child_samples=trial.suggest_int("min_child_samples",50,300,step=25),
                    learning_rate=get("learning_rate",.015,.18,log=True),
                    n_estimators=trial.suggest_int("n_estimators",90,390,step=30),
                    subsample=get("subsample",.65,1),colsample_bytree=get("colsample_bytree",.55,1),
                    reg_alpha=get("reg_alpha",.001,4,log=True),reg_lambda=get("reg_lambda",.1,12,log=True),
                    max_bin=trial.suggest_categorical("max_bin",[63,127,255]))
    return {"C":trial.suggest_float("C",.005,3,log=True),
            "class_weight":trial.suggest_categorical("class_weight",[None,"balanced"])}


def train(family,params,x,y,seed,lgb_device,validation=None):
    """Call the existing estimator families with their established training-only transforms."""
    impute = SimpleImputer(strategy="median",keep_empty_features=True)
    pre = make_pipeline(impute,StandardScaler()) if family == "M2" else impute
    array = pre.fit_transform(x)
    if family == "M2":
        model = LogisticRegression(**params,solver="lbfgs",max_iter=600,random_state=seed)
        model.fit(array,y)
        return pre,model,None
    eval_set = [] if validation is None else [(pre.transform(validation[0]),validation[1])]
    if family == "M4":
        early = {} if not eval_set else {"early_stopping_rounds":EARLY_STOP}
        model = xgb.XGBClassifier(**params,**early,device="cuda",tree_method="hist",eval_metric="logloss",
                                  n_jobs=2,random_state=seed,verbosity=0)
        model.fit(array,y,eval_set=eval_set or None,verbose=False)
        assert_cuda(model)
        return pre,model,model.best_iteration+1 if eval_set else params["n_estimators"]
    model = lgb.LGBMClassifier(**params,device_type=lgb_device,subsample_freq=1,random_state=seed,
                               verbosity=-1,n_jobs=2)
    callbacks = [lgb.early_stopping(EARLY_STOP,verbose=False)] if eval_set else []
    model.fit(array,y,eval_set=eval_set or None,callbacks=callbacks,eval_metric="binary_logloss")
    return pre,model,model.best_iteration_ if eval_set else params["n_estimators"]


def probabilities(pair,x):
    pre,model,_ = pair
    a = pre.transform(x)
    if isinstance(model,lgb.LGBMClassifier):
        return model.booster_.predict(a,num_threads=2)
    return model.predict_proba(a)[:,1]


def engineering(frame,prevalence):
    margin,slope,dl = frame[["ul_margin_30","ul_slope_10","dl_mean_5_minus_20"]].to_numpy(dtype=np.float32).T
    margin = np.where(np.isfinite(margin),margin,20)
    s = logit(np.clip(prevalence,1e-8,1-1e-8))-(margin-20)/12
    return expit(s+np.clip(np.nan_to_num(-slope)/2,-2,2)+np.clip(np.nan_to_num(-dl)/50,-2,2))


def subset(labels,mask,x):
    known = labels.binary_target.notna().to_numpy()
    return x[mask][known[mask]], labels.binary_target.to_numpy(dtype=float,na_value=np.nan)[mask][known[mask]].astype(int)


def fit_for_fold(family,params,fold,x,y,blocks,seed,backend):
    fit = subset(y,blocks[(fold,"fit")],x)
    if family == "M2":
        return train(family,params,*fit,seed,backend)
    inner = f"tree_rounds_before_{6 if fold=='deployment_development' else fold[-1]}"
    stopping = subset(y,blocks[(inner,"early_stop")],x)
    estimation = subset(y,blocks[(inner,"fit")],x)
    _,_,rounds = train(family,params,*estimation,seed,backend,validation=stopping)
    return train(family,{**params,"n_estimators":int(rounds)},*fit,seed,backend)


def assess(y,scores,events,thresholds=None):
    keep = y.binary_target.notna().to_numpy()
    actual = y.loc[keep,"binary_target"].to_numpy(dtype=int)
    p = scores[keep]
    report = {}
    for cap in CAPS:
        threshold = thresholds[cap] if thresholds is not None else fixed_pmax_threshold(actual,p,cap)
        metrics = anchor_metrics(actual,p,threshold)
        label = str(int(100*cap))
        for k in ("recall","fpr","precision"):
            report[f"{k}_{label}"] = finite(metrics[k])
        if cap == .05:
            event,_ = episode_scores(y,scores,events,threshold)
            for key in ("events_with_observed_onset","events_with_eligible_opportunity","events_with_timely_opportunity",
                        "event_detections","timely_events","detected_fraction","timely_fraction",
                        "false_alert_runs_per_labelled_hour"):
                report[key] = finite(event[key])
            report.update(average_precision=finite(metrics["average_precision"]),brier=finite(metrics["brier"]))
    return report


def evaluate(family,params,features,seed,problem,trial=None,keep_scores=False):
    x0,y,blocks,events,cfg,backend,budget = problem
    x = x0[features].to_numpy(dtype=np.float32)
    by_fold, scores = [], []
    for i,fold in enumerate(FOLDS):
        budget.tick()
        val = blocks[(fold,"validation")]
        if family == "M1":
            fit = y.iloc[blocks[(fold,"fit")]].binary_target.dropna()
            p = engineering(x0.iloc[val],float(fit.mean()))
        else:
            fitted = fit_for_fold(family,params,fold,x,y,blocks,seed,backend)
            p = probabilities(fitted,x[val])
        report = assess(y.iloc[val],p,events[events.fold.eq(fold)])
        report["fold"] = fold
        report["score_sha256"] = sha(p.astype("<f8").tobytes())
        by_fold.append(report)
        if keep_scores:
            actual = y.iloc[val].binary_target
            scores.append((actual.dropna().to_numpy(dtype=int), p[actual.notna().to_numpy()]))
        if trial is not None:
            trial.set_user_attr("fold_metrics",by_fold)
            trial.report(float(np.mean([r["average_precision"] for r in by_fold])),i)
            if i==0 and trial.should_prune():
                raise optuna.TrialPruned()
    return by_fold,scores

def checkpoint(local,remote):
    temporary = remote.with_suffix(".sqlite.tmp")
    with sqlite3.connect(local) as source, sqlite3.connect(temporary) as destination:
        source.backup(destination)
    temporary.replace(remote)


def trials_table(studies):
    rows = []
    for family,study in studies.items():
        for t in study.trials:
            common = dict(model=family,trial=t.number,state=t.state.name,value=t.value,
                          feature_set=t.params.get("feature_set"),
                          seconds=t.duration.total_seconds() if t.duration else None,
                          cpu_seconds=t.user_attrs.get("cpu_seconds"), error=t.user_attrs.get("error"),
                          params=json.dumps(t.params,sort_keys=True))
            metrics = t.user_attrs.get("fold_metrics",[])
            for m in metrics or [{}]:
                rows.append({**common,**m})
    return pd.DataFrame(rows)


def avg(rows,key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(values)) if values else None


def estimate(studies,cfg,deadline):
    medians = {}
    attempted = {}
    for family,study in studies.items():
        durations = [t.duration.total_seconds() for t in study.trials if t.duration]
        if durations:
            medians[family] = float(np.median(durations))
        attempted[family] = len(study.trials)
    remaining = None
    end = None
    if set(medians) == set(FAMILIES):
        remaining = sum((cfg["trials"][m]-attempted[m]+cfg["seeds"][m]) * medians[m] for m in FAMILIES)
        if deadline:
            end = remaining <= max(0,deadline-datetime.now(timezone.utc).timestamp())
    return {"attempts":attempted,"median_trial_seconds":medians,"projected_seconds_remaining":remaining,
            "fits_submission_deadline":end,
            "basis":"Conservative preliminary estimate using trial costs for seeds; queue/setup and censoring can change throughput."}


def optimize(studies,problem,local,remote,output,deadline):
    cfg,budget = problem[-3],problem[-1]
    state = output/"first_20_estimate.json"
    order = [m for c in range(2) for m in (*(["M4"]*8),"M3","M2")]
    order.extend(m for m in FAMILIES for _ in range(cfg["trials"][m]-order.count(m)))
    for family in order[sum(len(s.trials) for s in studies.values()):]:
        budget.tick()
        current = studies[family]
        # Recreate a deterministic sampler seed by trial index so a resume conditions on the exact stored history.
        ordinal = len(current.trials)
        seed = cfg["seed"] + 10000*FAMILIES.index(family) + ordinal
        sampler = optuna.samplers.TPESampler(seed=seed,n_startup_trials=8)
        variants = list(cfg["feature_sets"])
        current.sampler = (optuna.samplers.PartialFixedSampler({"feature_set":variants[ordinal]},sampler)
                           if ordinal < len(variants) else sampler)
        def objective(trial):
            cpu = time.process_time()
            variant = trial.suggest_categorical("feature_set",list(cfg["feature_sets"]))
            try:
                folds,_ = evaluate(family,parameters(family,trial),cfg["feature_sets"][variant],cfg["seed"],problem,trial)
                return avg(folds,"average_precision")
            except (xgb.core.XGBoostError,lgb.basic.LightGBMError,ValueError) as error:
                trial.set_user_attr("error",str(error)[:400])
                raise
            finally:
                trial.set_user_attr("cpu_seconds",time.process_time()-cpu)
        current.optimize(objective,n_trials=1,catch=(xgb.core.XGBoostError,lgb.basic.LightGBMError,ValueError))
        checkpoint(local,remote)
        save_table(output/"optimization_trials.csv",trials_table(studies))
        total = sum(len(s.trials) for s in studies.values())
        if total == 1:
            first = current.trials[0]
            if family != "M4" or first.state.name != "COMPLETE":
                raise RuntimeError("The first full XGBoost throughput check failed")
            runtime = first.duration.total_seconds()
            print("Measured benchmark",runtime,"seconds for two early-stopped CUDA folds.",
                  "GPU snapshot:",gpu_sample(),"Continuation concurrency: one trial per runtime.",flush=True)
        if total == 20:
            forecast = estimate(studies,cfg,deadline)
            seconds = forecast["projected_seconds_remaining"]
            forecast["fits_remaining_four_hour_window"] = seconds is not None and seconds <= cfg["budget_seconds"]-budget.tick()
            save_json(state,forecast)
            print("20-trial estimate:",json.dumps(forecast,sort_keys=True),flush=True)
    if any(len(studies[m].trials) != cfg["trials"][m] for m in FAMILIES):
        raise ValueError("Per-family trial count differs from frozen allocation")


def seeds(best,problem,output):
    cfg,budget = problem[-3],problem[-1]
    target = output/"seed_results.csv"
    old = pd.read_csv(target,float_precision="round_trip") if target.exists() else pd.DataFrame()
    records = old.to_dict("records")
    # On a resumed job, preserve already completed seed/fold pairs exactly.
    for family,t in best.items():
        variant = t.params["feature_set"]
        parameters = {k:v for k,v in t.params.items() if k!="feature_set"}
        start = cfg["seed"] + (FAMILIES.index(family)+1)*100000
        for seed in range(start,start+cfg["seeds"][family]):
            saved = [r for r in records if r["model"]==family]
            done = {r["seed"] for r in saved}
            if seed in done:
                continue
            if len(done)>=cfg["redundancy_after_seeds"] and all(
                    len({r["score_sha256"] for r in saved if r["fold"]==fold})==1 for fold in FOLDS):
                print("Exact score invariance observed. Stopping redundant seeds for",family,flush=True)
                break
            budget.tick()
            t0,cpu = time.monotonic(),time.process_time()
            metrics,_ = evaluate(family,parameters,cfg["feature_sets"][variant],seed,problem)
            records.extend(dict(model=family,feature_set=variant,seed=seed,seconds=time.monotonic()-t0,
                                cpu_seconds=time.process_time()-cpu,**r) for r in metrics)
            save_table(target,pd.DataFrame(records))
    detail = pd.DataFrame(records)
    metrics = [c for c in detail.select_dtypes("number").columns if c!="seed"]
    aggregate = detail.groupby(["model","seed"])[metrics].mean().reset_index().assign(fold="macro_temporal_folds")
    all_data = pd.concat([detail,aggregate],ignore_index=True)
    summary = all_data.melt(id_vars=["model","fold","seed"],value_vars=metrics,var_name="metric",value_name="value")
    summary = summary.groupby(["model","fold","metric"]).value.agg(
        count="count",mean="mean",median="median",std="std",minimum="min",maximum="max",
        p5=lambda a:a.quantile(.05),p95=lambda a:a.quantile(.95)).reset_index()
    save_table(output/"seed_summary.csv",summary)
    return detail


def final_operating(model,data,events,blocks,prob):
    keep = data.binary_target.notna().to_numpy()
    operating = blocks[("deployment_development","operating")]
    raw = prob(operating)
    y = data.iloc[operating]
    mask = keep[operating]
    cutoff = {cap:fixed_pmax_threshold(y.binary_target.iloc[np.flatnonzero(mask)].to_numpy(dtype=int),raw[mask],cap) for cap in CAPS}
    result = assess(y,raw,events[events.fold.eq("deployment_development")],cutoff)
    result.update(model=model,evaluation_scope="DEVELOPMENT_OPERATING_DAY_THRESHOLD_DERIVED_HERE")
    return result,cutoff


def select_and_serialize(best,problem,output,bundle_sha,protocol_sha,seed_detail):
    frame,y,blocks,events,cfg,backend,budget = problem
    final_seed = cfg["final_seed"]
    configurations = {key:(t.params["feature_set"],{n:v for n,v in t.params.items() if n!="feature_set"})
                      for key,t in best.items()}
    base = cfg["locked_config"]
    configurations.update(M2_LOCKED=("full",{"C":base["logistic_c"],"class_weight":None}),M1=("full",{}))
    scores = {}
    by_model = {}
    rows = []
    for key,(variant,hp) in configurations.items():
        family = "M2" if key=="M2_LOCKED" else key
        # Use the original Task 3 fit seed for the locked configuration replay.
        seed = cfg["seed"] if key in ("M2_LOCKED","M1") else final_seed
        metrics,curves = evaluate(family,hp,cfg["feature_sets"][variant],seed,problem,keep_scores=True)
        scores[key] = curves
        by_model[key] = metrics
        rows.extend(dict(model=key,feature_set=variant,evaluation_scope=SCOPE,**m) for m in metrics)
        mean_keys = [k for k in metrics[0] if k not in ("fold","score_sha256")]
        rows.append(dict(model=key,feature_set=variant,fold="macro",evaluation_scope=SCOPE,
                         **{k:avg(metrics,k) for k in mean_keys},
                         ap_std_across_folds=float(np.std([m["average_precision"] for m in metrics]))))
    means = {key:avg(by_model[key],"average_precision") for key in FAMILIES}
    leader = max(means,key=means.get)
    eligible = [m for m in FAMILIES if means[m]>=means[leader]-.010
                and avg(by_model[m],"recall_5")>=avg(by_model[leader],"recall_5")-.025
                and avg(by_model[m],"timely_fraction")>=avg(by_model[leader],"timely_fraction")-.025]
    def rank(key):
        ap_by_seed = seed_detail.loc[seed_detail.model.eq(key)].groupby("seed").average_precision.mean()
        variability = float(ap_by_seed.std(ddof=0))
        temporal_variation = float(np.std([m["average_precision"] for m in by_model[key]]))
        return key!="M2", temporal_variation, variability, avg(by_model[key],"brier"), -means[key]
    choice = min(eligible,key=rank)
    variant,hp = configurations[choice]
    columns = cfg["feature_sets"][variant]
    budget.tick()
    x = frame[columns].to_numpy(dtype=np.float32)
    fitted = fit_for_fold(choice,hp,"deployment_development",x,y,blocks,final_seed,backend)
    cal = blocks[("deployment_development","calibration")]
    yc = y.iloc[cal].binary_target
    pc = probabilities(fitted,x[cal])[yc.notna().to_numpy()]
    link = lambda p: logit(np.clip(p,1e-8,1-1e-8)).reshape(-1,1)
    calibration = LogisticRegression(C=1000,max_iter=400,random_state=final_seed).fit(link(pc),yc.dropna().to_numpy(dtype=int))
    def calibrated(ix):
        return calibration.predict_proba(link(probabilities(fitted,x[ix])))[:,1]
    op,cutoff = final_operating(choice,y,events,blocks,calibrated)
    rows.append(op)
    ff = frame[cfg["feature_sets"]["full"]].to_numpy(dtype=np.float32)
    baseline = fit_for_fold("M2",configurations["M2_LOCKED"][1],"deployment_development",ff,y,blocks,cfg["seed"],backend)
    oi = blocks[("deployment_development","operating")]
    base_cutoffs = {cap:cfg["locked_thresholds"][f"{cap:.2f}"] for cap in CAPS}
    rows.append(dict(model="M2_LOCKED",evaluation_scope="ORIGINAL_DEVELOPMENT_OPERATING_DAY",
                     **assess(y.iloc[oi],probabilities(baseline,ff[oi]),events[events.fold.eq("deployment_development")],base_cutoffs)))
    save_table(output/"model_comparison.csv",pd.DataFrame(rows))
    path = output/"candidate_model.joblib"
    pre,model,rounds = fitted
    # CPU-compatible inference on the official files, which never enter the Colab bundle.
    if choice == "M4":
        model.set_params(device="cpu")
    candidate = {"family":choice,"features":columns,"preprocessor":pre,"model":model,
                 "calibration":calibration,"final_seed":final_seed,"protocol_hash":protocol_sha}
    joblib.dump(candidate,path)
    receipt = {"chosen_family":choice,"chosen_feature_set":variant,"parameters":hp,
               "deployment_rounds":rounds,"final_seed":final_seed,"locked_baseline_dev_ap":avg(by_model["M2_LOCKED"],"average_precision"),
               "candidate_dev_ap":means[choice],"operating_thresholds":cutoff,"selection_scope":SCOPE,
               "candidate_sha256":sha(path.read_bytes()),"training_bundle_sha256":bundle_sha,"protocol_sha256":protocol_sha,
               "per_family":{key:{"trial":t.number,"params":t.params,"trial_mean_ap":t.value} for key,t in best.items()}}
    # Use string probability budgets as JSON keys.
    receipt["operating_thresholds"] = {f"{k:.2f}":v for k,v in cutoff.items()}
    save_json(output/"best_params.json",receipt)
    return receipt,scores


def plots(output,trials,seed_results,scores,receipt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,3,figsize=(13,7),layout="constrained")
    series = trials.drop_duplicates(["model","trial"])
    for model,group in series[series.state.eq("COMPLETE")].groupby("model"):
        axes[0,0].plot(group.trial,group.value,label=model,alpha=.8)
    axes[0,0].set(title="Bayesian tuning history",xlabel="Per-family trial",ylabel="Mean development AP")
    axes[0,0].legend()
    chosen = series.loc[series.model.eq(receipt["chosen_family"]) & series.state.eq("COMPLETE")]
    params = pd.DataFrame([json.loads(p) for p in chosen.params],index=chosen.index).select_dtypes("number")
    importance = params.corrwith(chosen.value,method="spearman").abs().dropna().nlargest(8).sort_values()
    axes[0,1].barh(importance.index,importance.values)
    axes[0,1].set(title="Parameter association with AP",xlabel="Absolute trial-level rank correlation")
    dist = seed_results.groupby(["model","seed"]).average_precision.mean().reset_index()
    axes[0,2].boxplot([g.average_precision for _,g in dist.groupby("model")],tick_labels=sorted(dist.model.unique()))
    axes[0,2].set(title="Seed variation (same folds)",ylabel="Mean AP")
    for name,curves in scores.items():
        for i,(y,p) in enumerate(curves):
            fpr,tpr,_ = roc_curve(y,p,drop_intermediate=False)
            axes[1,1].plot(fpr,tpr,label=name if i==0 else None,alpha=.75)
        from sklearn.metrics import average_precision_score
        axes[1,0].plot(list(FOLDS),[average_precision_score(y,p) for y,p in curves],"o-",label=name)
    axes[1,0].set(title="AP across fixed temporal folds",ylabel="AP")
    axes[1,0].legend()
    axes[1,1].set(title="Recall at common empirical FPR",xlabel="FPR",ylabel="Recall",xlim=(0,.11),ylim=(0,1))
    axes[1,1].legend()
    axes[1,2].axis("off")
    fig.savefig(output/"optimization_diagnostics.png",dpi=150)
    plt.close(fig)

def write_summary(output,status,hardware,backend,studies,seed_frame,receipt,timings):
    trials = [(key,{s:sum(t.state.name==s for t in study.trials) for s in ("COMPLETE","PRUNED","FAIL","RUNNING")})
              for key,study in studies.items()]
    trials_md = "\n".join(f"- {name}: {counts}" for name,counts in trials)
    samples_path = output/"gpu_samples.jsonl"
    samples = []
    if samples_path.exists():
        for line in samples_path.read_text(encoding="utf-8").splitlines():
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    utilization = [float(s["utilization.gpu"]) for s in samples if s.get("utilization.gpu","").isdigit()]
    peaks = [float(s["memory.used"]) for s in samples if s.get("memory.used","").isdigit()]
    count = {} if seed_frame.empty else seed_frame.groupby("model").seed.nunique().to_dict()
    selection = "No candidate was finalized within the recorded run."
    if receipt is not None:
        selection = (f"Candidate: {receipt['chosen_family']} / {receipt['chosen_feature_set']} with "
                     f"{receipt['parameters']}. Development macro AP was {receipt['candidate_dev_ap']:.4f}; "
                     f"the locked Logistic Regression replay was {receipt['locked_baseline_dev_ap']:.4f}. "
                     "The tuned folds are reused and results are exploratory. The evidence does not justify automatic replacement.")
    gpu = f"{float(np.mean(utilization)):.1f}% sampled mean" if utilization else "unmeasured"
    memory = f"{max(peaks):.0f} MiB peak sampled" if peaks else "unmeasured"
    total_elapsed,total_cpu = timings["active_wall_seconds"],timings["cpu_seconds"]
    summary = f"""# TEMIX GPU optimization

**Run status: {status}.**

## Executed evidence

- Device: {hardware.get('name','unmeasured')}, VRAM {hardware.get('memory.total','unmeasured')} MiB.
- Utilization: {gpu}, {memory}. XGBoost CUDA hist. LightGBM device: {backend}. Logistic Regression CPU.
- Active measured process runs: {total_elapsed:.1f} elapsed seconds, {total_cpu:.1f} CPU seconds ({100*total_cpu/max(.001,total_elapsed):.1f}% of one logical core). Interrupted time before a checkpoint may be absent from process counters. GPU samples describe the whole allocated device.
- Predeclared seed counts observed: {count}.

{trials_md}

## Model comparison and limits

{selection}

Event coverage, exact 10-second warning, precision, Brier and recall at fixed false-alarm budgets are in model_comparison.csv when a candidate is finalized. Per-fold ROC and warnings use retrospective development cutoffs. Final calibration uses the earlier calibration block and cutoffs use the separate operating block. Fold and seed variability are descriptive, and repeated seeds are not independent observations. The previously inspected temporal evaluation block and official queries were excluded from the training bundle. The outcome remains observed UL degradation and lacks the independently timed link-loss component. Official inference is a separate local step after model selection and provenance checks.
"""
    (output/"OPTIMIZATION_SUMMARY.md").write_text(summary,encoding="utf-8",newline="\n")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--bundle",required=True,type=Path)
    args.add_argument("--authorized-persistent-dir",required=True,type=Path)
    args.add_argument("--authorization-ref",required=True,help="Reference to documented permission covering input, runtime and storage")
    args.add_argument("--submission-deadline-utc",help="Timezone-aware ISO 8601 deadline from the invitation, if known")
    option = args.parse_args()
    if not (os.environ.get("COLAB_RELEASE_TAG") and Path("/content").is_dir()):
        raise RuntimeError("Hosted Google Colab runtime required; local training is disabled")
    if not option.authorization_ref.strip():
        raise ValueError("Cloud-processing authorization is required")
    output = option.authorized_persistent_dir.resolve(strict=True)
    if not output.is_dir():
        raise ValueError("Persistent checkpoint location must be an existing authorized directory")
    cfg,digest,protocol,(x,y,folds,events) = read_bundle(option.bundle)
    if cfg["trials"]!={"M4":240,"M3":40,"M2":20} or cfg["budget_seconds"]!=14400:
        raise ValueError("Trial allocation or compute budget differs from the frozen protocol")
    if not x.anchor_id.equals(y.anchor_id) or not x.anchor_id.is_unique or folds.role.eq("temporal_evaluation").any():
        raise ValueError("Development matrix identity violation")
    ids = pd.Index(y.anchor_id)
    blocks = {(fold,role):ids.get_indexer(part.anchor_id) for (fold,role),part in folds.groupby(["fold","role"])}
    if any((idx < 0).any() for idx in blocks.values()) or len(y)!=len(set(folds.anchor_id)):
        raise ValueError("Development split alignment failed")
    deadline = None
    if option.submission_deadline_utc:
        parsed = datetime.fromisoformat(option.submission_deadline_utc)
        if parsed.tzinfo is None:
            raise ValueError("Submission deadline must include a time zone")
        deadline = parsed.timestamp()
    marker = output/"active_colab_run.lock"
    # Exclusive writer. Confirm the old job is stopped before clearing an interrupted writer's lock.
    with marker.open("x",encoding="utf-8") as handle:
        handle.write(json.dumps({"created":datetime.now(timezone.utc).isoformat(),"bundle":digest})+"\n")
    start,cpu = time.monotonic(),time.process_time()
    stop = threading.Event()
    thread,budget = None,None
    hardware,backend,studies,detail,receipt,status = {},"unverified",{},pd.DataFrame(),None,"INTERRUPTED"
    runtime = output/"runtime_totals.json"
    prior = json.loads(runtime.read_text()) if runtime.exists() else {"active_wall_seconds":0,"cpu_seconds":0}
    try:
        session = output/"run_identity.json"
        identity = {"training_bundle_sha256":digest,"protocol_sha256":protocol,"authorization_ref":option.authorization_ref}
        if session.exists() and json.loads(session.read_text(encoding="utf-8"))!=identity:
            raise ValueError("Checkpoint belongs to a different bundle or authorization")
        save_json(session,identity)
        budget = Budget(output,cfg["budget_seconds"])
        thread = threading.Thread(target=gpu_monitor,args=(stop,output/"gpu_samples.jsonl",budget),daemon=True)
        thread.start()
        hardware,backend = devices()
        binding = output/"hardware_binding.json"
        equipment = {"gpu":hardware["name"],"lightgbm_device":backend}
        if binding.exists() and json.loads(binding.read_text())!=equipment:
            raise ValueError("Resume with the original GPU model and LightGBM backend for comparable seed results")
        save_json(binding,equipment)
        problem = (x,y,blocks,events,cfg,backend,budget)
        remote = output/"studies.sqlite"
        with tempfile.TemporaryDirectory() as scratch:
            db = Path(scratch)/"studies.sqlite"
            if remote.exists():
                db.write_bytes(remote.read_bytes())
            studies = {m:optuna.create_study(study_name=m,storage=f"sqlite:///{db}",load_if_exists=True,direction="maximize",
                                            pruner=optuna.pruners.MedianPruner(n_startup_trials=10,n_warmup_steps=0))
                       for m in FAMILIES}
            optimize(studies,problem,db,remote,output,deadline)
            best = {m:study.best_trial for m,study in studies.items()}
            detail = seeds(best,problem,output)
            receipt,scores = select_and_serialize(best,problem,output,digest,protocol,detail)
            plots(output,trials_table(studies),detail,scores,receipt)
            status = "COMPLETE_EXPLORATORY"
    except BudgetExpired:
        status = "BUDGET_EXHAUSTED"
        print("Time limit reached. Checkpointed trials and seeds remain valid.",flush=True)
    finally:
        signal.alarm(0)
        stop.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=9)
        timing = {"active_wall_seconds":prior["active_wall_seconds"]+time.monotonic()-start,
                  "cpu_seconds":prior["cpu_seconds"]+time.process_time()-cpu}
        try:
            if budget is not None and (thread is None or not thread.is_alive()):
                budget.checkpoint(closing=True)
            save_json(runtime,timing)
            if (output/"seed_results.csv").exists():
                detail = pd.read_csv(output/"seed_results.csv")
            write_summary(output,status,hardware,backend,studies,detail,receipt,timing)
        finally:
            marker.unlink()
    if status!="COMPLETE_EXPLORATORY":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
