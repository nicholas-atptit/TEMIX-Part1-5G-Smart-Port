"""Run Task 3 locally, freeze the decision, then score the official held-out inputs."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable]="1"

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
import yaml

from src.task1_data import PART,sha256_file
from src.task3_data import build_development,encode_history,official_features,split_calendar
from src.task3_pipeline import evaluate_all,fit_all

OUT=Path("outputs/task3")
DATA=Path("data/task3")
MANIFEST=OUT/"artifact_manifest.csv"
PREDICTIONS=Path("deliverables/pqos_predictions.csv")
MODEL=Path("deliverables/task3_model.joblib")


def protected_files():
    manifest=ROOT/"outputs/eda/artifact_manifest.csv"
    records={manifest.relative_to(ROOT).as_posix():sha256_file(manifest)}
    with manifest.open(encoding="utf-8",newline="") as handle:
        for line in csv.DictReader(handle):
            p=ROOT/line["path"]
            if not p.resolve().is_relative_to(ROOT) or p.stat().st_size!=int(line["bytes"]):
                raise ValueError(f"Missing or invalid protected input: {line['path']}")
            digest=sha256_file(p)
            if digest!=line["sha256"]:
                raise ValueError(f"Source or completed-phase artifact changed: {line['path']}")
            records[line["path"]]=digest
    return records


def verify_runtime():
    def pins(file):
        for line in file.read_text(encoding="utf-8").splitlines():
            s=line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("-r "):
                yield from pins(ROOT/s[3:])
            else:
                yield s.split("==")
    actual={name:metadata.version(name) for name,_ in pins(ROOT/"requirements-task3.txt")}
    expected=dict(pins(ROOT/"requirements-task3.txt"))
    if actual!=expected or sys.prefix==sys.base_prefix:
        raise RuntimeError("Use the isolated pinned Task 3 runtime described in requirements-task3.txt")
    return dict(python=sys.version.split()[0],**actual)


def future_gate(measurements,sites,policy):
    data=measurements.loc[measurements.pqos_development_sample_eligible]
    for _,trace in data.groupby("session_id"):
        if len(trace)>=80:
            trace=trace.sort_values("ts_utc").reset_index(drop=True).iloc[:80].copy()
            original,registry=encode_history(trace,[59,65],sites,policy)
            for col in ("ul_mbps","dl_mbps","rtt_ms","sinr_db","rsrp_dbm","pkt_loss_pct","x_m","y_m"):
                trace.loc[66:,col]=999
            trace.loc[66:,"serving"]="UNKNOWN"
            modified,current=encode_history(trace,[59,65],sites,policy)
            if not original.equals(modified) or not registry.equals(current):
                raise ValueError("Feature changed when future input rows were altered")
            return
    raise ValueError("No trace supports the real-data future-perturbation leakage test")


def save_csv(path,frame):
    frame.to_csv(path,index=False,lineterminator="\n")


def publish(stage):
    files=sorted(p.relative_to(stage) for p in stage.rglob("*") if p.is_file())
    for relative in [p for p in files if p!=MANIFEST]+[MANIFEST]:
        dst=ROOT/relative
        allowed=(relative.is_relative_to(OUT) or relative.is_relative_to(DATA) or relative in (MODEL,PREDICTIONS) or
                 relative.parts[0]=="docs" and relative.name.startswith("TASK3_") or
                 relative.parts[0]=="reports" and relative.name.startswith("TEMIX_TASK3_"))
        if not allowed or not dst.resolve().is_relative_to(ROOT):
            raise ValueError(f"Invalid target {relative}")
        dst.parent.mkdir(parents=True,exist_ok=True)
        sibling=dst.with_name(f".{dst.name}.{uuid4().hex}.tmp")
        try:
            with sibling.open("xb") as writer,(stage/relative).open("rb") as reader:
                shutil.copyfileobj(reader,writer)
            if sha256_file(sibling)!=sha256_file(stage/relative):
                raise ValueError(f"Publication bytes changed for {relative}")
            os.replace(sibling,dst)
        finally:
            sibling.unlink(missing_ok=True)


def digest_files(stage):
    return {p.relative_to(stage).as_posix():sha256_file(p)
            for p in sorted(stage.rglob("*")) if p.is_file() and p!=stage/MANIFEST}


def manifest(stage,baseline,runtime):
    source=["scripts/run_task3.py","scripts/reproduce.py","configs/task3.yaml","requirements-task3.txt","tests/test_task3.py",
            *[p.relative_to(ROOT).as_posix() for p in sorted((ROOT/"src").glob("task3_*.py"))]]
    with (stage/MANIFEST).open("x",encoding="utf-8",newline="") as file:
        out=csv.writer(file,lineterminator="\n")
        out.writerow(["path","kind","bytes","sha256","runtime"])
        for name,kind in sorted([(p,"protected_input") for p in baseline]+[(p,"task3_code") for p in source]
                                +[(p,"task3_generated") for p in digest_files(stage)]):
            p=(stage if kind=="task3_generated" else ROOT)/name
            out.writerow([name,kind,p.stat().st_size,sha256_file(p),json.dumps(runtime,sort_keys=True)])


def build(stage,baseline,runtime,policy,spec,part,measurements,sessions,prepared):
    os.environ["MPLCONFIGDIR"]=str(stage.parent/"mpl-cache")
    os.environ["MPLBACKEND"]="Agg"
    for path in (OUT/"figures",DATA,Path("deliverables"),Path("docs"),Path("reports")):
        (stage/path).mkdir(parents=True,exist_ok=True)
    labels,features,registry,elig,reconcile,events,roster,splits,assign,fold_summary,leakage,sites=prepared
    paths=dict(lock=stage/OUT/"final_model_selection.json",model=stage/MODEL,
               preprocess=stage/OUT/"model_preprocessing.joblib",calibration=stage/OUT/"model_calibration.joblib")
    lock,bundles,thresholds,fold,families,ablation=fit_all(paths,features,labels,registry,splits,fold_summary,events,roster,policy)
    evaluation,curves,examples=evaluate_all(features,labels,registry,splits,fold_summary,events,roster,
                                            lock,bundles,families,ablation,policy)
    for model,(y,p) in curves.items():
        order=pd.DataFrame({"y":y,"p":p}).groupby("p",sort=True).y.agg(["sum","size"]).iloc[::-1]
        precision=order["sum"].cumsum()/order["size"].cumsum()
        independently=float((precision*order["sum"]).sum()/sum(y))
        if not np.isclose(independently,average_precision_score(y,p),atol=2e-13,rtol=0):
            raise ValueError(f"Independent tied-score AP check failed: {model}")
    lock_digest=sha256_file(paths["lock"])
    # Official files are not opened until after model, calibrator and validation threshold are fixed.
    heldout,query_audit=official_features(part,sites,policy,spec,sessions,registry)
    frozen=joblib.load(paths["model"])
    chosen=bundles[(lock["model"],lock["feature_set"])][0]
    valid=query_audit.valid.to_numpy()
    p=np.full(len(heldout),lock["fit_positive_prevalence"],dtype=float)
    p[valid]=frozen.predict(heldout.loc[valid])
    model_replay=chosen.predict(heldout.loc[valid])
    if not np.allclose(p[valid],model_replay,atol=1e-12,rtol=0) or sha256_file(paths["lock"])!=lock_digest:
        raise ValueError("Serialized model or configuration differs during inference")
    submit=pd.DataFrame({"query_id":heldout.query_id,"p_drop":p})
    submit.to_csv(stage/PREDICTIONS,index=False,lineterminator="\n",float_format="%.12f")
    confirm=pd.read_csv(stage/PREDICTIONS)
    acceptable=(list(confirm.columns)==["query_id","p_drop"] and len(confirm)==3455 and
                confirm.query_id.astype("string").equals(heldout.query_id) and confirm.query_id.is_unique and
                np.isfinite(confirm.p_drop).all() and confirm.p_drop.between(0,1).all())
    if not acceptable:
        raise ValueError("Official prediction CSV contract failed")
    qsummary=dict(expected_rows=3455,written_rows=len(confirm),unique_queries=confirm.query_id.nunique(),
                  valid_history_queries=int(valid.sum()),fallback_queries=int((~valid).sum()),minimum=float(confirm.p_drop.min()),
                  maximum=float(confirm.p_drop.max()),session_end_supplied_queries=int(query_audit.session_end_supplied.sum()),
                  sha256=sha256_file(stage/PREDICTIONS),model_lock_sha256=lock_digest)
    (stage/OUT/"prediction_validation.json").write_text(json.dumps(qsummary,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    gates=pd.concat([leakage,pd.DataFrame([
          dict(check="real_future_perturbation",status="PASS"),
          dict(check="label_reconciliation_with_eda_and_list_slice",status="PASS"),
          dict(check="no_forbidden_predictor_columns",status="PASS"),
          dict(check="official_inputs_opened_after_serialized_selection_lock",status="PASS"),
          dict(check="serialized_and_in_memory_inference_agree",status="PASS"),
          dict(check="independent_tie_aware_average_precision",status="PASS"),
    ])],ignore_index=True)
    fit_rows=splits["deployment_development"]["fit"]
    calibration_counts=pd.DataFrame([dict(scope="all_development",state=k,count=int(v)) for k,v in labels.label_state.value_counts().items()])
    eligibility=elig
    label_groups=labels.groupby(["local_date","label_state"]).size().rename("count").reset_index().assign(scope="development_day")
    label_dist=pd.concat([calibration_counts,label_groups.rename(columns={"label_state":"state"})],ignore_index=True)
    censor=labels.groupby(["session_status","label_state"]).agg(
        anchors=("anchor_id","size"),complete_futures=("full_future_10s","sum"),
        partial_positive_windows=("positive_partial_future","sum"),
        additional_boundary_marker_positives=("boundary_marker_additional_positive","sum"),
        near_abort_guard_anchors=("abort_near_boundary_guard","sum")).reset_index()
    feature_quality=registry[["feature","group"]].copy()
    for column,frame in (("development",features),("fit",features.iloc[fit_rows]),("official",heldout)):
        values=frame[registry.feature.tolist()]
        feature_quality[column+"_missing"]=values.isna().sum().to_numpy()
        feature_quality[column+"_constant"]=values.nunique().le(1).to_numpy()
    tables=dict(anchor_eligibility=eligibility,label_distribution=label_dist,censoring_audit=censor,
        feature_registry=registry,feature_quality=feature_quality,fold_summary=fold_summary,leakage_audit=gates,
        heldout_query_validation=query_audit,fold_metrics=fold,operating_thresholds=thresholds,target_reconciliation=reconcile)
    tables.update(evaluation)
    for filename,frame in dict(development_features=features,development_labels=labels,fold_assignments=assign,
                               heldout_features=heldout,event_registry=events).items():
        frame.to_parquet(stage/DATA/f"{filename}.parquet",engine="pyarrow",compression="zstd",index=False)
    for filename,frame in tables.items():
        save_csv(stage/OUT/f"{filename}.csv",frame)
    from src.task3_reporting import render
    render(stage,ROOT,tables,lock,qsummary,curves,examples,measurements,runtime)
    manifest(stage,baseline,runtime)
    print("Validated official output:",json.dumps(qsummary,sort_keys=True),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-repeat",action="store_true",help="Run twice and compare bytes or documented model tolerance")
    args=parser.parse_args()
    runtime=verify_runtime()
    baseline=protected_files()
    config=yaml.safe_load((ROOT/"configs/task3.yaml").read_text(encoding="utf-8"))
    spec=yaml.safe_load((ROOT/"configs/project.yaml").read_text(encoding="utf-8"))["pqos"]
    if config["backend"]!="local_cpu" or config["cloud_authorization"]!="unavailable":
        raise ValueError("This Task 3 implementation authorizes local CPU only")
    part=ROOT/"source/Candidate_Package"/PART
    measurements=pd.read_parquet(ROOT/"data/audited/audited_measurements.parquet")
    sessions=pd.read_parquet(ROOT/"data/audited/audited_sessions.parquet")
    events=pd.read_csv(ROOT/"outputs/eda/failure_event_registry.csv")
    reference=pd.read_csv(ROOT/"outputs/eda/sample_sufficiency.csv").loc[lambda q:q.scope.eq("overall")].iloc[0]
    sites=pd.read_csv(part/"sites.csv")
    prepared=build_development(measurements,sessions,events,reference,spec,sites,config)
    future_gate(measurements,sites,config)
    folds=split_calendar(prepared[0],prepared[-1],config)
    if set(prepared[2].feature)&{"query_id","session_id","device_id","status","end_utc","owd_ul_ms","ship_exposure_proxy"}:
        raise ValueError("A forbidden feature was constructed")
    print("Pre-fit gates passed, including the independent label recount and chronology checks",flush=True)
    (ROOT/"outputs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/"outputs",prefix=".task3-stage-") as directory:
        first=Path(directory)/"first"
        arguments=(baseline,runtime,config,spec,part,measurements,sessions,(*prepared,*folds,sites))
        build(first,*arguments)
        if args.verify_repeat:
            second=Path(directory)/"second"
            build(second,*arguments)
            first_digests,second_digests=digest_files(first),digest_files(second)
            unequal={name for name,digest in first_digests.items() if second_digests.get(name)!=digest}
            # Native model containers may include build metadata. Scores and evidence must still reproduce exactly.
            tolerated={MODEL.as_posix(),(OUT/"model_preprocessing.joblib").as_posix(),(OUT/"model_calibration.joblib").as_posix()}
            if unequal-tolerated or first_digests.keys()!=second_digests.keys():
                raise ValueError(f"Task 3 numerical/report outputs differ: {sorted(unequal)}")
            print("Repeat build verified. Binary container differences:",sorted(unequal),flush=True)
        if protected_files()!=baseline:
            raise ValueError("Protected baseline changed during Task 3")
        publish(first)
    print(f"Preserved {len(baseline)} protected artifact bytes and paths",flush=True)


if __name__=="__main__":
    main()
