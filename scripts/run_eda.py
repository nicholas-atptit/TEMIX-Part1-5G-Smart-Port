"""Build local TEMIX EDA evidence and the owner's Vietnamese review package."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
os.environ.setdefault("OPENPYXL_LXML", "False")
from pathlib import Path
import shutil
import sys
import tempfile
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import pandas as pd
import yaml

from src.task1_data import PART, sha256_file
from src.eda_events import development_traces, account_events, calendar_sufficiency
from src.eda_insights import evidence_register
from src.eda_profiles import distributions, temporal_relationships, fixed_cutoff_sensitivity, predictor_audit
from src.eda_study import paired_windows, event_study, warning_diagnostics, berth_diagnostics
from src.eda_verify import independent_checks
from src.task2_stats import load_requirements

OUT=Path("outputs/eda")
REPORTS=Path("reports")
MANIFEST=OUT/"artifact_manifest.csv"
MANIFESTS=("outputs/task1/artifact_manifest.csv","outputs/task2/artifact_manifest.csv")


def baseline_receipt():
    records={}
    for name in MANIFESTS:
        path=ROOT/name
        with path.open(encoding="utf-8",newline="") as handle:
            for row in csv.DictReader(handle):
                item=ROOT/row["path"]
                digest=sha256_file(item)
                if not item.resolve().is_relative_to(ROOT) or item.stat().st_size!=int(row["bytes"]) or digest!=row["sha256"]:
                    raise ValueError(f"Baseline manifest mismatch: {row['path']}")
                records[row["path"]]=digest
        records[name]=sha256_file(path)
    return records


def build(stage, measurements, sessions, part, spec, policy):
    os.environ["MPLCONFIGDIR"]=str(stage.parent/"mpl-cache")
    os.environ["MPLBACKEND"]="Agg"
    from src.eda_figures import plot_all

    (stage/OUT/"figures").mkdir(parents=True)
    scope,roster,traces=development_traces(measurements,sessions,spec)
    events,counts,anchors=account_events(traces,roster,spec,policy)
    suff,anchors,cuts=calendar_sufficiency(anchors,events,scope,roster,policy)
    pairs,windows,compatible=paired_windows(traces,events,spec,policy)
    else_rows=events.loc[events.record_type.eq("UL_DEGRADATION")]
    pattern_cols=["abrupt_observed_ul_step","gradual_ul_deterioration","sustained_low_run","persistent_low_run",
                  "intermittent_next_30s","radio_deterioration","latency_or_loss_deterioration"]
    pattern=[dict(rule=key,count=int(else_rows[key].eq(True).sum()),eligible=int(else_rows[key].notna().sum()),
                  scope="UL_EPISODES_NONEXCLUSIVE") for key in pattern_cols]
    pattern += [dict(rule=key,count=int(n),eligible=len(else_rows),scope="UL_EPISODES_TIMING_CATEGORIES")
                for key,n in else_rows.timing_category.value_counts().items()]
    pattern.extend([dict(rule="DOCUMENTED_LINK_LOSS",count=int(events.record_type.eq("DOCUMENTED_LINK_LOSS").sum()),
                         eligible=scope.session_id.nunique(),scope="SESSION_LEVEL_EVENT"),
                    dict(rule="RECOVERY_CONFIRMED",count=int(else_rows.recovery_state.eq("OBSERVED").sum()),
                         eligible=len(else_rows),scope="UL_EPISODES")])
    temporal,cross,lag=temporal_relationships(traces,policy)
    trajectories,controls=event_study(pairs,windows,policy)
    controls=pd.concat([controls,fixed_cutoff_sensitivity(traces,events,pairs,policy)],ignore_index=True)
    warning=warning_diagnostics(pairs,windows,anchors,events,compatible,policy)
    prior_spatial=pd.read_csv(ROOT/"outputs/task2/spatial_diagnostics.csv")
    spatial=berth_diagnostics(scope,pd.read_csv(part/"sites.csv"),prior_spatial,spec)
    verified=independent_checks(part,scope,events,anchors,pairs,spatial)
    tables={
        "distribution_summary":distributions(measurements,scope,load_requirements(part/"requirements.csv")),
        "temporal_structure":temporal,"failure_event_registry":events,"event_accounting":counts,
        "failure_pattern_summary":pd.DataFrame(pattern),"pre_failure_trajectories":trajectories,
        "healthy_control_comparisons":controls,"cross_kpi_relationships":cross,"lagged_relationships":lag,
        "spatial_diagnostics":spatial,"predictor_information_audit":predictor_audit(controls),
        "sample_sufficiency":suff,"warning_time_diagnostics":warning,
    }
    tables["insight_register"]=evidence_register(tables,events,pairs,warning,int(scope.coincident_same_tech_device_second.sum()))
    cases=plot_all(stage/OUT/"figures",scope,traces,events,suff,pairs,tables)
    totals=counts.groupby("merge_gap_seconds")[["observed_seconds","failed_ul_seconds","episode_count","sustained_episode_count",
                  "left_censored_episodes","right_censored_episodes"]].sum().reset_index().assign(record_type="RULE_TOTALS")
    tables["event_accounting"]=pd.concat([totals,counts,cases],ignore_index=True)
    for key,table in tables.items():
        table.to_csv(stage/OUT/f"{key}.csv",index=False,lineterminator="\n")
    return tables,verified,cuts


def digests(stage):
    return {p.relative_to(stage).as_posix():sha256_file(p) for p in sorted(stage.rglob("*"))
            if p.is_file() and p!=stage/MANIFEST}


def write_manifest(stage, baseline):
    code=[Path("scripts/run_eda.py"),Path("configs/eda.yaml"),*[p.relative_to(ROOT) for p in sorted((ROOT/"src").glob("eda_*.py"))]]
    if (ROOT/"requirements-eda.txt").is_file():
        code.append(Path("requirements-eda.txt"))
    versions=json.dumps({name:importlib.metadata.version(name) for name in
                         ("numpy","pandas","pyarrow","scipy","matplotlib","PyYAML","openpyxl","pypdf")},sort_keys=True)
    with (stage/MANIFEST).open("x",encoding="utf-8",newline="") as handle:
        out=csv.writer(handle,lineterminator="\n")
        out.writerow(["path","kind","bytes","sha256","package_versions"])
        for name,kind in sorted([(s,"prior_baseline") for s in baseline]+[(s.as_posix(),"eda_code") for s in code]+
                                [(s,"eda_generated") for s in digests(stage)]):
            path=(stage if kind=="eda_generated" else ROOT)/name
            out.writerow([name,kind,path.stat().st_size,sha256_file(path),versions])


def publish(stage):
    files=sorted(f.relative_to(stage) for f in stage.rglob("*") if f.is_file())
    for relative in [f for f in files if f!=MANIFEST]+[MANIFEST]:
        target=ROOT/relative
        if not target.resolve().is_relative_to(ROOT) or not (
                relative.is_relative_to(OUT) or relative.is_relative_to(REPORTS) or
                relative.parts[0]=="docs" and relative.name in (
                    "DATA_AUDIT_AND_INSIGHT_REPORT.md","FAILURE_EVENT_ANALYSIS.md","PREDICTABILITY_ASSESSMENT.md",
                    "TASK3_DATA_READINESS.md","EDA_LEGACY_REUSE_LEDGER.md")):
            raise ValueError(f"Invalid EDA publication target {relative}")
        target.parent.mkdir(parents=True,exist_ok=True)
        sibling=target.with_name(f".{target.name}.{uuid4().hex}.tmp")
        with sibling.open("xb") as staged:
            try:
                with (stage/relative).open("rb") as source:
                    shutil.copyfileobj(source,staged)
            except BaseException:
                staged.close()
                sibling.unlink()
                raise
        try:
            if sha256_file(sibling)!=sha256_file(stage/relative):
                raise ValueError(f"EDA publication changed {relative}")
            os.replace(sibling,target)
        finally:
            sibling.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-repeat",action="store_true",help="Verify deterministic output with a second clean build.")
    parser.add_argument("--analysis-only",action="store_true",help="Regenerate numerical EDA evidence and figures only.")
    args=parser.parse_args()
    baseline=baseline_receipt()
    policy=yaml.safe_load((ROOT/"configs/eda.yaml").read_text(encoding="utf-8"))
    project=yaml.safe_load((ROOT/"configs/project.yaml").read_text(encoding="utf-8"))
    part=ROOT/project["source"]["extracted_root"]/PART
    measurements=pd.read_parquet(ROOT/"data/audited/audited_measurements.parquet")
    sessions=pd.read_parquet(ROOT/"data/audited/audited_sessions.parquet")
    (ROOT/"outputs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/"outputs",prefix=".eda-stage-") as work:
        stage=Path(work)/"first"
        inputs=(measurements,sessions,part,project["pqos"],policy)
        def produce(place):
            tables,verified,cuts=build(place,*inputs)
            if not args.analysis_only:
                from src.eda_report import build_reports
                build_reports(place,ROOT,tables,verified,cuts)
            write_manifest(place,baseline)
            return verified
        verified=produce(stage)
        if args.verify_repeat:
            second=Path(work)/"second"
            produce(second)
            if digests(stage)!=digests(second) or sha256_file(stage/MANIFEST)!=sha256_file(second/MANIFEST):
                raise ValueError("EDA repeat build differs")
            print("Two builds yielded identical audit tables, figures and requested reports")
        if baseline_receipt()!=baseline:
            raise ValueError("The protected EDA baseline changed")
        publish(stage)
    print("Protected baseline file hashes checked:",len(baseline))
    print("Independent raw development reconciliation:",json.dumps(verified,sort_keys=True))


if __name__=="__main__":
    main()
