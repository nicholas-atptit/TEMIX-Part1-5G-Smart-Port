"""Reproduce TEMIX Task 2 locally from the verified Task 1 audit layer."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import yaml

from src.task1_data import PART, sha256_file, verify_source
from src.task2_context import comparison_analysis, diagnostics, overlap_evidence, robustness
from src.task2_stats import absolute_analysis, analytic_population, circular_block_weights, load_requirements, requirement_estimands
from src.task2_verify import raw_metrics, verify_absolute_outputs

OUT = Path("outputs/task2")
REPORT = Path("docs/TASK2_FEASIBILITY_REPORT.md")
MANIFEST = OUT/"artifact_manifest.csv"
TASK1 = Path("outputs/task1/artifact_manifest.csv")
STATIC_DOCS = ["TASK2_STATISTICAL_METHODOLOGY","TASK2_LEGACY_REUSE_LEDGER","TASK2_REQUIREMENTS_COVERAGE","TASK2_LIMITATIONS"]


def task1_receipt():
    """Validate the baseline as published, with no Task 1 rerun or write."""
    with (ROOT/TASK1).open(encoding="utf-8",newline="") as handle:
        rows=list(csv.DictReader(handle))
    receipt={}
    for row in rows:
        item=ROOT/row["path"]
        if not item.resolve().is_relative_to(ROOT) or item.stat().st_size!=int(row["bytes"]):
            raise ValueError(f"Task 1 artifact absent or changed: {row['path']}")
        digest=sha256_file(item)
        if digest!=row["sha256"]:
            raise ValueError(f"Task 1 artifact hash mismatch: {row['path']}")
        receipt[row["path"]]=digest
    return receipt


def build(stage, data, roster, req, sites, baseline, prior_rule, dates, draws, policy, independent):
    os.environ["MPLCONFIGDIR"]=str(stage.parent/"mpl-cache")
    os.environ["MPLBACKEND"]="Agg"
    from src.task2_reporting import decision_matrix, plot_task2, recommendations, report

    locked, shared, phase1_tail=baseline
    (stage/OUT/"figures").mkdir(parents=True)
    (stage/"docs").mkdir()
    tables=absolute_analysis(data,roster,req,phase1_tail,dates,draws,policy)
    comp,effects=comparison_analysis(data,locked,shared,dates,draws,prior_rule,policy)
    op,sp=diagnostics(data,roster,sites,policy)
    robust=robustness(data,req,dates,policy)
    matrix=decision_matrix(req,tables,comp,robust)
    verified=verify_absolute_outputs(independent,matrix,tables["denominator_sensitivity"])
    recommendations_table=recommendations(matrix)
    overlap=overlap_evidence(data)
    robustness_table=pd.concat([robust,pd.DataFrame([dict(device_type="all",tech="all",sensitivity="OVERLAP_SCOPE_RECONCILIATION",**overlap)])],ignore_index=True)
    tables.update(requirement_estimands=requirement_estimands(req),feasibility_matrix=matrix,technology_comparisons=comp,
                  common_support_effects=effects,operational_diagnostics=op,spatial_diagnostics=sp,
                  robustness_results=robustness_table,recommendation_matrix=recommendations_table)
    for name,table in tables.items():
        table.to_csv(stage/OUT/f"{name}.csv",index=False,lineterminator="\n")
    plot_task2(stage/OUT/"figures",data,req,matrix,comp,sp)
    report(stage/REPORT,matrix,recommendations_table,tables,comp,robust,op,sp,overlap)
    return verified


def generated_digests(stage):
    return {p.relative_to(stage).as_posix():sha256_file(p) for p in sorted(stage.rglob("*"))
            if p.is_file() and p!=stage/MANIFEST}


def manifest(stage, baseline):
    env={name:importlib.metadata.version(name) for name in
         ("numpy","pandas","pyarrow","scipy","matplotlib","PyYAML")}
    env.update(python=platform.python_version())
    producer=json.dumps(env,sort_keys=True)
    source_paths=[TASK1,Path("configs/task2.yaml"),Path("requirements-task2.txt"),Path("scripts/run_task2.py"),
                  *[Path("docs")/f"{name}.md" for name in STATIC_DOCS]]
    source_paths.extend(p.relative_to(ROOT) for p in sorted((ROOT/"src").glob("task2_*.py")))
    records=[(p,"task1_baseline") for p in baseline]
    records.extend((p.as_posix(),"task2_inputs_and_code") for p in source_paths)
    records.extend((p,"task2_generated") for p in generated_digests(stage))
    with (stage/MANIFEST).open("x",encoding="utf-8",newline="") as handle:
        writer=csv.writer(handle,lineterminator="\n")
        writer.writerow(["path","kind","bytes","sha256","producer_versions"])
        for relative,kind in sorted(records):
            p=(stage if kind=="task2_generated" else ROOT)/relative
            writer.writerow([relative,kind,p.stat().st_size,sha256_file(p),producer])


def publish(stage):
    files=sorted(path.relative_to(stage) for path in stage.rglob("*") if path.is_file())
    for name in [p for p in files if p!=MANIFEST]+[MANIFEST]:
        destination=ROOT/name
        if not destination.resolve().is_relative_to(ROOT) or name not in (REPORT,MANIFEST) and not name.is_relative_to(OUT):
            raise ValueError(f"Unexpected publication path {name}")
        destination.parent.mkdir(parents=True,exist_ok=True)
        sibling=destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
        with sibling.open("xb") as writer:
            try:
                with (stage/name).open("rb") as reader:
                    shutil.copyfileobj(reader,writer)
            except BaseException:
                writer.close()
                sibling.unlink()
                raise
        try:
            if sha256_file(stage/name)!=sha256_file(sibling):
                raise ValueError(f"Published copy differs for {name}")
            os.replace(sibling,destination)
        finally:
            sibling.unlink(missing_ok=True)


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--verify-repeat",action="store_true",help="Require byte identity across two clean staged builds.")
    selected=args.parse_args()
    baseline=task1_receipt()
    project=yaml.safe_load((ROOT/"configs/project.yaml").read_text(encoding="utf-8"))
    policy=yaml.safe_load((ROOT/"configs/task2.yaml").read_text(encoding="utf-8"))
    audit_policy=yaml.safe_load((ROOT/"configs/task1.yaml").read_text(encoding="utf-8"))
    archive,extracted=(ROOT/project["source"][key] for key in ("archive","extracted_root"))
    supplied=verify_source(archive,extracted,project["source"]["archive_sha256"])
    paths=ROOT/"outputs/task1"
    locked=[pd.read_csv(paths/(name+".csv")) for name in ("comparability_matrix","common_support","tail_evidence_readiness")]
    audited=ROOT/"data/audited"
    req=load_requirements(extracted/PART/"requirements.csv")
    data,roster=analytic_population(pd.read_parquet(audited/"audited_measurements.parquet"),
                                    pd.read_parquet(audited/"audited_sessions.parquet"),req)
    sites=pd.read_csv(extracted/PART/"sites.csv")
    dates=pd.date_range(data.local_date.min(),data.local_date.max()).strftime("%Y-%m-%d").tolist()
    draw=circular_block_weights(dates,policy["primary_calendar_block_days"],policy["bootstrap_replications"],policy["seed"])
    independent=raw_metrics(extracted/PART,audit_policy["ulp_suspect_mbps_above"])
    (ROOT/"outputs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/"outputs",prefix=".task2-stage-") as tmp:
        stage=Path(tmp)/"first"
        inputs=(data,roster,req,sites,locked,audit_policy["comparison"],dates,draw,policy,independent)
        verified=build(stage,*inputs)
        manifest(stage,baseline)
        if selected.verify_repeat:
            repeat=Path(tmp)/"repeat"
            build(repeat,*inputs)
            manifest(repeat,baseline)
            if generated_digests(stage)!=generated_digests(repeat) or sha256_file(stage/MANIFEST)!=sha256_file(repeat/MANIFEST):
                raise ValueError("Task 2 repeat build differs")
            print("Repeat build: byte-identical report, figures, CSVs and manifest")
        if task1_receipt()!=baseline or verify_source(archive,extracted,project["source"]["archive_sha256"])!=supplied:
            raise ValueError("Task 1 baseline or candidate source changed during Task 2")
        publish(stage)
    print("Independent raw SQLite verification:",json.dumps(verified,sort_keys=True))
    print("Verified Task 1 manifest records unchanged:",len(baseline))


if __name__=="__main__":
    main()
