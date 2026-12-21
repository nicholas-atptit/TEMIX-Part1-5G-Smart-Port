
import csv
from html.parser import HTMLParser
import json
from pathlib import Path
import unittest
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from pypdf import PdfReader
from pypdf.generic import ContentStream

from scripts.run_task3 import protected_files, verify_runtime
from src.eda_events import complete_anchors
from src.task1_data import sha256_file
from src.task3_data import encode_history
from src.task3_eval import anchor_metrics, episode_scores, fixed_pmax_threshold


ROOT=Path(__file__).resolve().parents[1]
SPEC=dict(history_seconds=60,healthy_history_seconds=10,horizon_seconds=10,
          healthy_ul_min_mbps=40,drop_ul_below_mbps=30)


def trace(n=80):
    return pd.DataFrame(dict(ts_utc=pd.date_range("2025-10-05",freq="s",periods=n,tz="UTC"),
        ul_mbps=np.arange(n)+50.0,dl_mbps=np.arange(n)+60.0,sinr_db=5.0,rsrp_dbm=-70.0,rtt_ms=15.0,
        pkt_loss_pct=0.1,x_m=30.0,y_m=40.0,serving="S1",session_id="SID",device_id="D",
        local_date="2025-10-05",source_row=np.arange(n)))


class UnitTests(unittest.TestCase):
    def test_targets_and_incomplete_future(self):
        data=trace(72)
        data["ul_mbps"]=40.0
        data.loc[62,"ul_mbps"]=30
        data.loc[70,"ul_mbps"]=29.99
        session=SimpleNamespace(status="aborted",end_utc=data.ts_utc.iloc[-1]+pd.Timedelta(seconds=4))
        anchors=complete_anchors(data,SPEC,session,"trace")
        self.assertFalse(anchors.loc[58,"healthy_anchor"])
        self.assertTrue(anchors.loc[59,"observed_negative"])
        self.assertEqual(anchors.loc[60,"first_observed_failure_lead_s"],10)
        self.assertTrue(anchors.loc[61,"observed_positive"])
        self.assertFalse(anchors.loc[62,"healthy_anchor"])
        data["ul_mbps"]=40.0
        anchors=complete_anchors(data,SPEC,session,"trace")
        self.assertTrue(anchors.loc[62,"unresolved"])
        self.assertTrue(anchors.loc[65,"boundary_marker_additional_positive"])
        data.loc[70,"ul_mbps"]=29.99
        anchors=complete_anchors(data,SPEC,session,"trace")
        self.assertTrue(anchors.loc[65,"positive_partial_future"])

    def test_feature_causality_and_parity(self):
        data=trace()
        policy=dict(lags_s=[1,5,10,20,30,59],windows=[5,10,20,30,60])
        sites=pd.DataFrame({"site_id":["S1"],"x_m":[0],"y_m":[0]})
        observed,reg=encode_history(data,[59,69],sites,policy)
        isolated,reg2=encode_history(data.iloc[10:70],[59],sites,policy)
        data.loc[70:,"ul_mbps"]=0
        perturbed,_=encode_history(data,[59,69],sites,policy)
        pd.testing.assert_frame_equal(observed.iloc[[1]].reset_index(drop=True),isolated)
        pd.testing.assert_frame_equal(observed,perturbed)
        pd.testing.assert_frame_equal(reg,reg2)
        self.assertEqual(observed.loc[0,"ul_slope_5"],1)
        self.assertEqual(observed.loc[0,"serving_site_distance_m"],50)

    def test_threshold_respects_ties(self):
        y=[0,0,0,0,1,1]
        p=[.9,.9,.8,.5,.95,.9]
        t=fixed_pmax_threshold(y,p,.25)
        result=anchor_metrics(y,p,t)
        self.assertEqual(result["fp"],0)
        self.assertEqual(result["tp"],1)
        self.assertAlmostEqual(result["average_precision"],.75)

    def test_event_opportunity_and_unknown(self):
        a=trace(4).rename(columns={"source_row":"anchor_id"})
        a["binary_target"]=pd.Series([1,1,0,pd.NA],dtype="Int8")
        a["episode_id"]=["E1","E1",None,None]
        a["first_observed_failure_lead_s"]=[10,9,np.nan,np.nan]
        events=pd.DataFrame(dict(event_id=["E1","E2"],session_id="SID",device_id="D",local_date=a.local_date.iloc[0],
            record_type="UL_DEGRADATION",left_censored=False,timing_category="ambiguous_pattern",
            onset_utc=[a.ts_utc.iloc[0]+pd.Timedelta(seconds=10),a.ts_utc.iloc[0]+pd.Timedelta(seconds=50)]))
        m,record=episode_scores(a,[.9,.8,.1,.8],events,.5)
        self.assertEqual((m["timely_events"],m["events_without_opportunity"],m["repeated_alert_anchors"]),(1,1,1))
        self.assertEqual(m["alerts_with_unresolved_target"],1)
        self.assertEqual(record.outcome.tolist(),["DETECTED_TIMELY","NO_HEALTHY_ANCHOR_OPPORTUNITY"])


class InlineAssets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images=[]

    def handle_starttag(self,tag,attrs):
        if tag=="img":
            self.images.append(dict(attrs).get("src",""))


class PublishedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out=ROOT/"outputs/task3"
        if not (cls.out/"artifact_manifest.csv").is_file():
            raise unittest.SkipTest("Run Task 3 before verifying generated artifacts")

    def test_source_integrity_manifest_and_pins(self):
        baseline=protected_files()
        self.assertGreater(len(baseline),100)
        with (self.out/"artifact_manifest.csv").open(encoding="utf-8",newline="") as f:
            rows=list(csv.DictReader(f))
        saved={r["path"]:r["sha256"] for r in rows if r["kind"]=="protected_input"}
        self.assertEqual(saved,baseline)
        for r in rows:
            path=ROOT/r["path"]
            self.assertEqual(path.stat().st_size,int(r["bytes"]),r["path"])
            self.assertEqual(sha256_file(path),r["sha256"],r["path"])
        self.assertEqual(verify_runtime()["scikit-learn"],"1.8.0")

    def test_predictions_are_ordered_and_replayable(self):
        p=pd.read_csv(ROOT/"deliverables/pqos_predictions.csv")
        q=pd.read_csv(ROOT/"source/Candidate_Package/Part1_5G_Smart_Port/pqos_queries.csv")
        audit=pd.read_csv(self.out/"heldout_query_validation.csv")
        f=pd.read_parquet(ROOT/"data/task3/heldout_features.parquet")
        lock=json.loads((self.out/"final_model_selection.json").read_text(encoding="utf-8"))
        self.assertEqual(p.columns.tolist(),["query_id","p_drop"])
        self.assertEqual((len(p),p.query_id.nunique()),(3455,3455))
        self.assertEqual(p.query_id.tolist(),q.query_id.tolist())
        self.assertTrue(p.p_drop.between(0,1).all())
        self.assertTrue(audit.query_id.equals(q.query_id))
        self.assertTrue(audit.history_at_or_after_session_start.all())
        self.assertTrue(audit.query_before_reported_end.loc[~audit.session_end_supplied].isna().all())
        np.testing.assert_array_equal(f.query_id,p.query_id)
        m=joblib.load(ROOT/"deliverables/task3_model.joblib")
        self.assertEqual(m.features,lock["features"])
        self.assertEqual(m.calibration_mode,lock["calibration"])
        np.testing.assert_allclose(p.loc[audit.valid,"p_drop"],m.predict(f.loc[audit.valid]),rtol=0,atol=1e-12)
        np.testing.assert_allclose(p.loc[~audit.valid,"p_drop"],lock["fit_positive_prevalence"],rtol=0,atol=1e-12)

    def test_label_split_and_selection_contract(self):
        y=pd.read_parquet(ROOT/"data/task3/development_labels.parquet")
        f=pd.read_parquet(ROOT/"data/task3/development_features.parquet")
        a=pd.read_parquet(ROOT/"data/task3/fold_assignments.parquet")
        folds=a.loc[a.fold.eq("deployment_development")].merge(y,on=["anchor_id","device_id","session_id"],validate="one_to_one")
        self.assertTrue(y.anchor_id.is_unique)
        self.assertTrue(y.anchor_id.equals(f.anchor_id))
        self.assertFalse(y.session_status.eq("held_out").any())
        self.assertTrue(y.binary_target.isna().equals(y.unresolved))
        self.assertTrue(folds.groupby("session_id").role.nunique().eq(1).all())
        roles=["fit","calibration","operating","temporal_evaluation"]
        for early,late in zip(roles,roles[1:]):
            self.assertLess(folds.loc[folds.role.eq(early),"label_end_utc"].max(),folds.loc[folds.role.eq(late),"history_start_utc"].min())
        self.assertTrue(pd.read_csv(self.out/"target_reconciliation.csv").difference.eq(0).all())
        self.assertTrue(pd.read_csv(self.out/"leakage_audit.csv").status.eq("PASS").all())
        results=pd.read_csv(self.out/"model_comparison.csv")
        self.assertEqual(set(results.model),{"M0","M1","M2","M2_WEIGHTED","M3","M4"})
        self.assertEqual(int(results.selected.sum()),1)
        gates=pd.read_csv(self.out/"operating_thresholds.csv")
        self.assertTrue(gates.fpr.le(gates.target_fpr+1e-12).all())

    def test_observed_confusion_and_lead_counts(self):
        data=ROOT/"data/task3"
        y=pd.read_parquet(data/"development_labels.parquet").set_index("anchor_id")
        x=pd.read_parquet(data/"development_features.parquet").set_index("anchor_id")
        split=pd.read_parquet(data/"fold_assignments.parquet")
        ids=split.loc[split.fold.eq("deployment_development")&split.role.eq("temporal_evaluation"),"anchor_id"]
        active=y.loc[ids]
        model=joblib.load(ROOT/"deliverables/task3_model.joblib")
        metric=pd.read_csv(self.out/"model_comparison.csv").loc[lambda d:d.selected].iloc[0]
        lock=json.loads((self.out/"final_model_selection.json").read_text(encoding="utf-8"))
        cutoff=lock["cutoff"]["0.05"]
        positives,negatives,unknown=0,0,0
        leads={}
        for label,event,lead,prob in zip(active.binary_target,active.episode_id,
                active.first_observed_failure_lead_s,model.predict(x.loc[ids])):
            if prob<cutoff:
                continue
            if pd.isna(label):
                unknown+=1
            elif label==0:
                negatives+=1
            else:
                positives+=1
                leads[event]=max(leads.get(event,0),lead)
        ev=pd.read_csv(self.out/"event_level_metrics.csv").loc[lambda d:d.model.eq(metric.model)&d.target_fpr.eq(.05)].iloc[0]
        self.assertEqual((positives,negatives),(metric.tp,metric.fp))
        self.assertEqual((len(leads),sum(lead==10 for lead in leads.values()),unknown),
                         (ev.event_detections,ev.timely_events,ev.alerts_with_unresolved_target))

    def test_reports_include_offline_figures_and_page_numbers(self):
        reports=ROOT/"reports"
        for name in ("EXECUTIVE_SUMMARY","FULL_REPORT"):
            pdf=PdfReader(reports/f"TEMIX_TASK3_{name}.pdf")
            self.assertGreaterEqual(len(pdf.pages),2)
            images=0
            for i,page in enumerate(pdf.pages,1):
                text=page.extract_text()
                self.assertIn("TEMIX",text)
                self.assertRegex(text,rf"11/12/2026\s+{i}(?:\s|$)")
                ops=ContentStream(page.get_contents(),pdf).operations
                for j,(args,op) in enumerate(ops):
                    if op==b"Do" and args[0].startswith("/I"):
                        box,transform=ops[j-1]
                        width,_,_,height,x,y=map(float,box)
                        self.assertEqual(transform,b"cm")
                        self.assertTrue(0<x<x+width<float(page.mediabox.width))
                        self.assertTrue(0<y<y+height<float(page.mediabox.height))
                        images+=1
            self.assertEqual(images,2 if name=="EXECUTIVE_SUMMARY" else 8)
        html=InlineAssets()
        html.feed((reports/"TEMIX_TASK3_FULL_REPORT.html").read_text(encoding="utf-8"))
        self.assertEqual(len(html.images),8)
        self.assertTrue(all(s.startswith("data:image/png;base64,") for s in html.images))


if __name__=="__main__":
    unittest.main()
