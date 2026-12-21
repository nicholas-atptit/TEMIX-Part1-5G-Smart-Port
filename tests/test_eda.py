"""Boundary, locality, evidence and report checks for the TEMIX exploratory phase."""
from __future__ import annotations

import csv
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from pypdf import PdfReader

from src.eda_events import complete_anchors, development_traces, intervals
from src.eda_profiles import spearman
from src.eda_study import compatible_start, precursor_signal

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/eda"
SPEC={"technology":"NR_SA","device_type":"quay_crane","history_seconds":60,"healthy_history_seconds":10,
      "horizon_seconds":10,"healthy_ul_min_mbps":40,"drop_ul_below_mbps":30}


def trace(values):
    t=pd.date_range("2026-10-05T01:00:00Z",freq="s",periods=len(values))
    return pd.DataFrame(dict(session_id="campaign",device_id="C01",ts_utc=t,local_date="2026-10-05",
                             ultmp=values,source_row=np.arange(len(values))+1)).rename(columns={"ultmp":"ul_mbps"})


class BoundaryTests(unittest.TestCase):
    def test_event_runs_bridge_only_observed_seconds(self):
        b=np.array([True,True,False,False,True,False,True,False])
        self.assertEqual(intervals(b),[(0,1),(4,4),(6,6)])
        self.assertEqual(intervals(b,1),[(0,1),(4,6)])
        self.assertEqual(intervals(b,2),[(0,6)])
        self.assertEqual(intervals(np.array([False]*5)),[])

    def test_anchor_current_and_future_boundaries(self):
        values=np.full(82,45.0)
        values[68]=30.0
        values[69]=29.9
        g=trace(values)
        status=SimpleNamespace(end_utc=g.ts_utc.iloc[-1]+pd.Timedelta(seconds=1),status="completed")
        a=complete_anchors(g,SPEC,status,"campaign/1")
        self.assertFalse(a.loc[58,"complete_history"])
        self.assertTrue(a.loc[59,"complete_history"])
        self.assertTrue(a.loc[59,"healthy_anchor"])
        self.assertEqual(a.loc[59,"first_observed_failure_lead_s"],10)
        self.assertTrue(a.loc[59,"observed_positive"])
        self.assertFalse(a.loc[69,"healthy_anchor"])
        self.assertTrue(compatible_start(values,69,SPEC))
        self.assertFalse(compatible_start(values,68,SPEC))

    def test_censoring_and_marker_are_separate(self):
        g=trace(np.full(65,45.0))
        status=SimpleNamespace(end_utc=g.ts_utc.iloc[-1]+pd.Timedelta(seconds=1),status="aborted")
        a=complete_anchors(g,SPEC,status,"campaign/1")
        self.assertTrue(a.loc[59,"unresolved"])
        self.assertTrue(a.loc[59,"boundary_marker_additional_positive"])
        self.assertFalse(a.loc[59,"observed_positive"])
        g.loc[63,"ul_mbps"]=29
        b=complete_anchors(g,SPEC,status,"campaign/1")
        self.assertTrue(b.loc[59,"positive_partial_future"])
        self.assertFalse(b.loc[59,"unresolved"])

    def test_development_drops_holdout_and_splits_actual_gaps(self):
        g=trace([45,46,47]).drop(index=1).assign(pqos_development_sample_eligible=True,held_out_record=False,
            heldout_device_time_embargo=False,tech="NR_SA",device_type="quay_crane",throughput_eligible=True)
        h=g.iloc[:1].assign(session_id="held",held_out_record=True)
        r=pd.DataFrame({"session_id":["campaign","held"],"status":["completed","held_out"]})
        dev,roster,traces=development_traces(pd.concat([g,h],ignore_index=True),r,SPEC)
        self.assertEqual(dev.session_id.unique().tolist(),["campaign"])
        self.assertEqual(list(roster.index),["campaign"])
        self.assertEqual([len(x) for x in traces.values()],[1,1])

    def test_precursor_observable_only_at_third_consecutive_reading(self):
        values=[45]*10+[45]*20+[39,39,45,39,38,37]+[45]*24
        frame=pd.DataFrame({"ul_mbps":values,"relative_second":range(-60,0)})
        rule={"warning_ul_fall_mbps":5,"warning_min_consecutive_seconds":3}
        self.assertEqual(precursor_signal(frame,rule),-25)

    def test_lag_association_requires_variation(self):
        a=np.arange(30,dtype=float)
        self.assertAlmostEqual(spearman(a,a)[0],1.)
        self.assertAlmostEqual(spearman(a,-a)[0],-1.)
        self.assertTrue(np.isnan(spearman(a,np.ones(30))[0]))


class HtmlImages(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sources=[]
    def handle_starttag(self,tag,attrs):
        if tag=="img":
            self.sources.append(dict(attrs).get("src",""))


class PublishedTests(unittest.TestCase):
    def test_episode_and_anchor_reconciliation(self):
        e=pd.read_csv(OUT/"failure_event_registry.csv")
        lows=e.loc[e.record_type.eq("UL_DEGRADATION")]
        a=pd.read_csv(OUT/"sample_sufficiency.csv").loc[lambda x:x.scope.eq("overall")].iloc[0]
        self.assertEqual(len(lows),1743)
        self.assertEqual(lows.observed_low_seconds.sum(),13852)
        self.assertEqual(e.record_type.eq("DOCUMENTED_LINK_LOSS").sum(),26)
        self.assertTrue(e.loc[e.record_type.eq("DOCUMENTED_LINK_LOSS"),"onset_utc"].isna().all())
        self.assertEqual(a.healthy_anchors,a.positive_anchors+a.negative_anchors+a.unresolved_anchors)
        self.assertEqual(lows.positive_anchors_linked.sum(),a.positive_anchors)
        self.assertEqual(int((lows.positive_anchors_linked>0).sum()),a.positive_distinct_episodes)

    def test_control_and_event_footprints_are_disjoint(self):
        g=pd.read_csv(OUT/"healthy_control_comparisons.csv").loc[lambda x:x.record_type.eq("PAIR_MEMBERSHIP")]
        self.assertEqual(len(g),63)
        self.assertFalse(g.session_id.duplicated().any())
        for _, group in g.groupby("device_id"):
            ranges=[]
            for row in group.itertuples():
                for kind in ("event","control"):
                    a,b=(pd.Timestamp(getattr(row,f"{kind}_footprint_{key}_utc")) for key in ("start","end"))
                    self.assertFalse(any(max(a,x)<=min(b,y) for x,y in ranges))
                    ranges.append((a,b))

    def test_exact_manifest_bytes_and_heldout_not_used_in_artifacts(self):
        with (OUT/"artifact_manifest.csv").open(encoding="utf-8",newline="") as handle:
            records=list(csv.DictReader(handle))
        names=[item["path"] for item in records]
        self.assertEqual(len(names),len(set(names)))
        for row in records:
            path=ROOT/row["path"]
            self.assertEqual(path.stat().st_size,int(row["bytes"]))
            self.assertEqual(sha256(path.read_bytes()).hexdigest(),row["sha256"])
        qs=pd.read_csv(ROOT/"source/Candidate_Package/Part1_5G_Smart_Port/sessions.csv")
        held=set(qs.loc[qs.status.eq("held_out"),"session_id"])
        produced=pd.read_csv(OUT/"sample_sufficiency.csv").loc[lambda x:x.scope.eq("session_id")]
        self.assertTrue(set(produced.value).isdisjoint(held))

    def test_reports_open_with_vietnamese_chapters_and_local_assets(self):
        dest=ROOT/"reports"
        full=PdfReader(dest/"TEMIX_EDA_FULL_REPORT.pdf")
        ex=PdfReader(dest/"TEMIX_EDA_EXECUTIVE_SUMMARY.pdf")
        self.assertIn(len(ex.pages),(2,3))
        text="\n".join(page.extract_text() for page in full.pages)
        for heading in ("Hiểu bộ dữ liệu","Hiểu đợt suy giảm","Điều gì xảy ra trước suy giảm","Data readiness","Kết luận"):
            self.assertIn(heading,text)
        for i,page in enumerate(full.pages,1):
            lines=page.extract_text().splitlines()
            self.assertTrue(any(line.strip()==str(i) or ("10/12/2026" in line and line.rstrip().endswith(f" {i}"))
                                for line in lines))
        reader=HtmlImages()
        reader.feed((dest/"TEMIX_EDA_FULL_REPORT.html").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(reader.sources),14)
        self.assertTrue(all(src.startswith("data:image/png;base64,") for src in reader.sources))
        for file,sheet,minimum in [("TEMIX_DATA_DICTIONARY.xlsx","Trường dữ liệu",58),("TEMIX_INSIGHT_REGISTER.xlsx","Sổ insight",12)]:
            wb=load_workbook(dest/file,read_only=True,data_only=True)
            try:
                self.assertGreaterEqual(wb[sheet].max_row-1,minimum)
            finally:
                wb.close()


if __name__=="__main__":
    unittest.main()
