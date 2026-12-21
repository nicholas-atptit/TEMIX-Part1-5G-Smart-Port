"""Numerical and provenance checks for Task 2."""
from __future__ import annotations

import csv
from hashlib import sha256
import math
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src.task2_context import metric_scope, shared_stratum_records, standardized_draws
from src.task2_stats import (analytic_population, circular_block_weights, denominator_rows, draw_intervals,
                             empirical_quantile, load_requirements, passes_count)

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/task2"
SOURCE=ROOT/"source/Candidate_Package/Part1_5G_Smart_Port"


class EstimandTests(unittest.TestCase):
    def test_source_thresholds_and_required_percentiles(self):
        req=load_requirements(SOURCE/"requirements.csv")
        self.assertEqual(req.loc["agv"].tolist(),[2,99.9,30,99.99])
        self.assertEqual(req.loc["quay_crane"].tolist(),[30,99,50,99.9])
        self.assertEqual(req.loc["yard_crane"].tolist(),[20,99,50,99.9])

    def test_empirical_percentile_and_count_rule_agree_at_boundary(self):
        values=np.r_[np.full(999,50),600]
        self.assertEqual(empirical_quantile(values,99.9),50)
        self.assertTrue(passes_count(999,1000,99.9))
        self.assertFalse(passes_count(998,1000,99.9))
        self.assertEqual(empirical_quantile(values,99.9,2),math.inf)
        self.assertEqual(empirical_quantile([30]*9999+[1000],99.99),30)

    def test_population_preserves_units_and_excludes_exact_copies_and_holdout(self):
        dt=pd.to_datetime(["2026-01-01T00:00:00Z"]*3)
        rd=pd.DataFrame(dict(session_id=["campaign","campaign","hold"],ts_utc=dt,
            device_id=["A01"]*3, tech=["LTE"]*3, device_type=["agv"]*3,
            descriptive_eligible=[True,False,True],held_out_record=[False,False,True],
            ul_mbps=[212252.0]*3,rtt_ms=[30]*3,missing_or_nonfinite_ul_mbps=[False]*3,
            negative_ul=[False]*3,throughput_eligible=[False]*3,latency_eligible=[True]*3,
            availability_observation_eligible=[True]*3,missing_or_nonfinite_dl_mbps=[False]*3,
            negative_dl=[False]*3,missing_or_nonfinite_owd_ul_ms=[False]*3,
            negative_owd=[True]*3,owd_exceeds_rtt=[False]*3))
        sd=pd.DataFrame(dict(session_id=["campaign","hold"],availability_session_eligible=[True,False],
                            status=["completed","held_out"]))
        result,roster=analytic_population(rd,sd,load_requirements(SOURCE/"requirements.csv"))
        self.assertEqual(result.session_id.tolist(),["campaign"])
        self.assertEqual(roster.session_id.tolist(),["campaign"])
        self.assertEqual(result.ul_mbps.tolist(),[212252.0])
        self.assertTrue(result.ul_hit.iloc[0])
        self.assertFalse(result.ul_strict_hit.iloc[0])
        self.assertTrue(result.negative_owd.iloc[0])
        self.assertTrue(result.latency_eligible.iloc[0])

    def test_denominators_bound_unknown_without_creating_observed_rows(self):
        group=pd.DataFrame(dict(throughput_eligible=[True,False,True],ul_raw_valid=[True]*3,
                               ul_strict_hit=[True,False,False],ul_hit=[True,True,False],
                               latency_eligible=[True]*3,rtt_ms=[20,40,80],rtt_bad=[False,False,True]))
        roster=pd.DataFrame(dict(post_abort_unobserved_nominal_seconds=[2],link_loss_reported_at_session_level=[True],
                                 recorded_window_seconds=[3],nominal_session_seconds_assumption=[5]))
        a,raw,b,c=denominator_rows(group,roster,load_requirements(SOURCE/"requirements.csv").loc["quay_crane"],{})
        self.assertEqual((a["ul_success_seconds"],a["ul_denominator_seconds"]),(1,2))
        self.assertEqual((raw["ul_success_seconds"],raw["ul_denominator_seconds"]),(2,3))
        self.assertEqual((b["ul_denominator_seconds"],b["rtt_exceedance_count"]),(3,2))
        self.assertEqual((c["ul_denominator_seconds"],c["rtt_exceedance_count"]),(4,3))
        self.assertEqual((c["scheduled_ul_lower_pct"],c["scheduled_ul_upper_pct"]),(20,40))
        self.assertEqual(c["rtt_required_quantile_ms"],math.inf)
        self.assertEqual(len(group),3)

    def test_small_fixed_strata_preserve_locked_status_and_counts(self):
        a=pd.DataFrame({"zone":["x","y","a"], "fair_comparison_context_eligible":[True]*3,
                        "session_id":["a1","a2","a3"],"local_date":["1","2","2"],"eligible":[True]*3})
        b=pd.DataFrame({"zone":["x","y","b"], "fair_comparison_context_eligible":[True]*3,
                        "session_id":["b1","b2","b3"],"local_date":["1","2","2"],"eligible":[True,False,True]})
        locked=pd.DataFrame({"zone":["x","y","a","b"],"shared":[True,True,False,False],
                            "observations_a":[1,1,1,0],"observations_b":[1,1,0,1]})
        x,y,w=shared_stratum_records(a,b,locked,["zone"])
        self.assertEqual(w.tolist(),[2,2])
        rules=dict(min_shared_strata=2,min_sessions_per_arm=1,min_days_per_arm=1,min_observation_share_per_arm=.1)
        *_,ok=metric_scope(x,y,w,"eligible",a,b,"CONDITIONALLY_COMPARABLE","C",rules)
        self.assertEqual(ok["metric_strata_lost"],1)
        self.assertEqual(ok["metric_comparison_status"],"METRIC_ELIGIBILITY_WEAKENS_SUPPORT")
        *_,blocked=metric_scope(x,y,w,"eligible",a,b,"NOT_COMPARABLE","C",rules)
        self.assertEqual(blocked["metric_comparison_status"],"LOCKED_NOT_COMPARABLE")

    def test_circular_bootstrap_preserves_contiguous_days_and_pairing(self):
        dates=list("abcd")
        weights=circular_block_weights(dates,2,80,123)
        self.assertTrue(np.all(weights.sum(axis=1)==4))
        self.assertTrue(np.all(weights[:,0]+weights[:,2]==2))
        self.assertTrue(np.array_equal(weights,circular_block_weights(dates,2,80,123)))
        a=pd.DataFrame(dict(local_date=dates,stratum_id=[0]*4,hit=[True,False,False,True]))
        b=a.copy()
        delta=standardized_draws(a,dates,[0],np.array([1.]),"hit",weights)-standardized_draws(b,dates,[0],np.array([1.]),"hit",weights)
        self.assertTrue(np.all(delta==0))
        self.assertEqual(draw_intervals(delta,.95,.9)[-1],"DEGENERATE_RESAMPLING")


class PublishedEvidenceTests(unittest.TestCase):
    def test_feasibility_and_bounds_are_reconciled(self):
        m=pd.read_csv(OUT/"feasibility_matrix.csv")
        self.assertEqual(len(m),12)
        self.assertEqual(m.observed_joint_empirical.eq("PASS").sum(),2)
        self.assertEqual(m.statistical_assurance.eq("INSUFFICIENT_EVIDENCE").sum(),12)
        self.assertEqual(m.loc[m.unresolved_ul_magnitude_rows.gt(0),"feasibility_classification"].unique().tolist(),["CONDITIONAL"])
        den=pd.read_csv(OUT/"denominator_sensitivity.csv")
        self.assertEqual(len(den),48)
        self.assertTrue((den.ul_success_seconds<=den.ul_denominator_seconds).all())
        self.assertTrue((den.rtt_success_seconds+den.rtt_exceedance_count==den.rtt_denominator_seconds).all())
        self.assertTrue((den.scheduled_ul_lower_pct<=den.scheduled_ul_upper_pct).all())
        self.assertFalse(den.rtt_required_quantile_ms.isna().any())

    def test_unsupported_fine_effects_are_absent_and_weights_rebuild_effects(self):
        result=pd.read_csv(OUT/"technology_comparisons.csv")
        context=pd.read_csv(OUT/"common_support_effects.csv")
        target=result[(result.device_type=="yard_crane")&(result.tech_a=="LTE")&(result.tech_b=="WIFI6")&(result.level=="C")]
        self.assertEqual(len(target),2)
        self.assertTrue(target.effect_a_minus_b_pp.isna().all())
        self.assertTrue(target.classification.eq("NOT_COMPARABLE").all())
        keys=["device_type","tech_a","tech_b","level","metric"]
        for values,group in context.groupby(keys):
            lookup=result.set_index(keys).loc[values]
            self.assertAlmostEqual(group.stratum_weight.sum(),1)
            self.assertAlmostEqual(group.stratum_weight.dot(group.difference_a_minus_b_pp),lookup.effect_a_minus_b_pp)

    def test_manifest_has_valid_relative_paths_and_exact_bytes(self):
        with (OUT/"artifact_manifest.csv").open(newline="",encoding="utf-8") as handle:
            entries=list(csv.DictReader(handle))
        self.assertEqual(len(entries),len({r["path"] for r in entries}))
        for entry in entries:
            rel=Path(entry["path"])
            self.assertFalse(rel.is_absolute())
            self.assertNotIn("..",rel.parts)
            value=(ROOT/rel).read_bytes()
            self.assertEqual(len(value),int(entry["bytes"]))
            self.assertEqual(sha256(value).hexdigest(),entry["sha256"],str(rel))


if __name__=="__main__":
    unittest.main()
