"""Tests for the adapted Task 1 audit primitives and held-out controls."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd

from scripts.run_task1 import ROOT, artifact_hashes, write_frame
from src.task1_campaign import common_support, kpi_flags
from src.task1_data import attach, cutoff_flags, gap_counts, heldout_embargo, key_flags, parse_timestamp, session_windows, sha256_file, verify_source


class TaskOneTests(unittest.TestCase):
    def test_streaming_hash_and_source_preservation(self):
        archive = ROOT/"Candidate_Package.zip"
        expected = "c57fa7762d14fa5eb26ec8067b4759f950c5844cf649f7bae8b3b6fb8b176396"
        self.assertEqual(sha256_file(archive, 131), hashlib.sha256(archive.read_bytes()).hexdigest())
        before = verify_source(archive, ROOT/"source/Candidate_Package", expected)
        self.assertEqual(len(before), 12)
        self.assertEqual(before, verify_source(archive, ROOT/"source/Candidate_Package", expected))

    def test_tampered_extracted_file_stops_authoritative_read(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"outputs") as folder:
            root = Path(folder)
            extracted = root/"source"/"sample"
            extracted.mkdir(parents=True)
            arc = root/"sample.zip"
            with ZipFile(arc, "x") as package:
                package.writestr("sample/data.csv", "original")
            (extracted/"data.csv").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match archive"):
                verify_source(arc, extracted, sha256_file(arc))

    def test_join_does_not_multiply_or_pick_ambiguous_keys(self):
        left = pd.DataFrame({"key": ["a", "a", "b", "c", None]})
        right = pd.DataFrame({"key": ["a", "b", "b", None], "result": [1, 2, 3, 4]})
        audit = []
        joined = attach(left, right, "key", {"result": "value"}, "test", audit)
        self.assertEqual(len(joined), len(left))
        self.assertEqual(joined.value.dropna().tolist(), [1, 1])
        self.assertEqual(audit[0]["unmatched_left_rows"], 3)
        self.assertEqual(audit[0]["ambiguous_parent_rows"], 2)

    def test_exact_and_conflicting_key_payloads_remain_distinct(self):
        raw = pd.DataFrame({"session": ["a"]*4 + [None], "second": [0,0,1,1,2], "ul": [1,1,2,3,4]})
        flags = key_flags(raw, ["session", "second"])
        self.assertEqual(flags.exact_duplicate_extra.tolist(), [False, True, False, False, False])
        self.assertEqual(flags.candidate_key_duplicate.tolist(), [True, True, True, True, False])
        self.assertEqual(flags.candidate_key_conflict.tolist(), [False, False, True, True, False])
        self.assertEqual(flags.candidate_key_missing.tolist(), [False, False, False, False, True])

    def test_timezone_normalization_agrees_with_explicit_utc(self):
        local = pd.Series(["2026-10-05 00:00:00", "malformed", None])
        utc = pd.Series(["2026-10-04T17:00:00Z"])
        actual = parse_timestamp(local, 7)
        self.assertEqual(actual.iloc[0], parse_timestamp(utc, 7, True).iloc[0])
        self.assertTrue(actual.iloc[1:].isna().all())

    def test_boundary_gaps_and_aborted_session_preservation(self):
        start = pd.Timestamp("2026-10-04T17:00:00Z")
        session = pd.DataFrame({"session_id": ["ab", "held"], "device_type": ["quay_crane"]*2,
                                "tech": ["NR_SA"]*2, "status": ["aborted", "held_out"],
                                "start_utc": [start,start], "end_utc": [start+pd.Timedelta(seconds=4),pd.NaT]})
        sample = pd.DataFrame({"session_id": ["ab"]*4, "ts_utc": [start+pd.Timedelta(seconds=i) for i in (0, 0, 3, 4)],
                               "grid_eligible": [True, False, True, False]})
        self.assertEqual(gap_counts(sample), (1, 2))
        result = session_windows(session, sample, 600).set_index("session_id")
        self.assertEqual(result.loc["ab", "post_abort_unobserved_nominal_seconds"], 596)
        self.assertEqual(result.loc["ab", "missing_within_recorded_seconds"], 2)
        self.assertTrue(result.loc["ab", "link_loss_reported_at_session_level"])
        self.assertFalse(result.loc["held", "availability_session_eligible"])
        self.assertTrue(pd.isna(result.loc["held", "recorded_window_seconds"]))

    def test_field_specific_missingness_and_observed_zero(self):
        data = pd.DataFrame({"tech": ["WIFI6","NR_SA"], "x_m":[1,2], "y_m":[1,2], "rsrp_dbm":[-80,np.nan],
                             "sinr_db":[-1,2], "ul_mbps":[0,1001], "dl_mbps":[5,7],
                             "rtt_ms":[200,35], "owd_ul_ms":[-3,20], "pkt_loss_pct":[1,2]})
        kpi_flags(data, {"ulp_suspect_mbps_above": 500, "rtt_diagnostic_ms_above":150})
        self.assertEqual(data.rsrp_not_validated_for_wifi.tolist(), [True, False])
        self.assertEqual(data.missing_or_nonfinite_rsrp_dbm.tolist(), [False, True])
        self.assertEqual(data.negative_owd.tolist(), [True, False])
        self.assertEqual(data.ul_magnitude_suspect.tolist(), [False, True])
        self.assertEqual(data.observed_zero_ul.tolist(), [True, False])
        self.assertFalse(data.nonpositive_rtt.any())

    def test_cutoff_and_embargo_are_half_open(self):
        anchor = pd.Timestamp("2026-10-05T17:00:00Z")
        h = pd.DataFrame({"anchor_utc":[anchor]*4,
                          "ts_utc":[anchor+pd.Timedelta(seconds=i) for i in (-59,0,1,-60)],
                          "rel_s":[-59,0,0,-60]})
        qc = cutoff_flags(h,60)
        self.assertEqual(qc.future_timestamp.tolist(), [False,False,True,False])
        self.assertEqual(qc.relative_offset_mismatch.tolist(), [False,False,True,False])
        self.assertEqual(qc.outside_history_grid.tolist(), [False,False,False,True])
        windows = pd.DataFrame({"session_id":["held"],"device_id":["A"],"status":["held_out"],"start_utc":[anchor]})
        queries = pd.DataFrame({"session_id":["held"],"anchor_utc":[anchor+pd.Timedelta(seconds=595)]})
        rows = pd.DataFrame({"device_id":["A","A","A","A","B"],
                             "ts_utc":[anchor+pd.Timedelta(seconds=i) for i in (-1,0,605,606,5)]})
        self.assertEqual(heldout_embargo(rows,windows,queries,600,10).tolist(), [False,True,True,False,False])

    def test_common_support_counts_sessions_once_and_keeps_excluded_exposure(self):
        m = pd.DataFrame({
            "device_type": ["quay_crane"]*5, "tech": ["LTE","LTE","NR_SA","NR_SA","LTE"],
            "session_id": ["l","l","n","n","l2"], "device_id": ["C01"]*5,
            "local_date": ["2026-10-05"]*5, "x_band_start_m":[0,300,0,300,600],
            "zone": ["quayside"]*5, "shift_start_hour":[0]*5, "ship_exposure_proxy":["absent"]*5,
            "descriptive_eligible":[True]*5,"fair_comparison_context_eligible":[True]*5,
        })
        policy = dict(min_shared_strata=2, min_sessions_per_arm=1, min_days_per_arm=1, min_observation_share_per_arm=.1)
        matrix,support = common_support(m,policy)
        row = matrix[(matrix.device_type=="quay_crane") & (matrix.tech_a=="LTE") & (matrix.tech_b=="NR_SA") & (matrix.level=="C")].iloc[0]
        self.assertEqual(row.classification, "CONDITIONALLY_COMPARABLE")
        self.assertEqual((row.supported_sessions_a,row.supported_sessions_b), (1,1))
        self.assertEqual((row.supported_observations_a,row.excluded_observations_a), (2,1))
        self.assertEqual(row.unsupported_strata, 1)
        self.assertEqual(int(support.loc[(support.tech_a=="LTE") & (support.tech_b=="NR_SA") & (support.level=="C")].shared.sum()),2)

    def test_generated_csv_and_parquet_are_repeatable(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"outputs") as folder:
            root = Path(folder)
            frame = pd.DataFrame({"value": [0,1,2], "flag": [True, False, True]})
            hashes = []
            for name in ("a","b"):
                target = root/name
                target.mkdir()
                for filename in ("counts.csv","counts.parquet"):
                    write_frame(frame, target/filename)
                hashes.append(artifact_hashes(target))
            self.assertEqual(*hashes)


if __name__ == "__main__":
    unittest.main()
