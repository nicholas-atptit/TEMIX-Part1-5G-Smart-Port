"""Integration checks against artifacts produced by scripts/run_task1.py."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/task1"
DATA = ROOT/"data/audited"


class PublishedAuditTests(unittest.TestCase):
    def test_manifest_matches_published_bytes(self):
        with (OUT/"artifact_manifest.csv").open(encoding="utf-8", newline="") as handle:
            records = list(csv.DictReader(handle))
        self.assertEqual(len(records), len({row["path"] for row in records}))
        for row in records:
            file = ROOT/row["path"]
            data = file.read_bytes()
            self.assertEqual(len(data), int(row["bytes"]), row["path"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"], row["path"])

    def test_published_layer_reconciles_and_keeps_holdout_separate(self):
        m = pd.read_parquet(DATA/"audited_measurements.parquet")
        s = pd.read_parquet(DATA/"audited_sessions.parquet")
        flags = pd.read_parquet(DATA/"analysis_eligibility.parquet")
        self.assertFalse(m.source_row.duplicated().any())
        self.assertFalse(s.session_id.duplicated().any())
        self.assertFalse(flags[["source_dataset", "source_row"]].duplicated().any())
        self.assertFalse(m.loc[m.grid_eligible].duplicated(["session_id", "ts_utc"]).any())
        self.assertEqual(int(m.grid_eligible.sum()), int(s.observed_sample_seconds.sum()))
        self.assertEqual(len(m), int(m.grid_eligible.sum()+m.exact_duplicate_extra.sum()))
        self.assertEqual(int(s.status.eq("aborted").sum()), 35)
        self.assertTrue(s.loc[s.status.eq("held_out"), "end_utc"].isna().all())
        campaign, queries, histories = (flags.loc[flags.record_kind.eq(grain)]
                                        for grain in ("measurement", "query", "query_history"))
        self.assertEqual(len(queries), 3455)
        self.assertTrue(queries.heldout_inference_eligible.all())
        self.assertFalse(campaign.heldout_inference_eligible.any())
        self.assertFalse(bool((campaign.pqos_development_sample_eligible & campaign.heldout_device_time_embargo).any()))
        self.assertTrue(histories.pqos_history_sample_eligible.all())
        self.assertTrue(set(queries.session_id).isdisjoint(campaign.session_id))
        self.assertEqual(len(histories), 60*len(queries))

    def test_all_common_support_rows_against_independent_key_intersection(self):
        columns = ["device_type", "tech", "session_id", "device_id", "local_date", "x_band_start_m",
                   "zone", "shift_start_hour", "ship_exposure_proxy", "fair_comparison_context_eligible"]
        frame = pd.read_parquet(DATA/"audited_measurements.parquet", columns=columns)
        counters = defaultdict(Counter)
        footprints = defaultdict(set)
        for row in frame.loc[frame.fair_comparison_context_eligible].itertuples(index=False):
            coarse = row.zone, row.shift_start_hour, row.ship_exposure_proxy
            fine = row.device_id, row.local_date, row.x_band_start_m, *coarse
            for level, stratum in (("B", coarse), ("C", fine)):
                arm = row.device_type, row.tech, level
                counters[arm][stratum] += 1
                footprints[arm + (stratum,)].add(row.session_id)
        matrix = pd.read_csv(OUT/"comparability_matrix.csv")
        assessed = 0
        for row in matrix.loc[matrix.level.ne("A")].itertuples(index=False):
            left = row.device_type, row.tech_a, row.level
            right = row.device_type, row.tech_b, row.level
            shared = set(counters[left]) & set(counters[right])
            self.assertEqual(len(shared), row.shared_strata)
            self.assertEqual(len(set(counters[left]) | set(counters[right])) - len(shared), row.unsupported_strata)
            for arm, expected_rows, expected_sessions in ((left, row.supported_observations_a, row.supported_sessions_a),
                                                          (right, row.supported_observations_b, row.supported_sessions_b)):
                self.assertEqual(sum(counters[arm][key] for key in shared), expected_rows)
                self.assertEqual(len(set().union(*(footprints[arm + (key,)] for key in shared))), expected_sessions)
            assessed += 1
        self.assertEqual(assessed, 36)


if __name__ == "__main__":
    unittest.main()
