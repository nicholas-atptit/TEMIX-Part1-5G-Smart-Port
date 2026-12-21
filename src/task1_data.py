"""Task 1 input contracts, cardinality checks and session reconciliation."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


PART = "Part1_5G_Smart_Port"
KPI = "x_m y_m rsrp_dbm sinr_db ul_mbps dl_mbps rtt_ms owd_ul_ms pkt_loss_pct".split()
TECH = ("LTE", "NR_NSA", "NR_SA", "WIFI6")
DEVICE_TYPES = ("agv", "quay_crane", "yard_crane")
STATUS = ("completed", "aborted", "held_out")
SCHEMA = {
    "devices.csv": ("device_id device_type use_case", "device_id", "", "", "Probe roster", "Reference"),
    "requirements.csv": ("device_type ul_min_mbps ul_availability_pct rtt_max_ms rtt_percentile", "device_type",
                         "ul_min_mbps ul_availability_pct rtt_max_ms rtt_percentile", "",
                         "Device-type targets", "Task 2 tail level only in Task 1"),
    "sites.csv": ("site_id kind x_m y_m", "site_id", "x_m y_m", "", "Site geometry", "AP-level join requires a specific AP identifier"),
    "sessions.csv": ("session_id device_id tech start_local end_local status", "session_id", "", "start_local end_local",
                     "Session roster", "Held-out outcome and end time unavailable"),
    "measurements.csv.gz": ("session_id ts_local device_id tech serving " + " ".join(KPI), "session_id ts_local",
                            " ".join(KPI), "ts_local", "Campaign samples", "Campaign only, deduplicate at analytical read"),
    "ship_calls.csv": ("call_id berth_start_utc berth_end_utc quay_x_from_m quay_x_to_m loa_m air_draft_m", "call_id",
                       "quay_x_from_m quay_x_to_m loa_m air_draft_m", "berth_start_utc berth_end_utc",
                       "Berthing schedule", "Retrospective proxy, availability at inference unverified"),
    "pqos_queries.csv": ("query_id device_id session_id t_query_local", "query_id", "", "t_query_local",
                         "Held-out query anchors", "Inference only"),
    "pqos_history.csv.gz": ("query_id rel_s ts_local device_id tech serving " + " ".join(KPI), "query_id rel_s",
                            "rel_s " + " ".join(KPI), "ts_local", "Held-out feature history", "Inference only, overlapping windows"),
}
FK = {
    "sessions.csv": "device_id -> devices",
    "measurements.csv.gz": "session_id -> sessions; device_id -> devices; serving -> sites for cellular",
    "devices.csv": "device_type -> requirements",
    "pqos_queries.csv": "session_id -> sessions; device_id -> devices",
    "pqos_history.csv.gz": "query_id -> queries; device_id -> devices; serving -> sites",
}
CATEGORIES = {
    "tech": TECH, "device_type": DEVICE_TYPES, "status": STATUS,
    "kind": ("Wi-Fi 6 private", "public macro (LTE B3 + NR n78)"),
}
UNITS = dict.fromkeys(("x_m", "y_m", "quay_x_from_m", "quay_x_to_m", "loa_m", "air_draft_m"), "m")
UNITS.update(dict.fromkeys(("ul_mbps", "dl_mbps", "ul_min_mbps"), "Mbps"))
UNITS.update(dict.fromkeys(("pkt_loss_pct", "ul_availability_pct", "rtt_percentile"), "percent scale 0–100"))
UNITS.update(dict.fromkeys(("rtt_ms", "owd_ul_ms", "rtt_max_ms"), "ms"))
UNITS.update(rsrp_dbm="dBm (cellular)", sinr_db="dB", rel_s="seconds")


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Streaming Research Executor primitive. See the Phase 1 reuse ledger."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_source(archive: Path, extracted: Path, expected: str) -> list[dict]:
    """Validate the immutable archive and every extracted file before parsing."""
    if sha256_file(archive) != expected:
        raise ValueError("Candidate archive SHA-256 does not match the Phase 0 receipt")
    receipts = []
    with ZipFile(archive) as package:
        members = [item for item in package.infolist() if not item.is_dir()]
        root = extracted.parent
        if (len(members) != len({item.filename for item in members})
                or {item.filename for item in members}
                != {path.relative_to(root).as_posix() for path in extracted.rglob("*") if path.is_file()}):
            raise ValueError("Extracted source inventory does not match archive membership")
        for item in members:
            file = root / item.filename
            digest = sha256_file(file)
            if digest != hashlib.sha256(package.read(item)).hexdigest():
                raise ValueError(f"Extracted file does not match archive: {item.filename}")
            receipts.append(dict(filename=file.relative_to(extracted).as_posix(), sha256=digest,
                                 bytes=file.stat().st_size, zip_member_bytes=item.compress_size))
    return receipts


def parse_timestamp(raw: pd.Series, offset: int, is_utc: bool = False) -> pd.Series:
    """Use strict package encodings; normalize local wall times only once."""
    if is_utc:
        return pd.to_datetime(raw, format="%Y-%m-%dT%H:%M:%SZ", errors="coerce", utc=True)
    parsed = pd.to_datetime(raw, format="%Y-%m-%d %H:%M:%S", errors="coerce", utc=True)
    return parsed - pd.Timedelta(hours=offset)


def key_flags(raw: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Separate extra identical rows from multiple distinct payloads at one key."""
    extra = raw.duplicated()
    missing = raw[keys].isna().any(axis=1)
    unique_payload_keys = raw.loc[~extra & ~missing, keys]
    conflict_keys = unique_payload_keys.loc[unique_payload_keys.duplicated(), keys].drop_duplicates()
    return pd.DataFrame({
        "exact_duplicate_extra": extra,
        "candidate_key_duplicate": raw.duplicated(keys, keep=False),
        "candidate_key_conflict": pd.MultiIndex.from_frame(raw[keys]).isin(pd.MultiIndex.from_frame(conflict_keys)),
        "candidate_key_missing": missing,
    }, index=raw.index)


def read_datasets(root: Path, receipts: list[dict], offset: int):
    """Read strings before parsing so duplicates and original times are auditable."""
    frames, inventory, schema = {}, [], []
    receipt_by_name = {row["filename"]: row for row in receipts}
    for name, (columns, key, numbers, time, purpose, scope) in SCHEMA.items():
        columns, key, numbers, time = (part.split() for part in (columns, key, numbers, time))
        path = root / PART / name
        raw = pd.read_csv(path, dtype="string", keep_default_na=False, na_values=[""])
        if list(raw.columns) != columns:
            raise ValueError(f"{name}: columns differ from the Phase 0 observed contract")
        frame = raw.copy()
        time_ranges, missing, entity_counts = {}, {}, {}
        for col in columns:
            timezone = "UTC" if col in time and col.endswith("_utc") else ""
            if col in time and not timezone:
                timezone = f"UTC{offset:+03d}:00"
                if name.startswith("pqos_"):
                    timezone += " assumed, checked against offsets and session bounds"
            if col in numbers:
                parsed = pd.to_numeric(raw[col], errors="coerce")
                if col == "rel_s":
                    parsed = parsed.where(parsed.mod(1).eq(0)).astype("Int64")
                frame[col] = parsed
                failures = (raw[col].notna() & (parsed.isna() | ~np.isfinite(parsed))).sum()
                validity = "numeric parse and finite"
            elif col in time:
                parsed = parse_timestamp(raw[col], offset, col.endswith("_utc"))
                frame[col + "_normalized"] = parsed
                failures = (raw[col].notna() & parsed.isna()).sum()
                time_ranges[col] = [str(parsed.min()), str(parsed.max())]
                validity = "timestamp parse"
            else:
                parsed = raw[col]
                failures = (raw[col].notna() & ~raw[col].isin(CATEGORIES[col])).sum() if col in CATEGORIES else 0
                validity = "category membership" if col in CATEGORIES else "original text"
            nulls = int(raw[col].isna().sum())
            missing[col] = nulls
            if col.endswith("_id") or col in ("tech", "device_type", "serving", "status", "kind"):
                entity_counts[col] = int(raw[col].nunique())
            schema.append(dict(dataset=name, column=col, key_component=col in key,
                               parsed_dtype=str(parsed.dtype), units=UNITS.get(col, ""),
                               timestamp_timezone=timezone, raw_missing=nulls, invalid_values=int(failures),
                               validation=validity, category_values="|".join(CATEGORIES.get(col, ())),
                               source_discrepancy=("Present in physical header, omitted from brief's KPI column list"
                                                   if name == "measurements.csv.gz" and col == "session_id" else "")))
        frame["source_row"] = np.arange(1, len(raw) + 1)
        frame = frame.join(key_flags(raw, key))
        frames[name] = frame
        receipt = receipt_by_name[f"{PART}/{name}"]
        decoded_size = receipt["bytes"]
        if name.endswith(".gz"):
            with gzip.open(path, "rb") as handle:
                decoded_size = sum(iter(lambda: len(handle.read(1024 * 1024)), 0))
        inventory.append(dict(**receipt, uncompressed_bytes=decoded_size, row_count=len(raw), column_count=len(columns),
                              header="|".join(columns), candidate_key="|".join(key),
                              key_contract="candidate sample key" if name.endswith(".gz") else "intended primary key",
                              key_observed_unique=not (frame["candidate_key_duplicate"] | frame["candidate_key_missing"]).any(),
                              foreign_keys=FK.get(name, ""), utc_timestamp_ranges=json.dumps(time_ranges),
                              missing_by_field=json.dumps(missing), distinct_entities=json.dumps(entity_counts),
                              purpose=purpose, downstream_usage=scope))
    return frames, pd.DataFrame(inventory), pd.DataFrame(schema)


def structure_checks(frames: dict) -> pd.DataFrame:
    rows = []
    for name, frame in frames.items():
        keys = SCHEMA[name][1].split()
        counts = {
            "exact_duplicate_extra_rows": int(frame.exact_duplicate_extra.sum()),
            "duplicate_key_participant_rows": int(frame.candidate_key_duplicate.sum()),
            "duplicate_key_distinct_keys": len(frame.loc[frame.candidate_key_duplicate, keys].drop_duplicates()),
            "conflicting_key_participant_rows": int(frame.candidate_key_conflict.sum()),
            "conflicting_distinct_keys": len(frame.loc[frame.candidate_key_conflict, keys].drop_duplicates()),
            "missing_candidate_key_rows": int(frame.candidate_key_missing.sum()),
        }
        counts.update({f"missing_identifier_{col}": int(frame[col].isna().sum())
                       for col in SCHEMA[name][0].split() if col.endswith("_id")})
        rows.extend(dict(dataset=name, check=check, affected_count=count,
                         denominator=len(frame), grain="keys" if check.endswith("distinct_keys") else "rows")
                    for check, count in counts.items())
    return pd.DataFrame(rows)


def attach(left: pd.DataFrame, right: pd.DataFrame, key: str, columns: dict, name: str, audits: list):
    """Attach only unambiguous lookup keys and account for attempted joins."""
    unique = right[key].notna() & ~right[key].duplicated(keep=False)
    lookup = right.loc[unique, [key, *columns]].rename(columns=columns)
    missing = ~left[key].isin(lookup[key])
    out = left.merge(lookup, on=key, how="left", validate="many_to_one", sort=False)
    audits.append(dict(join=name, key=key, expectation="many_to_one left", left_rows=len(left),
                       right_rows=len(right), usable_right_rows=len(lookup), output_rows=len(out),
                       unmatched_left_rows=int(missing.sum()), unmatched_left_distinct_keys=left.loc[missing, key].nunique(),
                       unmatched_key_examples="|".join(sorted(left.loc[missing, key].dropna().unique())[:8]),
                       ambiguous_parent_rows=int((right[key].notna() & ~unique).sum()),
                       extra_rows=len(out) - len(left)))
    return out


def session_windows(sessions: pd.DataFrame, samples: pd.DataFrame, nominal_seconds: int) -> pd.DataFrame:
    """Reconcile the declared half-open grid, preserving aborted and held-out states."""
    occupied = samples.loc[samples.grid_eligible].sort_values(["session_id", "ts_utc"])
    step = occupied.groupby("session_id")["ts_utc"].diff().dt.total_seconds()
    occupied = occupied.assign(gap_seconds=step.sub(1).clip(lower=0).fillna(0))
    counts = occupied.groupby("session_id").agg(
        observed_sample_seconds=("ts_utc", "size"), first_observed_utc=("ts_utc", "min"),
        last_observed_utc=("ts_utc", "max"), interior_missing_seconds=("gap_seconds", "sum"))
    out = sessions.join(counts, on="session_id", validate="one_to_one")
    out["observed_sample_seconds"] = out.observed_sample_seconds.fillna(0).astype("int64")
    out["recorded_window_seconds"] = (out.end_utc - out.start_utc).dt.total_seconds().astype("Int64")
    out["nominal_session_seconds_assumption"] = nominal_seconds
    held = out.status.eq("held_out")
    bounded = ~held & out.recorded_window_seconds.gt(0).fillna(False)
    out["leading_missing_seconds"] = (out.first_observed_utc - out.start_utc).dt.total_seconds().clip(lower=0).astype("Int64")
    out["trailing_missing_seconds"] = (out.end_utc - out.last_observed_utc).dt.total_seconds().sub(1).clip(lower=0).astype("Int64")
    out["interior_missing_seconds"] = out.interior_missing_seconds.astype("Int64")
    out["missing_within_recorded_seconds"] = (out.recorded_window_seconds - out.observed_sample_seconds).where(bounded)
    out["whole_window_missing_seconds"] = out.recorded_window_seconds.where(bounded & out.observed_sample_seconds.eq(0), 0).where(bounded)
    out["post_abort_unobserved_nominal_seconds"] = (nominal_seconds - out.recorded_window_seconds).clip(lower=0).where(out.status.eq("aborted"))
    out["link_loss_reported_at_session_level"] = out.status.eq("aborted")
    out["availability_session_eligible"] = bounded & out.device_type.notna() & out.tech.isin(TECH)
    return out


def cutoff_flags(history: pd.DataFrame, window_seconds: int) -> pd.DataFrame:
    """Adapt H5 availability checks to a query-anchored one-second history grid."""
    actual_offset = (history.ts_utc - history.anchor_utc).dt.total_seconds()
    return pd.DataFrame({
        "future_timestamp": history.ts_utc.gt(history.anchor_utc),
        "relative_offset_mismatch": actual_offset.ne(history.rel_s).fillna(True),
        "outside_history_grid": ~history.rel_s.between(1 - window_seconds, 0).fillna(False),
        "missing_cutoff_timestamp": history.ts_utc.isna() | history.anchor_utc.isna(),
    }, index=history.index)


def heldout_embargo(samples: pd.DataFrame, sessions: pd.DataFrame, queries: pd.DataFrame, nominal: int, horizon: int) -> pd.Series:
    """Exclude same-device records in a conservative held-out time envelope."""
    last = queries.groupby("session_id")["anchor_utc"].max() + pd.Timedelta(seconds=horizon + 1)
    held = sessions.loc[sessions.status.eq("held_out"), ["session_id", "device_id", "start_utc"]].copy()
    held["end_exclusive"] = pd.concat([held.start_utc + pd.Timedelta(seconds=nominal), held.session_id.map(last)], axis=1).max(axis=1)
    blocked = pd.Series(False, index=samples.index)
    for device, windows in held.groupby("device_id"):
        rows = samples.loc[samples.device_id.eq(device)]
        times = rows.ts_utc.dropna().sort_values()
        if times.empty:
            continue
        starts = times.searchsorted(windows.start_utc, side="left")
        ends = times.searchsorted(windows.end_exclusive, side="left")
        transitions = np.zeros(len(times) + 1, dtype=int)
        np.add.at(transitions, starts, 1)
        np.add.at(transitions, ends, -1)
        blocked.loc[times.index] = transitions.cumsum()[:-1] > 0
    return blocked


def gap_counts(samples: pd.DataFrame) -> tuple[int, int]:
    ordered = samples.loc[samples.grid_eligible].sort_values(["session_id", "ts_utc"])
    delta = ordered.groupby("session_id")["ts_utc"].diff().dt.total_seconds()
    return int(delta.gt(1).sum()), int(delta.sub(1).clip(lower=0).sum())
