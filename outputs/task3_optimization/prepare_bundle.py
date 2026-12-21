
"""Prepare the development bundle, score queries, or plot returned results locally."""
from __future__ import annotations

import argparse
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src.task3_models import select_features

FOLDS = ("forward_4", "forward_5", "tree_rounds_before_4", "tree_rounds_before_5",
         "tree_rounds_before_6", "deployment_development")
SETS = ("full", "throughput", "long_30_to_60")
SUBMISSION = ROOT / "deliverables/pqos_predictions.csv"
CANDIDATE = HERE / "candidate_predictions.csv"
TRAINING = HERE / "colab_training_bundle.zip"
MANIFEST = "outputs/task3/artifact_manifest.csv"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def protected():
    with (ROOT/MANIFEST).open(encoding="utf-8", newline="") as handle:
        entries = {row["path"]: row["sha256"] for row in csv.DictReader(handle)}
    extras = [MANIFEST, "scripts/verify_task3.py", "docs/TASK3_FINAL_VERIFICATION.md",
              *[f"outputs/task3/{name}.csv" for name in ("fixed_fpr_comparison", "ablation_verification", "event_metric_reconciliation")],
              *[p.relative_to(ROOT).as_posix() for p in sorted((ROOT/"deliverables").glob("TEMIX_COMPETITION_PROPOSAL.*"))]]
    for name in extras:
        entries[name] = sha(ROOT/name)
    for name, checksum in entries.items():
        path = ROOT/name
        if not path.resolve().is_relative_to(ROOT) or sha(path) != checksum:
            raise ValueError(f"Protected baseline hash differs: {name}")
    return entries


def package(snapshot):
    data = ROOT/"data/task3"
    out = ROOT/"outputs/task3"
    plan = pd.read_parquet(data/"fold_assignments.parquet")
    plan = plan.loc[plan.fold.isin(FOLDS) & ~plan.role.str.startswith("purged")
                    & plan.role.ne("temporal_evaluation")].copy()
    indices = pd.Index(sorted(plan.anchor_id.unique()), name="anchor_id")
    mapping = pd.Series(range(len(indices)), index=indices)
    x = pd.read_parquet(data/"development_features.parquet").set_index("anchor_id").loc[indices]
    y = pd.read_parquet(data/"development_labels.parquet").set_index("anchor_id").loc[indices].copy()
    if not x.index.equals(y.index) or not len(indices) or y.session_status.eq("held_out").any():
        raise ValueError("Invalid development cohort")
    cols = pd.read_csv(out/"feature_registry.csv")
    features = {key: select_features(cols, "M2", key) for key in SETS}
    if features["full"] != list(x.columns):
        raise ValueError("Feature fingerprint differs from the exact existing registry")
    lock = json.loads((ROOT/"outputs/task3/final_model_selection.json").read_text(encoding="utf-8"))
    if lock["model"] != "M2" or lock["features"] != features["full"]:
        raise ValueError("Locked baseline identity differs")
    snapshot_plan = pd.read_csv(out/"fold_summary.csv", dtype={"start_local":"str","end_local":"str"})
    events = pd.read_parquet(data/"event_registry.parquet")
    roster = pd.read_parquet(ROOT/"data/audited/audited_sessions.parquet",
                             columns=["session_id","status","start_utc","end_utc"])
    roster = roster.loc[roster.status.isin(("completed","aborted"))].set_index("session_id")
    scope = []
    for role, fold in (("validation","forward_4"),("validation","forward_5"),("operating","deployment_development")):
        bounds = snapshot_plan.loc[snapshot_plan.fold.eq(fold)&snapshot_plan.role.eq(role)].iloc[0]
        start = pd.Timestamp(bounds.start_local, tz="UTC") - pd.Timedelta(hours=7)
        end = pd.Timestamp(bounds.end_local, tz="UTC") + pd.Timedelta(hours=17)
        sessions = roster.index[roster.start_utc.ge(start) & roster.end_utc.le(end)]
        eligible = events.loc[events.session_id.isin(sessions),
                              ["event_id","record_type","left_censored","onset_utc","session_id","device_id","timing_category"]].copy()
        scope.append(eligible.assign(fold=fold))
    events = pd.concat(scope, ignore_index=True)
    # Keep link/episode grouping and time differences without exposing original identifiers or calendar dates.
    session_ids = sorted(set(y.session_id) | set(events.session_id))
    device_ids = sorted(set(y.device_id) | set(events.device_id))
    event_ids = sorted(set(y.episode_id.dropna()) | set(events.event_id))
    sessions = {key:f"S{i:04d}" for i,key in enumerate(session_ids)}
    devices = {key:f"D{i:02d}" for i,key in enumerate(device_ids)}
    episodes = {key:f"E{i:04d}" for i,key in enumerate(event_ids)}
    offset = y.ts_utc.min().floor("D") - pd.Timestamp("2000-01-01", tz="UTC")
    y = y[["session_id","device_id","ts_utc","history_start_utc","label_end_utc","binary_target",
           "episode_id","first_observed_failure_lead_s"]].copy()
    for frame in (y,events):
        frame["session_id"] = frame.session_id.map(sessions)
        frame["device_id"] = frame.device_id.map(devices)
    y["episode_id"] = y.episode_id.map(episodes)
    for field in ("ts_utc","history_start_utc","label_end_utc"):
        y[field] -= offset
    events["event_id"] = events.event_id.map(episodes)
    events["onset_utc"] = pd.to_datetime(events.onset_utc, utc=True) - offset
    events["left_censored"] = events.left_censored.fillna(False).astype(bool)
    events["local_date"] = events.onset_utc.dt.date.astype("string")
    y.index = mapping.loc[y.index].to_numpy()
    x.index = y.index
    y.index.name = x.index.name = "anchor_id"
    plan["anchor_id"] = plan.anchor_id.map(mapping)
    verify_splits(y, plan)
    for fold, role in (("forward_4","validation"),("forward_5","validation"),("deployment_development","operating")):
        keys = plan.loc[plan.fold.eq(fold)&plan.role.eq(role),"anchor_id"]
        target_events = set(y.loc[keys].episode_id.dropna())
        if not target_events <= set(events.loc[events.fold.eq(fold),"event_id"]):
            raise ValueError(f"Event scope is incomplete: {fold}")
    data_files = {"features.parquet": x.reset_index(), "labels.parquet": y.reset_index(),
                  "folds.parquet": plan[["fold","role","anchor_id"]], "events.parquet": events}
    config = {
        "feature_sets":features, "seed":int(lock["seed"]), "locked_config":lock["hyperparameters"],
        "locked_thresholds":lock["cutoff"], "locked_baseline_sha256":snapshot["deliverables/task3_model.joblib"],
        "official_predictions_sha256":snapshot["deliverables/pqos_predictions.csv"],
        "budget_seconds":14400, "trials":{"M4":240,"M3":40,"M2":20},
        "seeds":{"M4":500,"M3":300,"M2":3}, "final_seed":int(lock["seed"]) + 90000,
        "redundancy_after_seeds":20, "earliest_deadline_reporting_at_trials":20,
        "evaluation_period_excluded":"previously inspected 2026-10-12 through 2026-10-14",
        "phase":"development_only"
    }
    payload = {n: df.to_parquet(index=False, compression="zstd") for n,df in data_files.items()}
    payload.update({"run_colab.py":(HERE/"run_colab.py").read_bytes(),
                    "task3_eval.py":(ROOT/"src/task3_eval.py").read_bytes(),
                    "requirements-colab.txt":(HERE/"requirements-colab.txt").read_bytes(),
                    "protocol.json": (json.dumps(config, sort_keys=True, indent=2)+"\n").encode()})
    payload["SHA256SUMS.json"] = (json.dumps({k:hashlib.sha256(v).hexdigest() for k,v in payload.items()},
                                            sort_keys=True, indent=2)+"\n").encode()
    output = BytesIO()
    with ZipFile(output, "w") as z:
        for name, content in sorted(payload.items()):
            z.writestr(ZipInfo(name, (2026,1,1,0,0,0)), content, compress_type=ZIP_DEFLATED)
    return output.getvalue(), {name:len(df) for name,df in data_files.items()}


def verify_splits(y, plan):
    if plan.duplicated(["fold","anchor_id"]).any():
        raise ValueError("An anchor crosses roles in a fold")
    role_order = ("fit","early_stop","calibration","operating","validation")
    for fold, exhibit in plan.groupby("fold"):
        groups = [y.loc[exhibit.loc[exhibit.role.eq(role),"anchor_id"]]
                  for role in role_order if exhibit.role.eq(role).any()]
        for i, early in enumerate(groups):
            if early.binary_target.dropna().nunique() != 2:
                raise ValueError(f"Training/evaluation role missing a labelled class: {fold}")
            for late in groups[i+1:]:
                if set(early.session_id) & set(late.session_id) or early.label_end_utc.max() >= late.history_start_utc.min():
                    raise ValueError(f"Session or available-information boundaries cross in {fold}")


def infer(returned):
    """Score the official matrix locally, after verifying the authorized returned model receipt."""
    import joblib
    import numpy as np
    modelpath = returned/"candidate_model.joblib"
    receipt = json.loads((returned/"best_params.json").read_text(encoding="utf-8"))
    if receipt["candidate_sha256"] != sha(modelpath) or receipt["training_bundle_sha256"] != sha(TRAINING):
        raise ValueError("Returned model bundle or lineage hash mismatch")
    bundle = joblib.load(modelpath)  # Use only authenticated run outputs from the authorized account.
    if bundle["protocol_hash"] != receipt["protocol_sha256"] or bundle["final_seed"] != receipt["final_seed"]:
        raise ValueError("Returned model differs from the candidate selection receipt")
    features = pd.read_parquet(ROOT/"data/task3/heldout_features.parquet")
    expected = pd.read_csv(ROOT/"source/Candidate_Package/Part1_5G_Smart_Port/pqos_queries.csv")["query_id"]
    quality = pd.read_csv(ROOT/"outputs/task3/heldout_query_validation.csv")
    expected_ids = expected.astype("string[python]")
    feature_ids = features.query_id.astype("string[python]")
    quality_ids = quality.query_id.astype("string[python]")
    if (len(expected_ids) != 3455 or expected_ids.isna().any() or not expected_ids.is_unique
            or not expected_ids.equals(feature_ids) or not expected_ids.equals(quality_ids)
            or not quality.valid.eq(True).fillna(False).all()):
        raise ValueError("Official query scope or source order differs")
    columns = bundle["features"]
    x = bundle["preprocessor"].transform(features[columns].to_numpy(dtype=np.float32))
    if bundle["family"] == "M4":
        bundle["model"].set_params(device="cpu")
    raw = bundle["model"].predict_proba(x)[:,1]
    if bundle["calibration"] is not None:
        from scipy.special import logit
        p = bundle["calibration"].predict_proba(logit(np.clip(raw,1e-8,1-1e-8)).reshape(-1,1))[:,1]
    else:
        p = raw
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or len(p) != 3455:
        raise ValueError("Candidate probabilities violate the submission contract")
    result = pd.DataFrame({"query_id":expected,"p_drop":p}).to_csv(index=False,lineterminator="\n",float_format="%.12f")
    CANDIDATE.write_text(result,encoding="utf-8",newline="\n")
    print("Verified candidate output:", len(p), "queries; SHA256", sha(CANDIDATE))


def render_diagnostics(returned):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    trials = pd.read_csv(returned/"optimization_trials.csv").drop_duplicates(["model", "trial"])
    completed = trials.loc[trials.state.eq("COMPLETE")]
    seeds = pd.read_csv(returned/"seed_results.csv")
    seed_ap = seeds.groupby(["model", "seed"]).average_precision.mean()
    comparison = pd.read_csv(returned/"model_comparison.csv")
    folds = ("forward_4", "forward_5")
    families = ("M1", "M2_LOCKED", "M2", "M3", "M4")
    colors = dict(zip(families, ("#62727b", "#a64c2b", "#1b6d53", "#8866a5", "#2058a2")))
    names = dict(zip(families, ("Engineering", "Locked Logistic", "Tuned Logistic", "LightGBM", "XGBoost")))
    fig = plt.figure(figsize=(14, 7.5), layout="constrained")
    grid = fig.add_gridspec(2, 3)
    history, association, variation = [fig.add_subplot(grid[0, i]) for i in range(3)]
    temporal = fig.add_subplot(grid[1, 0])
    recall = fig.add_subplot(grid[1, 1:])
    for model in ("M2", "M3", "M4"):
        done = completed.loc[completed.model.eq(model)]
        history.plot(done.trial, done.value, color=colors[model], label=names[model], linewidth=1.2)
    history.set(title="Optuna history for completed trials", xlabel="Trial within model family", ylabel="Mean AP")
    history.legend(fontsize=8, loc="lower right")

    xgb = completed.loc[completed.model.eq("M4")]
    values = pd.DataFrame(xgb.params.map(json.loads).tolist(), index=xgb.index).select_dtypes("number")
    ranks = values.corrwith(xgb.value, method="spearman").abs().dropna().nlargest(7).sort_values()
    association.barh(ranks.index, ranks.values, color=colors["M4"])
    association.set(title=f"XGBoost parameter association (n={len(xgb)})", xlabel="Absolute trial-level Spearman correlation")
    variation.boxplot([seed_ap.loc[m] for m in ("M2", "M3", "M4")],
                      tick_labels=[f"{names[m]}\nn={len(seed_ap.loc[m])}" for m in ("M2", "M3", "M4")])
    variation.set(title="Seed variation on the same two folds", ylabel="Mean AP")

    for model in families:
        metrics = comparison.loc[comparison.model.eq(model) & comparison.fold.isin(folds)].set_index("fold").loc[list(folds)]
        temporal.plot(list(folds), metrics.average_precision, "o-", color=colors[model])
        for fold, linestyle, marker in zip(folds, ("-", "--"), ("o", "^")):
            row = metrics.loc[fold]
            recall.plot([row[f"fpr_{cap}"] for cap in (1, 5, 10)],
                        [row[f"recall_{cap}"] for cap in (1, 5, 10)],
                        color=colors[model], linestyle=linestyle, marker=marker, markersize=4,
                        label=names[model] if fold == folds[0] else None)
    temporal.set(title="AP across temporal folds", ylabel="AP")
    recall.set(title="Retrospective recall at 1%, 5% and 10% FPR budgets",
               xlabel="Achieved FPR (solid: forward_4, dashed: forward_5)", ylabel="Recall", ylim=(0, 0.85))
    recall.xaxis.set_major_formatter(PercentFormatter(1))
    recall.yaxis.set_major_formatter(PercentFormatter(1))
    recall.legend(fontsize=8, ncols=2, loc="lower right")
    fig.savefig(returned/"optimization_diagnostics.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inference-from-authorized-return", type=Path, help="Use only a trusted local copy of the completed authorized run")
    mode.add_argument("--render-returned-diagnostics", type=Path, help="Render local diagnostics from verified result tables")
    args = parser.parse_args()
    if args.render_returned_diagnostics:
        render_diagnostics(args.render_returned_diagnostics)
        return
    before = protected()
    if args.inference_from_authorized_return:
        infer(args.inference_from_authorized_return)
    else:
        blob, counts = package(before)
        independent, _ = package(before)
        if blob != independent or protected() != before:
            raise ValueError("Bundle generation is not deterministic or protected artifacts changed")
        TRAINING.write_bytes(blob)
        print(json.dumps({"rows":counts, "bundle_sha256":sha(TRAINING), "bytes":len(blob)},sort_keys=True))
    if protected() != before:
        raise ValueError("Protected artifacts changed")
    print("Protected paths verified:", len(before))


if __name__ == "__main__":
    main()
