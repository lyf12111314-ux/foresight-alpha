"""Freeze a local experimental prediction package from verified annual counts."""

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import date, datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from scripts import build_v12_tech_panel as source
from scripts import run_v12_tech_benchmark as benchmark
from scripts import run_v12_window_query_followup as followup


PILOT_ORIGIN = 2025
STANDARD_ORIGIN = 2026
FORECAST_HORIZON = 3
REGISTERED = {
    (PILOT_ORIGIN, FORECAST_HORIZON): 2028,
    (STANDARD_ORIGIN, FORECAST_HORIZON): 2029,
}


def availability_window(year):
    """Half-open UTC window after six calendar months of indexing."""
    start = date(year + 1, 7, 1)
    return start, start + timedelta(days=7)


def issue_window(origin, mode):
    if (origin, mode) == (PILOT_ORIGIN, "DELAYED_ORIGIN_PILOT"):
        return date(2026, 12, 2), date(2026, 12, 3)
    if (origin, mode) == (STANDARD_ORIGIN, "STANDARD_PROSPECTIVE"):
        return availability_window(origin)
    raise ValueError("Origin and mode are outside the registered forecast batches")


def require_issue_window(origin, mode, timestamp):
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("Issue timestamps must include an explicit timezone")
    start, end = issue_window(origin, mode)
    if not start <= timestamp.astimezone(timezone.utc).date() < end:
        raise ValueError(f"Freeze is outside the registered UTC issue window [{start}, {end})")


def forecast(counts, origin, horizons):
    years = tuple(range(followup.YEARS[0], origin + 1))
    if set(counts.topic) != set(source.TOPICS):
        raise ValueError("Incomplete fixed topic pool")
    if set(counts.year) != set(years):
        raise ValueError("Annual counts must stop exactly at the prediction origin")
    panel = benchmark.build_panel(counts, years=years)
    features, inputs, predictions, folds = [], [], [], []
    for horizon in horizons:
        train, _ = benchmark.split(panel, origin, horizon)
        test = panel[(panel.origin == origin) & (panel.horizon == horizon)]
        if len(train) < 5 or len(test) != len(source.TOPICS) or test.actual.notna().any():
            raise ValueError("Incomplete training or invalid forecast inputs")
        estimates, splitting_trees = benchmark.fit_fold(train, test, horizon)
        folds.append({
            "horizon": horizon, "training_rows": len(train),
            "latest_training_target_year": int(train.target_year.max()),
            "lightgbm_splitting_trees": splitting_trees,
        })
        features.append(test)
        inputs.append(train)
        keys = ["topic", "cohort", "origin", "horizon", "target_year", "base_count"]
        for model, values in estimates.items():
            predictions.append(test[keys].assign(
                model=model, prediction_log_growth=values,
                target_status="NOT_MATURED", model_stage="EXPERIMENTAL",
            ))
    return pd.concat(predictions), pd.concat(features), pd.concat(inputs), folds


def capture_counts(output, origin):
    collector = followup.openalex_collector(output / "raw")
    manifest, rows = [], []
    years = tuple(range(followup.YEARS[0], origin + 1))
    endpoint = f"{collector.base_url}/works"
    for topic, (cohort, query) in source.TOPICS.items():
        params = followup.request_params("counts", query, (years[0], years[-1]))
        response, status, error = followup.fetch_openalex(collector, endpoint, params)
        meta = collector.save_raw_response_snapshot(
            snapshot_dir=collector.snapshot_dir, request_url=endpoint, query_params=params,
            http_status=status, raw_bytes=response.content if response is not None else None,
            as_of_date=datetime.now(timezone.utc).date(), file_prefix=topic,
            error_message=error, historical_eligibility=source.ELIGIBILITY,
        )
        if not meta["content_integrity_verified"]:
            raise RuntimeError(f"{topic}: {error or 'invalid snapshot'}")
        manifest.append({"topic": topic, "meta": meta})
        rows.extend({
            "topic": topic, "cohort": cohort, "year": year, "papers_count": count,
            "snapshot_id": meta["snapshot_id"], "historical_eligibility": source.ELIGIBILITY.value,
        } for year, count in source.annual_counts(source.read_snapshot(meta), years=years).items())
    return pd.DataFrame(rows), manifest


def freeze(output, origin, horizons, protocol, evidence=None):
    started = datetime.now(timezone.utc)
    if tuple(horizons) != (FORECAST_HORIZON,):
        raise ValueError("Only the three-year horizon is registered for prospective issuance")
    mode = "DELAYED_ORIGIN_PILOT" if evidence else "STANDARD_PROSPECTIVE"
    require_issue_window(origin, mode, started)
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise ValueError("Commit the experiment source before freezing predictions")
    output.mkdir(parents=True, exist_ok=False)
    if evidence:
        data, _ = followup.replay(evidence)
        counts = data[data.variant == "original"].drop(columns="variant")
        entries = json.loads((evidence / "manifest.json").read_text())
        manifest = [{"topic": entry["topic"], "meta": entry["meta"]}
                    for entry in entries if entry["variant"] == "original" and entry["kind"] == "counts"]
        (output / "raw").mkdir()
        for entry in manifest:
            meta = entry["meta"]
            for field in ("snapshot_path", "meta_path"):
                name = Path(meta[field]).name
                shutil.copyfile(evidence / "raw" / name, output / "raw" / name)
    else:
        counts, manifest = capture_counts(output, origin)
    for entry in manifest:
        meta = entry["meta"]
        for field in ("snapshot_path", "meta_path"):
            meta[field] = f"raw/{Path(meta[field]).name}"
    shutil.copyfile(protocol, output / "protocol.md")
    predictions, features, training, folds = forecast(counts, origin, horizons)
    frames = {"annual_counts": counts, "predictions": predictions, "features": features, "training": training}
    for name, frame in frames.items():
        followup.write_csv(frame, output / f"{name}.csv")
    (output / "input_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    sealed = datetime.now(timezone.utc)
    require_issue_window(origin, mode, sealed)
    lock = {
        "issued_at_utc": sealed.isoformat(), "freeze_started_at_utc": started.isoformat(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "mode": mode,
        "historical_eligibility": source.ELIGIBILITY.value,
        "target_status": "NOT_MATURED",
        "origin": origin, "horizons": list(horizons), "topics": len(source.TOPICS),
        "model_versions": {package: version(package) for package in ("lightgbm", "numpy", "pandas", "scikit-learn")},
        "folds": folds,
        "files_sha256": {path.relative_to(output).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in sorted(output.rglob("*")) if path.is_file()},
    }
    (output / "freeze_manifest.json").write_text(json.dumps(lock, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", type=int, required=True)
    parser.add_argument("--horizons", type=int, nargs="+", choices=(FORECAST_HORIZON,), required=True)
    parser.add_argument("--evidence", type=Path, help="Frozen V1.2 expanded panel evidence for delayed pilot")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.horizons)) != len(args.horizons):
        parser.error("Horizons must be distinct")
    freeze(args.output, args.origin, args.horizons, args.protocol, args.evidence)


if __name__ == "__main__":
    main()
