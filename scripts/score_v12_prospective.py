"""Collect registered OpenAlex labels and score a frozen prospective package."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import build_v12_tech_panel as source
from scripts import run_v12_tech_benchmark as benchmark
from scripts.freeze_v12_prospective import FORECAST_HORIZON, REGISTERED, availability_window, require_issue_window
from scripts.run_v12_window_query_followup import fetch_openalex, openalex_collector, write_csv


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc_timestamp(value):
    timestamp = datetime.fromisoformat(value)
    return (timestamp.replace(tzinfo=timezone.utc) if timestamp.tzinfo is None
            else timestamp.astimezone(timezone.utc))


def load_frozen(package, expected_sha256, horizon):
    lock_path = package / "freeze_manifest.json"
    if sha256(lock_path) != expected_sha256:
        raise ValueError("Frozen manifest digest does not match the published digest")
    lock = json.loads(lock_path.read_bytes())
    files = lock["files_sha256"]
    if "predictions.csv" not in files or not files.keys() >= {"features.csv", "protocol.md", "input_manifest.json"}:
        raise ValueError("Missing frozen prediction artifacts")
    for name, expected in files.items():
        path = (package / name).resolve()
        if not path.is_relative_to(package.resolve()) or sha256(path) != expected:
            raise ValueError(f"Frozen file mismatch: {name}")
    year = REGISTERED.get((lock["origin"], horizon))
    if not year or lock["horizons"] != [FORECAST_HORIZON]:
        raise ValueError("Horizon is outside the registered forecast batches")
    issued_at = utc_timestamp(lock["issued_at_utc"])
    require_issue_window(lock["origin"], lock["mode"], issued_at)
    started_at = utc_timestamp(lock["freeze_started_at_utc"])
    require_issue_window(lock["origin"], lock["mode"], started_at)
    if started_at > issued_at:
        raise ValueError("Freeze started after its stated issue time")
    predictions = pd.read_csv(package / "predictions.csv").query("horizon == @horizon").copy()
    keys = {(topic, model) for topic in source.TOPICS for model in benchmark.MODELS}
    if (len(predictions) != len(keys) or set(zip(predictions.topic, predictions.model)) != keys
            or set(predictions.origin) != {lock["origin"]} or set(predictions.target_year) != {year}
            or set(predictions.target_status) != {"NOT_MATURED"}
            or set(predictions.model_stage) != {"EXPERIMENTAL"}
            or not np.isfinite(predictions.prediction_log_growth).all()
            or not np.isfinite(predictions.base_count).all() or (predictions.base_count < 0).any()
            or (predictions.base_count % 1 != 0).any()
            or predictions.groupby("topic").base_count.nunique().ne(1).any()):
        raise ValueError("Frozen prediction keys, values or stages do not match the registered batch")
    return predictions, year


def request_map(year):
    return {
        topic: {"filter": f"title.search.exact:{query},type:article|review,publication_year:{year}",
                "group_by": "publication_year"}
        for topic, (_, query) in source.TOPICS.items()
    }


def read_labels(directory, year, as_of=None):
    expected = request_map(year)
    start, end = availability_window(year)
    as_of = as_of or datetime.now(timezone.utc)
    results = []
    for path in (directory / "raw").glob("*.meta.json"):
        meta = json.loads(path.read_bytes())
        topic = next((key for key, params in expected.items() if meta["query_params"] == params), None)
        timestamp = utc_timestamp(meta["ingested_at_utc"])
        if (topic is None or timestamp > as_of or not start <= timestamp.date() < end
                or meta["source_name"] != "OpenAlex" or meta["http_status"] != 200
                or not meta["content_integrity_verified"]
                or meta["historical_eligibility"] != source.ELIGIBILITY.value):
            continue
        local = path.parent / Path(meta["snapshot_path"]).name
        payload = source.read_snapshot({**meta, "snapshot_path": str(local.resolve())})
        count = source.annual_counts(payload, years=(year,))[year]
        results.append((topic, count, timestamp.isoformat(), meta["snapshot_id"], meta["raw_sha256"]))
    data = pd.DataFrame(results, columns=["topic", "target_count", "captured_at_utc", "snapshot_id", "raw_sha256"])
    return (
        data.astype({"target_count": "int64"}).sort_values(["captured_at_utc", "snapshot_id"])
        .drop_duplicates("topic")
    )


def collect_labels(directory, year, captured):
    collector = openalex_collector(directory / "raw")
    endpoint = f"{collector.base_url}/works"
    start, end = availability_window(year)
    for topic, params in request_map(year).items():
        if topic in captured:
            continue
        now = datetime.now(timezone.utc).date()
        if not start <= now < end:
            break
        response, status, error = fetch_openalex(collector, endpoint, params)
        received_at = datetime.now(timezone.utc)
        if not start <= received_at.date() < end:
            break
        payload = response.content if response is not None else None
        if status == 200 and error is None and payload is not None:
            try:
                source.annual_counts(json.loads(payload), years=(year,))
            except (KeyError, TypeError, ValueError) as exc:
                error = f"Malformed annual aggregate: {exc}"
        collector.save_raw_response_snapshot(
            snapshot_dir=collector.snapshot_dir, request_url=endpoint, query_params=params,
            http_status=status, raw_bytes=payload, as_of_date=received_at.date(), file_prefix=topic,
            ingested_at_utc=received_at.replace(tzinfo=None), error_message=error, historical_eligibility=source.ELIGIBILITY,
        )


def score(predictions, labels):
    if (labels.topic.duplicated().any() or not set(labels.topic) <= set(predictions.topic)
            or not np.isfinite(labels.target_count).all() or (labels.target_count < 0).any()
            or (labels.target_count % 1 != 0).any()):
        raise ValueError("Invalid target counts")
    paired = predictions.merge(labels, on="topic", how="left", validate="many_to_one")
    paired["actual"] = np.log1p(paired.target_count) - np.log1p(paired.base_count)
    paired["evaluation_status"] = np.where(paired.actual.notna(), "SCORED", "PENDING_LABEL")
    complete = paired[paired.actual.notna()].rename(columns={"prediction_log_growth": "prediction"})
    metrics = pd.DataFrame([
        {"model": model, **benchmark.error_metrics(rows), **benchmark.ranking_metrics(rows)}
        for model, rows in complete.groupby("model")
    ], columns=["model", "n", "mae", "rmse", "medae", "spearman_ic", "top3", "top5"])
    return paired, metrics


def evaluate(package, expected_sha256, horizon, directory, collect=False):
    if directory.resolve().is_relative_to(package.resolve()):
        raise ValueError("Use a label directory outside the frozen prediction package")
    predictions, year = load_frozen(package, expected_sha256, horizon)
    start, end = availability_window(year)
    today = datetime.now(timezone.utc).date()
    if today < start:
        raise ValueError(f"Label window has not opened. First UTC date: {start}")
    if collect and today >= end:
        raise ValueError("The registered UTC label-collection window has closed")
    labels = read_labels(directory, year)
    if collect:
        collect_labels(directory, year, set(labels.topic))
        labels = read_labels(directory, year)
    paired, metrics = score(predictions, labels)
    run = directory / datetime.now(timezone.utc).strftime("score-%Y%m%dT%H%M%S%fZ")
    run.mkdir(parents=True, exist_ok=False)
    write_csv(labels, run / "labels.csv")
    write_csv(paired, run / "scored_predictions.csv")
    write_csv(metrics, run / "metrics.csv")
    status = {
        "target_year": year, "prediction_freeze_sha256": expected_sha256,
        "label_topics": len(labels), "expected_topics": predictions.topic.nunique(),
        "missing_topics": sorted(set(predictions.topic) - set(labels.topic)),
        "evaluation_status": "SCORED" if len(labels) == predictions.topic.nunique() else "PENDING_LABELS",
        "comparison_threshold_met": len(labels) >= 12,
    }
    (run / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--horizon", type=int, choices=(FORECAST_HORIZON,), required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    evaluate(args.package, args.freeze_sha256, args.horizon, args.labels, collect=args.collect)


if __name__ == "__main__":
    main()
