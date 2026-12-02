"""Offline checks for registered dates, frozen integrity and common coverage."""

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import score_v12_prospective as evaluation
from scripts.run_v12_tech_benchmark import MODELS


@pytest.fixture
def frozen(tmp_path):
    package = tmp_path / "prediction"
    package.mkdir()
    pd.DataFrame([
        {"topic": topic, "model": model, "horizon": 3, "origin": 2025,
         "target_year": 2028, "base_count": 5, "prediction_log_growth": 0,
         "target_status": "NOT_MATURED", "model_stage": "EXPERIMENTAL"}
        for topic in evaluation.source.TOPICS for model in MODELS
    ]).to_csv(package / "predictions.csv", index=False)
    for filename in ("protocol.md", "input_manifest.json", "features.csv"):
        (package / filename).write_text("TEST_ONLY")
    lock = package / "freeze_manifest.json"
    lock.write_text(json.dumps({
        "origin": 2025, "horizons": [3], "mode": "DELAYED_ORIGIN_PILOT",
        "issued_at_utc": "2026-12-02T08:44:33+00:00",
        "files_sha256": {p.name: evaluation.sha256(p) for p in package.iterdir()},
    }))
    return package, evaluation.sha256(lock)


def test_frozen_verifies_anchor_and_each_file(frozen):
    package, digest = frozen
    rows, year = evaluation.load_frozen(package, digest, 3)
    assert len(rows) == 90 and year == 2028
    with pytest.raises(ValueError, match="published digest"):
        evaluation.load_frozen(package, "0" * 64, 3)
    (package / "protocol.md").write_text("changed")
    with pytest.raises(ValueError, match="file mismatch"):
        evaluation.load_frozen(package, digest, 3)


def test_preregistered_dates_and_no_early_score(tmp_path, frozen, monkeypatch):
    class StudyClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 2, tzinfo=timezone.utc)

    monkeypatch.setattr(evaluation, "datetime", StudyClock)
    package, digest = frozen
    assert evaluation.window(2028) == (date(2029, 7, 1), date(2029, 7, 8))
    with pytest.raises(ValueError, match="has not opened"):
        evaluation.evaluate(package, digest, 3, tmp_path / "label", collect=True)
    assert not (tmp_path / "label").exists()


def test_missing_topics_remain_pending_and_all_models_share_denominator(frozen, tmp_path):
    predictions, _ = evaluation.load_frozen(*frozen, 3)
    topic = predictions.topic.iloc[0]
    labels = pd.DataFrame([{"topic": topic, "target_count": 0}])
    paired, metrics = evaluation.score(predictions, labels)
    assert paired.evaluation_status.value_counts().to_dict() == {"PENDING_LABEL": 84, "SCORED": 6}
    assert metrics.n.eq(1).all() and np.allclose(metrics.mae, np.log(6))
    assert metrics.top3.isna().all()
    assert evaluation.score(predictions, evaluation.read_labels(tmp_path, 2028))[1].empty


def test_first_valid_in_window_is_selected_and_zero_is_an_observation(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    topic, params = next(iter(evaluation.request_map(2028).items()))
    for i, (stamp, count, valid) in enumerate([
        ("2029-06-30T23:59:00", 8, True), ("2029-07-01T00:00:00", 2, False),
        ("2029-07-01T09:00:00+08:00", 0, True), ("2029-07-01T02:00:00", 1, True),
        ("2029-07-08T00:00:00", 3, True),
    ]):
        body = json.dumps({"meta": {"groups_count": int(bool(count)), "count": count},
                           "group_by": [{"key": "2028", "count": count}] if count else []}).encode()
        name = f"{i}.raw.json"
        (raw / name).write_bytes(body)
        (raw / f"{i}.meta.json").write_text(json.dumps({
            "query_params": params, "ingested_at_utc": stamp, "source_name": "OpenAlex",
            "http_status": 200, "content_integrity_verified": valid,
            "historical_eligibility": evaluation.source.ELIGIBILITY.value,
            "snapshot_id": str(i), "snapshot_path": str(Path("raw") / name),
            "raw_sha256": hashlib.sha256(body).hexdigest(),
        }))
    early = datetime(2029, 7, 1, 0, 30, tzinfo=timezone.utc)
    assert evaluation.read_labels(tmp_path, 2028, as_of=early).empty
    as_of = datetime(2029, 8, 1, tzinfo=timezone.utc)
    labels = evaluation.read_labels(tmp_path, 2028, as_of=as_of)
    assert labels.topic.tolist() == [topic]
    assert labels.target_count.tolist() == [0]
    (raw / "2.raw.json").write_text("tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        evaluation.read_labels(tmp_path, 2028, as_of=as_of)


def test_late_issue_is_not_the_registered_batch(frozen):
    package, _ = frozen
    lock_file = package / "freeze_manifest.json"
    lock = json.loads(lock_file.read_text())
    lock["issued_at_utc"] = "2026-12-03T00:00:00+00:00"
    lock_file.write_text(json.dumps(lock))
    with pytest.raises(ValueError, match="issue date"):
        evaluation.load_frozen(package, evaluation.sha256(lock_file), 3)
