"""Offline checks for registered dates, frozen integrity and common coverage."""

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import freeze_v12_prospective as prospective
from scripts import run_v12_window_query_followup as followup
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
        "freeze_started_at_utc": "2026-12-02T08:44:32+00:00",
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
    assert prospective.availability_window(2028) == (date(2029, 7, 1), date(2029, 7, 8))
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
    with pytest.raises(ValueError, match="issue window"):
        evaluation.load_frozen(package, evaluation.sha256(lock_file), 3)


@pytest.mark.parametrize(("stamp", "allowed"), [
    ("2027-06-30T23:59:59+00:00", False),
    ("2027-07-01T00:00:00+00:00", True),
    ("2027-07-07T23:59:59+00:00", True),
    ("2027-07-08T00:00:00+00:00", False),
])
def test_standard_issue_boundaries_match_freeze_and_scoring(frozen, stamp, allowed):
    package, _ = frozen
    rows = pd.read_csv(package / "predictions.csv").assign(origin=2026, target_year=2029)
    rows.to_csv(package / "predictions.csv", index=False)
    lock_file = package / "freeze_manifest.json"
    lock = json.loads(lock_file.read_text())
    lock.update(origin=2026, mode="STANDARD_PROSPECTIVE", issued_at_utc=stamp, freeze_started_at_utc=stamp)
    lock["files_sha256"]["predictions.csv"] = evaluation.sha256(package / "predictions.csv")
    lock_file.write_text(json.dumps(lock))

    def issue():
        prospective.require_issue_window(2026, "STANDARD_PROSPECTIVE", datetime.fromisoformat(stamp))

    def load():
        return evaluation.load_frozen(package, evaluation.sha256(lock_file), 3)

    if allowed:
        issue()
        assert load()[1] == 2029
    else:
        with pytest.raises(ValueError, match="issue window"):
            issue()
        with pytest.raises(ValueError, match="issue window"):
            load()


def test_standard_has_only_future_three_year_target():
    assert prospective.REGISTERED == {(2025, 3): 2028, (2026, 3): 2029}
    assert prospective.availability_window(2026) == (date(2027, 7, 1), date(2027, 7, 8))
    assert prospective.availability_window(2029) == (date(2030, 7, 1), date(2030, 7, 8))


def test_500_html_keeps_http_error(tmp_path, monkeypatch):
    class StudyClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2029, 7, 1, tzinfo=timezone.utc)

    monkeypatch.setattr(evaluation, "datetime", StudyClock)
    collector = followup.openalex_collector(tmp_path / "raw")
    topic = next(iter(evaluation.source.TOPICS))
    error = "HTTP 500 (attempt 3/3)"
    monkeypatch.setattr(evaluation, "openalex_collector", lambda _: collector)
    monkeypatch.setattr(
        collector, "fetch_raw_with_audit",
        lambda *_args, **_kwargs: (SimpleNamespace(content=b"<html>Server error</html>"), 500, error),
    )
    evaluation.collect_labels(tmp_path, 2028, set(evaluation.source.TOPICS) - {topic})
    [metadata] = (tmp_path / "raw").glob("*.meta.json")
    record = json.loads(metadata.read_text())
    assert record["http_status"] == 500 and record["error_message"] == error


@pytest.mark.parametrize("key", [None, "TEST_ONLY_OPENALEX_KEY"])
def test_openalex_key_is_optional_and_not_written_in_query_metadata(tmp_path, monkeypatch, key):
    if key is None:
        monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENALEX_API_KEY", key)
    collector = followup.openalex_collector(tmp_path)
    assert collector.session.params.get("api_key") == key
    params = {"filter": "publication_year:2029"}
    error = f"Transport error: {key}"
    monkeypatch.setattr(collector, "fetch_raw_with_audit", lambda *args, **kwargs: (None, None, error))
    _, _, persisted_error = followup.fetch_openalex(collector, "https://api.openalex.org/works", params)
    assert persisted_error == (error if key is None else "Transport error: [redacted]")
    assert params == {"filter": "publication_year:2029"}


def test_public_pilot_anchor_is_byte_identical():
    anchor = Path(__file__).resolve().parents[1] / "docs" / "prospective" / "2026-12-02-pilot"
    lock_path = anchor / "freeze_manifest.json"
    assert evaluation.sha256(lock_path) == "9effd0a6a762e7cd2d4f22b13d71f9cc007b9963e4b79756b6cdb571fb4f2ef0"
    locked = json.loads(lock_path.read_bytes())["files_sha256"]
    for filename in ("predictions.csv", "protocol.md"):
        assert evaluation.sha256(anchor / filename) == locked[filename]
    predictions = pd.read_csv(anchor / "predictions.csv")
    assert len(predictions) == 90 and set(predictions.target_year) == {2028}


@pytest.mark.parametrize(("stamp", "expected_error"), [
    ("2030-06-30T23:59:59+00:00", "has not opened"),
    ("2030-07-01T00:00:00+00:00", None),
    ("2030-07-07T23:59:59+00:00", None),
    ("2030-07-08T00:00:00+00:00", "has closed"),
])
def test_standard_label_collection_boundaries(tmp_path, frozen, monkeypatch, stamp, expected_error):
    class StudyClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromisoformat(stamp)

    package, digest = frozen
    predictions, _ = evaluation.load_frozen(package, digest, 3)
    monkeypatch.setattr(evaluation, "load_frozen", lambda *_args: (predictions.assign(target_year=2029), 2029))
    monkeypatch.setattr(evaluation, "datetime", StudyClock)
    calls = []
    monkeypatch.setattr(evaluation, "collect_labels", lambda _path, year, _captured: calls.append(year))
    directory = tmp_path / "labels"
    if expected_error:
        with pytest.raises(ValueError, match=expected_error):
            evaluation.evaluate(package, digest, 3, directory, collect=True)
        assert not calls and not directory.exists()
    else:
        evaluation.evaluate(package, digest, 3, directory, collect=True)
        assert calls == [2029]
        [result] = directory.glob("score-*/status.json")
        assert json.loads(result.read_text())["evaluation_status"] == "PENDING_LABELS"


def test_openalex_echoed_key_is_not_saved_as_a_raw_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "TEST_ONLY +KEY")
    collector = followup.openalex_collector(tmp_path)
    monkeypatch.setattr(
        collector, "fetch_raw_with_audit",
        lambda *_args, **_kwargs: (SimpleNamespace(content=b'{"api_key":"TEST_ONLY+%2BKEY"}'), 200, None),
    )
    response, status, error = followup.fetch_openalex(collector, "https://api.openalex.org/works", {})
    assert response is None and status == 200 and error == "OpenAlex response echoed its API key"


@pytest.mark.parametrize("echo", ["abc%2fdef%2bghi", "abc%2Fdef%2bghi", r"abc\/def+ghi"])
def test_encoded_secret_is_redacted_without_changing_key_case(tmp_path, monkeypatch, echo):
    monkeypatch.setenv("OPENALEX_API_KEY", "abc/def+ghi")
    collector = followup.openalex_collector(tmp_path)
    monkeypatch.setattr(
        collector, "fetch_raw_with_audit",
        lambda *_args, **_kwargs: (SimpleNamespace(content=echo.encode()), 500, f"HTTP 500: {echo}"),
    )
    response, status, error = followup.fetch_openalex(collector, "https://api.openalex.org/works", {})
    assert response is None and status == 500 and error == "HTTP 500: [redacted]"


@pytest.mark.parametrize(("configured", "expected"), [(" \n\t", None), (" TEST_ONLY_KEY\n", "TEST_ONLY_KEY")])
def test_api_key_configuration_trims_whitespace(tmp_path, monkeypatch, configured, expected):
    monkeypatch.setenv("OPENALEX_API_KEY", configured)
    collector = followup.openalex_collector(tmp_path)
    assert collector.session.params.get("api_key") == expected
    monkeypatch.setattr(
        collector, "fetch_raw_with_audit",
        lambda *_args, **_kwargs: (SimpleNamespace(content=b'{"count": 1}'), 200, None),
    )
    response, status, error = followup.fetch_openalex(collector, "https://api.openalex.org/works", {})
    assert response is not None and status == 200 and error is None


def test_issue_window_rejects_naive_time():
    with pytest.raises(ValueError, match="explicit timezone"):
        prospective.require_issue_window(2026, "STANDARD_PROSPECTIVE", datetime(2027, 7, 8, 2))


@pytest.mark.parametrize(("started", "message"), [
    ("2026-12-01T23:59:59+00:00", "issue window"),
    ("2026-12-02T08:44:34+00:00", "started after"),
])
def test_pilot_start_must_be_in_window_and_before_issue(frozen, started, message):
    package, _ = frozen
    lock_file = package / "freeze_manifest.json"
    lock = json.loads(lock_file.read_text())
    lock["freeze_started_at_utc"] = started
    lock_file.write_text(json.dumps(lock))
    with pytest.raises(ValueError, match=message):
        evaluation.load_frozen(package, evaluation.sha256(lock_file), 3)


def test_other_key_character_case_is_not_treated_as_the_secret(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "abc/def+ghi")
    collector = followup.openalex_collector(tmp_path)
    response = SimpleNamespace(content=b"ABC%2fDEF%2bGHI")
    error = "HTTP 500: ABC%2fDEF%2bGHI"
    monkeypatch.setattr(collector, "fetch_raw_with_audit", lambda *args, **kwargs: (response, 500, error))
    actual, status, actual_error = followup.fetch_openalex(collector, "https://api.openalex.org/works", {})
    assert actual is response and status == 500 and actual_error == error


@pytest.mark.parametrize(("before", "after", "expected_date"), [
    ("2030-07-01T23:59:59+00:00", "2030-07-02T00:00:01+00:00", "2030-07-02"),
    ("2030-07-07T23:59:59+00:00", "2030-07-08T00:00:01+00:00", None),
])
def test_label_response_time_controls_window_and_snapshot_dates(tmp_path, monkeypatch, before, after, expected_date):
    phase = {"returned": False}

    class StudyClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromisoformat(after if phase["returned"] else before)

    topic = next(iter(evaluation.source.TOPICS))

    def fetch(*args, **kwargs):
        phase["returned"] = True
        return SimpleNamespace(content=b'{"meta":{"count":0,"groups_count":0},"group_by":[]}'), 200, None

    monkeypatch.setattr(evaluation, "datetime", StudyClock)
    monkeypatch.setattr(evaluation, "fetch_openalex", fetch)
    evaluation.collect_labels(tmp_path, 2029, set(evaluation.source.TOPICS) - {topic})
    metadata = list((tmp_path / "raw").glob("*.meta.json"))
    if expected_date is None:
        assert not metadata and not list((tmp_path / "raw").glob("*.raw.json"))
    else:
        assert len(metadata) == 1
        record = json.loads(metadata[0].read_text())
        assert record["as_of_date"] == expected_date
        assert evaluation.utc_timestamp(record["ingested_at_utc"]) == datetime.fromisoformat(after)
        labels = evaluation.read_labels(tmp_path, 2029, as_of=datetime(2030, 7, 9, tzinfo=timezone.utc))
        assert labels.topic.tolist() == [topic]
        assert labels.target_count.tolist() == [0]
