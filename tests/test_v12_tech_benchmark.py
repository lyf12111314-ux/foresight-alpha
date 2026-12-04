"""Offline fixtures only. Real results are reproduced separately from saved HTTP responses."""

import numpy as np
import pandas as pd
import pytest

from scripts.build_v12_tech_panel import ELIGIBILITY, YEARS, annual_counts, read_snapshot
from scripts.run_v12_tech_benchmark import (
    FEATURES, MODELS, build_panel, ranking_metrics, split, summarize, walk_forward,
)


@pytest.fixture
def counts():
    return pd.DataFrame([
        {"topic": f"TEST_ONLY_{topic}", "cohort": "fixture", "year": year,
         "papers_count": (year - 2014) ** 2 + topic * (year - 2015) + topic,
         "historical_eligibility": ELIGIBILITY.value, "snapshot_id": "TEST_ONLY_FIXTURE"}
        for topic in range(6) for year in YEARS
    ])


def test_future_counts_do_not_change_earlier_features_or_mature_training(counts):
    before = build_panel(counts)
    changed = counts.copy()
    changed.loc[changed.year > 2021, "papers_count"] *= 10
    after = build_panel(changed)
    pd.testing.assert_frame_equal(before.loc[before.origin <= 2021, FEATURES],
                                  after.loc[after.origin <= 2021, FEATURES])
    for horizon in (1, 3):
        train, test = split(before, 2021, horizon)
        changed_train, changed_test = split(after, 2021, horizon)
        pd.testing.assert_frame_equal(train, changed_train)
        assert train.target_year.max() == 2021
        assert set(train.horizon) == {horizon}
        assert (train.origin < 2021).all()
        assert not test.actual.equals(changed_test.actual)


def test_maturity_and_common_evaluation_keys(counts):
    panel = build_panel(counts)
    pending = panel[panel.target_year > 2025]
    assert len(pending) == 24
    assert pending.target_status.eq("NOT_MATURED").all()
    assert pending.actual.isna().all() and pending.target_count.isna().all()
    predictions, folds = walk_forward(panel)
    assert predictions.target_year.max() == 2025
    assert set(predictions.model) == set(MODELS)
    assert predictions.groupby(["topic", "origin", "horizon"]).model.nunique().eq(len(MODELS)).all()
    assert predictions.groupby(["topic", "origin", "horizon"]).actual.nunique().eq(1).all()
    assert folds.query("horizon == 3 and origin == 2020").status.item() == "INSUFFICIENT_TRAINING"
    assert folds.query("horizon == 3 and origin == 2023").status.item() == "NOT_MATURED"
    overall, by_year, by_topic = summarize(predictions)
    assert overall.groupby("horizon").n.nunique().eq(1).all()
    assert not by_year.empty and not by_topic.empty


def test_tied_rank_is_not_an_alphabetical_pick():
    frame = pd.DataFrame({"actual": range(6), "prediction": [0.0] * 6})
    assert np.isnan(ranking_metrics(frame)["spearman_ic"])
    assert ranking_metrics(frame)["top3"] == pytest.approx(3 / 6)
    assert ranking_metrics(frame.sample(frac=1, random_state=43))["top5"] == pytest.approx(5 / 6)


def test_missing_or_duplicate_input_fails(counts):
    with pytest.raises(ValueError, match="incomplete"):
        build_panel(counts.iloc[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        build_panel(pd.concat([counts, counts.iloc[:1]]))
    with pytest.raises(ValueError, match="current-snapshot"):
        build_panel(counts.assign(historical_eligibility="STRICT_PIT_VERIFIED"))


def test_reconciled_groups_and_snapshot_tamper(tmp_path):
    payload = {"meta": {"count": 2, "groups_count": 1}, "group_by": [{"key": "2020", "count": 2}]}
    assert annual_counts(payload)[2019] == 0
    payload["meta"]["count"] = 3
    with pytest.raises(ValueError, match="Incomplete"):
        annual_counts(payload)
    raw = tmp_path / "raw.json"
    raw.write_text("{}")
    with pytest.raises(ValueError, match="mismatch|SHA-256"):
        read_snapshot({"snapshot_path": str(raw), "raw_sha256": "0" * 64, "snapshot_id": "TEST_ONLY"})


def test_arxiv_count_requires_exact_query_echo():
    from scripts.compare_v12_arxiv import parse_count

    html = b"""
        <input name="date-date_type" value="submitted_date_first" checked>
        <input name="date-year" value="2021">
        <input name="terms-0-term" value="&quot;quantum error correction&quot;">
        <select name="terms-0-field"><option selected value="title">Title</option></select>
        <h1 class="title is-clearfix">Showing 1&ndash;25 of 1,004 results</h1>
    """
    assert parse_count(html, 2021, "submitted_date_first") == 1004
    with pytest.raises(ValueError, match="query echo"):
        parse_count(html, 2021, "submitted_date")
    with pytest.raises(ValueError, match="result header"):
        parse_count(html.replace(b"Showing", b"Server error"), 2021, "submitted_date_first")


def test_extended_years_score_earlier_origins_without_future_training(counts):
    extra = counts[counts.year == 2015].assign(year=2014)
    panel = build_panel(pd.concat([extra, counts]), years=(2014, *YEARS))
    forecasts, folds = walk_forward(panel, origins=(2018, 2019, 2020))
    assert set(forecasts.query("horizon == 1").origin) == {2018, 2019, 2020}
    assert set(forecasts.query("horizon == 3").origin) == {2020}
    assert (folds.dropna(subset=["max_train_target_year"]).max_train_target_year <=
            folds.dropna(subset=["max_train_target_year"]).origin).all()
    with pytest.raises(ValueError, match="consecutive"):
        build_panel(counts, years=(2014, 2016, 2017, 2018))
    payload = {"meta": {"count": 1, "groups_count": 1}, "group_by": [{"key": "2014", "count": 1}]}
    assert annual_counts(payload, years=(2014, *YEARS))[2014] == 1


def test_prospective_fit_works_without_target_year(counts, monkeypatch):
    from scripts import freeze_v12_prospective as prospective

    monkeypatch.setattr(prospective.source, "TOPICS", dict.fromkeys(counts.topic.unique()))
    monkeypatch.setattr(prospective.followup, "YEARS", YEARS)
    truncated = counts[counts.year <= 2022]
    forecasts, features, training, folds = prospective.forecast(truncated, 2022, (1, 3))
    assert len(forecasts) == 2 * 6 * len(MODELS)
    assert forecasts.target_status.eq("NOT_MATURED").all()
    assert features.actual.isna().all()
    assert training.target_year.max() == 2022
    assert {fold["horizon"] for fold in folds} == {1, 3}
    with pytest.raises(ValueError, match="stop exactly"):
        prospective.forecast(counts, 2022, (1, 3))
