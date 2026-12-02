"""Run the Stage 2 current-snapshot walk-forward experiment offline."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.build_v12_tech_panel import ELIGIBILITY, YEARS, replay
from src.diffusion.lgbm_forecaster import LightGBMGrowthForecaster

HORIZONS = (1, 3)
ORIGINS = tuple(range(2019, 2026))
FEATURES = ["log_volume", "velocity_1y", "velocity_3y", "acceleration"]
MODELS = ("zero", "trend_1y", "trend_3y", "ridge", "poisson", "lightgbm")


def build_panel(counts, years=YEARS):
    if len(years) < 4 or tuple(years) != tuple(range(years[0], years[-1] + 1)):
        raise ValueError("Expected at least four consecutive observation years")
    if counts.empty or set(counts.historical_eligibility) != {ELIGIBILITY.value}:
        raise ValueError("Expected nonempty current-snapshot counts")
    if counts.duplicated(["topic", "year"]).any():
        raise ValueError("Duplicate topic-year")
    if (not np.isfinite(counts.papers_count).all() or (counts.papers_count < 0).any()
            or (counts.papers_count % 1 != 0).any()):
        raise ValueError("Counts must be finite nonnegative integers")
    rows = []
    for topic, group in counts.groupby("topic"):
        history = group.set_index("year").sort_index()
        if tuple(history.index) != tuple(years):
            raise ValueError(f"{topic}: incomplete annual series")
        logs = np.log1p(history.papers_count)
        for year in years[3:]:
            velocity = logs[year] - logs[year - 1]
            for horizon in HORIZONS:
                target_year = year + horizon
                target = history.papers_count.get(target_year)
                rows.append({
                    "topic": topic, "cohort": history.at[year, "cohort"], "origin": year,
                    "horizon": horizon, "feature_latest_year": year, "target_year": target_year,
                    "historical_eligibility": ELIGIBILITY.value,
                    "snapshot_id": history.at[year, "snapshot_id"], "base_count": history.at[year, "papers_count"],
                    "target_count": target, "target_status": "NOT_MATURED" if target is None else "MATURED",
                    "actual": None if target is None else logs[target_year] - logs[year],
                    "log_volume": logs[year], "velocity_1y": velocity,
                    "velocity_3y": (logs[year] - logs[year - 3]) / 3,
                    "acceleration": velocity - (logs[year - 1] - logs[year - 2]),
                })
    return pd.DataFrame(rows)


def split(panel, origin, horizon, label_lag=0):
    eligible = panel[(panel.horizon == horizon) & (panel.target_status == "MATURED")]
    train = eligible[eligible.target_year + label_lag <= origin]
    test = eligible[eligible.origin == origin]
    return train, test


def walk_forward(panel, features=FEATURES, label_lag=0, origins=ORIGINS):
    predictions, folds = [], []
    for horizon in HORIZONS:
        for origin in origins:
            train, test = split(panel, origin, horizon, label_lag)
            status = "SCORED"
            if test.empty:
                status = "NOT_MATURED"
            elif len(train) < 5:
                status = "INSUFFICIENT_TRAINING"
            folds.append({
                "horizon": horizon, "origin": origin, "train_n": len(train), "test_n": len(test),
                "max_train_target_year": train.target_year.max(), "status": status,
            })
            if status != "SCORED":
                continue

            x_train, x_test = train[features], test[features]
            ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            ridge.fit(x_train, train.actual)
            # Poisson rate with base count + 1 as an exposure. This fits the
            # smoothed terminal count while making log rate the growth target.
            poisson = make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.1, max_iter=1000))
            exposure = train.base_count + 1
            poisson.fit(x_train, (train.target_count + 1) / exposure,
                        poissonregressor__sample_weight=exposure)
            forecaster = LightGBMGrowthForecaster()
            fitted = forecaster.fit_experimental(
                x_train, {horizon: train.actual.to_numpy()}, dataset_version=ELIGIBILITY.value,
            )
            if fitted["model_stage"] != "EXPERIMENTAL" or fitted["is_verified"]:
                raise RuntimeError("Unexpected LightGBM experiment status")
            # Use the fitted regressor on the same feature vector, preserving
            # log units and avoiding the production growth-multiple rounding.
            regressor = forecaster.models[horizon]
            estimates = {
                "zero": np.zeros(len(test)),
                "trend_1y": test.velocity_1y * horizon,
                "trend_3y": test.velocity_3y * horizon,
                "ridge": ridge.predict(x_test),
                "poisson": np.log(poisson.predict(x_test)),
                "lightgbm": regressor.predict(x_test.to_numpy()),
            }
            if not all(np.isfinite(values).all() for values in estimates.values()):
                raise ValueError("Nonfinite forecast")
            folds[-1]["lightgbm_splitting_trees"] = sum(
                tree["num_leaves"] > 1 for tree in regressor.booster_.dump_model()["tree_info"]
            )
            keys = ["topic", "cohort", "origin", "horizon", "target_year", "actual"]
            for model, values in estimates.items():
                predictions.append(test[keys].assign(model=model, prediction=values))
    if not predictions:
        raise ValueError("No comparable walk-forward folds")
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(folds)


def error_metrics(frame):
    diff = frame.prediction - frame.actual
    return {
        "n": len(frame), "mae": diff.abs().mean(), "rmse": np.sqrt((diff ** 2).mean()),
        "medae": diff.abs().median(),
    }


def top_weights(values, k):
    """Expected selection under a uniform tie break at the top-k boundary."""
    threshold = values.nlargest(k).iloc[-1]
    better, tied = values > threshold, values == threshold
    return better.astype(float) + tied.astype(float) * (k - better.sum()) / tied.sum()


def ranking_metrics(frame):
    actual, predicted = frame.actual, frame.prediction
    metrics = {"spearman_ic": np.nan}
    if actual.nunique() > 1 and predicted.nunique() > 1:
        metrics["spearman_ic"] = spearmanr(actual, predicted).statistic
    for k in (3, 5):
        metrics[f"top{k}"] = (
            (top_weights(actual, k) * top_weights(predicted, k)).sum() / k
            if len(frame) >= k else np.nan
        )
    return metrics


def summarize(predictions):
    years, topics, overall = [], [], []
    for (horizon, model), group in predictions.groupby(["horizon", "model"], sort=False):
        ranking = []
        for origin, fold in group.groupby("origin"):
            rank = ranking_metrics(fold)
            ranking.append(rank)
            years.append({"origin": origin, "horizon": horizon, "model": model,
                          **error_metrics(fold), **rank})
        ranks = pd.DataFrame(ranking)
        overall.append({"horizon": horizon, "model": model, **error_metrics(group),
                        **ranks.mean().to_dict(), "ic_folds": ranks.spearman_ic.count()})
        for topic, rows in group.groupby("topic"):
            topics.append({"topic": topic, "cohort": rows.cohort.iloc[0], "horizon": horizon,
                           "model": model, **error_metrics(rows)})
    return pd.DataFrame(overall), pd.DataFrame(years), pd.DataFrame(topics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True, help="Dedicated experiment database")
    args = parser.parse_args()
    replay(args.data, args.db)
    panel = build_panel(pd.read_csv(args.data / "annual_counts.csv"))
    predictions, folds = walk_forward(panel)
    overall, years, topics = summarize(predictions)
    sensitivity = []
    for name, features, lag in [
        ("no_volume", FEATURES[1:], 0), ("label_lag_1y", FEATURES, 1),
    ]:
        variant, _ = walk_forward(panel, features, lag)
        sensitivity.append(summarize(variant)[1].assign(variant=name))
    frames = {
        "panel": panel, "predictions": predictions, "folds": folds, "metrics": overall,
        "metrics_by_year": years, "metrics_by_topic": topics,
        "sensitivity_by_year": pd.concat(sensitivity, ignore_index=True),
    }
    for name, frame in frames.items():
        frame.to_csv(args.data / f"{name}.csv", index=False, float_format="%.12g")
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
