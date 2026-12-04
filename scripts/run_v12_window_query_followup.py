"""Rebuild the extended experiment from frozen OpenAlex responses."""

import argparse
import json
import os
import re
from datetime import date
from pathlib import Path
from urllib.parse import quote, quote_plus

import pandas as pd

from scripts import build_v12_tech_panel as source
from scripts import run_v12_tech_benchmark as benchmark
from src.ingestion.openalex import OpenAlexCollector

YEARS = tuple(range(2009, 2026))
ORIGINS = tuple(range(2015, 2026))
REVISED = {
    "embodied_ai": (
        '(("embodied artificial intelligence" OR "embodied AI") AND ("robot" OR "robots" OR '
        '"robotics" OR "navigation" OR "manipulation" OR "locomotion")) OR "embodied navigation" '
        'OR "embodied visual navigation" OR "embodied object navigation"'
    ),
    "vr_headset_optics": (
        '("head mounted display" OR "virtual reality headset" OR "VR headset" OR '
        '("near eye display" AND ("virtual reality" OR "VR"))) AND ("optical design" OR '
        '"optical system" OR "pancake optics" OR "pancake lens" OR "waveguide" OR '
        '"lens design" OR "freeform optics")'
    ),
}
PERIODS = {"early": (2009, 2018), "recent": (2019, 2025)}


def queries():
    for topic, (_, query) in source.TOPICS.items():
        yield topic, "original", "counts", query, (YEARS[0], YEARS[-1])
        if topic in REVISED:
            yield topic, "revised", "counts", REVISED[topic], (YEARS[0], YEARS[-1])
            for period, bounds in PERIODS.items():
                yield topic, "original", period, query, bounds
                yield topic, "revised", period, REVISED[topic], bounds


def request_params(kind, query, bounds):
    start, end = bounds
    scope = f"title.search.exact:{query},type:article|review,publication_year:{start}-{end}"
    params = {"filter": scope}
    if kind == "counts":
        params["group_by"] = "publication_year"
    else:
        params.update(sample=8, seed=1202, per_page=8, select="id,title,publication_year,type")
    return params


def openalex_collector(snapshot_dir):
    collector = OpenAlexCollector(snapshot_dir=str(snapshot_dir))
    if key := os.getenv("OPENALEX_API_KEY", "").strip():
        collector.session.params["api_key"] = key
    return collector


def fetch_openalex(collector, endpoint, params):
    response, status, error = collector.fetch_raw_with_audit(endpoint, params=params)
    key = collector.session.params.get("api_key")
    if key:
        forms = {re.escape(key), re.escape(json.dumps(key)[1:-1]),
                 re.escape(json.dumps(key)[1:-1].replace("/", r"\/"))}
        for encoded in (quote(key, safe=""), quote_plus(key, safe="")):
            parts = re.split(r"(%[0-9A-Fa-f]{2})", encoded)
            forms.add("".join(
                "(?i:" + part + ")" if re.fullmatch(r"%[0-9A-Fa-f]{2}", part)
                else re.escape(part) for part in parts
            ))
        pattern = re.compile("|".join(sorted(forms, key=len, reverse=True)))
        if error:
            error = pattern.sub("[redacted]", error)
        if response is not None and pattern.search(response.content.decode("utf-8", errors="replace")):
            return None, status, error or "OpenAlex response echoed its API key"
    return response, status, error


def collect(output):
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        raise ValueError("Choose a fresh directory for live collection")
    collector = openalex_collector(output / "raw")
    endpoint = f"{collector.base_url}/works"
    manifest = []
    for topic, variant, kind, query, bounds in queries():
        params = request_params(kind, query, bounds)
        response, status, error = fetch_openalex(collector, endpoint, params)
        meta = collector.save_raw_response_snapshot(
            snapshot_dir=collector.snapshot_dir, request_url=endpoint, query_params=params,
            http_status=status, raw_bytes=response.content if response is not None else None,
            as_of_date=date.today(), file_prefix=f"{topic}_{variant}_{kind}", error_message=error,
            historical_eligibility=source.ELIGIBILITY,
        )
        if not meta["content_integrity_verified"]:
            raise RuntimeError(f"{topic}/{variant}/{kind}: {error or 'snapshot integrity failed'}")
        manifest.append({"topic": topic, "variant": variant, "kind": kind, "meta": meta})
        print(f"Captured {topic}/{variant}/{kind}", flush=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


def replay(output):
    manifest = json.loads((output / "manifest.json").read_text())
    expected = {(topic, variant, kind): request_params(kind, query, bounds)
                for topic, variant, kind, query, bounds in queries()}
    if len(manifest) != len(expected):
        raise ValueError("Incomplete manifest")
    rows, samples, series = [], [], {}
    for entry in manifest:
        topic, variant, kind = entry["topic"], entry["variant"], entry["kind"]
        meta = entry["meta"]
        if (meta["query_params"] != expected.pop((topic, variant, kind))
                or meta["historical_eligibility"] != source.ELIGIBILITY.value):
            raise ValueError(f"{topic}/{variant}/{kind}: invalid query or eligibility")
        raw_path = output / "raw" / Path(meta["snapshot_path"]).name
        payload = source.read_snapshot({**meta, "snapshot_path": str(raw_path.resolve())})
        if kind == "counts":
            series[topic, variant] = source.annual_counts(payload, years=YEARS)
            rows.extend({
                "topic": topic, "variant": variant, "year": year, "papers_count": count,
                "cohort": source.TOPICS[topic][0], "snapshot_id": meta["snapshot_id"],
                "historical_eligibility": source.ELIGIBILITY.value,
            } for year, count in series[topic, variant].items())
        else:
            start, end = PERIODS[kind]
            items = payload["results"]
            expected_n = min(8, sum(series[topic, variant][year] for year in range(start, end + 1)))
            if len(items) != expected_n or len({item["id"] for item in items}) != len(items):
                raise ValueError(f"{topic}/{variant}/{kind}: incomplete or duplicate sample")
            if any(not start <= item["publication_year"] <= end for item in items):
                raise ValueError(f"{topic}/{variant}/{kind}: unexpected sample year")
            samples.extend({"topic": topic, "variant": variant, "period": kind, **item}
                           for item in items)
    return pd.DataFrame(rows), pd.DataFrame(samples)


def score(output, frozen_counts):
    counts, samples = replay(output)
    counts.to_csv(output / "annual_counts.csv", index=False)
    samples.to_csv(output / "title_samples.csv", index=False)
    original = counts[counts.variant == "original"]
    frozen = pd.read_csv(frozen_counts)
    bridge = frozen[["topic", "year", "papers_count"]].merge(
        original[["topic", "year", "papers_count"]], on=["topic", "year"],
        how="left", validate="one_to_one", suffixes=("_pr8", "_new"),
    )
    if (set(frozen.year) != set(source.YEARS) or len(bridge) != len(source.TOPICS) * len(source.YEARS)
            or bridge.papers_count_new.isna().any()):
        raise ValueError("Incomplete or incompatible PR #8 overlap")
    bridge["delta"] = bridge.papers_count_new - bridge.papers_count_pr8
    revision = counts[counts.variant == "revised"]
    scenarios = {
        "original": original,
        "revised_queries": pd.concat([original[~original.topic.isin(REVISED)], revision]),
    }
    write_csv(bridge, output / "pr8_overlap.csv")
    for scenario, data in scenarios.items():
        panel = benchmark.build_panel(data, years=YEARS)
        predictions, folds = benchmark.walk_forward(panel, origins=ORIGINS)
        groups = {
            "all": predictions,
            "earlier_origins": predictions[
                ((predictions.horizon == 1) & (predictions.origin < 2019))
                | ((predictions.horizon == 3) & (predictions.origin < 2021))
            ],
            "nonoverlap_3y": predictions[
                (predictions.horizon == 3) & predictions.origin.isin([2015, 2018, 2021])
            ],
        }
        # Condition on information known at the forecast origin, with fitting unchanged.
        eligible = panel.loc[panel.base_count >= 5, ["topic", "origin", "horizon"]]
        groups["base_count_ge_5"] = predictions.merge(eligible)
        metrics = []
        for scope, subset in groups.items():
            aggregate, _, _ = benchmark.summarize(subset)
            metrics.append(aggregate.assign(scope=scope))
        _, by_year, by_topic = benchmark.summarize(predictions)
        for name, frame in {
            "panel": panel, "predictions": predictions, "folds": folds,
            "metrics": pd.concat(metrics, ignore_index=True), "metrics_by_year": by_year,
            "metrics_by_topic": by_topic,
        }.items():
            write_csv(frame, output / f"{scenario}_{name}.csv")


def write_csv(frame, path):
    frame.to_csv(path, index=False, float_format="%.12g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-counts", type=Path, required=True)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect(args.output)
    score(args.output, args.frozen_counts)


if __name__ == "__main__":
    main()
