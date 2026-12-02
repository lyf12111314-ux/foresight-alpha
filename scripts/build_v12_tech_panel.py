"""Freeze or replay current-snapshot OpenAlex counts for Stage 2."""

import argparse
import json
import os
from datetime import date
from pathlib import Path

import pandas as pd

from src.core.database import DatabaseManager
from src.core.types import HistoricalEligibilityStatus
from src.ingestion.openalex import OpenAlexCollector

ELIGIBILITY = HistoricalEligibilityStatus.CURRENT_SNAPSHOT_HISTORICAL_STATS
YEARS = tuple(range(2015, 2026))
TOPICS = {
    "solid_state_battery": ("growth", '"solid state battery" OR "solid state batteries"'),
    "embodied_ai": ("growth", '"embodied artificial intelligence" OR "embodied AI"'),
    "llm_agent": ("growth", '"large language model agent" OR "large language model agents" OR "LLM agent" OR "LLM agents"'),
    "perovskite_solar": ("growth", '"perovskite solar cell" OR "perovskite solar cells"'),
    "sic_power": ("growth", '("silicon carbide" OR "SiC") AND ("power MOSFET" OR "power MOSFETs")'),
    "synthetic_biology": ("diffusion", '"synthetic biology"'),
    "brain_computer_interface": ("diffusion", '"brain computer interface" OR "brain computer interfaces"'),
    "quantum_error_correction": ("diffusion", '"quantum error correction" OR "quantum error correcting code" OR "quantum error correcting codes"'),
    "liquid_server_cooling": ("diffusion", '("liquid cooling" OR "immersion cooling") AND ("data center" OR "data centers" OR "server" OR "servers")'),
    "alkaline_electrolyzer": ("diffusion", '"alkaline water electrolysis" OR "alkaline water electrolyzer" OR "alkaline water electrolyser"'),
    "graphene_supercapacitor": ("cycle_control", '"graphene" AND ("supercapacitor" OR "supercapacitors")'),
    "metal_sls": ("cycle_control", '"direct metal laser sintering" OR ("selective laser sintering" AND ("metal" OR "metallic"))'),
    "blockchain_pow": ("cycle_control", '"proof of work" AND ("blockchain" OR "bitcoin")'),
    "dye_sensitized_solar": ("cycle_control", '"dye sensitized solar cell" OR "dye sensitized solar cells"'),
    "vr_headset_optics": ("cycle_control", '("virtual reality" OR "VR") AND ("head mounted display" OR "headset") AND ("optic" OR "optics" OR "lens" OR "lenses" OR "optical")'),
}


def request_params(query):
    scope = f"title.search.exact:{query},type:article|review,publication_year:2015-2025"
    return {
        "counts": {"filter": scope, "group_by": "publication_year"},
        "sample": {"filter": scope, "sample": 12, "seed": 2212, "per_page": 12,
                   "select": "id,title,publication_year,type"},
    }


def annual_counts(payload, years=YEARS):
    """A missing year is zero only after the complete response reconciles."""
    groups = payload["group_by"]
    meta = payload["meta"]
    counts = {}
    for group in groups:
        year, count = int(group["key"]), group["count"]
        if year not in years or year in counts or type(count) is not int or count < 0:
            raise ValueError(f"Invalid annual group: {group}")
        counts[year] = count
    if len(groups) != meta["groups_count"] or sum(counts.values()) != meta["count"]:
        raise ValueError("Incomplete OpenAlex year groups")
    return {year: counts.get(year, 0) for year in years}


def read_snapshot(meta):
    check = OpenAlexCollector.verify_snapshot_integrity(meta["snapshot_path"], meta["raw_sha256"])
    if not check["content_integrity_verified"]:
        raise ValueError(f'{meta["snapshot_id"]}: {check["reason"]}')
    return json.loads(Path(OpenAlexCollector._resolve_snapshot_path(meta["snapshot_path"])).read_bytes())


def collect(output):
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        raise ValueError("Use --replay for an existing frozen collection or choose a new output directory")
    collector = OpenAlexCollector(snapshot_dir=str(output / "raw"))
    if key := os.getenv("OPENALEX_API_KEY"):
        collector.session.params["api_key"] = key
    manifest = {}
    endpoint = f"{collector.base_url}/works"
    for topic, (_, query) in TOPICS.items():
        manifest[topic] = {}
        for kind, params in request_params(query).items():
            response, status, error = collector.fetch_raw_with_audit(endpoint, params=params)
            meta = collector.save_raw_response_snapshot(
                snapshot_dir=collector.snapshot_dir, request_url=endpoint, query_params=params,
                http_status=status, raw_bytes=response.content if response is not None else None,
                as_of_date=date.today(), file_prefix=f"{topic}_{kind}", error_message=error,
                historical_eligibility=ELIGIBILITY,
            )
            if not meta["content_integrity_verified"]:
                raise RuntimeError(f"{topic}/{kind}: {error or 'snapshot integrity failed'}")
            manifest[topic][kind] = meta
        print(f"Captured {topic}", flush=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


def replay(output, db_path):
    manifest = json.loads((output / "manifest.json").read_text())
    if set(manifest) != set(TOPICS):
        raise ValueError("Snapshot does not cover the frozen topic pool")
    rows, samples = [], []
    db = DatabaseManager(str(db_path.resolve()))
    with db.get_connection() as conn:
        conn.begin()
        for topic, (cohort, query) in TOPICS.items():
            metas = manifest[topic]
            for kind, params in request_params(query).items():
                if metas[kind]["query_params"] != params or metas[kind]["historical_eligibility"] != ELIGIBILITY.value:
                    raise ValueError(f"{topic}/{kind}: incompatible frozen query or eligibility")
                db.save_raw_snapshot(metas[kind], conn=conn)
            meta = metas["counts"]
            counts = annual_counts(read_snapshot(meta))
            items = read_snapshot(metas["sample"])["results"]
            if len(items) != min(12, sum(counts.values())) or len({item["id"] for item in items}) != len(items):
                raise ValueError(f"{topic}: incomplete or duplicate audit sample")
            samples.extend({"topic": topic, **item} for item in items)
            for year, count in counts.items():
                row = {"topic": topic, "cohort": cohort, "year": year, "papers_count": count,
                       "snapshot_id": meta["snapshot_id"], "raw_sha256": meta["raw_sha256"],
                       "historical_eligibility": ELIGIBILITY.value}
                as_of = date(year, 12, 31)
                record_id = f"stage2_openalex_{topic}_{year}"
                previous = conn.execute(
                    "SELECT 1 FROM raw_records WHERE logical_record_id = ? AND snapshot_id = ?",
                    [record_id, meta["snapshot_id"]],
                ).fetchone()
                if previous is None:
                    db.append_raw_record({
                        **row, "record_id": record_id, "source_name": "OpenAlex",
                        "source_url": meta["request_url"], "as_of_date": as_of,
                        "published_at": meta["ingested_at_utc"], "ingested_at": meta["ingested_at_utc"],
                        "quality_status": "UNVERIFIED", "data_version": meta["processor_code_version"],
                        "raw_hash": meta["raw_sha256"], "payload": row,
                    }, conn=conn)
                    db.append_tech_metric_version({
                        **row, "topic_id": topic, "as_of_date": as_of,
                        "published_at": meta["ingested_at_utc"], "ingested_at": meta["ingested_at_utc"],
                        "processor_code_version": meta["processor_code_version"],
                        "github_pit_eligible": False,
                        "feature_lineage_json": {"papers_count": {
                            "method": "stage2_group_by_year_reconciled", "year": year, "value": count,
                            "snapshot_id": meta["snapshot_id"], "snapshot_path": meta["snapshot_path"],
                            "raw_sha256": meta["raw_sha256"],
                        }},
                    }, conn=conn, update_latest=False)
                rows.append(row)
        conn.commit()
    pd.DataFrame(rows).to_csv(output / "annual_counts.csv", index=False)
    pd.DataFrame(samples).to_csv(output / "title_samples.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True, help="Dedicated experiment database")
    parser.add_argument("--replay", action="store_true", help="Use frozen, hash-verified responses offline")
    args = parser.parse_args()
    if not args.replay:
        collect(args.output)
    replay(args.output, args.db)


if __name__ == "__main__":
    main()
