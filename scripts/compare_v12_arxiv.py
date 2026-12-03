"""Compare arXiv quantum error correction first and latest submission-year counts."""

import argparse
import gzip
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from scripts.build_v12_tech_panel import ELIGIBILITY, YEARS

URL = "https://arxiv.org/search/advanced"
MODES = ("submitted_date_first", "submitted_date")


def parse_count(raw, year, mode):
    soup = BeautifulSoup(raw, "html.parser")
    selected = soup.select_one('input[name="date-date_type"][checked]')
    year_input = soup.select_one('input[name="date-year"]')
    term = soup.select_one('input[name="terms-0-term"]')
    field = soup.select_one('select[name="terms-0-field"] option[selected]')
    if (not all((selected, year_input, term, field)) or selected["value"] != mode
            or year_input["value"] != str(year) or term["value"] != '"quantum error correction"'
            or field["value"] != "title"):
        raise ValueError(f"Unexpected arXiv query echo: {year}/{mode}")
    heading = soup.select_one("h1.title")
    text = heading.get_text(" ", strip=True) if heading else ""
    match = re.fullmatch(r"Showing [\d,]+\s*[–-]\s*[\d,]+ of ([\d,]+) results?", text)
    if match:
        return int(match[1].replace(",", ""))
    if text.startswith("Sorry, your query returned no results"):
        return 0
    raise ValueError(f"Unexpected arXiv result header: {text!r}")


def collect(output):
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        raise ValueError("Choose --replay or a new output directory")
    manifest = []
    with requests.Session() as session:
        retry = Retry(total=3, status_forcelist=(429, 500, 502, 503, 504), backoff_factor=2)
        session.mount("https://", HTTPAdapter(max_retries=retry))
        for mode in MODES:
            for year in YEARS:
                params = {
                    "advanced": "", "terms-0-operator": "AND", "terms-0-term": '"quantum error correction"',
                    "terms-0-field": "title", "date-filter_by": "specific_year", "date-year": year,
                    "date-date_type": mode, "abstracts": "hide", "size": 25,
                }
                response = session.get(URL, params=params, timeout=30)
                response.raise_for_status()
                raw = response.content
                count = parse_count(raw, year, mode)
                filename = f"{mode}_{year}.html.gz"
                (output / filename).write_bytes(gzip.compress(raw, mtime=0))
                manifest.append({
                    "year": year, "mode": mode, "count": count, "file": filename, "url": response.url,
                    "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                    "http_status": response.status_code, "sha256_uncompressed": hashlib.sha256(raw).hexdigest(),
                })
                time.sleep(3)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def compare(output, openalex_path, allow_partial=False):
    manifest = json.loads((output / "manifest.json").read_text())
    expected = {(year, mode) for year in YEARS for mode in MODES}
    observed = {(item["year"], item["mode"]) for item in manifest}
    if not observed or len(observed) != len(manifest) or not observed <= expected:
        raise ValueError("Invalid arXiv manifest coverage")
    if observed != expected and not allow_partial:
        raise ValueError("Incomplete arXiv manifest (use --allow-partial to inspect)")
    for item in manifest:
        raw = gzip.decompress((output / item["file"]).read_bytes())
        if (hashlib.sha256(raw).hexdigest() != item["sha256_uncompressed"]
                or parse_count(raw, item["year"], item["mode"]) != item["count"]):
            raise ValueError(f'arXiv snapshot mismatch: {item["file"]}')
    comparison = (
        pd.DataFrame(manifest).pivot(index="year", columns="mode", values="count")
        .reindex(index=YEARS, columns=MODES)
    )
    openalex = pd.read_csv(openalex_path).query("topic == 'quantum_error_correction'").set_index("year")
    if (tuple(sorted(openalex.index)) != YEARS
            or set(openalex.historical_eligibility) != {ELIGIBILITY.value}
            or not np.isfinite(openalex.papers_count).all()
            or (openalex.papers_count < 0).any()):
        raise ValueError("Incomplete or incompatible OpenAlex comparison series")
    comparison["openalex"] = openalex.papers_count
    comparison["latest_minus_first"] = comparison.submitted_date - comparison.submitted_date_first
    growth = np.log1p(comparison[["submitted_date_first", "submitted_date", "openalex"]]).diff()
    comparison.to_csv(output / "annual_comparison.csv")
    correlation = growth.corr(min_periods=3)
    coverage = growth.notna().astype(int)
    (coverage.T @ coverage).to_csv(output / "growth_pair_coverage.csv")
    correlation.to_csv(output / "growth_pearson.csv", float_format="%.12g")
    print(f"Verified arXiv responses: {len(observed)}/{len(expected)}")
    print(comparison.to_string())
    print(correlation.to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--openalex", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--allow-partial", action="store_true", help="Explicitly inspect partial arXiv coverage")
    args = parser.parse_args()
    if not args.replay:
        collect(args.output)
    compare(args.output, args.openalex, allow_partial=args.allow_partial)


if __name__ == "__main__":
    main()
