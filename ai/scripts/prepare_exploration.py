"""Freeze upstream data and reuse the current production cleaning rules.

Run from ai/: python scripts/prepare_exploration.py
Existing complete raw snapshots are reused; no production caches are overwritten.
"""

import gzip
import hashlib
import io
import json
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import rdkit
import sklearn
import torch

from pipeline.bioactivity_loader import (
    ACTIVITY_URL,
    API_FIELDS,
    CHEMBL_HOST,
    PAGE_SIZE,
    REQUEST_TIMEOUT_S,
    TARGETS,
    _parse_page,
    add_active_label,
    clean_activities,
)
from pipeline.combined_loader import add_active_labels, combine_sources
from pipeline.preprocess import standardize_smiles_column
from pipeline.toxicity_loader import DATASETS, MOLECULENET_URL, clean_dataset

DATA = Path(__file__).resolve().parents[1] / "data" / "exploration_snapshot"


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_bytes(url):
    # curl avoids the observed Python/OpenSSL EOF during TLS negotiation.
    return subprocess.check_output([
        "curl", "--fail", "--silent", "--show-error",
        "--max-time", str(REQUEST_TIMEOUT_S), url,
    ])


def get_json(url):
    return json.loads(get_bytes(url))


def acquire(name, url, target_id=None):
    raw_path = DATA / f"raw_{name}.csv"
    meta_path = DATA / f"source_{name}.json"
    if raw_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if sha256(raw_path) != meta["csv_sha256"]:
            raise RuntimeError(f"Snapshot changed: {raw_path}")
        print(f"Reusing {name}: {meta['rows']} rows", flush=True)
        return pd.read_csv(raw_path, low_memory=False), meta

    started = now()
    if target_id:
        params = {"target_chembl_id": target_id, "standard_type": "IC50", "limit": PAGE_SIZE}
        page_dir = DATA / f"pages_{name}"
        page_dir.mkdir(exist_ok=True)

        def payload_at(offset):
            path = page_dir / f"{offset}.json.gz"
            if path.exists():
                return json.loads(gzip.decompress(path.read_bytes()))
            payload = get_json(f"{ACTIVITY_URL}?{urlencode(params | {'offset': offset})}")
            path.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))
            return payload

        first = payload_at(0)
        rows, _, count = _parse_page(first)
        rows = list(rows)
        print(f"{name}: fetching {count} IC50 activities", flush=True)

        def page(offset):
            payload = payload_at(offset)
            activities, _, page_count = _parse_page(payload)
            if page_count != count:
                raise RuntimeError(f"Upstream count changed for {name}")
            print(f"{name}: received offset {offset}", flush=True)
            return activities

        with ThreadPoolExecutor(max_workers=2) as pool:
            for activities in pool.map(page, range(PAGE_SIZE, count, PAGE_SIZE)):
                rows.extend(activities)
        if len(rows) != count or len({row["activity_id"] for row in rows}) != count:
            raise RuntimeError(f"Incomplete/overlapping activities for {name}")
        raw = pd.DataFrame.from_records(rows)
        missing = set(API_FIELDS) - set(raw.columns)
        if missing:
            raise RuntimeError(f"Missing production fields: {missing}")
        archive = DATA / f"upstream_{name}.json.gz"
        archive.write_bytes(gzip.compress(json.dumps(rows).encode(), mtime=0))
    else:
        payload = get_bytes(url)
        archive = DATA / f"upstream_{name}{'.csv.gz' if url.endswith('.gz') else '.csv'}"
        archive.write_bytes(payload)
        raw = pd.read_csv(io.BytesIO(payload), compression="gzip" if url.endswith(".gz") else None)
        count = len(raw)
    raw.to_csv(raw_path, index=False)
    meta = {
        "name": name, "url": url, "target_id": target_id,
        "started_utc": started, "finished_utc": now(), "rows": count,
        "archive": archive.name, "archive_sha256": sha256(archive),
        "csv": raw_path.name, "csv_sha256": sha256(raw_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved {name}: {len(raw)} rows", flush=True)
    return raw, meta


def quality_rows(raw, name, counts):
    df = raw.assign(pchembl_value=pd.to_numeric(raw["pchembl_value"], errors="coerce"))
    rules = [
        ("exact_relation", lambda d: d["standard_relation"].eq("=")),
        ("unit_nM", lambda d: d["standard_units"].eq("nM")),
        ("binding_assay", lambda d: d["assay_type"].eq("B")),
        ("not_potential_duplicate", lambda d: d["potential_duplicate"].eq(0)),
        ("no_validity_comment", lambda d: d["data_validity_comment"].isna()),
        ("has_structure_and_pchembl", lambda d: d["canonical_smiles"].notna() & d["pchembl_value"].notna()),
    ]
    counts.append({"dataset": name, "stage": "raw", "unit": "activity_rows", "n": len(df)})
    for label, keep in rules:
        df = df.loc[keep(df)].copy()
        counts.append({"dataset": name, "stage": label, "unit": "activity_rows", "n": len(df)})
    return df


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    sources, metadata, counts = {}, [], []
    for name, spec in TARGETS.items():
        url = f"{ACTIVITY_URL}?{urlencode({'target_chembl_id': spec['target_id'], 'standard_type': 'IC50', 'limit': PAGE_SIZE})}"
        raw, meta = acquire(name, url, spec["target_id"])
        quality = quality_rows(raw, name, counts)
        quality.to_csv(DATA / f"quality_{name}.csv", index=False)
        valid = standardize_smiles_column(quality, "canonical_smiles")
        counts.append({"dataset": name, "stage": "valid_model_structure", "unit": "activity_rows", "n": len(valid)})
        clean = add_active_label(clean_activities(raw))
        counts.append({"dataset": name, "stage": "final", "unit": "unique_model_molecules", "n": len(clean)})
        sources[name] = clean
        clean.to_csv(DATA / f"clean_{name}.csv", index=False)
        metadata.append(meta)

    for name, spec in DATASETS.items():
        raw, meta = acquire(name, MOLECULENET_URL.format(name=name))
        counts.append({"dataset": name, "stage": "raw", "unit": "source_rows", "n": len(raw)})
        valid = standardize_smiles_column(raw)
        counts.append({"dataset": name, "stage": "valid_model_structure", "unit": "source_rows", "n": len(valid)})
        clean = clean_dataset(raw, **spec)
        counts.append({"dataset": name, "stage": "final", "unit": "unique_model_molecules", "n": len(clean)})
        sources[name] = clean
        clean.to_csv(DATA / f"clean_{name}.csv", index=False)
        metadata.append(meta)

    raw, meta = acquire("bace_reference", "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv")
    reference = standardize_smiles_column(raw, "mol")
    clean = reference.groupby("smiles", as_index=False).agg(pIC50=("pIC50", "median"))
    clean.to_csv(DATA / "clean_bace_reference.csv", index=False)
    counts.extend([
        {"dataset": "bace_reference", "stage": "raw", "unit": "source_rows", "n": len(raw)},
        {"dataset": "bace_reference", "stage": "valid_model_structure", "unit": "source_rows", "n": len(reference)},
        {"dataset": "bace_reference", "stage": "final", "unit": "unique_model_molecules", "n": len(clean)},
    ])
    metadata.append(meta)
    combined = add_active_labels(combine_sources(sources))
    combined.to_csv(DATA / "combined.csv", index=False)
    pd.DataFrame(counts).to_csv(DATA / "filter_counts.csv", index=False)
    status_path = DATA / "chembl_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else get_json(f"{CHEMBL_HOST}/chembl/api/data/status.json")
    if not status_path.exists():
        status_path.write_text(json.dumps(status, indent=2) + "\n")
    manifest = {
        "prepared_utc": now(), "chembl_status": status, "sources": metadata,
        "versions": {"python": platform.python_version(), "rdkit": rdkit.__version__, "pandas": pd.__version__,
                     "numpy": np.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__},
        "rules": "Unchanged production clean_activities, clean_dataset, standardize_smiles; active >= 6; reference excluded from combined.",
        "derived_sha256": {p.name: sha256(p) for p in DATA.glob("*.csv")},
        "processing_code_sha256": {name: sha256(Path(__file__).resolve().parents[1] / "src" / "pipeline" / name)
                                   for name in ["preprocess.py", "bioactivity_loader.py", "toxicity_loader.py", "combined_loader.py", "split.py"]},
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(pd.DataFrame(counts).to_string(index=False), flush=True)
    print(f"Combined: {len(combined)} unique molecules; snapshot: {DATA}", flush=True)


if __name__ == "__main__":
    main()
