"""Load an independent EPA invitrodb v4.3 exploration snapshot.

Run from ai/: PYTHONPATH=src python -m pipeline.epa_loader
No production caches, training labels, or frozen baselines are modified.
The default result subset is three human enzyme and three viability endpoints;
complete annotations, cytotoxicity-burst summaries and analytical QC are retained.
"""

import argparse
import hashlib
import json
import re
import struct
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from pipeline.preprocess import standardize_smiles

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "epa"
RELEASE = "invitrodb v4.3 AUG2025"
RELEASE_URL = "https://doi.org/10.23645/epacomptox.6062623.v14"
DEFAULT_AEIDS = (198, 254, 395, 429, 1187, 2573)
SMALL_FILES = {
    "annotations": ("68af6bd3e4b02565fc7c3aa8", "assay_annotations_invitrodb_v4_3_AUG2025.xlsx", 1088201),
    "target_mappings": ("68af6bd3e4b02565fc7c3aa0", "assay_target_mappings_invitrodb_v4_3_AUG2025.xlsx", 97652),
    "cytotox": ("68af6bd3e4b02565fc7c3aa4", "cytotox_invitrodb_v4_3_AUG2025.xlsx", 943302),
    "analytical_qc": ("68af6bd3e4b02565fc7c3ab8", "analytical_qc_invitrodb_v4_3_AUG2025.xlsx", 2915329),
}
RESULT_ZIP_URL = "https://clowder.edap-cluster.com/files/6a85a260e4b0731a36bd04cc/blob"
RESULT_ZIP_BYTES = 192901527
STRUCTURE_ZIP_URL = "https://clowder.edap-cluster.com/files/69529775e4b0731a616efc4b/blob"
STRUCTURE_ZIP_BYTES = 289824966
STRUCTURE_RELEASE = "DSSTox CCD dump 2025-12-09 (published 2025-12-29)"
RESULT_METADATA = {
    "RESULT_TYPE", "RESULT_DESCR", "RESULT_UNIT",
    "RESULT_ATTR_CONC_MICROMOL", "RESULT_IS_ACTIVE_CONCENTRATION",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _range_response(url, start, end, size):
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    response = urllib.request.urlopen(request, timeout=180)
    expected = f"bytes {start}-{end}/{size}"
    if response.status != 206 or response.headers.get("Content-Range") != expected:
        response.close()
        raise RuntimeError(f"EPA byte range not honored: {url}; expected {expected}")
    return response


def _range_bytes(url, start, end, size):
    with _range_response(url, start, end, size) as response:
        data = response.read(end - start + 2)
    if len(data) != end - start + 1:
        raise RuntimeError("Truncated EPA byte-range response")
    return data


def _parse_directory(data):
    entries, position = [], 0
    while position < len(data):
        header = struct.unpack("<4s6H3L5H2L", data[position:position + 46])
        if header[0] != b"PK\x01\x02" or header[3] & 1:
            raise ValueError("Invalid or encrypted EPA ZIP directory")
        length = 46 + header[10] + header[11] + header[12]
        if position + length > len(data):
            raise ValueError("Truncated EPA ZIP directory entry")
        name = data[position + 46:position + 46 + header[10]].decode(
            "utf-8" if header[3] & 2048 else "cp437"
        )
        if 0xFFFFFFFF in (header[8], header[9], header[16]):
            raise ValueError("These selected EPA archives must use non-ZIP64 entries")
        entries.append({"name": name, "compression": header[4],
                        "compressed_bytes": header[8], "bytes": header[9],
                        "offset": header[16], "crc32": header[7]})
        position += length
    return entries


def _zip_index(url, size, path):
    if path.exists():
        index = json.loads(path.read_text())
        if index["url"] != url or index["archive_bytes"] != size:
            raise RuntimeError(f"EPA archive cache has a different source: {path}")
        return index
    start = max(0, size - 65557)
    tail = _range_bytes(url, start, size - 1, size)
    eocd_position = tail.rfind(b"PK\x05\x06")
    if eocd_position < 0:
        raise ValueError("EPA ZIP end-of-directory record missing")
    end = struct.unpack("<4s4H2LH", tail[eocd_position:eocd_position + 22])
    if end[1] or end[2] or end[3] != end[4] or end[6] == 0xFFFFFFFF:
        raise ValueError("Unsupported multi-disk or ZIP64 EPA archive")
    cd_start, cd_size = end[6], end[5]
    directory = (tail[cd_start - start:cd_start - start + cd_size]
                 if cd_start >= start else _range_bytes(url, cd_start, cd_start + cd_size - 1, size))
    entries = _parse_directory(directory)
    if len(entries) != end[4]:
        raise ValueError("EPA ZIP entry count does not match directory")
    index = {"url": url, "archive_bytes": size, "directory_start": cd_start,
             "directory_bytes": cd_size, "entries": entries}
    path.write_text(json.dumps(index, indent=2) + "\n")
    return index


def _cache_member(index, entry, path):
    if path.exists():
        count, crc = 0, 0
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                count += len(chunk)
                crc = zlib.crc32(chunk, crc)
        if count != entry["bytes"] or crc != entry["crc32"]:
            raise RuntimeError(f"EPA member cache changed or incomplete: {path}")
        return
    url, size, offset = index["url"], index["archive_bytes"], entry["offset"]
    header = struct.unpack("<4s5H3L2H", _range_bytes(url, offset, offset + 29, size))
    if header[0] != b"PK\x03\x04" or header[2] & 1 or header[3] != entry["compression"]:
        raise ValueError("EPA ZIP local header does not match directory")
    start = offset + 30 + header[9] + header[10]
    if entry["compression"] not in (0, 8):
        raise ValueError("Unsupported EPA ZIP compression")
    decoder = zlib.decompressobj(-15) if entry["compression"] == 8 else None
    temporary = path.with_suffix(path.suffix + ".part")
    received, written, crc = 0, 0, 0
    print(f"Downloading EPA member {entry['name']} ({entry['compressed_bytes']:,} compressed bytes)", flush=True)
    with _range_response(url, start, start + entry["compressed_bytes"] - 1, size) as response, temporary.open("wb") as output:
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            received += len(chunk)
            decoded = decoder.decompress(chunk) if decoder else chunk
            output.write(decoded)
            written += len(decoded)
            crc = zlib.crc32(decoded, crc)
    if received != entry["compressed_bytes"] or written != entry["bytes"] or crc != entry["crc32"] or (decoder and not decoder.eof):
        raise RuntimeError(f"Incomplete or corrupt EPA ZIP member: {entry['name']}")
    temporary.replace(path)


def parse_assay_results(workbook, aeid, endpoint):
    """Preserve sample records; outcome 3 is unknown, never an inactive label."""
    raw = pd.read_excel(workbook, sheet_name="Results")
    required = ["PUBCHEM_RESULT_TAG", "PUBCHEM_EXT_DATASOURCE_REGID",
                "PUBCHEM_ACTIVITY_OUTCOME", "PUBCHEM_ACTIVITY_URL", "AC50", "HITC", "BMD"]
    missing = set(required) - set(raw.columns)
    if missing:
        raise ValueError(f"EPA Results missing columns: {sorted(missing)}")
    units = raw.loc[raw.PUBCHEM_RESULT_TAG.eq("RESULT_UNIT")]
    if len(units) != 1 or units.iloc[0]["AC50"] != "MICROMOLAR" or units.iloc[0]["BMD"] != "MICROMOLAR":
        raise ValueError("EPA potency fields must be explicitly micromolar")
    records = raw.loc[~raw.PUBCHEM_RESULT_TAG.isin(RESULT_METADATA)].copy()
    tags = pd.to_numeric(records.PUBCHEM_RESULT_TAG, errors="raise")
    if tags.isna().any() or tags.le(0).any() or tags.mod(1).ne(0).any() or tags.duplicated().any():
        raise ValueError("EPA result tags must be unique positive integers")
    outcome = pd.to_numeric(records.PUBCHEM_ACTIVITY_OUTCOME, errors="raise")
    if not outcome.isin([1, 2, 3]).all():
        raise ValueError("Unexpected EPA activity outcome")
    hitc = pd.to_numeric(records.HITC, errors="raise")
    inconsistent = ((outcome.eq(1) & ~(hitc.ge(0) & hitc.lt(.9))) |
                    (outcome.eq(2) & ~hitc.ge(.9)))
    if inconsistent.any():
        raise ValueError("EPA binary outcome disagrees with documented HITC threshold")
    ids = records.PUBCHEM_ACTIVITY_URL.str.findall(r"DTXSID\d+")
    if not ids.map(lambda values: isinstance(values, list) and len(values) == 1).all():
        raise ValueError("EPA result needs exactly one DTXSID activity URL")
    if records.PUBCHEM_EXT_DATASOURCE_REGID.isna().any():
        raise ValueError("EPA sample identifier missing")
    return pd.DataFrame({"aeid": aeid, "endpoint": endpoint,
                         "sample_id": records.PUBCHEM_EXT_DATASOURCE_REGID,
                         "dsstox_substance_id": ids.str[0],
                         "activity_outcome": outcome.astype(int),
                         "active": outcome.map({1: 0., 2: 1.}), "hitc": hitc,
                         "ac50_um": pd.to_numeric(records.AC50, errors="raise"),
                         "bmd_um": pd.to_numeric(records.BMD, errors="raise")}).reset_index(drop=True)


def resolve_structures(raw, substance_ids):
    """Keep unresolved identities; never choose between distinct model structures."""
    lookup = {s: standardize_smiles(s) for s in raw.SMILES.dropna().unique() if isinstance(s, str)}
    raw = raw.assign(model_smiles=raw.SMILES.map(lookup))
    groups = {sid: group for sid, group in raw.groupby("DTXSID", sort=False)}
    rows = []
    for sid in sorted(set(substance_ids)):
        group = groups.get(sid)
        source, smiles = None, None
        if group is None:
            status = "not_in_structure_release"
        else:
            sources = sorted(set(group.SMILES.dropna()))
            source = sources[0] if len(sources) == 1 else None
            models = group.model_smiles.dropna().unique()
            if len(models) > 1 or (len(models) and group.SMILES.notna().any() and group.loc[group.SMILES.notna(), "model_smiles"].isna().any()):
                status = "ambiguous"
            elif len(models) == 1:
                status, smiles = "resolved", models[0]
            else:
                status = "invalid_smiles" if sources else "missing_smiles"
        rows.append({"dsstox_substance_id": sid, "source_smiles": source, "smiles": smiles,
                     "structure_status": status, "structure_source": STRUCTURE_RELEASE})
    return pd.DataFrame(rows)


def _record_source(manifest, path, url, **details):
    manifest["files"][f"raw/{path.name}"] = {"url": url, "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "cache_mtime_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
        **details}


def load_epa_data(data_dir=None, aeids=None):
    """Acquire/load official metadata, chosen results and requested DSSTox structures."""
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "source_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        for name, spec in previous["files"].items():
            path = root / name
            if not path.exists() or sha256(path) != spec["sha256"]:
                raise RuntimeError(f"EPA source snapshot changed: {path}")
    selected = tuple(dict.fromkeys(DEFAULT_AEIDS if aeids is None else aeids))
    if not selected:
        raise ValueError("Select at least one EPA assay endpoint")
    manifest = {"release": RELEASE, "release_url": RELEASE_URL,
                "created_utc": datetime.now(timezone.utc).isoformat(), "selected_aeids": list(selected),
                "scope": "Full annotations/cytotox/QC; selected official 2026-08-18 PubChem export endpoints; DSSTox 2025-12-09 structures",
                "active_definition": "Original outcome 1=inactive, 2=active (HITC>=0.90), 3=unknown/not-applicable; AC50 is not IC50",
                "limitations": ["Selected export lacks mc6 curve-fit caution flags", "Analytical QC is preserved, not automatically treated as a training filter", "Cytotox 1000 uM may be a default, not measured potency"],
                "files": {}}
    frames = {}
    for key, (file_id, filename, expected_size) in SMALL_FILES.items():
        url = f"https://clowder.edap-cluster.com/api/files/{file_id}/blob"
        path = raw_dir / filename
        if not path.exists():
            with urllib.request.urlopen(url, timeout=180) as response:
                data = response.read(expected_size + 1)
            if len(data) != expected_size:
                raise RuntimeError(f"EPA standalone file size changed: {filename}")
            path.write_bytes(data)
        if path.stat().st_size != expected_size:
            raise RuntimeError(f"EPA standalone cache incomplete: {filename}")
        frames[key] = pd.read_excel(path, sheet_name="annotations_combined" if key == "annotations" else 0)
        _record_source(manifest, path, url)
    annotations = frames["annotations"].set_index("aeid")
    if not annotations.index.is_unique:
        raise ValueError("EPA annotations must have one row per assay endpoint ID")
    index_path = raw_dir / "pubchem_archive_directory.json"
    index = _zip_index(RESULT_ZIP_URL, RESULT_ZIP_BYTES, index_path)
    _record_source(manifest, index_path, RESULT_ZIP_URL, kind="ZIP directory, not full archive")
    entries = {int(match.group(1)): item for item in index["entries"]
               if (match := re.search(r"_aeid(\d+)_", item["name"]))}
    results = []
    for aeid in selected:
        if aeid not in annotations.index or aeid not in entries:
            raise ValueError(f"EPA endpoint {aeid} absent from annotations or official result export")
        entry = entries[aeid]
        path = raw_dir / Path(entry["name"]).name
        _cache_member(index, entry, path)
        frame = parse_assay_results(path, aeid, annotations.loc[aeid, "assay_component_endpoint_name"])
        results.append(frame.assign(source_file=path.name))
        _record_source(manifest, path, RESULT_ZIP_URL, zip_member=entry["name"], crc32=entry["crc32"])
    frames["assay_results"] = pd.concat(results, ignore_index=True)
    ids = set(frames["cytotox"].dsstox_substance_id.dropna()) | set(frames["assay_results"].dsstox_substance_id)
    structure_index_path = raw_dir / "dsstox_archive_directory.json"
    structure_index = _zip_index(STRUCTURE_ZIP_URL, STRUCTURE_ZIP_BYTES, structure_index_path)
    entry = next(e for e in structure_index["entries"] if e["name"].endswith("/DSSToxCCDdump.csv"))
    structure_path = raw_dir / "DSSToxCCDdump.csv"
    _cache_member(structure_index, entry, structure_path)
    _record_source(manifest, structure_index_path, STRUCTURE_ZIP_URL, kind="ZIP directory, not full archive")
    _record_source(manifest, structure_path, STRUCTURE_ZIP_URL, zip_member=entry["name"], crc32=entry["crc32"], release=STRUCTURE_RELEASE)
    chunks = []
    for chunk in pd.read_csv(structure_path, usecols=["DTXSID", "SMILES"], dtype=str, chunksize=50000):
        matches = chunk.loc[chunk.DTXSID.isin(ids)]
        if len(matches):
            chunks.append(matches)
    structures = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=["DTXSID", "SMILES"])
    frames["structures"] = resolve_structures(structures, ids)
    for key, frame in frames.items():
        frame.to_csv(root / f"{key}.csv", index=False)
    manifest["rows"] = {key: len(frame) for key, frame in frames.items()}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--aeids", nargs="+", type=int, default=list(DEFAULT_AEIDS))
    args = parser.parse_args()
    frames = load_epa_data(args.data_dir, args.aeids)
    print(json.dumps({key: len(frame) for key, frame in frames.items()}, indent=2))
    print(f"Saved independent EPA snapshot: {args.data_dir}")


if __name__ == "__main__":
    main()
