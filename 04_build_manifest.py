#!/usr/bin/env python3
"""Build the unified manifest parquet from scan + parsed indexes + description matches.

Joins:
  1. scan.parquet (image inventory from 01_scan_collections.py)
  2. ocr_entries.parquet (index descriptions from 02_parse_indexes.py)
  3. description_matches.parquet (OCR↔CSV fuzzy matches from 03_match_descriptions.py)

The manifest has one row per image file. Each image gets:
  - Its own metadata (collection, path, dimensions)
  - A canonical photo_id (extracted from filename where possible)
  - All index descriptions that reference that photo_id (JSON array)
  - Worcester CSV metadata if matched via photo_id or fuzzy description match
  - Cross-collection flag: whether this photo_id appears in multiple collections

Produces processed/manifest.parquet.

Usage:
    uv run python 04_build_manifest.py
"""

import json
import re
from pathlib import Path

import pandas as pd

from paths import MANIFEST_OUTPUT, MATCH_OUTPUT, OCR_ENTRIES_OUTPUT, PROCESSED_DIR, SCAN_OUTPUT, indexes_dir


def _load_rjm_mapping() -> dict[str, str] | None:
    """Try to load an RJM institutional-ID → Worcester-ID mapping.

    Looks for a CSV in RJM indexes/ with columns like 'rjm_id' and
    'worcester_id' (or 'photo_id'). Returns a dict mapping
    'RJM_10022' → '01A003' style, or None if no mapping file exists.
    """
    import csv as csv_mod

    rjm_idx = indexes_dir("RJM")
    if not rjm_idx.exists():
        return None

    # Look for any CSV that might be a mapping file (not the OCR JSONs)
    for p in rjm_idx.glob("*.csv"):
        with open(p, encoding="utf-8") as f:
            reader = csv_mod.DictReader(f)
            cols = [c.lower().strip() for c in (reader.fieldnames or [])]
            # Need some column with 'rjm' and some with 'worcester' or 'photo'
            rjm_col = next((c for c in reader.fieldnames if "rjm" in c.lower()), None)
            wor_col = next(
                (c for c in reader.fieldnames if "worcester" in c.lower() or "photo_id" in c.lower()),
                None,
            )
            if rjm_col and wor_col:
                mapping = {}
                f.seek(0)
                next(reader)  # skip header re-read
                reader = csv_mod.DictReader(f)
                for row in reader:
                    rjm_id = row[rjm_col].strip()
                    wor_id = row[wor_col].strip()
                    if rjm_id and wor_id:
                        mapping[f"RJM_{rjm_id}"] = wor_id
                if mapping:
                    print(f"  Loaded RJM mapping from {p.name}: {len(mapping)} entries")
                    return mapping

    return None


def extract_photo_id(stem: str, collection: str) -> str | None:
    """Try to extract a canonical photo ID from a filename stem.

    Collection-specific logic:
        UMMAA (Michigan): 01A001, 23G006_Cotabato, etc. -> Worcester photo ID
        NBL (Newberry):   ..._box_00020_000003_02 -> "NBL_20_000003"
                          ..._box_00001_a_000001_01 -> 01A001 (with subseries letter)
        RJM:              10022.jpg -> "RJM_10022" (institutional numbering,
                          no Worcester ID mapping from filename alone)
        HPL:              no photos on server currently
    """
    # UMMAA / Michigan-style: starts with 2-digit series + letter + 3-digit number
    if collection in ("UMMAA", "HPL"):
        m = re.match(r"^(\d{2}[A-Z]{1,3}\d{3}(?:\.\d+)?)", stem)
        return m.group(1) if m else None

    # NBL / Newberry-style: two variants
    if collection == "NBL":
        # With subseries letter: box_00001_a_000001_01 -> 01A001
        m = re.search(r"box_(\d+)_([a-z])_(\d+)_\d+$", stem)
        if m:
            series = int(m.group(1))
            letter = m.group(2).upper()
            number = int(m.group(3))
            return f"{series:02d}{letter}{number:03d}"
        # Without subseries letter: box_00020_000003_02 -> NBL_20_3
        m = re.search(r"box_(\d+)_(\d+)_\d+$", stem)
        if m:
            series = int(m.group(1))
            number = int(m.group(2))
            return f"NBL_{series:02d}_{number:06d}"
        return None

    # RJM: plain numeric (10022.jpg); verso already filtered by 01_scan
    if collection == "RJM":
        m = re.match(r"^(\d+)$", stem)
        return f"RJM_{m.group(1)}" if m else None

    return None


def main():
    # Load inputs
    print("Loading scan...")
    scan = pd.read_parquet(SCAN_OUTPUT)
    print(f"  {len(scan)} image files across {scan['collection'].nunique()} collections")

    has_ocr = Path(OCR_ENTRIES_OUTPUT).exists()
    has_matches = Path(MATCH_OUTPUT).exists()

    ocr_entries = pd.read_parquet(OCR_ENTRIES_OUTPUT) if has_ocr else pd.DataFrame()
    matches = pd.read_parquet(MATCH_OUTPUT) if has_matches else pd.DataFrame()

    if has_ocr:
        print(f"  {len(ocr_entries)} index entries")
    if has_matches:
        print(f"  {len(matches)} description matches")

    # --- Extract photo IDs from filenames ---
    # photo_id is the canonical identifier (Worcester-style where possible,
    # collection-prefixed otherwise). institutional_id preserves the
    # original filename-based ID for tracking provenance.
    scan["photo_id"] = scan.apply(lambda r: extract_photo_id(r["stem"], r["collection"]), axis=1)
    scan["institutional_id"] = scan["photo_id"].copy()
    id_rate = scan["photo_id"].notna().mean()
    print(f"\nPhoto ID extraction: {scan['photo_id'].notna().sum()}/{len(scan)} ({id_rate:.0%})")

    # --- Attempt RJM institutional→Worcester ID mapping ---
    # RJM OCR indexes reference Worcester photo IDs (e.g. "1-a 3" → 01A003).
    # If there's any mapping file or if the RJM index metadata contains
    # their institutional numbers alongside Worcester refs, we can link them.
    # For now, check if a mapping CSV exists in RJM indexes/.
    rjm_mapping = _load_rjm_mapping()
    if rjm_mapping is not None:
        rjm_mask = scan["collection"] == "RJM"
        before_mapped = scan.loc[rjm_mask, "photo_id"].str.startswith("RJM_").sum()
        scan.loc[rjm_mask, "photo_id"] = scan.loc[rjm_mask, "institutional_id"].map(
            lambda x: rjm_mapping.get(x, x)
        )
        after_mapped = scan.loc[rjm_mask, "photo_id"].str.startswith("RJM_").sum()
        mapped_count = before_mapped - after_mapped
        print(f"RJM ID mapping: {mapped_count} photos mapped to Worcester IDs")
    else:
        rjm_count = (scan["collection"] == "RJM").sum()
        if rjm_count > 0:
            print(f"RJM: no mapping file found — {rjm_count} photos have institutional IDs only")
            print(f"  (Place a CSV with columns 'rjm_id,worcester_id' in RJM indexes/ to enable mapping)")

    # --- Join index descriptions ---
    # Group OCR entries by photo_id into JSON arrays
    if has_ocr and not ocr_entries.empty:
        desc_agg = (
            ocr_entries.groupby("photo_id")
            .apply(
                lambda g: json.dumps(
                    [
                        {
                            "ref": r["ref"],
                            "description": r["description"],
                            "source": r["source"],
                            "series_name": r["series_name"],
                        }
                        for _, r in g.iterrows()
                    ]
                ),
                include_groups=False,
            )
            .reset_index()
            .rename(columns={0: "index_descriptions"})
        )
        scan = scan.merge(desc_agg, on="photo_id", how="left")
        matched_descs = scan["index_descriptions"].notna().sum()
        print(f"Index descriptions joined: {matched_descs} images have descriptions")
    else:
        scan["index_descriptions"] = pd.Series(dtype="string")

    # --- Join Worcester CSV metadata via description matches ---
    if has_matches and not matches.empty:
        # For each csv_photo_id, take the best match (highest similarity)
        best_matches = matches.sort_values("similarity", ascending=False).drop_duplicates(
            subset="csv_photo_id", keep="first"
        )
        worcester_cols = best_matches[
            [
                "csv_photo_id",
                "csv_description",
                "csv_region",
                "csv_location",
                "csv_category",
                "ocr_ref",
                "ocr_source",
                "similarity",
            ]
        ].rename(
            columns={
                "csv_photo_id": "photo_id",
                "csv_description": "worcester_description",
                "csv_region": "worcester_region",
                "csv_location": "worcester_location",
                "csv_category": "worcester_category",
                "ocr_ref": "matched_ocr_ref",
                "ocr_source": "matched_ocr_source",
                "similarity": "match_similarity",
            }
        )
        scan = scan.merge(worcester_cols, on="photo_id", how="left")
        matched_w = scan["worcester_description"].notna().sum()
        print(f"Worcester metadata joined: {matched_w} images have CSV metadata")
    else:
        for col in [
            "worcester_description", "worcester_region", "worcester_location",
            "worcester_category", "matched_ocr_ref", "matched_ocr_source", "match_similarity",
        ]:
            scan[col] = pd.Series(dtype="string") if col != "match_similarity" else pd.Series(dtype="float64")

    # --- Cross-collection flag ---
    # Mark photo_ids that appear in more than one collection
    if scan["photo_id"].notna().any():
        id_collections = (
            scan[scan["photo_id"].notna()]
            .groupby("photo_id")["collection"]
            .apply(lambda x: list(x.unique()))
            .reset_index()
            .rename(columns={"collection": "collections_present"})
        )
        id_collections["cross_collection"] = id_collections["collections_present"].apply(len) > 1
        id_collections["collections_present"] = id_collections["collections_present"].apply(json.dumps)
        scan = scan.merge(
            id_collections[["photo_id", "cross_collection", "collections_present"]],
            on="photo_id",
            how="left",
        )
        scan["cross_collection"] = scan["cross_collection"].fillna(False)
        cross_count = scan["cross_collection"].sum()
        print(f"Cross-collection images: {cross_count}")
    else:
        scan["cross_collection"] = False
        scan["collections_present"] = pd.Series(dtype="string")

    # --- Save ---
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    scan.to_parquet(MANIFEST_OUTPUT, index=False)

    print(f"\n=== Manifest ===")
    print(f"Shape: {scan.shape}")
    print(f"Columns: {list(scan.columns)}")
    print(f"\nPer collection:")
    for code, group in scan.groupby("collection"):
        has_desc = group["index_descriptions"].notna().sum()
        has_wor = group.get("worcester_description", pd.Series()).notna().sum()
        print(f"  {code}: {len(group)} images, {has_desc} with index descriptions, {has_wor} with Worcester metadata")
    print(f"\nSaved: {MANIFEST_OUTPUT}")


if __name__ == "__main__":
    main()
