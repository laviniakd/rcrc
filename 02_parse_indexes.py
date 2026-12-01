#!/usr/bin/env python3
"""Parse all index files into a unified table of (photo_id, description, source).

Handles two index types:
  - OCR JSON files (NBL, HPL, RJM): Worcester-style photo index notation
    parsed from olmOCR output. Each entry maps a ref like "1-a 3 to 5"
    to a description, expanded into individual photo IDs (01A003, 01A004, 01A005).
  - UMMAA CSV: Worcester glass plate negative inventory with Picture ID,
    Picture Description, and structured metadata columns.

Produces processed/ocr_entries.parquet with columns:
    photo_id, ref, description, page, series_name, subseries, source

Usage:
    uv run python 02_parse_indexes.py
    uv run python 02_parse_indexes.py --ocr-dir /path/to/ocr/jsons  # override
"""

import argparse
import bisect
import csv
import json
import re
from pathlib import Path

import pandas as pd

from paths import COLLECTIONS, OCR_ENTRIES_OUTPUT, PROCESSED_DIR, indexes_dir


# ---------------------------------------------------------------------------
# OCR JSON parsing (ported from src/parse_index.py)
# ---------------------------------------------------------------------------

def _strip_yaml_header(text: str) -> str:
    """Remove the olmOCR YAML front-matter block."""
    return re.sub(r"^---.*?---\s*", "", text, count=1, flags=re.DOTALL)


def _index_ref_to_photo_id(series: str, letter: str, number: str) -> str:
    """Convert index notation to filename-style ID: '1','a','1' -> '01A001'."""
    return f"{int(series):02d}{letter.upper()}{int(number):03d}"


_FRAC = r"\d+(?:[\s-]+\d+/\d+)?"
_ENTRY_RE = re.compile(
    r"(?P<series>\d+)-(?P<letter>[a-zA-Z]+)\s+"
    rf"(?P<start>{_FRAC})"
    rf"(?:\s+(?P<connector>to|and)\s+(?P<end>{_FRAC}))?"
    r"\s*[\.\,]\s*"
)

_SERIES_HEADER_RE = re.compile(
    r"SERIES\s+([\dI]+(?:-\d+/\d+)?)\s*[,\-\u2014]+\s*(?:THE\s+)?([A-Z][A-Za-z\s()]+?)\.?\s*$",
    re.MULTILINE,
)
_SERIES_TOC_RE = re.compile(
    r"SERIES\s+(\d+(?:-\d+/\d+)?)\s*--\s*(?:THE\s+)?([A-Z][A-Z\s()&,/\u00bd]+)",
)
_SUBSERIES_HEADER_RE = re.compile(
    r"(?:^|\n|\s)\s*\d+-([a-z]+)\.\s+([A-Z][^.]+\.)",
)


def _parse_number(num_str: str) -> tuple[int, str | None]:
    num_str = num_str.strip()
    m = re.match(r"(\d+)[\s-]+(\d+/\d+)", num_str)
    if m:
        return int(m.group(1)), m.group(2)
    return int(num_str), None


def _page_number_at(offset: int, page_breaks: list[tuple[int, int]]) -> int:
    for start, page_num in reversed(page_breaks):
        if offset >= start:
            return page_num
    return page_breaks[0][1] if page_breaks else 0


def parse_ocr_json(ocr_path: Path, source_label: str) -> list[dict]:
    """Parse an OCR output JSON and extract photo index entries.

    Returns list of dicts with keys:
        photo_ids, ref, description, page, series_name, subseries, source
    """
    with open(ocr_path) as f:
        data = json.load(f)

    # Build series name lookup from TOC pages
    series_names: dict[str, str] = {}
    for raw_text in data["pages"].values():
        text = _strip_yaml_header(raw_text)
        for sm in _SERIES_TOC_RE.finditer(text):
            series_names[sm.group(1)] = sm.group(2).strip().title()
        for sm in _SERIES_HEADER_RE.finditer(text):
            raw_num = sm.group(1)
            num = "1" if raw_num.upper() == "I" else raw_num
            series_names[num] = sm.group(2).strip().title()

    # Concatenate all pages, tracking page offsets
    unified_parts = []
    page_breaks = []
    offset = 0
    for page_str, raw_text in sorted(data["pages"].items(), key=lambda x: int(x[0])):
        page_num = int(page_str)
        text = _strip_yaml_header(raw_text)
        text = re.sub(r"</?(?:table|tr|td|th)[^>]*>", "", text)
        page_breaks.append((offset, page_num))
        if unified_parts:
            unified_parts.append(" ")
            offset += 1
        unified_parts.append(text)
        offset += len(text)
    unified = "".join(unified_parts)

    # Fix common OCR misreads
    unified = re.sub(r"(?<![a-zA-Z])l-([a-z]+)\s+(\d+)", r"1-\1 \2", unified)
    unified = re.sub(r"(\d+)-0(\d*\s*[\.\,])", r"\1-o\2", unified)

    # Extract headers
    header_events = []
    for sm in _SERIES_HEADER_RE.finditer(unified):
        raw_num = sm.group(1)
        num = "1" if raw_num.upper() == "I" else raw_num
        header_events.append((sm.start(), "series", num))
    for sm in re.finditer(r"SERIES\s+(\d+)\s*[\.\n]", unified):
        header_events.append((sm.start(), "series", sm.group(1)))
    for sm in _SUBSERIES_HEADER_RE.finditer(unified):
        header_events.append((sm.start(), "subseries", (sm.group(1).lower(), sm.group(2).strip())))
    header_events.sort(key=lambda x: x[0])

    section_boundaries = sorted(set(pos for pos, _, _ in header_events))
    for sm in re.finditer(
        r"For\s+(?:Series\s+\d+\s*[-\u2013]\s*[a-z]|all\s+other\s+Series)",
        unified, re.IGNORECASE,
    ):
        section_boundaries.append(sm.start())
    section_boundaries.sort()

    def _find_desc_end(start: int, next_entry_start: int | None) -> int:
        limit = next_entry_start if next_entry_start is not None else len(unified)
        idx = bisect.bisect_left(section_boundaries, start)
        if idx < len(section_boundaries) and section_boundaries[idx] < limit:
            return section_boundaries[idx]
        return limit

    matches = list(_ENTRY_RE.finditer(unified))
    entries = []
    current_series_num = ""
    current_subseries: dict[str, str] = {}
    header_idx = 0

    for i, m in enumerate(matches):
        while header_idx < len(header_events) and header_events[header_idx][0] <= m.start():
            _, kind, val = header_events[header_idx]
            if kind == "series":
                if val != current_series_num:
                    current_series_num = val
                    current_subseries = {}
            else:
                letter, header_text = val
                current_subseries[letter] = header_text
            header_idx += 1

        series = m.group("series")
        letter = m.group("letter")
        start_str = m.group("start")
        connector = m.group("connector")
        end_str = m.group("end")

        desc_start = m.end()
        next_start = matches[i + 1].start() if i + 1 < len(matches) else None
        desc_end = _find_desc_end(desc_start, next_start)
        description = re.sub(r"\s+", " ", unified[desc_start:desc_end].strip())

        ref = f"{series}-{letter} {start_str}"
        if connector and end_str:
            ref += f" {connector} {end_str}"

        start_num, start_frac = _parse_number(start_str)
        photo_ids = []
        if connector and end_str:
            end_num, _ = _parse_number(end_str)
            if connector == "to":
                for n in range(start_num, end_num + 1):
                    photo_ids.append(_index_ref_to_photo_id(series, letter, str(n)))
            else:
                photo_ids.append(_index_ref_to_photo_id(series, letter, str(start_num)))
                photo_ids.append(_index_ref_to_photo_id(series, letter, str(end_num)))
        else:
            photo_ids.append(_index_ref_to_photo_id(series, letter, str(start_num)))

        if start_frac:
            frac_id = f"{int(series):02d}{letter.upper()}{start_num:03d}.5"
            photo_ids = [frac_id]

        if description:
            page_num = _page_number_at(m.start(), page_breaks)
            entry = {
                "photo_ids": photo_ids,
                "ref": ref,
                "description": description,
                "page": page_num,
                "series_name": series_names.get(current_series_num, ""),
                "subseries": current_subseries.get(letter.lower(), ""),
                "source": source_label,
            }
            entries.append(entry)

    return entries


# ---------------------------------------------------------------------------
# UMMAA CSV parsing
# ---------------------------------------------------------------------------

def parse_ummaa_csv(csv_path: Path) -> list[dict]:
    """Parse the Worcester glass plate negative inventory CSV.

    Returns entries in the same schema as OCR entries, with photo_ids
    derived from the Picture ID column.
    """
    entries = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = row.get("Picture ID", "").strip()
            desc = row.get("Picture Description", "").strip()
            if not pid:
                continue

            # Build a combined description from available metadata
            parts = []
            if desc:
                parts.append(desc)
            region = row.get("Island/Region", "").strip()
            location = row.get("Specific Location", "").strip()
            category = row.get("Worcester's Catagory", "").strip()
            if region:
                parts.append(f"[Region: {region}]")
            if location:
                parts.append(f"[Location: {location}]")
            if category:
                parts.append(f"[Category: {category}]")

            entries.append({
                "photo_ids": [pid],
                "ref": pid,
                "description": " ".join(parts) if parts else "",
                "page": 0,
                "series_name": "",
                "subseries": "",
                "source": "UMMAA_csv",
            })

    return entries


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def find_ocr_jsons(code: str) -> list[Path]:
    """Find all .json files in a collection's indexes/ directory."""
    idx_dir = indexes_dir(code)
    if not idx_dir.exists():
        return []
    return sorted(p for p in idx_dir.glob("*.json") if p.stat().st_size > 0)


def find_ummaa_csv() -> Path | None:
    """Find the Worcester CSV in UMMAA indexes/."""
    idx_dir = indexes_dir("UMMAA")
    if not idx_dir.exists():
        return None
    csvs = list(idx_dir.glob("*.csv"))
    if csvs:
        return csvs[0]  # expect exactly one
    return None


def entries_to_dataframe(entries: list[dict]) -> pd.DataFrame:
    """Explode entries so there's one row per (photo_id, source) pair."""
    rows = []
    for entry in entries:
        for pid in entry["photo_ids"]:
            rows.append({
                "photo_id": pid,
                "ref": entry["ref"],
                "description": entry["description"],
                "page": entry["page"],
                "series_name": entry["series_name"],
                "subseries": entry.get("subseries", ""),
                "source": entry["source"],
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Parse all index files into unified table")
    parser.add_argument(
        "--ocr-dir",
        type=Path,
        default=None,
        help="Override: directory containing all OCR JSONs (instead of per-collection indexes/)",
    )
    args = parser.parse_args()

    all_entries = []

    # --- OCR indexes (NBL, HPL, RJM) ---
    ocr_sources = ["NBL", "HPL", "RJM"]
    for code in ocr_sources:
        if args.ocr_dir:
            # Look for files matching the collection code
            jsons = sorted(args.ocr_dir.glob(f"*{code.lower()}*json")) + sorted(
                args.ocr_dir.glob(f"*{COLLECTIONS[code].lower()}*json")
            )
        else:
            jsons = find_ocr_jsons(code)

        if not jsons:
            print(f"{code}: no OCR JSONs found")
            continue

        for json_path in jsons:
            source_label = f"{code}_{json_path.stem}"
            print(f"{code}: parsing {json_path.name} ...", end=" ")
            entries = parse_ocr_json(json_path, source_label)
            print(f"{len(entries)} entries")
            all_entries.extend(entries)

    # --- UMMAA CSV ---
    csv_path = find_ummaa_csv()
    if csv_path:
        print(f"UMMAA: parsing {csv_path.name} ...", end=" ")
        ummaa_entries = parse_ummaa_csv(csv_path)
        print(f"{len(ummaa_entries)} entries")
        all_entries.extend(ummaa_entries)
    else:
        print("UMMAA: no CSV found in indexes/")

    if not all_entries:
        print("\nNo entries parsed. Check that index files are in place.")
        return

    # Explode to one row per photo_id and deduplicate
    df = entries_to_dataframe(all_entries)

    # Deduplicate: same photo_id + first 60 chars of description = duplicate
    df["_dedup_key"] = df["photo_id"] + "|" + df["description"].str[:60]
    before = len(df)
    df = df.drop_duplicates(subset="_dedup_key").drop(columns="_dedup_key")
    deduped = before - len(df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OCR_ENTRIES_OUTPUT, index=False)

    print(f"\n=== Summary ===")
    print(f"Total entries (exploded): {len(df)} ({deduped} duplicates removed)")
    print(f"Unique photo IDs: {df['photo_id'].nunique()}")
    print(f"By source:")
    for src, count in df["source"].value_counts().items():
        print(f"  {src}: {count}")
    print(f"\nSaved: {OCR_ENTRIES_OUTPUT}")


if __name__ == "__main__":
    main()
