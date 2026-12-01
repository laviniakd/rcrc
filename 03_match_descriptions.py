#!/usr/bin/env python3
"""Fuzzy-match OCR index descriptions against the UMMAA Worcester CSV descriptions.

Reads ocr_entries.parquet (from 02_parse_indexes.py), separates UMMAA_csv
entries from OCR entries, and uses TF-IDF + SequenceMatcher to find the
best OCR description for each Worcester CSV description.

Produces processed/description_matches.parquet with columns:
    csv_photo_id, csv_description, csv_region, csv_location, csv_category,
    ocr_ref, ocr_photo_ids, ocr_description, ocr_series, ocr_source,
    similarity, ocr_page

Usage:
    uv run python 03_match_descriptions.py
    uv run python 03_match_descriptions.py --min-similarity 0.6
"""

import argparse
import json
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from paths import MATCH_OUTPUT, OCR_ENTRIES_OUTPUT, PROCESSED_DIR

MIN_SIMILARITY = 0.55
TOP_K = 20
BATCH_SIZE = 500


def load_entries() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load OCR entries, split into UMMAA CSV rows and OCR rows."""
    df = pd.read_parquet(OCR_ENTRIES_OUTPUT)
    csv_mask = df["source"] == "UMMAA_csv"
    csv_df = df[csv_mask].copy()
    ocr_df = df[~csv_mask].copy()
    return csv_df, ocr_df


def extract_csv_metadata(description: str) -> dict:
    """Pull bracketed metadata out of the combined UMMAA description."""
    region = location = category = ""
    import re

    m = re.search(r"\[Region:\s*([^\]]+)\]", description)
    if m:
        region = m.group(1).strip()
    m = re.search(r"\[Location:\s*([^\]]+)\]", description)
    if m:
        location = m.group(1).strip()
    m = re.search(r"\[Category:\s*([^\]]+)\]", description)
    if m:
        category = m.group(1).strip()

    # Strip metadata brackets from description text
    clean = re.sub(r"\s*\[[A-Z][a-z]+:\s*[^\]]+\]", "", description).strip()
    return {
        "clean_description": clean,
        "region": region,
        "location": location,
        "category": category,
    }


def match_descriptions(
    csv_df: pd.DataFrame,
    ocr_df: pd.DataFrame,
    min_similarity: float = MIN_SIMILARITY,
) -> pd.DataFrame:
    """TF-IDF candidate retrieval + SequenceMatcher refinement."""
    # Group OCR entries back by ref to get unique descriptions
    ocr_grouped = (
        ocr_df.groupby(["ref", "source", "description", "page", "series_name"])
        .agg(photo_ids=("photo_id", list))
        .reset_index()
    )

    # Extract clean UMMAA descriptions
    csv_meta = csv_df["description"].apply(extract_csv_metadata).apply(pd.Series)
    csv_records = pd.concat([csv_df[["photo_id"]].reset_index(drop=True), csv_meta], axis=1)

    ocr_texts = ocr_grouped["description"].str.lower().tolist()
    csv_texts = csv_records["clean_description"].str.lower().tolist()

    print(f"  Building TF-IDF matrix ({len(ocr_texts)} OCR x {len(csv_texts)} CSV)...")
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=50000)
    all_texts = ocr_texts + csv_texts
    tfidf = vectorizer.fit_transform(all_texts)
    ocr_tfidf = tfidf[: len(ocr_texts)]
    csv_tfidf = tfidf[len(ocr_texts) :]

    print("  Computing cosine similarities in batches...")
    matches = []
    for batch_start in range(0, len(csv_records), BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, len(csv_records))
        batch_sim = cosine_similarity(csv_tfidf[batch_start:batch_end], ocr_tfidf)

        for i_in_batch, csv_idx in enumerate(range(batch_start, batch_end)):
            csv_row = csv_records.iloc[csv_idx]
            csv_lower = csv_texts[csv_idx]

            top_indices = np.argsort(batch_sim[i_in_batch])[-TOP_K:][::-1]
            best_score = 0.0
            best_ocr_idx = None

            for ocr_idx in top_indices:
                if batch_sim[i_in_batch][ocr_idx] < 0.1:
                    break
                entry_lower = ocr_texts[ocr_idx]

                if csv_lower == entry_lower:
                    score = 1.0
                elif csv_lower in entry_lower or entry_lower in csv_lower:
                    score = 0.95
                else:
                    score = SequenceMatcher(None, csv_lower, entry_lower).ratio()

                if score > best_score:
                    best_score = score
                    best_ocr_idx = ocr_idx

            if best_ocr_idx is not None and best_score >= min_similarity:
                ocr_row = ocr_grouped.iloc[best_ocr_idx]
                matches.append({
                    "csv_photo_id": csv_row["photo_id"],
                    "csv_description": csv_row["clean_description"],
                    "csv_region": csv_row["region"],
                    "csv_location": csv_row["location"],
                    "csv_category": csv_row["category"],
                    "ocr_ref": ocr_row["ref"],
                    "ocr_photo_ids": json.dumps(ocr_row["photo_ids"]),
                    "ocr_description": ocr_row["description"],
                    "ocr_series": ocr_row["series_name"],
                    "ocr_source": ocr_row["source"],
                    "similarity": round(best_score, 3),
                    "ocr_page": ocr_row["page"],
                })

        if batch_end % 1000 == 0 or batch_end == len(csv_records):
            print(f"  Processed {batch_end}/{len(csv_records)} CSV rows, {len(matches)} matches")

    return pd.DataFrame(matches)


def main():
    parser = argparse.ArgumentParser(description="Fuzzy-match OCR to Worcester CSV descriptions")
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=MIN_SIMILARITY,
        help=f"Minimum similarity threshold (default: {MIN_SIMILARITY})",
    )
    args = parser.parse_args()

    print("Loading parsed entries...")
    csv_df, ocr_df = load_entries()
    print(f"  UMMAA CSV entries: {len(csv_df)}")
    print(f"  OCR entries: {len(ocr_df)}")

    if csv_df.empty:
        print("No UMMAA CSV entries found. Run 02_parse_indexes.py with the Worcester CSV first.")
        return
    if ocr_df.empty:
        print("No OCR entries found. Run 02_parse_indexes.py with OCR JSONs first.")
        return

    print(f"\nMatching (min similarity: {args.min_similarity:.0%})...")
    matches_df = match_descriptions(csv_df, ocr_df, min_similarity=args.min_similarity)

    if matches_df.empty:
        print("No matches found.")
        return

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    matches_df.to_parquet(MATCH_OUTPUT, index=False)

    # Stats
    bands = {"exact (1.0)": 0, "high (0.8-0.99)": 0, "medium (0.6-0.79)": 0, "low (0.55-0.59)": 0}
    for s in matches_df["similarity"]:
        if s >= 1.0:
            bands["exact (1.0)"] += 1
        elif s >= 0.8:
            bands["high (0.8-0.99)"] += 1
        elif s >= 0.6:
            bands["medium (0.6-0.79)"] += 1
        else:
            bands["low (0.55-0.59)"] += 1

    print(f"\n=== Summary ===")
    print(f"Total matches: {len(matches_df)}")
    for band, count in bands.items():
        print(f"  {band}: {count}")
    print(f"Unique CSV IDs matched: {matches_df['csv_photo_id'].nunique()} / {len(csv_df)}")
    print(f"\nMatches by OCR source:")
    for src, count in matches_df["ocr_source"].value_counts().items():
        print(f"  {src}: {count}")
    print(f"\nSaved: {MATCH_OUTPUT}")


if __name__ == "__main__":
    main()
