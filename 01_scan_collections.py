#!/usr/bin/env python3
"""Scan all collections under originals/ and inventory every image and index file.

Produces processed/scan.parquet with one row per image file:
    collection, filename, stem, extension, relative_path, size_bytes,
    width, height, has_index

Also prints a summary of what was found in each collection.

Usage:
    uv run python 01_scan_collections.py
    uv run python 01_scan_collections.py --skip-dimensions   # faster, no Pillow
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from paths import (
    COLLECTIONS,
    IMAGE_EXTS,
    PROCESSED_DIR,
    SCAN_OUTPUT,
    collection_dir,
    indexes_dir,
    photographs_dir,
)

# RJM verso pattern: numeric stem ending in 'v' (e.g. 10022v.jpg)
# These are photos of the back of the physical photograph (handwriting, stamps)
# and should be excluded from the main image inventory.
_RJM_VERSO_RE = re.compile(r"^\d+v$", re.IGNORECASE)


def scan_photographs(code: str, *, read_dimensions: bool = True) -> list[dict]:
    """Walk photographs/ for a collection, return one dict per image file."""
    photo_dir = photographs_dir(code)
    if not photo_dir.exists():
        print(f"  {code}: photographs/ not found at {photo_dir}")
        return []

    rows = []
    skipped_verso = 0
    for p in sorted(photo_dir.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue

        # Skip RJM verso images (backs of photos with handwriting)
        if code == "RJM" and _RJM_VERSO_RE.match(p.stem):
            skipped_verso += 1
            continue

        row = {
            "collection": code,
            "filename": p.name,
            "stem": p.stem,
            "extension": p.suffix.lower(),
            "relative_path": str(p.relative_to(collection_dir(code))),
            "size_bytes": p.stat().st_size,
            "width": None,
            "height": None,
        }

        if read_dimensions:
            try:
                from PIL import Image

                img = Image.open(p)
                row["width"], row["height"] = img.size
                img.close()
            except Exception as e:
                print(f"  Warning: can't read dimensions for {p}: {e}")

        rows.append(row)

    if skipped_verso:
        print(f"  {code}: skipped {skipped_verso} verso images (backs of photos)")
    return rows


def scan_indexes(code: str) -> list[dict]:
    """List all files in indexes/ for a collection."""
    idx_dir = indexes_dir(code)
    if not idx_dir.exists():
        return []
    return [
        {
            "collection": code,
            "filename": p.name,
            "relative_path": str(p.relative_to(collection_dir(code))),
            "size_bytes": p.stat().st_size,
        }
        for p in sorted(idx_dir.rglob("*"))
        if p.is_file() and not p.name.startswith(".")
    ]


def main():
    parser = argparse.ArgumentParser(description="Scan collections and inventory files")
    parser.add_argument(
        "--skip-dimensions",
        action="store_true",
        help="Skip reading image dimensions (faster, no Pillow needed)",
    )
    args = parser.parse_args()

    all_photos = []
    all_indexes = []

    for code in COLLECTIONS:
        print(f"\n=== {code} ({COLLECTIONS[code]}) ===")

        photos = scan_photographs(code, read_dimensions=not args.skip_dimensions)
        indexes = scan_indexes(code)
        all_photos.extend(photos)
        all_indexes.extend(indexes)

        # Summary
        exts = {}
        for r in photos:
            exts[r["extension"]] = exts.get(r["extension"], 0) + 1
        ext_str = ", ".join(f"{n} {e}" for e, n in sorted(exts.items()))
        print(f"  Photographs: {len(photos)} files ({ext_str})")
        print(f"  Indexes: {len(indexes)} files")
        for idx in indexes:
            print(f"    - {idx['filename']} ({idx['size_bytes']:,} bytes)")

    # Build photo dataframe
    if not all_photos:
        print("\nNo photographs found. Check REUNIFICATION_ROOT and directory structure.")
        sys.exit(1)

    df = pd.DataFrame(all_photos)
    df["width"] = df["width"].astype("Int64")
    df["height"] = df["height"].astype("Int64")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SCAN_OUTPUT, index=False)

    # Also save index inventory as a sidecar
    if all_indexes:
        idx_df = pd.DataFrame(all_indexes)
        idx_df.to_parquet(PROCESSED_DIR / "index_files.parquet", index=False)

    print(f"\n=== Summary ===")
    print(f"Total photographs: {len(df)}")
    for code in COLLECTIONS:
        n = len(df[df["collection"] == code])
        if n:
            print(f"  {code}: {n}")
    print(f"Total index files: {len(all_indexes)}")
    print(f"\nSaved: {SCAN_OUTPUT}")


if __name__ == "__main__":
    main()
