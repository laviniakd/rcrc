"""Central path configuration for HPC pipeline.

All scripts import from here. Override PROJECT_ROOT via the environment
variable REUNIFICATION_ROOT if the project lives somewhere other than
the default.

Expected layout under PROJECT_ROOT:
    originals/
        RJM_RautenstrauchJoest/
            indexes/        # OCR JSON(s)
            photographs/    # images or subfolders of images
        HPL_HarvardPeabody/
            indexes/        # OCR JSON(s)
            photographs/    # (may be empty — photos not on server)
        NBL_NewberryLibrary/
            indexes/        # OCR JSON(s)
            photographs/    # images or subfolders of images
        UMMAA_Umich/
            indexes/        # worcesterglassplatenegativeinventory.csv
            photographs/    # (may be empty — photos not on server)
    processed/              # pipeline outputs (created by scripts)
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("REUNIFICATION_ROOT", Path(__file__).resolve().parent))

# --- Source data ---
ORIGINALS_DIR = PROJECT_ROOT / "originals"

# Collection codes and their directory names
COLLECTIONS = {
    "RJM": "RJM_RautenstrauchJoest",
    "HPL": "HPL_HarvardPeabody",
    "NBL": "NBL_NewberryLibrary",
    "UMMAA": "UMMAA_Umich",
}


def collection_dir(code: str) -> Path:
    return ORIGINALS_DIR / COLLECTIONS[code]


def indexes_dir(code: str) -> Path:
    return collection_dir(code) / "indexes"


def photographs_dir(code: str) -> Path:
    return collection_dir(code) / "photographs"


# --- Pipeline outputs ---
PROCESSED_DIR = PROJECT_ROOT / "processed"
SCAN_OUTPUT = PROCESSED_DIR / "scan.parquet"
OCR_ENTRIES_OUTPUT = PROCESSED_DIR / "ocr_entries.parquet"
MATCH_OUTPUT = PROCESSED_DIR / "description_matches.parquet"
MANIFEST_OUTPUT = PROCESSED_DIR / "manifest.parquet"

# --- Image extensions ---
IMAGE_EXTS = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}
