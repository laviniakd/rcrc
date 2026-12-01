# rcrc

Reunification Collection Research Codebase — pipeline for building a unified manifest across four overlapping ethnographic photograph collections (early 1900s Philippines, Dean Worcester).

## Collections

| Code | Institution | Photos on server? | Index type |
|------|------------|-------------------|------------|
| **UMMAA** | U. Michigan Museum of Anthropology | No | Worcester CSV inventory |
| **NBL** | Newberry Library | Yes | olmOCR JSON |
| **HPL** | Harvard Peabody Library | No | olmOCR JSON |
| **RJM** | Rautenstrauch-Joest Museum | Yes | olmOCR JSON |

## Setup

```bash
uv sync                    # base deps (steps 01-04)
uv sync --extra clip-gpu   # + CLIP/FAISS/torch for step 05
```

## Pipeline

Run scripts in order. Steps 01-04 are CPU-only; step 05 requires GPU for encoding (or `--skip-encode` to reuse cached embeddings).

```bash
uv run python 01_scan_collections.py           # inventory all images
uv run python 02_parse_indexes.py              # parse OCR JSONs + UMMAA CSV
uv run python 03_match_descriptions.py         # fuzzy-match OCR <-> Worcester CSV
uv run python 04_build_manifest.py             # build unified parquet manifest
uv run python 05_clip_match.py                 # CLIP embeddings + cross-collection matching + Venn diagram
```

Override the project root (default: script directory):
```bash
export REUNIFICATION_ROOT=/path/to/project
```

## Expected directory layout

```
originals/
    RJM_RautenstrauchJoest/
        indexes/            # olmOCR JSON(s)
        photographs/        # 10022.jpg (numeric); 10022v.jpg = verso, excluded
    HPL_HarvardPeabody/
        indexes/            # olmOCR JSON(s)
        photographs/
    NBL_NewberryLibrary/
        indexes/            # olmOCR JSON(s)
        photographs/        # 9911674730505867_ayer_photo_philippine_box_00020_000003_02.tif
    UMMAA_Umich/
        indexes/            # worcesterglassplatenegativeinventory.csv
        photographs/
processed/                  # created by pipeline
```

## Outputs

All outputs land in `processed/`:

| File | Producer | Description |
|------|----------|-------------|
| `scan.parquet` | 01 | One row per image file (path, dimensions, collection) |
| `ocr_entries.parquet` | 02 | One row per (photo_id, description, source) |
| `description_matches.parquet` | 03 | Fuzzy matches between OCR and Worcester CSV |
| `manifest.parquet` | 04 | Unified manifest joining images, descriptions, metadata |
| `clip_index/` | 05 | CLIP embeddings + FAISS index |
| `clip_matches/` | 05 | Cross-collection nearest-neighbor matches |
| `collection_overlap.png` | 05 | Venn diagram of CLIP-detected duplicates |
