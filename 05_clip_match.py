#!/usr/bin/env python3
"""CLIP-based cross-collection image matching + overlap Venn diagram.

Steps:
  1. Encode all photographs with CLIP ViT-B/32 (or load cached embeddings)
  2. Compute per-collection style centroids, subtract them to factor out
     medium-specific style (e.g., lantern-slide look vs. photographic print)
  3. For each pair of collections with images, find nearest neighbors
  4. Produce a Venn/Euler diagram of overlapping series/subcollections

Requires GPU for encoding (or pre-computed embeddings).

Dependencies beyond pyproject.toml base:
    uv pip install open-clip-torch faiss-cpu torch matplotlib matplotlib-venn

Usage:
    uv run python 05_clip_match.py                      # full pipeline
    uv run python 05_clip_match.py --skip-encode         # reuse cached embeddings
    uv run python 05_clip_match.py --venn-only            # just the diagram
    uv run python 05_clip_match.py --grayscale --flip     # augmentation options
"""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from paths import (
    COLLECTIONS,
    IMAGE_EXTS,
    MANIFEST_OUTPUT,
    PROCESSED_DIR,
    photographs_dir,
)

CLIP_DIR = PROCESSED_DIR / "clip_index"
MATCHES_DIR = PROCESSED_DIR / "clip_matches"
VENN_OUTPUT = PROCESSED_DIR / "collection_overlap.png"

MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"
BATCH_SIZE = 128


# ---------------------------------------------------------------------------
# Image collection
# ---------------------------------------------------------------------------

def collect_images() -> list[dict]:
    """Gather all image paths with collection labels from photographs/ dirs."""
    entries = []
    for code in COLLECTIONS:
        pdir = photographs_dir(code)
        if not pdir.exists():
            continue
        for p in sorted(pdir.rglob("*")):
            if not p.is_file() or p.name.startswith("."):
                continue
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            entries.append({"path": p, "collection": code, "filename": p.name})
    return entries


# ---------------------------------------------------------------------------
# CLIP encoding
# ---------------------------------------------------------------------------

def encode_all(
    entries: list[dict],
    grayscale: bool = False,
    flip: bool = False,
) -> tuple[np.ndarray, list[dict]]:
    """Encode all images with CLIP, return embeddings + manifest."""
    import torch
    import open_clip
    from PIL import Image, ImageOps

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.enabled = False  # driver compat workaround
    print(f"Device: {device}")

    print(f"Loading CLIP {MODEL_NAME} ({PRETRAINED})...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, device=device
    )
    model.eval()

    all_embeddings = []
    manifest = []
    n = len(entries)

    for start in range(0, n, BATCH_SIZE):
        batch_entries = entries[start : start + BATCH_SIZE]
        batch_tensors = []
        batch_manifest = []

        for e in batch_entries:
            try:
                img = Image.open(e["path"]).convert("RGB")
                if grayscale:
                    img = ImageOps.grayscale(img).convert("RGB")

                batch_tensors.append(preprocess(img))
                batch_manifest.append({**e, "path": str(e["path"]), "augment": "none"})

                if flip:
                    img_flip = ImageOps.mirror(img)
                    batch_tensors.append(preprocess(img_flip))
                    batch_manifest.append({**e, "path": str(e["path"]), "augment": "hflip"})
            except Exception as ex:
                print(f"  Warning: skipping {e['path']}: {ex}")

        if not batch_tensors:
            continue

        batch = torch.stack(batch_tensors).to(device)
        with torch.no_grad():
            features = model.encode_image(batch)
            features = features / features.norm(dim=-1, keepdim=True)

        all_embeddings.append(features.cpu().numpy().astype(np.float32))
        manifest.extend(batch_manifest)

        done = min(start + BATCH_SIZE, n)
        print(f"  Encoded {done}/{n} images")

    embeddings = np.vstack(all_embeddings)
    return embeddings, manifest


def save_clip_data(embeddings: np.ndarray, manifest: list[dict]):
    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    np.save(str(CLIP_DIR / "embeddings.npy"), embeddings)
    with open(CLIP_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved {embeddings.shape[0]} embeddings to {CLIP_DIR}")


def load_clip_data() -> tuple[np.ndarray, list[dict]]:
    embeddings = np.load(str(CLIP_DIR / "embeddings.npy"))
    with open(CLIP_DIR / "manifest.json") as f:
        manifest = json.load(f)
    return embeddings, manifest


# ---------------------------------------------------------------------------
# Style-factored matching
# ---------------------------------------------------------------------------

def compute_centroids(
    embeddings: np.ndarray, manifest: list[dict]
) -> dict[str, np.ndarray]:
    """Mean embedding per collection (originals only)."""
    centroids = {}
    for col in sorted(set(e["collection"] for e in manifest)):
        mask = np.array([
            e["collection"] == col and e.get("augment", "none") == "none"
            for e in manifest
        ])
        if mask.sum() == 0:
            continue
        centroid = embeddings[mask].mean(axis=0)
        centroid = centroid / np.linalg.norm(centroid)
        centroids[col] = centroid
        print(f"  {col}: {mask.sum()} images")
    return centroids


def subtract_centroids(
    embeddings: np.ndarray,
    manifest: list[dict],
    centroids: dict[str, np.ndarray],
) -> np.ndarray:
    adjusted = embeddings.copy()
    for col, centroid in centroids.items():
        mask = np.array([e["collection"] == col for e in manifest])
        adjusted[mask] -= centroid
    norms = np.linalg.norm(adjusted, axis=1, keepdims=True)
    adjusted = adjusted / np.maximum(norms, 1e-8)
    return adjusted


def match_pair(
    source_col: str,
    target_col: str,
    embeddings: np.ndarray,
    manifest: list[dict],
    k: int = 5,
    threshold: float = 0.3,
) -> list[dict]:
    """Find top-k matches from source to target collection."""
    import faiss

    source_mask = np.array([e["collection"] == source_col for e in manifest])
    target_mask = np.array([e["collection"] == target_col for e in manifest])
    source_indices = np.where(source_mask)[0]
    target_indices = np.where(target_mask)[0]

    if len(source_indices) == 0 or len(target_indices) == 0:
        return []

    target_embs = embeddings[target_indices].astype(np.float32)
    dim = target_embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(target_embs)

    has_flip = any(manifest[i].get("augment") == "hflip" for i in source_indices)
    search_k = k * 4 if has_flip else k

    source_embs = embeddings[source_indices].astype(np.float32)
    scores, local_indices = index.search(source_embs, search_k)

    # Merge flip variants
    source_groups: dict[str, list[int]] = defaultdict(list)
    for i, src_idx in enumerate(source_indices):
        source_groups[manifest[src_idx]["path"]].append(i)

    results = []
    for src_path, group_rows in source_groups.items():
        target_scores: dict[str, float] = {}
        for row in group_rows:
            for j in range(search_k):
                local_idx = local_indices[row][j]
                if local_idx < 0:
                    continue
                tgt_path = manifest[target_indices[local_idx]]["path"]
                score = float(scores[row][j])
                if score > target_scores.get(tgt_path, -1):
                    target_scores[tgt_path] = score

        sorted_targets = sorted(target_scores.items(), key=lambda x: -x[1])[:k]
        top_matches = [
            {"path": tgt, "score": round(s, 4)}
            for tgt, s in sorted_targets
            if s >= threshold
        ]
        if top_matches:
            results.append({
                "source": src_path,
                "source_collection": source_col,
                "target_collection": target_col,
                "matches": top_matches,
            })

    return results


# ---------------------------------------------------------------------------
# Venn / Euler diagram of CLIP-detected image duplicates
# ---------------------------------------------------------------------------

def build_venn_diagram(
    all_match_results: list[dict],
    manifest: list[dict],
    output_path: Path,
    duplicate_threshold: float = 0.85,
):
    """Build Venn/Euler diagram showing cross-collection image duplicates.

    Uses CLIP match results (not photo ID overlap) to determine which
    images appear in multiple collections. A match above duplicate_threshold
    is treated as the same image in two collections.

    The diagram shows:
      - Each collection as an ellipse (sized by image count)
      - Pairwise overlaps labeled with duplicate counts
      - Annotation of which collections share the most content
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    # Count images per collection
    col_counts: dict[str, int] = defaultdict(int)
    for e in manifest:
        if e.get("augment", "none") == "none":
            col_counts[e["collection"]] += 1

    # Extract pairwise duplicate counts from match results
    # A "duplicate" is a match above the threshold
    pair_duplicates: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    for result in all_match_results:
        src_col = result["source_collection"]
        tgt_col = result["target_collection"]
        src_path = result["source"]
        pair_key = tuple(sorted([src_col, tgt_col]))

        for m in result["matches"]:
            if m["score"] >= duplicate_threshold:
                # Store as sorted pair to avoid double-counting
                dup_pair = tuple(sorted([src_path, m["path"]]))
                pair_duplicates[pair_key].add(dup_pair)

    codes = sorted(col_counts.keys())
    if not codes:
        print("No collections with images found.")
        return

    print(f"\n=== CLIP duplicate detection (threshold: {duplicate_threshold}) ===")
    for code in codes:
        print(f"  {code}: {col_counts[code]} images")

    print("\n=== Pairwise duplicates ===")
    for (c1, c2), dups in sorted(pair_duplicates.items()):
        print(f"  {c1} & {c2}: {len(dups)} duplicate image pairs")

    # --- Draw the diagram ---
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-3, 3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        f"Cross-Collection Image Duplicates (CLIP cosine \u2265 {duplicate_threshold})",
        fontsize=15, fontweight="bold", pad=20,
    )

    # Position ellipses for up to 4 collections
    positions = {
        0: (-1.0,  0.8),
        1: ( 1.0,  0.8),
        2: (-1.0, -0.8),
        3: ( 1.0, -0.8),
    }
    colors = ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2"]
    ellipse_w, ellipse_h = 2.8, 2.0

    code_to_idx = {code: i for i, code in enumerate(codes)}

    for i, code in enumerate(codes):
        cx, cy = positions.get(i, (0, 0))
        ellipse = Ellipse(
            (cx, cy), ellipse_w, ellipse_h,
            alpha=0.2, facecolor=colors[i % len(colors)],
            edgecolor=colors[i % len(colors)], linewidth=2,
        )
        ax.add_patch(ellipse)

        label = f"{code}\n{col_counts[code]} images"
        # Place label at the outer edge
        label_x = cx + (0.7 if cx >= 0 else -0.7)
        label_y = cy + (0.5 if cy >= 0 else -0.5)
        ax.text(
            label_x, label_y, label,
            ha="center", va="center", fontsize=12, fontweight="bold",
            color=colors[i % len(colors)],
        )

    # Annotate pairwise overlaps
    for (c1, c2), dups in sorted(pair_duplicates.items()):
        if not dups:
            continue
        i, j = code_to_idx[c1], code_to_idx[c2]
        cx1, cy1 = positions[i]
        cx2, cy2 = positions[j]
        mx, my = (cx1 + cx2) / 2, (cy1 + cy2) / 2

        overlap_text = f"{len(dups)} duplicates"
        ax.text(
            mx, my, overlap_text,
            ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.9),
        )

    # All-collection intersection (if > 2 collections)
    if len(codes) > 2:
        # Find images that appear in 3+ collections
        image_collections: dict[str, set[str]] = defaultdict(set)
        for result in all_match_results:
            src_path = result["source"]
            src_col = result["source_collection"]
            image_collections[src_path].add(src_col)
            for m in result["matches"]:
                if m["score"] >= duplicate_threshold:
                    image_collections[m["path"]].add(result["target_collection"])
                    image_collections[src_path].add(result["target_collection"])

        multi_col = sum(1 for cols in image_collections.values() if len(cols) >= 3)
        if multi_col > 0:
            ax.text(
                0, 0, f"{multi_col} images in 3+ collections",
                ha="center", va="center", fontsize=10, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", edgecolor="orange", alpha=0.95),
            )

    # Summary stats at bottom
    total_dups = sum(len(d) for d in pair_duplicates.values())
    total_images = sum(col_counts.values())
    ax.text(
        0, -2.6,
        f"Total: {total_images} images across {len(codes)} collections, {total_dups} cross-collection duplicate pairs",
        ha="center", va="center", fontsize=10, style="italic", color="gray",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nVenn diagram saved: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="CLIP cross-collection matching + overlap Venn diagram"
    )
    parser.add_argument("--skip-encode", action="store_true", help="Reuse cached embeddings")
    parser.add_argument("--venn-only", action="store_true", help="Rebuild Venn from cached matches")
    parser.add_argument("--grayscale", action="store_true", help="Convert to grayscale before encoding")
    parser.add_argument("--flip", action="store_true", help="Also encode hflip augmentations")
    parser.add_argument("-k", type=int, default=5, help="Matches per image (default: 5)")
    parser.add_argument("--threshold", type=float, default=0.3, help="Min similarity for match output (default: 0.3)")
    parser.add_argument("--dup-threshold", type=float, default=0.85, help="Min similarity to count as duplicate for Venn (default: 0.85)")
    parser.add_argument("--raw", action="store_true", help="Skip centroid subtraction")
    args = parser.parse_args()

    # --- Venn-only mode: rebuild diagram from cached match results ---
    if args.venn_only:
        cached_matches = MATCHES_DIR / "all_matches.json"
        if not cached_matches.exists():
            print(f"No cached matches at {cached_matches}. Run full pipeline first.")
            return
        with open(cached_matches) as f:
            all_results = json.load(f)
        _, manifest = load_clip_data()
        print("=== Rebuilding Venn diagram from cached matches ===")
        build_venn_diagram(all_results, manifest, VENN_OUTPUT, args.dup_threshold)
        return

    # --- CLIP encoding ---
    if args.skip_encode:
        print("=== Loading cached CLIP embeddings ===")
        embeddings, manifest = load_clip_data()
    else:
        print("=== Collecting images ===")
        entries = collect_images()
        per_col = defaultdict(int)
        for e in entries:
            per_col[e["collection"]] += 1
        for col, count in sorted(per_col.items()):
            print(f"  {col}: {count}")

        if not entries:
            print("No images found in any photographs/ directory.")
            return

        print(f"\n=== Encoding {len(entries)} images with CLIP ===")
        t0 = time.time()
        embeddings, manifest = encode_all(entries, grayscale=args.grayscale, flip=args.flip)
        print(f"Encoding took {time.time() - t0:.1f}s")
        save_clip_data(embeddings, manifest)

    # --- Cross-collection matching ---
    collections_with_images = sorted(set(e["collection"] for e in manifest))
    if len(collections_with_images) < 2:
        print(f"\nOnly {len(collections_with_images)} collection(s) have images. Need >= 2 for matching.")
        return

    if not args.raw:
        print("\n=== Computing style centroids ===")
        centroids = compute_centroids(embeddings, manifest)
        print("\nCentroid similarities:")
        for i, c1 in enumerate(collections_with_images):
            for c2 in collections_with_images[i + 1 :]:
                if c1 in centroids and c2 in centroids:
                    sim = float(centroids[c1] @ centroids[c2])
                    print(f"  {c1} <-> {c2}: {sim:.4f}")
        adj_embeddings = subtract_centroids(embeddings, manifest, centroids)
    else:
        print("\n=== Using raw embeddings (no centroid subtraction) ===")
        adj_embeddings = embeddings

    MATCHES_DIR.mkdir(parents=True, exist_ok=True)
    all_results = []

    print(f"\n=== Matching across collection pairs (k={args.k}, threshold={args.threshold}) ===")
    for i, c1 in enumerate(collections_with_images):
        for c2 in collections_with_images[i + 1 :]:
            print(f"\n  {c1} -> {c2}...")
            results_fwd = match_pair(c1, c2, adj_embeddings, manifest, args.k, args.threshold)
            print(f"    {len(results_fwd)} source images with matches")

            print(f"  {c2} -> {c1}...")
            results_rev = match_pair(c2, c1, adj_embeddings, manifest, args.k, args.threshold)
            print(f"    {len(results_rev)} source images with matches")

            all_results.extend(results_fwd)
            all_results.extend(results_rev)

    # Save all matches
    output_path = MATCHES_DIR / "all_matches.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {len(all_results)} match groups to {output_path}")

    # Summary stats
    if all_results:
        all_scores = [m["score"] for r in all_results for m in r["matches"]]
        print(f"\nScore distribution ({len(all_scores)} match pairs):")
        for pct in [100, 95, 90, 75, 50, 25, 10]:
            val = np.percentile(all_scores, pct)
            print(f"  p{pct:3d}: {val:.4f}")

    # --- Venn diagram from match results ---
    print("\n=== Building duplicate Venn diagram ===")
    build_venn_diagram(all_results, manifest, VENN_OUTPUT, args.dup_threshold)


if __name__ == "__main__":
    main()
