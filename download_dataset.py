import os
import sys
import json
import csv
import hashlib
import requests
import pandas as pd
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# Add root directory to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from backend.utils.logger import get_logger

logger = get_logger("download_dataset")

# Path configuration
DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
PROCESSED_DIR = DATASETS_DIR / "processed"
IMAGES_DIR = RAW_DIR / "images"

# Ensure dirs exist
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────
# LIAR dataset: original 6-class labels as defined by Wang (2017)
#   Source: https://paperswithcode.com/dataset/liar
#   Repository: https://github.com/thiagorainmaker77/liar_dataset
#   Citation: Wang, W. Y. (2017). "Liar, Liar Pants on Fire":
#             A New Benchmark Dataset for Fake News Detection.
#             ACL 2017. https://aclanthology.org/P17-2067/
#
# Verified source split counts (from official TSV files):
#   train : 10,269 statements (14 fields per row)
#   val   :  1,284 statements (14 fields per row)
#   test  :  1,283 statements (14 fields per row)
#   Total : 12,836 statements
#
# Original 6 labels:
#   1. pants-on-fire  (TSV spelling variant: 'pants-fire' is normalized to 'pants-on-fire')
#   2. false
#   3. barely-true
#   4. half-true
#   5. mostly-true
#   6. true
#
# Binary mapping used for classification benchmarks:
#   FAKE <- { pants-on-fire, false, barely-true }
#   REAL <- { half-true, mostly-true, true }
#
# Licensing & Modality:
#   - LIAR is strictly a TEXT-ONLY benchmark of political claims from PolitiFact.
#   - No placeholder images are attached to LIAR records or used as visual features.
#   - LIAR has no open-source license (e.g. CC-BY-4.0); it is an academic
#     dataset compiled from PolitiFact for non-commercial research use.
#   - Fakeddit multimodal benchmark is NOT IMPLEMENTED (requires Pushshift API
#     dump and author approval for images).
# ─────────────────────────────────────────────────────────

LIAR_SIX_LABELS = [
    "pants-on-fire",
    "false",
    "barely-true",
    "half-true",
    "mostly-true",
    "true",
]

# Label normalization mapping for spelling variants in raw TSV files
LABEL_NORMALIZATION = {
    "pants-fire": "pants-on-fire",
    "pants-on-fire": "pants-on-fire",
    "false": "false",
    "barely-true": "barely-true",
    "half-true": "half-true",
    "mostly-true": "mostly-true",
    "true": "true",
}

FAKE_LABELS = {"pants-on-fire", "false", "barely-true"}
REAL_LABELS = {"half-true", "mostly-true", "true"}

# Demonstration seed images (for interactive single-item upload UI testing ONLY, NOT attached to LIAR records)
DEMO_IMAGES = {
    "politics": {
        "filename": "politics_white_house.jpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/2/25/White_House_south_facade.jpg",
        "license": "Public Domain",
    },
    "science": {
        "filename": "science_brain.jpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/e/ea/Human_brain_organoid.jpg",
        "license": "CC BY 4.0",
    },
    "tech": {
        "filename": "tech_microchip.jpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/d/dd/Microchip_detail.jpg",
        "license": "CC BY-SA 3.0",
    },
    "space": {
        "filename": "space_flare.jpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/f/f3/Limb_flare_July_2_1989.jpg",
        "license": "Public Domain",
    },
    "people": {
        "filename": "people_einstein.jpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/5/5a/Albert_Einstein_Head_Cleaned_NPG.jpg",
        "license": "Public Domain",
    },
}


# ─── Helpers ─────────────────────────────────────────────

def download_file(url: str, output_path: Path) -> bool:
    """Download a file with basic resume support."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/115.0.0.0 Safari/537.36"
        )
    }
    file_size = 0
    try:
        if output_path.exists():
            file_size = output_path.stat().st_size
            r_head = requests.head(url, headers=headers, timeout=15)
            total = int(r_head.headers.get("content-length", 0))
            if file_size >= total > 0:
                logger.info(f"Already complete: {output_path.name}")
                return True
            headers["Range"] = f"bytes={file_size}-"

        logger.info(f"Downloading {url} ...")
        mode = "ab" if file_size > 0 else "wb"
        response = requests.get(url, headers=headers, stream=True, timeout=30)
        total_size = int(response.headers.get("content-length", 0)) + file_size
        t = tqdm(total=total_size, initial=file_size, unit="iB", unit_scale=True,
                 desc=output_path.name)
        with open(output_path, mode) as f:
            for chunk in response.iter_content(1024):
                t.update(len(chunk))
                f.write(chunk)
        t.close()
        return True
    except Exception as e:
        logger.error(f"Download failed for {url}: {e}")
        return False


def verify_image(path: Path) -> bool:
    """Return True only if the file exists and PIL can open it."""
    if not path.exists():
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        logger.warning(f"Corrupt or unreadable image: {path}.")
        return False


def download_demo_images() -> bool:
    """Download representative images for the interactive analysis demo UI."""
    logger.info("Ensuring demo images for interactive UI exist...")
    ok = 0
    for key, spec in DEMO_IMAGES.items():
        path = IMAGES_DIR / spec["filename"]
        if not path.exists() or not verify_image(path):
            download_file(spec["url"], path)
        if verify_image(path):
            ok += 1
    logger.info(f"{ok}/{len(DEMO_IMAGES)} demo images available for interactive testing.")
    return ok == len(DEMO_IMAGES)


# ─── Robust LIAR TSV Parser ──────────────────────────────

def parse_liar_tsv(split_name: str, url: str) -> tuple[pd.DataFrame, list]:
    """
    Parses an official LIAR split TSV file using csv.reader with QUOTE_NONE.
    Validates field count (14) and ID format for every row.
    Normalizes spelling variants (e.g. pants-fire -> pants-on-fire) to preserve
    exactly the 6 official classes.
    Does NOT silently drop malformed rows; records any exclusions explicitly.
    Does NOT attach category placeholder images.
    """
    raw_file = RAW_DIR / f"liar_{split_name}.tsv"

    # Delete stale stubs (<100 bytes)
    if raw_file.exists() and raw_file.stat().st_size <= 100:
        raw_file.unlink(missing_ok=True)

    if not raw_file.exists():
        if not download_file(url, raw_file):
            logger.error(f"Could not download LIAR {split_name} split.")
            return pd.DataFrame(), []

    exclusions = []
    valid_records = []

    with open(raw_file, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for line_num, row in enumerate(reader, start=1):
            # Validate field count
            if len(row) != 14:
                reason = f"Field count mismatch: expected 14, got {len(row)}"
                logger.error(f"[{split_name} row {line_num}] {reason}: {row[:3]}")
                exclusions.append({
                    "split": split_name,
                    "line_number": line_num,
                    "raw_id": row[0] if len(row) > 0 else "N/A",
                    "reason": reason
                })
                continue

            doc_id, raw_label, statement, subject, speaker, job_title, \
                state_info, party, barely_cnt, false_cnt, half_cnt, \
                mostly_cnt, pants_cnt, context = row

            doc_id = doc_id.strip()
            # Validate document ID
            if not doc_id:
                reason = "Empty document ID"
                logger.error(f"[{split_name} row {line_num}] {reason}")
                exclusions.append({
                    "split": split_name,
                    "line_number": line_num,
                    "raw_id": doc_id,
                    "reason": reason
                })
                continue

            # Normalize label
            raw_label_clean = raw_label.strip().lower()
            norm_label = LABEL_NORMALIZATION.get(raw_label_clean)
            if norm_label is None or norm_label not in LIAR_SIX_LABELS:
                reason = f"Unrecognized label '{raw_label}'"
                logger.error(f"[{split_name} row {line_num}] {reason}")
                exclusions.append({
                    "split": split_name,
                    "line_number": line_num,
                    "raw_id": doc_id,
                    "reason": reason
                })
                continue

            # Binary label
            binary_label = "FAKE" if norm_label in FAKE_LABELS else "REAL"

            # Enriched article context
            article_context = (
                f"Statement by {speaker or 'Unknown'} "
                f"({party or 'Independent'}), on "
                f"{context or 'public forum'}, regarding "
                f"{subject or 'general topics'}: {statement or ''}"
            )

            metadata_json = json.dumps({
                "original_id": doc_id,
                "original_label_6class": norm_label,
                "raw_tsv_label": raw_label_clean,
                "subject": subject,
                "speaker": speaker,
                "party": party,
                "context": context,
                "barely_true_cnt": barely_cnt,
                "false_cnt": false_cnt,
                "half_true_cnt": half_cnt,
                "mostly_true_cnt": mostly_cnt,
                "pants_on_fire_cnt": pants_cnt,
                "split": split_name,
                "source": "LIAR — PolitiFact via Wang (2017)",
            })

            valid_records.append({
                "id": f"liar_{doc_id}",
                "clean_title": statement or "",
                "article": article_context,
                "label": binary_label,
                "original_label": norm_label,
                "split": split_name,
                "category": subject.split(",")[0].strip() if subject else "general",
                "image_filename": "",   # Strictly text-only: no placeholder images attached
                "metadata": metadata_json
            })

    df = pd.DataFrame(valid_records)
    logger.info(
        f"LIAR {split_name}: {len(df)} valid records retained, {len(exclusions)} exclusions. "
        f"(REAL={(df['label'] == 'REAL').sum()}, FAKE={(df['label'] == 'FAKE').sum()})"
    )
    return df, exclusions


# ─── Main Pipeline ────────────────────────────────────────

def run():
    logger.info("=== Dataset Preparation Pipeline (LIAR Text-Only Benchmark) ===")

    # 1. Ensure demo images exist for interactive UI demonstrations
    download_demo_images()

    # 2. Fetch and parse each official LIAR split
    liar_urls = {
        "train": "https://raw.githubusercontent.com/thiagorainmaker77/liar_dataset/master/train.tsv",
        "val":   "https://raw.githubusercontent.com/thiagorainmaker77/liar_dataset/master/valid.tsv",
        "test":  "https://raw.githubusercontent.com/thiagorainmaker77/liar_dataset/master/test.tsv",
    }

    split_dfs = {}
    all_exclusions = []

    for split_name, url in liar_urls.items():
        df, exclusions = parse_liar_tsv(split_name, url)
        if df.empty and not exclusions:
            logger.error(f"LIAR {split_name} split could not be loaded. Aborting.")
            return
        split_dfs[split_name] = df
        all_exclusions.extend(exclusions)

    train_df = split_dfs["train"]
    val_df   = split_dfs["val"]
    test_df  = split_dfs["test"]

    # 3. Check for cross-split overlap
    train_ids = set(train_df["id"])
    val_ids   = set(val_df["id"])
    test_ids  = set(test_df["id"])

    overlap_train_val  = len(train_ids & val_ids)
    overlap_train_test = len(train_ids & test_ids)
    overlap_val_test   = len(val_ids & test_ids)
    total_overlap = overlap_train_val + overlap_train_test + overlap_val_test

    if total_overlap > 0:
        logger.warning(
            f"Cross-split overlap detected! train-val: {overlap_train_val}, "
            f"train-test: {overlap_train_test}, val-test: {overlap_val_test}"
        )
    else:
        logger.info("No cross-split id overlap detected across train, val, and test splits. [OK]")

    # 4. Save processed CSV files
    train_path    = PROCESSED_DIR / "train_paired_multimodal.csv"
    val_path      = PROCESSED_DIR / "val_paired_multimodal.csv"
    test_path     = PROCESSED_DIR / "test_paired_multimodal.csv"
    combined_path = PROCESSED_DIR / "fakeddit_paired_multimodal.csv"  # legacy compatibility alias

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    combined_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    combined_df.to_csv(combined_path, index=False)

    # Clean text-named aliases
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

    # 5. Label distribution computation
    def get_six_class_counts(df: pd.DataFrame) -> dict:
        counts = {label: 0 for label in LIAR_SIX_LABELS}
        for label, count in df["original_label"].value_counts().items():
            counts[label] = int(count)
        return counts

    # 6. Generate comprehensive dataset manifest
    manifest = {
        "schema_version": "3.1.0",
        "generated_at": pd.Timestamp.utcnow().isoformat() + "Z",
        "description": (
            "LIAR benchmark corpus — strictly text-only PolitiFact statements. "
            "Retains 100% of valid records across official splits with exact 6-class labels. "
            "No category placeholder images are attached or used as visual features."
        ),
        "modality": "Text-Only (statements and context from PolitiFact.com)",
        "sources": [
            {
                "name": "LIAR",
                "citation": (
                    'Wang, W. Y. (2017). "Liar, Liar Pants on Fire": '
                    "A New Benchmark Dataset for Fake News Detection. "
                    "ACL 2017. https://aclanthology.org/P17-2067/"
                ),
                "link": "https://paperswithcode.com/dataset/liar",
                "license": "Academic / Non-Commercial Research Use (No open-source license asserted; compiled from PolitiFact)",
                "modality": "Text (political claims from PolitiFact.com)",
                "labels_original_6class": LIAR_SIX_LABELS,
                "label_normalization": {
                    "pants-fire": "pants-on-fire"
                },
                "binary_mapping": {
                    "FAKE": sorted(list(FAKE_LABELS)),
                    "REAL": sorted(list(REAL_LABELS)),
                },
            },
            {
                "name": "Fakeddit",
                "citation": (
                    "Nakamura, K., Levy, S., & Wang, W. Y. (2020). "
                    "r/Fakeddit: A New Multimodal Benchmark Dataset for "
                    "Fine-grained Fake News Detection. LREC 2020."
                ),
                "link": "https://github.com/entitize/Fakeddit",
                "status": "NOT IMPLEMENTED — real Fakeddit images require a "
                          "Pushshift API dump and author approval. No Fakeddit "
                          "records or synthetic Fakeddit-style records are present.",
            },
        ],
        "splits": {
            "train": {
                "file": train_path.name,
                "samples": len(train_df),
                "binary": {
                    "REAL": int((train_df["label"] == "REAL").sum()),
                    "FAKE": int((train_df["label"] == "FAKE").sum()),
                },
                "six_class_counts": get_six_class_counts(train_df),
            },
            "val": {
                "file": val_path.name,
                "samples": len(val_df),
                "binary": {
                    "REAL": int((val_df["label"] == "REAL").sum()),
                    "FAKE": int((val_df["label"] == "FAKE").sum()),
                },
                "six_class_counts": get_six_class_counts(val_df),
            },
            "test": {
                "file": test_path.name,
                "samples": len(test_df),
                "binary": {
                    "REAL": int((test_df["label"] == "REAL").sum()),
                    "FAKE": int((test_df["label"] == "FAKE").sum()),
                },
                "six_class_counts": get_six_class_counts(test_df),
            },
            "total_samples": len(train_df) + len(val_df) + len(test_df),
            "combined_legacy": {
                "file": combined_path.name,
                "samples": len(combined_df),
                "note": "Concatenation of all three splits for backwards-compatibility only.",
            },
        },
        "exclusions": {
            "total_excluded": len(all_exclusions),
            "details": all_exclusions,
        },
        "cross_split_overlap": {
            "total_duplicate_ids": total_overlap,
            "train_val_overlap": overlap_train_val,
            "train_test_overlap": overlap_train_test,
            "val_test_overlap": overlap_val_test,
            "status": "clean" if total_overlap == 0 else "WARNING — duplicates found",
        },
        "modality_audit": {
            "attached_images_to_liar": False,
            "category_placeholder_images_used": False,
            "note": "LIAR records have empty image_filename; benchmark evaluation is strictly text-only."
        },
        "unsupported_claims_removed": [
            "18,000+ custom samples claim (fabricated)",
            "Fakeddit license claim (unverified)",
            "Creative Commons 4.0 license claim (LIAR is academic research data from PolitiFact)",
            "Category placeholder images as multimodal features (LIAR is text-only)",
        ],
    }

    manifest_path = PROCESSED_DIR / "dataset_index.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4)
    logger.info(f"Dataset manifest written to: {manifest_path}")

    total = len(train_df) + len(val_df) + len(test_df)
    print("=" * 72)
    print("LIAR DATASET PIPELINE COMPLETE (VERIFIED & AUDITED)")
    print(f"  Train : {len(train_df):>6}  (REAL={int((train_df['label']=='REAL').sum())}, FAKE={int((train_df['label']=='FAKE').sum())})")
    print(f"  Val   : {len(val_df):>6}  (REAL={int((val_df['label']=='REAL').sum())}, FAKE={int((val_df['label']=='FAKE').sum())})")
    print(f"  Test  : {len(test_df):>6}  (REAL={int((test_df['label']=='REAL').sum())}, FAKE={int((test_df['label']=='FAKE').sum())})")
    print(f"  Total : {total:>6}")
    print(f"  Exclusions: {len(all_exclusions)}")
    print(f"  Cross-Split ID Overlap: {total_overlap}")
    print(f"  Splits saved to: {PROCESSED_DIR}")
    print(f"  Manifest: {manifest_path}")
    print("=" * 72)


if __name__ == "__main__":
    run()
