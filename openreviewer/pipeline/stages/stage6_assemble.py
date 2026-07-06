"""
Stage 6: Dataset Assembly.
Assembles Parquet files in Qwen3.5-35B-A3B chat format.
Train/Val/Test split: Test=400 newest (2024-2025), Val=1000 random, Train=rest.
No thinking chain (enable_thinking=False).
"""

import json
import logging
import random
from pathlib import Path

import pandas as pd

import db
from config import (
    DATASET_DIR, TEST_SIZE, VAL_SIZE, RANDOM_SEED,
)
from utils.qwen_formatter import format_sample, validate_sample

logger = logging.getLogger(__name__)

try:
    import tiktoken
    _enc = tiktoken.get_encoding("cl100k_base")
    def _count_tokens(text: str) -> int:
        return len(_enc.encode(text))
except Exception:
    def _count_tokens(text: str) -> int:
        return len(text) // 4


def _assign_splits(dois_by_date: list[str], all_dois: list[str]) -> dict[str, str]:
    """
    dois_by_date: sorted newest→oldest
    Returns: {doi: "train"|"validation"|"test"}
    """
    rng = random.Random(RANDOM_SEED)
    split_map = {}

    # Test: newest TEST_SIZE articles
    test_dois = set(dois_by_date[:TEST_SIZE])
    remaining = [d for d in all_dois if d not in test_dois]
    rng.shuffle(remaining)

    val_dois = set(remaining[:VAL_SIZE])
    train_dois = set(remaining[VAL_SIZE:])

    for doi in test_dois:
        split_map[doi] = "test"
    for doi in val_dois:
        split_map[doi] = "validation"
    for doi in train_dois:
        split_map[doi] = "train"

    return split_map


def _build_sample(row, split: str, summary: str) -> dict | None:
    """Build a single training sample dict. Returns None if validation fails."""
    doi = row["doi"]
    article_id = row["article_id"] or doi.split("/", 1)[-1]

    # Load fulltext
    ft = db.get_fulltext(doi)
    if not ft or not ft["markdown"]:
        logger.warning(f"{doi}: no fulltext markdown, skipping")
        return None

    # Load Round 1 reviews
    reviews = db.get_peer_reviews(doi, round_=1)
    if not reviews:
        logger.warning(f"{doi}: no Round 1 reviews, skipping")
        return None

    # Convert sqlite3.Row to ReviewRecord-like objects
    class _Rev:
        def __init__(self, r):
            self.reviewer_id = r["reviewer_id"]
            self.round = r["round"]
            self.reviewer_text = r["reviewer_text"] or ""
            self.author_response = r["author_response"]
            self.editor_decision = r["editor_decision"]
            self.word_count = r["word_count"] or 0

    rev_objs = [_Rev(r) for r in reviews]

    subject_areas = json.loads(row["subject_areas"] or "[]")
    published_date = row["published_date"] or ""

    sample = format_sample(
        doi=doi,
        paper_markdown=ft["markdown"],
        reviews=rev_objs,
        summary=summary,
        editor_decision=rev_objs[0].editor_decision if rev_objs else None,
        subject_areas=subject_areas,
        published_date=published_date,
        paper_word_count=ft["word_count"] or 0,
    )

    errors = validate_sample(sample)
    if errors:
        for e in errors:
            logger.warning(f"{doi}: validation error — {e}")
        if any("empty content" in e for e in errors):
            return None  # hard fail

    # Token count
    full_text = " ".join(m["content"] for m in sample["messages"])
    token_count = _count_tokens(full_text)
    sample["metadata"]["token_count"] = token_count
    sample["metadata"]["split"] = split

    # Filter by token bounds (6k ± 3x margin)
    if token_count < 500:
        logger.warning(f"{doi}: too few tokens ({token_count}), skipping")
        return None
    if token_count > 32000:
        logger.warning(f"{doi}: too many tokens ({token_count}), skipping")
        return None

    return sample


def run():
    """Run Stage 6: assemble final Parquet dataset."""
    db.init_db()

    # Fetch all stage5_passed articles ordered by date (newest first for split assignment)
    with db.get_db() as conn:
        rows_by_date = conn.execute(
            """
            SELECT a.*, ds.summary
            FROM articles a
            LEFT JOIN dataset_samples ds ON a.doi = ds.doi
            WHERE a.stage5_passed = 1
            ORDER BY a.published_date DESC
            """
        ).fetchall()

    if not rows_by_date:
        logger.info("Stage 6: no qualifying articles found")
        return {"total": 0}

    logger.info(f"Stage 6: assembling dataset from {len(rows_by_date)} articles")

    dois_by_date = [r["doi"] for r in rows_by_date]
    all_dois = list(dois_by_date)  # same order
    split_map = _assign_splits(dois_by_date, all_dois)

    samples = {"train": [], "validation": [], "test": []}
    skipped = 0

    # Build a lookup for rows
    row_lookup = {r["doi"]: r for r in rows_by_date}

    for doi, split in split_map.items():
        row = row_lookup[doi]
        summary = row["summary"] or ""
        sample = _build_sample(row, split, summary)

        if sample is None:
            skipped += 1
            continue

        samples[split].append(sample)
        token_count = sample["metadata"]["token_count"]
        subject_areas = sample["metadata"]["subject_areas"]

        db.upsert_article(doi=doi, stage6_done=1)
        db.upsert_dataset_sample(
            doi=doi,
            split=split,
            token_count=token_count,
            subject_area=subject_areas[0] if subject_areas else "",
            summary=summary,
        )

    # Write Parquet files per split
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    stats = {}

    for split, split_samples in samples.items():
        if not split_samples:
            logger.info(f"  {split}: 0 samples")
            stats[split] = 0
            continue

        df = pd.DataFrame([{
            "messages": json.dumps(s["messages"], ensure_ascii=False),
            "doi": s["metadata"]["doi"],
            "subject_areas": json.dumps(s["metadata"]["subject_areas"]),
            "n_reviewers": s["metadata"]["n_reviewers"],
            "review_word_count": s["metadata"]["review_word_count"],
            "paper_word_count": s["metadata"]["paper_word_count"],
            "published_date": s["metadata"]["published_date"],
            "token_count": s["metadata"]["token_count"],
            "split": split,
        } for s in split_samples])

        out_path = DATASET_DIR / f"natcomms_sft_{split}.parquet"
        df.to_parquet(out_path, index=False, compression="snappy")
        stats[split] = len(split_samples)
        logger.info(
            f"  {split}: {len(split_samples)} samples → {out_path.name} "
            f"({out_path.stat().st_size / 1e6:.1f} MB)"
        )

    total = sum(stats.values())
    logger.info(
        f"Stage 6 complete: {total} samples total | "
        f"train={stats.get('train', 0)}, "
        f"val={stats.get('validation', 0)}, "
        f"test={stats.get('test', 0)} | "
        f"skipped={skipped}"
    )

    # Validation report
    _validate_dataset(samples)

    return {**stats, "total": total, "skipped": skipped}


def _validate_dataset(samples: dict):
    """Print validation summary."""
    for split, split_samples in samples.items():
        if not split_samples:
            continue
        token_counts = [s["metadata"]["token_count"] for s in split_samples]
        avg_tokens = sum(token_counts) / len(token_counts)
        empty_fields = sum(
            1 for s in split_samples
            if any(not m["content"].strip() for m in s["messages"])
        )
        logger.info(
            f"  [{split}] avg_tokens={avg_tokens:.0f}, empty_fields={empty_fields}"
        )
        if empty_fields > 0:
            logger.warning(f"  [{split}] WARNING: {empty_fields} samples with empty fields!")
