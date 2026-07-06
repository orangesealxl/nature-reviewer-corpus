"""
Stage 8: V3 Dataset Assembly.

Assembles Parquet files in Qwen3.5-35B-A3B chat format with thinking CoT.

Training sample format:
  system: [Nature Communications reviewer system prompt]
  user:   [paper fulltext]
  assistant:
    <think>
    [Qwen3's genuine reasoning about the paper — generated in Stage 7]
    </think>

    ## Summary
    [clean 2-3 sentence summary extracted from V2]

    ---

    ## Reviewer N
    [authentic human peer review text]

Split: Test=400 newest (2024-2026), Val=1000 random, Train=rest.
"""

import json
import logging
import random
from pathlib import Path

import pandas as pd
import tiktoken

import db
from config import DATASET_DIR, TEST_SIZE, VAL_SIZE, RANDOM_SEED, MAX_TOKENS
from utils.formatter import extract_clean_summary, format_v3_sample

logger = logging.getLogger(__name__)

try:
    _enc = tiktoken.get_encoding("cl100k_base")
    def _count_tokens(text: str) -> int:
        return len(_enc.encode(text, disallowed_special=()))
except Exception:
    def _count_tokens(text: str) -> int:
        return len(text) // 4


def _assign_splits(dois_by_date: list, all_dois: list) -> dict:
    """Assign train/val/test splits. Newest articles → test."""
    random.seed(RANDOM_SEED)
    split_map = {}
    test_dois = set(dois_by_date[:TEST_SIZE])
    remaining = [d for d in all_dois if d not in test_dois]
    random.shuffle(remaining)
    val_dois = set(remaining[:VAL_SIZE])
    for doi in all_dois:
        if doi in test_dois:
            split_map[doi] = "test"
        elif doi in val_dois:
            split_map[doi] = "validation"
        else:
            split_map[doi] = "train"
    return split_map


def run():
    """Run Stage 8: assemble V3 Parquet dataset."""
    db.init_db()

    # Fetch all articles with CoT generated (reads from main DB + all shard DBs)
    cot_rows = db.fetch_all_cot_articles()

    if not cot_rows:
        logger.info("Stage 8: no CoT articles found")
        return {"total": 0}

    logger.info(f"Stage 8: assembling dataset from {len(cot_rows)} articles")

    # Build DOI→CoT lookup
    cot_map = {r["doi"]: r["stage7_cot"] or "" for r in cot_rows}

    # Fetch article metadata from V2 sorted newest first (for split assignment)
    v2 = db._get_v2()
    dois_str = ",".join(f"'{d}'" for d in cot_map.keys())
    meta_rows = v2.execute(
        f"SELECT doi, published_date, subject_areas FROM articles "
        f"WHERE doi IN ({dois_str}) ORDER BY published_date DESC"
    ).fetchall()

    dois_by_date = [r["doi"] for r in meta_rows]
    split_map = _assign_splits(dois_by_date, list(cot_map.keys()))

    samples = {"train": [], "validation": [], "test": []}
    skipped = 0

    for doi, split in split_map.items():
        cot = cot_map[doi]

        # Load fulltext
        ft = db.get_v2_fulltext(doi)
        if not ft or not ft["markdown"]:
            skipped += 1
            continue

        # Load Round 1 reviews
        reviews = db.get_v2_peer_reviews(doi, round_=1)
        if not reviews:
            skipped += 1
            continue

        # Extract clean summary from V2
        v2_sample = db.get_v2_dataset_sample(doi)
        raw_summary = v2_sample["summary"] if v2_sample else ""
        clean_summary = extract_clean_summary(raw_summary)

        # Article metadata
        meta = v2.execute("SELECT * FROM articles WHERE doi=?", (doi,)).fetchone()
        subject_areas = json.loads(meta["subject_areas"] or "[]") if meta else []
        published_date = meta["published_date"] or "" if meta else ""
        paper_word_count = ft["word_count"] or 0

        sample = format_v3_sample(
            doi=doi,
            paper_markdown=ft["markdown"],
            cot=cot,
            summary=clean_summary,
            reviews=[dict(r) for r in reviews],
            editor_decision=reviews[0]["editor_decision"] if reviews else None,
            subject_areas=subject_areas,
            published_date=published_date,
            paper_word_count=paper_word_count,
        )

        # Token count and filter
        full_text = " ".join(m["content"] for m in sample["messages"])
        token_count = _count_tokens(full_text)

        if token_count > MAX_TOKENS:
            logger.warning(f"{doi}: too many tokens ({token_count}), skipping")
            skipped += 1
            continue

        sample["metadata"]["token_count"] = token_count
        sample["metadata"]["split"] = split
        samples[split].append(sample)

    # Write Parquet files
    result = {"total": 0, "skipped": skipped}
    for split, split_samples in samples.items():
        if not split_samples:
            continue

        records = []
        for s in split_samples:
            meta = s["metadata"]
            records.append({
                "messages":         json.dumps(s["messages"], ensure_ascii=False),
                "doi":              meta["doi"],
                "subject_areas":    json.dumps(meta["subject_areas"]),
                "n_reviewers":      meta["n_reviewers"],
                "review_word_count": meta["review_word_count"],
                "paper_word_count": meta["paper_word_count"],
                "published_date":   meta["published_date"],
                "token_count":      meta["token_count"],
                "split":            meta["split"],
            })

        df = pd.DataFrame(records)
        out_path = DATASET_DIR / f"natcomms_thinking_{split}.parquet"
        df.to_parquet(out_path, index=False)

        size_mb = out_path.stat().st_size / 1024 / 1024
        avg_tokens = int(df["token_count"].mean())
        logger.info(f"  {split}: {len(df)} samples → {out_path.name} ({size_mb:.1f} MB) avg_tokens={avg_tokens}")

        result[split] = len(df)
        result["total"] += len(df)

    logger.info(
        f"Stage 8 complete: {result['total']} samples total | "
        f"train={result.get('train',0)}, val={result.get('validation',0)}, "
        f"test={result.get('test',0)} | skipped={skipped}"
    )
    return result
