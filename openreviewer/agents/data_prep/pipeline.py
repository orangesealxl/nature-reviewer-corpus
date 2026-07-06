"""
pipeline.py — Data Preparation Agent Orchestrator
──────────────────────────────────────────────────
Runs the complete data preparation pipeline in 4 stages:

  Stage 1: Parse metadata PDFs → paper_id / title / domain mapping
  Stage 2: Parse all RR / AR .txt files → structured review objects
  Stage 3: Fetch paper texts via Semantic Scholar + PubMed Central APIs
  Stage 4: Structurize papers + build JSONL training data

Each stage saves intermediate results so the pipeline can be resumed
at any point without re-fetching from external APIs.

Usage:
  python run_data_prep.py [--stages 1,2,3,4] [--force-refetch]
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


def setup_logging(config: dict):
    level = getattr(logging, config["logging"]["level"].upper(), logging.INFO)
    handlers = [logging.StreamHandler(sys.stdout)]

    if config["logging"].get("save_to_file"):
        log_dir = Path(config["paths"]["logs"])
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(
            logging.FileHandler(log_dir / "data_prep.log", encoding="utf-8")
        )

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ── Stage helpers ──────────────────────────────────────────────────────────────

def _processed_dir(config: dict) -> Path:
    base = Path(config["paths"].get("data_root", "data"))
    d = base / "processed"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_stage1_metadata(config: dict) -> dict:
    """Parse metadata PDFs → {paper_id: {title, domain, ...}}"""
    from .metadata_parser import parse_metadata, save_metadata, load_metadata

    cache = _processed_dir(config) / "metadata.json"
    if cache.exists():
        logger.info(f"Stage 1: loading cached metadata from {cache}")
        return load_metadata(str(cache))

    logger.info("Stage 1: parsing metadata PDFs…")
    metadata = parse_metadata(config)
    save_metadata(metadata, str(cache))
    logger.info(f"Stage 1 done: {len(metadata)} papers")
    return metadata


def run_stage2_reviews(config: dict) -> dict:
    """Parse all RR/AR .txt files → {paper_id: PaperReviews}"""
    import pickle
    from .review_parser import parse_all_reviews

    cache = _processed_dir(config) / "reviews.pkl"
    if cache.exists():
        logger.info(f"Stage 2: loading cached reviews from {cache}")
        with open(cache, "rb") as f:
            return pickle.load(f)

    logger.info("Stage 2: parsing all reviewer reports and author responses…")
    all_reviews = parse_all_reviews(config)

    with open(cache, "wb") as f:
        pickle.dump(all_reviews, f)

    logger.info(f"Stage 2 done: {len(all_reviews)} papers parsed")
    return all_reviews


def run_stage3_fetch(
    metadata: dict,
    config: dict,
    force_refetch: bool = False,
) -> dict:
    """Fetch abstracts + full texts from S2 / PMC APIs → {paper_id: PaperMetadata}"""
    from .paper_fetcher import fetch_papers, load_fetch_results

    data_root = Path(config["paths"].get("data_root", "data"))
    cache_dir = str(data_root)

    # Check if we already have most papers fetched
    cached = load_fetch_results(cache_dir)
    n_cached = len(cached)
    n_total = len(metadata)

    if not force_refetch and n_cached >= n_total * 0.95:
        logger.info(
            f"Stage 3: {n_cached}/{n_total} papers already fetched — skipping API calls. "
            f"Use --force-refetch to re-fetch."
        )
        return cached

    logger.info(
        f"Stage 3: fetching papers ({n_cached}/{n_total} cached, "
        f"{n_total - n_cached} remaining)…"
    )
    # Only fetch missing papers
    missing_meta = {
        pid: m for pid, m in metadata.items()
        if pid not in cached or force_refetch
    }

    fetched = fetch_papers(missing_meta, config, cache_dir=cache_dir,
                           force_refetch=force_refetch)
    cached.update(fetched)
    logger.info(f"Stage 3 done: {len(cached)} papers total")
    return cached


def run_stage4_build(
    paper_metadata_fetched: dict,
    all_reviews: dict,
    metadata: dict,
    config: dict,
) -> dict:
    """Structurize papers + build JSONL training data."""
    from .paper_structurizer import structurize_all_papers
    from .training_builder import build_training_data

    data_root = Path(config["paths"].get("data_root", "data"))
    fulltext_dir = str(data_root / "papers" / "fulltext_xml")
    training_dir = str(data_root / "training")

    logger.info("Stage 4a: structurizing papers…")
    structured_papers = structurize_all_papers(
        paper_metadata_fetched, fulltext_dir, config
    )

    logger.info("Stage 4b: building training JSONL files…")
    stats = build_training_data(
        structured_papers, all_reviews, metadata, config, training_dir
    )

    logger.info(f"Stage 4 done: {stats}")
    return stats


# ── Main pipeline ──────────────────────────────────────────────────────────────

def run(
    config_path: str = "config/config.yaml",
    stages: Optional[list[int]] = None,
    force_refetch: bool = False,
):
    """
    Run the complete data preparation pipeline.

    Args:
        config_path:   path to config.yaml
        stages:        list of stage numbers to run (default: all [1,2,3,4])
        force_refetch: re-fetch from APIs even if cache exists
    """
    config = load_config(config_path)
    setup_logging(config)

    if stages is None:
        stages = [1, 2, 3, 4]

    logger.info("=" * 60)
    logger.info("OpenReviewer — Data Preparation Agent")
    logger.info(f"Running stages: {stages}")
    logger.info("=" * 60)

    metadata = {}
    all_reviews = {}
    fetched_papers = {}

    if 1 in stages:
        metadata = run_stage1_metadata(config)

    if 2 in stages:
        all_reviews = run_stage2_reviews(config)

    if 3 in stages:
        if not metadata:
            metadata = run_stage1_metadata(config)
        fetched_papers = run_stage3_fetch(metadata, config, force_refetch)

    if 4 in stages:
        if not metadata:
            metadata = run_stage1_metadata(config)
        if not all_reviews:
            all_reviews = run_stage2_reviews(config)
        if not fetched_papers:
            from .paper_fetcher import load_fetch_results
            data_root = Path(config["paths"].get("data_root", "data"))
            fetched_papers = load_fetch_results(str(data_root))

        stats = run_stage4_build(fetched_papers, all_reviews, metadata, config)
        _print_summary(stats, config)

    logger.info("Pipeline complete.")


def _print_summary(stats: dict, config: dict):
    data_root = Path(config["paths"].get("data_root", "data"))
    training_dir = data_root / "training"
    logger.info("")
    logger.info("─" * 50)
    logger.info("TRAINING DATA SUMMARY")
    logger.info("─" * 50)
    logger.info(f"  single_round samples : {stats.get('single_round', 0)}")
    logger.info(f"  multi_round samples  : {stats.get('multi_round', 0)}")
    logger.info(f"  skipped papers       : {stats.get('skipped', 0)}")
    logger.info(f"  output directory     : {training_dir}")
    logger.info("─" * 50)
