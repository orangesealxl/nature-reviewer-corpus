"""
Stage 5: Parsing & Filtering + LLM-based summary synthesis.

Runs entirely on Mac Mini (no GPU required).

5a. Load MinerU markdown for peer reviews (from MINERU_OUTPUT_DIR)
5b. Parse reviewer structure (review_parser)
5c. Quality filtering (heuristics)
5d. LLM summary synthesis — LOCAL Qwen3.5-9B-IQ4_XS on Mac Mini
    — served via OpenClaw Gateway (OpenAI-compatible, http://127.0.0.1:18789/v1)
    — input: abstract + each reviewer's first paragraph
    — output: 2–3 sentence factual summary
    — enable_thinking=False (no thinking chain)
"""

import json
import logging
import re
from pathlib import Path

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

import db
from config import (
    LOCAL_LLM_BASE_URL, LOCAL_LLM_API_KEY, LOCAL_LLM_MODEL,
    PYMUPDF_OUTPUT_DIR,
    MIN_PAPER_WORDS, MAX_PAPER_WORDS,
    MIN_REVIEW_WORDS_PER_REVIEWER, MIN_REVIEWERS, MAX_REVIEWERS,
    MIN_PARSE_CONFIDENCE, MAX_GARBAGE_RATIO,
)
from utils.review_parser import parse_review_document, reviewer_first_paragraph
from utils.xml_parser import garbage_ratio

logger = logging.getLogger(__name__)

# Local Mac Mini inference — Qwen3.5-9B-IQ4_XS via OpenClaw Gateway
_llm_client = OpenAI(base_url=LOCAL_LLM_BASE_URL, api_key=LOCAL_LLM_API_KEY)

SUMMARY_PROMPT = """\
You are summarizing a scientific paper for a peer review report.

Paper abstract:
{abstract}

First comments from each reviewer:
{reviewer_intros}

Write a 2–3 sentence summary of this paper's main contribution, methodology, and key findings. \
Be factual and concise. Do not evaluate or judge — just describe what the paper reports."""


# ── Review PDF markdown loading ────────────────────────────────────────────

def _load_mineru_markdown(article_id: str) -> str:
    """Load PyMuPDF-extracted markdown from output directory."""
    md_file = PYMUPDF_OUTPUT_DIR / article_id / f"{article_id}.md"
    if md_file.exists():
        return md_file.read_text(encoding="utf-8")
    raise FileNotFoundError(f"No review markdown found: {md_file}")


# ── Quality filters ────────────────────────────────────────────────────────

def _apply_filters(
    paper_word_count: int,
    parsed: dict,
    review_md: str,
) -> tuple[bool, list[str]]:
    """
    Apply quality filters. Returns (passed, reasons_for_rejection).
    """
    reasons = []

    # Paper length
    if paper_word_count < MIN_PAPER_WORDS:
        reasons.append(f"paper too short: {paper_word_count} words < {MIN_PAPER_WORDS}")
    if paper_word_count > MAX_PAPER_WORDS:
        reasons.append(f"paper too long: {paper_word_count} words > {MAX_PAPER_WORDS}")

    # Reviewer count (Round 1)
    n_r1 = parsed["n_reviewers"]
    if n_r1 < MIN_REVIEWERS:
        reasons.append(f"too few Round 1 reviewers: {n_r1} < {MIN_REVIEWERS}")
    if n_r1 > MAX_REVIEWERS:
        reasons.append(f"too many reviewers: {n_r1} > {MAX_REVIEWERS}")

    # Per-reviewer word count
    for rev in parsed["round1_reviews"]:
        if rev.word_count < MIN_REVIEW_WORDS_PER_REVIEWER:
            reasons.append(
                f"reviewer {rev.reviewer_id} too short: "
                f"{rev.word_count} words < {MIN_REVIEW_WORDS_PER_REVIEWER}"
            )

    # Parse confidence
    if parsed["parse_confidence"] < MIN_PARSE_CONFIDENCE:
        reasons.append(
            f"low parse confidence: {parsed['parse_confidence']:.2f} < {MIN_PARSE_CONFIDENCE}"
        )

    # Garbage ratio (MinerU failure proxy)
    gr = garbage_ratio(review_md)
    if gr > MAX_GARBAGE_RATIO:
        reasons.append(f"high garbage ratio in review PDF: {gr:.2f} > {MAX_GARBAGE_RATIO}")

    return len(reasons) == 0, reasons


# ── LLM summary synthesis ──────────────────────────────────────────────────

@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=4, max=30))
def _synthesize_summary(abstract: str, round1_reviews: list) -> str:
    """
    Generate 2–3 sentence summary using local Qwen3.5 gateway.
    enable_thinking=False (no /think prefix, no thinking in response).
    """
    reviewer_intros = "\n\n".join(
        f"Reviewer {rev.reviewer_id}: {reviewer_first_paragraph(rev.reviewer_text)}"
        for rev in round1_reviews
    )

    prompt = SUMMARY_PROMPT.format(
        abstract=abstract[:2000],
        reviewer_intros=reviewer_intros[:2000],
    )

    response = _llm_client.chat.completions.create(
        model=LOCAL_LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=256,
        extra_body={"enable_thinking": False},
    )
    return response.choices[0].message.content.strip()


# ── Main stage runner ──────────────────────────────────────────────────────

def process_article(row) -> dict:
    doi = row["doi"]
    article_id = row["article_id"] or doi.split("/", 1)[-1]

    try:
        # Load peer review markdown from MinerU output
        review_md = _load_mineru_markdown(article_id)
    except FileNotFoundError as e:
        logger.warning(f"{doi}: {e}")
        db.append_error(doi, str(e))
        db.upsert_article(doi=doi, stage5_done=1, stage5_passed=0)
        return {"doi": doi, "passed": False, "error": str(e)}

    # Parse review structure
    parsed = parse_review_document(review_md)

    # Load paper fulltext from DB
    ft_row = db.get_fulltext(doi)
    if not ft_row:
        err = "Stage5: no fulltext record"
        db.append_error(doi, err)
        db.upsert_article(doi=doi, stage5_done=1, stage5_passed=0)
        return {"doi": doi, "passed": False, "error": err}

    paper_word_count = ft_row["word_count"] or 0

    # Quality filters
    passed, rejection_reasons = _apply_filters(paper_word_count, parsed, review_md)

    if not passed:
        logger.info(f"{doi}: REJECTED — {'; '.join(rejection_reasons)}")
        for reason in rejection_reasons:
            db.append_error(doi, f"Stage5 filter: {reason}")
        db.upsert_article(doi=doi, stage5_done=1, stage5_passed=0)
        return {"doi": doi, "passed": False, "reasons": rejection_reasons}

    # Store peer reviews in DB
    review_records = [
        {
            "round": rev.round,
            "reviewer_id": rev.reviewer_id,
            "reviewer_text": rev.reviewer_text,
            "editor_decision": rev.editor_decision,
            "author_response": rev.author_response,
        }
        for rev in parsed["round1_reviews"]
    ]
    db.insert_peer_reviews(doi, review_records)

    # Synthesize summary via LLM
    try:
        # Extract abstract from fulltext markdown (heuristic: text between ## Abstract and next ##)
        md_text = ft_row["markdown"] or ""
        abstract_match = re.search(
            r"## Abstract\s*\n\n(.+?)(?=\n\n##|\Z)", md_text, re.S
        )
        abstract = abstract_match.group(1).strip() if abstract_match else md_text[:1000]

        summary = _synthesize_summary(abstract, parsed["round1_reviews"])
    except Exception as e:
        logger.warning(f"{doi}: summary synthesis failed: {e} — using empty placeholder")
        summary = ""

    # Store summary in dataset_samples (placeholder, stage6 assembles final format)
    article_row = db.get_article(doi)
    subject_areas = json.loads(article_row["subject_areas"] or "[]") if article_row else []
    db.upsert_dataset_sample(
        doi=doi,
        split="",  # assigned in Stage 6
        token_count=0,
        subject_area=subject_areas[0] if subject_areas else "",
        summary=summary,
    )

    db.upsert_article(doi=doi, stage5_done=1, stage5_passed=1)
    logger.info(
        f"{doi}: PASSED — {parsed['n_reviewers']} reviewers, "
        f"{paper_word_count} paper words"
    )
    return {
        "doi": doi,
        "passed": True,
        "n_reviewers": parsed["n_reviewers"],
        "summary_length": len(summary.split()),
    }


def run(limit: int = None):
    """Run Stage 5: parse, filter, synthesize summaries."""
    db.init_db()

    effective_limit = limit or 999_999
    processed = 0
    passed = 0
    errors = 0

    logger.info("Stage 5: starting parse + filter + summary synthesis")

    while processed < effective_limit:
        batch = min(50, effective_limit - processed)
        rows = db.fetch_articles_for_stage(5, limit=batch)
        if not rows:
            break

        for row in rows:
            result = process_article(row)
            processed += 1
            if result.get("passed"):
                passed += 1
            if result.get("error"):
                errors += 1
            if processed % 50 == 0:
                logger.info(
                    f"Stage 5: {processed} processed, {passed} passed, {errors} errors"
                )

    logger.info(
        f"Stage 5 complete: {processed} processed, {passed} passed quality filter, {errors} errors"
    )
    return {"processed": processed, "passed": passed, "errors": errors}
