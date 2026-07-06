"""
Stage 7: Aligned CoT Generation via Qwen3 Thinking Mode.

For each stage5_passed article from V2:
  - Load paper fulltext + actual Round 1 human reviews
  - Send BOTH to Qwen3.5-35B-A3B with thinking mode enabled
  - Ask the model to reason through HOW it would arrive at these specific reviews
  - Extract <think>...</think> reasoning block (CoT aligned with actual reviews)
  - Store CoT in V3 DB

Design rationale:
  The model sees the paper AND the real reviewer comments, then reconstructs
  the reasoning process that leads to those comments. This ensures the <think>
  block is semantically aligned with the actual review content, producing a
  coherent training signal: "think THIS way → write THIS review."

Supports resume: skips articles where stage7_done=1.
"""

import logging

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

import db
from config import LOCAL_LLM_BASE_URL, LOCAL_LLM_API_KEY, LOCAL_LLM_MODEL, MAX_PAPER_CHARS, MAX_COT_TOKENS
from utils.formatter import extract_cot_from_response

logger = logging.getLogger(__name__)

_llm_client = OpenAI(base_url=LOCAL_LLM_BASE_URL, api_key=LOCAL_LLM_API_KEY)

# Max chars allocated to reviews section (leaves room for paper + thinking output)
MAX_REVIEW_CHARS = 8000

COT_PROMPT = """\
You are an expert peer reviewer for Nature Communications who has already reviewed \
the following paper and written the review comments below.

Think carefully through your reasoning process: what did you examine in the paper, \
what evidence led you to each conclusion, and why did you raise each specific concern \
or praise each specific strength? Your thinking should reflect how a rigorous scientist \
reads and evaluates a manuscript — examining methodology, statistical soundness, novelty, \
clarity, and fit for Nature Communications.

## Paper

{paper_markdown}

## Your Review Comments

{reviews_text}"""


def _format_reviews(reviews: list) -> str:
    """Format human reviews into a readable block for the prompt."""
    parts = []
    for rev in reviews:
        reviewer_id = rev["reviewer_id"]
        text = (rev["reviewer_text"] or "").strip()
        if text:
            parts.append(f"### Reviewer {reviewer_id}\n\n{text}")
    return "\n\n---\n\n".join(parts)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=4, max=30))
def _generate_cot(paper_markdown: str, reviews: list) -> str:
    """
    Call Qwen3.5 with thinking mode (default on).
    Model sees paper + real reviews, reasons through the process that
    produced those reviews.
    Returns the <think> content only (CoT without tags).
    """
    reviews_text = _format_reviews(reviews)

    prompt = COT_PROMPT.format(
        paper_markdown=paper_markdown[:MAX_PAPER_CHARS],
        reviews_text=reviews_text[:MAX_REVIEW_CHARS],
    )

    response = _llm_client.chat.completions.create(
        model=LOCAL_LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.6,
        max_tokens=MAX_COT_TOKENS,
    )

    msg = response.choices[0].message

    # With --reasoning-parser qwen3: thinking → reasoning, answer → content
    reasoning = getattr(msg, "reasoning", None)
    if reasoning:
        return reasoning.strip()

    # Without reasoning parser: full <think>...</think> is in content
    content = msg.content or ""
    cot, _ = extract_cot_from_response(content)
    return cot


def process_article(row) -> dict:
    doi = row["doi"]

    # Load paper fulltext
    ft = db.get_v2_fulltext(doi)
    if not ft or not ft["markdown"]:
        logger.warning(f"{doi}: no fulltext, skipping")
        db.upsert_cot_article(doi=doi, stage7_done=1, stage7_cot="")
        return {"doi": doi, "ok": False, "reason": "no_fulltext"}

    # Load Round 1 human reviews
    reviews = db.get_v2_peer_reviews(doi, round_=1)
    if not reviews:
        logger.warning(f"{doi}: no Round 1 reviews, skipping")
        db.upsert_cot_article(doi=doi, stage7_done=1, stage7_cot="")
        return {"doi": doi, "ok": False, "reason": "no_reviews"}

    try:
        cot = _generate_cot(ft["markdown"], [dict(r) for r in reviews])
    except Exception as e:
        logger.error(f"{doi}: CoT generation failed: {e}")
        db.upsert_cot_article(doi=doi, stage7_done=1, stage7_cot="")
        return {"doi": doi, "ok": False, "reason": str(e)}

    if not cot:
        logger.warning(f"{doi}: empty CoT returned")

    db.upsert_cot_article(doi=doi, stage7_done=1, stage7_cot=cot)
    logger.info(f"{doi}: CoT generated ({len(cot)} chars, {len(reviews)} reviewers)")
    return {"doi": doi, "ok": True, "cot_chars": len(cot)}


def run(limit: int = None, shard_id: int = None, num_shards: int = None):
    """Run Stage 7: generate aligned CoT for all stage5_passed articles."""
    db.init_db()

    total_v2 = db.count_v2_stage5_passed()
    shard_info = f" [shard {shard_id}/{num_shards}]" if shard_id is not None else ""
    logger.info(f"Stage 7{shard_info}: {total_v2} total V2 articles")

    processed = 0
    success = 0
    errors = 0

    while True:
        batch_limit = min(50, (limit - processed) if limit else 50)
        rows = db.fetch_v2_articles_for_cot(limit=batch_limit, shard_id=shard_id, num_shards=num_shards)
        if not rows:
            break

        for row in rows:
            result = process_article(row)
            processed += 1
            if result.get("ok"):
                success += 1
            else:
                errors += 1

            if limit and processed >= limit:
                break

            if processed % 50 == 0:
                logger.info(f"Stage 7{shard_info}: {processed} processed, {success} ok, {errors} errors")

        if limit and processed >= limit:
            break

    logger.info(f"Stage 7{shard_info} complete: {processed} processed, {success} ok, {errors} errors")
    return {"processed": processed, "success": success, "errors": errors}
