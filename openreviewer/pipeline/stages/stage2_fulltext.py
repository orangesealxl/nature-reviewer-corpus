"""
Stage 2: Full-text XML download via Springer Nature Open Access API.
RATE-LIMITED: 500 hits/day, 100 hits/min. Stops automatically at daily budget.
Only processes articles with confirmed TPR (has_tpr=1).
"""

import logging

import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

import db
from config import (
    OPENACCESS_API_KEY,
    OA_API_RATE_PER_MIN,
    OA_API_RATE_PER_DAY,
    OA_API_DAILY_BUFFER,
)
from utils.rate_limiter import TokenBucketRateLimiter, DailyBudgetExhausted
from utils.xml_parser import jats_to_markdown

logger = logging.getLogger(__name__)

OA_API_URL = "https://api.springernature.com/openaccess/jats"

limiter = TokenBucketRateLimiter(
    rate_per_min=OA_API_RATE_PER_MIN,
    rate_per_day=OA_API_RATE_PER_DAY,
    api_type="openaccess",
    daily_buffer=OA_API_DAILY_BUFFER,
)

try:
    import tiktoken
    _enc = tiktoken.get_encoding("cl100k_base")
    def _count_tokens(text: str) -> int:
        return len(_enc.encode(text))
except Exception:
    def _count_tokens(text: str) -> int:
        return len(text) // 4  # rough fallback


@retry(
    retry=retry_if_exception_type(requests.RequestException),
    wait=wait_exponential(multiplier=2, min=4, max=60),
    stop=stop_after_attempt(4),
)
def _fetch_xml(doi: str, session: requests.Session) -> str:
    limiter.acquire()
    params = {"q": f"doi:{doi}", "api_key": OPENACCESS_API_KEY}
    resp = session.get(OA_API_URL, params=params, timeout=30)

    if resp.status_code == 404:
        raise FileNotFoundError(f"DOI not found in OA API: {doi}")
    if resp.status_code == 401:
        raise PermissionError("Invalid OA API key")
    resp.raise_for_status()

    # Response is JATS XML; may be wrapped in JSON envelope
    content_type = resp.headers.get("Content-Type", "")
    if "json" in content_type:
        data = resp.json()
        # Springer returns {"records": [{"fulltext": "<xml>..."}]}
        records = data.get("records", [])
        if not records:
            raise FileNotFoundError(f"No records for DOI: {doi}")
        return records[0].get("fulltext", "")
    else:
        return resp.text


def process_article(row, session: requests.Session) -> dict:
    doi = row["doi"]

    try:
        xml = _fetch_xml(doi, session)
        if not xml or len(xml) < 500:
            raise ValueError(f"Empty or too-short XML response ({len(xml)} chars)")

        parsed = jats_to_markdown(xml)
        token_count = _count_tokens(parsed["full_markdown"])

        db.upsert_fulltext(
            doi=doi,
            xml_raw=xml,
            markdown=parsed["full_markdown"],
            word_count=parsed["word_count"],
            token_count=token_count,
        )
        db.upsert_article(doi=doi, stage2_done=1)

        return {
            "doi": doi,
            "word_count": parsed["word_count"],
            "token_count": token_count,
            "error": None,
        }

    except DailyBudgetExhausted:
        raise  # propagate to caller to stop the loop
    except FileNotFoundError as e:
        logger.warning(f"{doi}: {e} — marking stage2 done with no fulltext")
        db.append_error(doi, str(e))
        db.upsert_article(doi=doi, stage2_done=1)  # mark done, no retry
        return {"doi": doi, "error": str(e)}
    except Exception as e:
        err_msg = f"Stage2 error: {e}"
        logger.warning(f"{doi}: {err_msg}")
        db.append_error(doi, err_msg)
        return {"doi": doi, "error": str(e)}


def run():
    """Run Stage 2 until daily OA API budget is exhausted."""
    if not OPENACCESS_API_KEY:
        raise RuntimeError("OPENACCESS_API_KEY not set")

    db.init_db()
    session = requests.Session()
    session.headers.update({"User-Agent": "NatCommsPipeline/1.0"})

    hits_today = db.get_api_hits_today("openaccess")
    budget_remaining = (OA_API_RATE_PER_DAY - OA_API_DAILY_BUFFER) - hits_today

    if budget_remaining <= 0:
        logger.info(f"Stage 2: daily budget exhausted ({hits_today} hits used today)")
        return {"processed": 0, "errors": 0, "budget_exhausted": True}

    logger.info(
        f"Stage 2: starting full-text download | budget remaining today: {budget_remaining}"
    )

    processed = 0
    errors = 0

    while True:
        rows = db.fetch_articles_for_stage(2, limit=50)
        if not rows:
            logger.info("Stage 2: no more articles to process")
            break

        for row in rows:
            try:
                result = process_article(row, session)
            except DailyBudgetExhausted as e:
                logger.info(f"Stage 2: {e} — stopping for today")
                return {
                    "processed": processed,
                    "errors": errors,
                    "budget_exhausted": True,
                }

            processed += 1
            if result.get("error"):
                errors += 1

            if processed % 50 == 0:
                hits = db.get_api_hits_today("openaccess")
                logger.info(f"Stage 2: {processed} processed, {errors} errors | OA hits today: {hits}")

    total_hits = db.get_api_hits_today("openaccess")
    logger.info(f"Stage 2 complete: {processed} processed, {errors} errors | total OA hits today: {total_hits}")
    return {"processed": processed, "errors": errors, "budget_exhausted": False}
