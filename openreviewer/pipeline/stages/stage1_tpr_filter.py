"""
Stage 1: TPR Filter — runs on Mac Mini (no GPU required).
Scrapes nature.com article pages to detect peer review file presence.
Rate: 0.5 req/s (2s delay).
"""

import logging
import re

import requests
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

import db
from config import NATCOMMS_BASE_URL, SCRAPER_RATE_PER_SEC, STAGE1_BATCH_SIZE
from utils.rate_limiter import SimpleRateLimiter

logger = logging.getLogger(__name__)

limiter = SimpleRateLimiter(rate_per_sec=SCRAPER_RATE_PER_SEC)

PEER_REVIEW_LINK_PATTERNS = [
    # Primary: data-track-label attribute
    {"attrs": {"data-track-label": re.compile(r"peer.?review.?file", re.I)}},
    # Anchor text
    {"string": re.compile(r"peer.?review.?file", re.I)},
    # Supplementary material pattern used for review PDFs
    {"href": re.compile(r"MOESM\d+_ESM", re.I)},
]

REVIEW_PDF_HREF_PATTERN = re.compile(
    r"(springer\.com|nature\.com).+\.(pdf|PDF)", re.I
)


@retry(
    retry=retry_if_exception_type(requests.RequestException),
    wait=wait_exponential(multiplier=2, min=4, max=120),
    stop=stop_after_attempt(4),
)
def _fetch_article_page(article_id: str, session: requests.Session) -> str:
    url = f"{NATCOMMS_BASE_URL}/{article_id}"
    limiter.acquire()
    resp = session.get(url, timeout=20)
    resp.raise_for_status()
    return resp.text


def _detect_tpr_url(html: str) -> tuple[bool, str]:
    """
    Parse article HTML and detect peer review file link.
    Returns (has_tpr, tpr_url).
    """
    soup = BeautifulSoup(html, "lxml")

    # Pattern 1: explicit data-track-label
    link = soup.find("a", attrs={"data-track-label": re.compile(r"peer.?review.?file", re.I)})
    if link and link.get("href"):
        return True, link["href"]

    # Pattern 2: anchor text match
    for a in soup.find_all("a", href=True):
        text = a.get_text(strip=True)
        if re.search(r"peer.?review.?file", text, re.I):
            return True, a["href"]

    # Pattern 3: look for supplementary MOESM links that are PDFs in peer review section
    # Nature stores review PDFs as MOESM1_ESM.pdf
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if re.search(r"MOESM1_ESM\.pdf", href, re.I):
            # Verify it's in peer review context
            parent_text = a.find_parent().get_text(strip=True).lower() if a.find_parent() else ""
            if "peer review" in parent_text or "review file" in parent_text:
                return True, href

    # Pattern 4: check for "Peer Review File" section header in article
    for el in soup.find_all(["h2", "h3", "h4", "span", "div"]):
        if re.search(r"peer.?review.?file", el.get_text(strip=True), re.I):
            # Find nearest PDF link
            sibling = el.find_next("a", href=re.compile(r"\.pdf", re.I))
            if sibling and sibling.get("href"):
                return True, sibling["href"]

    return False, ""


def _normalize_tpr_url(url: str, article_id: str) -> str:
    """Ensure URL is absolute."""
    if url.startswith("//"):
        return "https:" + url
    if url.startswith("/"):
        return "https://www.nature.com" + url
    return url


def process_article(row, session: requests.Session) -> dict:
    doi = row["doi"]
    article_id = row["article_id"] or doi.split("/", 1)[-1]

    try:
        html = _fetch_article_page(article_id, session)
        has_tpr, tpr_url = _detect_tpr_url(html)
        tpr_url = _normalize_tpr_url(tpr_url, article_id) if tpr_url else None

        db.upsert_article(
            doi=doi,
            has_tpr=1 if has_tpr else 2,
            tpr_url=tpr_url,
            stage1_done=1,
        )
        return {"doi": doi, "has_tpr": has_tpr, "tpr_url": tpr_url, "error": None}

    except Exception as e:
        err_msg = f"Stage1 error: {e}"
        logger.warning(f"{doi}: {err_msg}")
        db.append_error(doi, err_msg)
        db.upsert_article(doi=doi, stage1_done=0)
        return {"doi": doi, "has_tpr": False, "error": str(e)}


def run(limit: int = None):
    """Run Stage 1: check all stage0_done articles for TPR."""
    db.init_db()

    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/120.0.0.0 Safari/537.36"
    })

    effective_limit = limit or 999_999
    processed = 0
    tpr_found = 0
    errors = 0

    logger.info("Stage 1: starting TPR filter scan")

    while processed < effective_limit:
        batch_size = min(STAGE1_BATCH_SIZE, effective_limit - processed)
        rows = db.fetch_articles_for_stage(1, limit=batch_size)
        if not rows:
            logger.info("No more articles to process in Stage 1")
            break

        for row in rows:
            result = process_article(row, session)
            processed += 1
            if result["has_tpr"]:
                tpr_found += 1
            if result["error"]:
                errors += 1

            if processed % 100 == 0:
                logger.info(
                    f"Stage 1 progress: {processed} processed, "
                    f"{tpr_found} TPR found, {errors} errors"
                )

    logger.info(
        f"Stage 1 complete: {processed} articles checked, "
        f"{tpr_found} with TPR, {errors} errors"
    )
    return {"processed": processed, "tpr_found": tpr_found, "errors": errors}
