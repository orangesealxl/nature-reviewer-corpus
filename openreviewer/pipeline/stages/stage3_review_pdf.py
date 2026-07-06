"""
Stage 3: Peer review PDF download from nature.com / springer static CDN.
Independent rate budget from OA API: 0.5 req/s.
"""

import hashlib
import logging
from pathlib import Path

import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

import db
from config import PDF_DIR, SCRAPER_RATE_PER_SEC
from utils.rate_limiter import SimpleRateLimiter

logger = logging.getLogger(__name__)

limiter = SimpleRateLimiter(rate_per_sec=SCRAPER_RATE_PER_SEC)
PDF_MAGIC = b"%PDF"


@retry(
    retry=retry_if_exception_type(requests.RequestException),
    wait=wait_exponential(multiplier=2, min=4, max=120),
    stop=stop_after_attempt(4),
)
def _download_pdf(url: str, session: requests.Session) -> bytes:
    limiter.acquire()
    resp = session.get(url, timeout=60, stream=True)
    resp.raise_for_status()
    content = resp.content
    return content


def _verify_pdf(data: bytes) -> bool:
    return data[:4] == PDF_MAGIC


def _article_id_from_doi(doi: str) -> str:
    return doi.split("/", 1)[-1] if "/" in doi else doi


def process_article(row, session: requests.Session) -> dict:
    doi = row["doi"]
    tpr_url = row["tpr_url"]
    article_id = row["article_id"] or _article_id_from_doi(doi)

    if not tpr_url:
        logger.warning(f"{doi}: no TPR URL stored, skipping")
        db.upsert_article(doi=doi, stage3_done=1)
        db.append_error(doi, "Stage3: no TPR URL")
        return {"doi": doi, "error": "no tpr_url"}

    out_path: Path = PDF_DIR / f"{article_id}.pdf"

    # Idempotent: skip if already downloaded and valid
    if out_path.exists() and out_path.stat().st_size > 1024:
        data = out_path.read_bytes()
        if _verify_pdf(data):
            db.upsert_article(doi=doi, stage3_done=1)
            return {"doi": doi, "path": str(out_path), "cached": True}

    try:
        data = _download_pdf(tpr_url, session)
    except Exception as e:
        # Try fallback: construct URL from article_id if direct URL fails
        fallback_url = _build_fallback_url(doi, article_id)
        if fallback_url and fallback_url != tpr_url:
            logger.info(f"{doi}: primary URL failed, trying fallback {fallback_url}")
            try:
                data = _download_pdf(fallback_url, session)
            except Exception as e2:
                err = f"Stage3 download failed: {e} | fallback: {e2}"
                logger.warning(f"{doi}: {err}")
                db.append_error(doi, err)
                return {"doi": doi, "error": err}
        else:
            err = f"Stage3 download failed: {e}"
            logger.warning(f"{doi}: {err}")
            db.append_error(doi, err)
            return {"doi": doi, "error": err}

    if not _verify_pdf(data):
        err = "Downloaded file is not a valid PDF"
        logger.warning(f"{doi}: {err}")
        db.append_error(doi, err)
        return {"doi": doi, "error": err}

    out_path.write_bytes(data)
    db.upsert_article(doi=doi, stage3_done=1)
    logger.debug(f"{doi}: saved PDF ({len(data)} bytes) → {out_path.name}")
    return {"doi": doi, "path": str(out_path), "size_bytes": len(data)}


def _build_fallback_url(doi: str, article_id: str) -> str:
    """
    Construct a guessed CDN URL pattern for Nature review PDFs.
    Pattern: https://static-content.springer.com/esm/art%3A{encoded_doi}/
             MediaObjects/{numeric_id}_MOESM1_ESM.pdf
    """
    import urllib.parse
    encoded_doi = urllib.parse.quote(f"10.1038/{article_id}", safe="")
    # Extract numeric part from article_id, e.g. s41467-024-12345-6 → 41467_2024_12345
    parts = article_id.replace("s", "").split("-")
    if len(parts) >= 3:
        try:
            journal = parts[0]
            year = parts[1]
            num = parts[2]
            media_id = f"{journal}_{year}_{num}"
            return (
                f"https://static-content.springer.com/esm/art%3A10.1038%2F{article_id}/"
                f"MediaObjects/{media_id}_MOESM1_ESM.pdf"
            )
        except Exception:
            pass
    return ""


def run(limit: int = None, workers: int = 1):
    """Run Stage 3: download peer review PDFs."""
    db.init_db()

    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                      "AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
        "Referer": "https://www.nature.com/",
    })

    effective_limit = limit or 999_999
    processed = 0
    errors = 0

    logger.info(f"Stage 3: starting PDF download (limit={limit})")

    while processed < effective_limit:
        batch = min(100, effective_limit - processed)
        rows = db.fetch_articles_for_stage(3, limit=batch)
        if not rows:
            logger.info("Stage 3: no more PDFs to download")
            break

        for row in rows:
            result = process_article(row, session)
            processed += 1
            if result.get("error"):
                errors += 1
            if processed % 50 == 0:
                logger.info(f"Stage 3: {processed} processed, {errors} errors")

    logger.info(f"Stage 3 complete: {processed} PDFs processed, {errors} errors")
    return {"processed": processed, "errors": errors}
