"""
Stage 0: DOI Discovery via CrossRef offset-based pagination, split by year.

CrossRef cursor API breaks when combined with `select` parameter (cursor stalls).
Solution: iterate year-by-year (2016–current), paginate with offset within each year.
NatComms publishes ~8k–12k articles/year → well under CrossRef's 10k offset limit.
No rate limit in polite pool (provide email in User-Agent).
"""

import json
import logging
import time
from datetime import date

import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

import db
from config import NATCOMMS_ISSN, CROSSREF_MAILTO, CROSSREF_RATE_PER_SEC

logger = logging.getLogger(__name__)

CROSSREF_API = "https://api.crossref.org/works"
MIN_YEAR = 2016
ROWS_PER_PAGE = 1000


@retry(
    retry=retry_if_exception_type(requests.RequestException),
    wait=wait_exponential(multiplier=2, min=4, max=60),
    stop=stop_after_attempt(5),
)
def _fetch_page(year: int, offset: int, session: requests.Session) -> dict:
    params = {
        "filter": (
            f"issn:{NATCOMMS_ISSN},"
            f"type:journal-article,"
            f"from-pub-date:{year}-01-01,"
            f"until-pub-date:{year}-12-31"
        ),
        "select": "DOI,title,published,subject",
        "rows": ROWS_PER_PAGE,
        "offset": offset,
        "mailto": CROSSREF_MAILTO,
    }
    resp = session.get(CROSSREF_API, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def _extract_year(item: dict) -> int:
    pub = item.get("published", {})
    parts = pub.get("date-parts", [[0]])
    try:
        return int(parts[0][0])
    except (IndexError, TypeError, ValueError):
        return 0


def _extract_article_id(doi: str) -> str:
    return doi.split("/", 1)[1] if "/" in doi else doi


def _extract_subjects(item: dict) -> str:
    return json.dumps(item.get("subject", []))


def _process_year(year: int, session: requests.Session, limit: int) -> tuple[int, int]:
    """
    Paginate all articles for a given year. Returns (inserted, skipped).
    """
    inserted = 0
    skipped = 0
    offset = 0
    interval = 1.0 / CROSSREF_RATE_PER_SEC

    while True:
        try:
            data = _fetch_page(year, offset, session)
        except Exception as e:
            logger.error(f"Year {year} offset {offset}: CrossRef error: {e}")
            break

        msg = data.get("message", {})
        items = msg.get("items", [])
        total = msg.get("total-results", 0)

        if not items:
            break

        for item in items:
            if limit and inserted >= limit:
                return inserted, skipped

            doi = item.get("DOI", "").lower().strip()
            if not doi:
                continue

            titles = item.get("title", [])
            title = titles[0] if titles else ""

            pub = item.get("published", {})
            parts = pub.get("date-parts", [[year]])
            try:
                published_date = date(*[int(p) for p in parts[0][:3]]).isoformat()
            except Exception:
                published_date = str(year)

            article_id = _extract_article_id(doi)
            subjects = _extract_subjects(item)

            try:
                db.upsert_article(
                    doi=doi,
                    article_id=article_id,
                    title=title,
                    published_date=published_date,
                    subject_areas=subjects,
                    stage0_done=1,
                )
                inserted += 1
            except Exception as e:
                logger.warning(f"DB error for {doi}: {e}")
                skipped += 1

        offset += len(items)
        logger.info(
            f"  Year {year}: {offset}/{total} fetched, {inserted} inserted so far"
        )

        if offset >= total or offset >= 9000:
            # CrossRef offset hard limit ~9800; NatComms ~8-12k/year
            # If year has >9k articles, log warning
            if total > 9000:
                logger.warning(
                    f"Year {year}: {total} articles exceed safe offset limit — "
                    f"some articles may be missed. Consider splitting by month."
                )
            break

        time.sleep(interval)

    return inserted, skipped


def run(limit: int = None):
    """
    Run Stage 0: enumerate all NatComms DOIs year-by-year (2016–present).
    Fully idempotent — safe to re-run.
    """
    db.init_db()
    session = requests.Session()
    session.headers.update(
        {"User-Agent": f"NatCommsPipeline/1.0 (mailto:{CROSSREF_MAILTO})"}
    )

    current_year = date.today().year
    years = list(range(MIN_YEAR, current_year + 1))

    total_inserted = 0
    total_skipped = 0

    logger.info(
        f"Stage 0: DOI discovery for {len(years)} years ({MIN_YEAR}–{current_year})"
    )

    for year in years:
        logger.info(f"Stage 0: processing year {year}...")
        year_limit = (limit - total_inserted) if limit else None
        ins, skp = _process_year(year, session, year_limit)
        total_inserted += ins
        total_skipped += skp
        logger.info(f"Stage 0: year {year} done — {ins} inserted, {skp} errors")

        if limit and total_inserted >= limit:
            logger.info(f"Reached limit {limit}, stopping")
            break

    logger.info(
        f"Stage 0 complete: {total_inserted} DOIs inserted, "
        f"{total_skipped} errors across {len(years)} years"
    )
    return {"inserted": total_inserted, "skipped": total_skipped}
