"""
paper_fetcher.py
────────────────
Fetches paper metadata (abstract, DOI) and full-text XML for each paper.

Pipeline (revised — no Semantic Scholar):
  title → [CrossRef API]  → DOI + abstract (fast, 50 req/sec, no auth)
         → [NCBI ID conv] → PMCID  (from DOI)
         → [PMC E-fetch]  → full-text XML

CrossRef is preferred over Semantic Scholar for title search because:
  - No API key required
  - Very generous rate limits (50 req/sec with polite mailto header)
  - Reliable DOI resolution

Rate limits respected:
  CrossRef:       5 req/sec (well below their 50/sec limit, polite pool)
  NCBI ID conv:   2 req/sec
  PMC E-fetch:    2 req/sec
"""

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, asdict

import requests

logger = logging.getLogger(__name__)


# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class PaperMetadata:
    paper_id: str
    title: str
    abstract: str = ""
    doi: str = ""
    pmid: str = ""
    pmcid: str = ""
    year: Optional[int] = None
    fetch_status: str = "pending"   # pending | abstract_only | fulltext | failed


# ── HTTP helper ────────────────────────────────────────────────────────────────

class RateLimitedSession:
    """requests.Session with per-request rate limiting and retry logic."""

    def __init__(self, rps: float = 2.0):
        self._session = requests.Session()
        self._min_interval = 1.0 / rps
        self._last_call = 0.0

    def get(self, url: str, **kwargs) -> requests.Response:
        elapsed = time.monotonic() - self._last_call
        wait = self._min_interval - elapsed
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

        for attempt in range(4):
            try:
                resp = self._session.get(url, timeout=30, **kwargs)
                if resp.status_code == 429:
                    wait_s = int(resp.headers.get("Retry-After", 30)) + 5
                    logger.warning(f"Rate limited ({url[:60]}…) — sleeping {wait_s}s")
                    time.sleep(wait_s)
                    continue
                if resp.status_code in (500, 502, 503, 504):
                    time.sleep(10 * (attempt + 1))
                    continue
                return resp
            except requests.RequestException as e:
                if attempt == 3:
                    raise
                logger.warning(f"Request error: {e}, retrying in 10s…")
                time.sleep(10)

        raise RuntimeError(f"Failed to GET {url} after 4 attempts")


# ── CrossRef API ───────────────────────────────────────────────────────────────

_CROSSREF_BASE = "https://api.crossref.org/works"
_CROSSREF_MAILTO = "openreviewer@project.ai"  # polite pool


def _normalize_title(title: str) -> str:
    """Lowercase and strip punctuation for fuzzy title matching."""
    return re.sub(r"[^\w\s]", "", title.lower()).strip()


def _title_similarity(a: str, b: str) -> float:
    """Simple word-overlap similarity between two titles."""
    wa = set(_normalize_title(a).split())
    wb = set(_normalize_title(b).split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / max(len(wa), len(wb))


def search_crossref(
    title: str,
    session: RateLimitedSession,
) -> Optional[dict]:
    """
    Search CrossRef by title. Returns the best-matching work dict or None.
    Applies title similarity filter to avoid wrong matches.
    """
    params = {
        "query.title": title,
        "filter": "type:journal-article",
        "rows": 3,
        "select": "DOI,title,abstract,published,author",
        "mailto": _CROSSREF_MAILTO,
    }
    try:
        resp = session.get(_CROSSREF_BASE, params=params)
        if resp.status_code != 200:
            logger.debug(f"CrossRef returned {resp.status_code} for '{title[:60]}'")
            return None
        items = resp.json().get("message", {}).get("items", [])
    except Exception as e:
        logger.warning(f"CrossRef error for '{title[:60]}': {e}")
        return None

    if not items:
        return None

    # Pick item with highest title similarity
    best, best_score = None, 0.0
    for item in items:
        cr_titles = item.get("title", [])
        if not cr_titles:
            continue
        score = _title_similarity(title, cr_titles[0])
        if score > best_score:
            best, best_score = item, score

    # Require at least 60% word overlap to accept
    if best_score < 0.6:
        logger.debug(
            f"CrossRef best match score {best_score:.2f} too low for '{title[:60]}'"
        )
        return None

    return best


def _extract_crossref_fields(item: dict) -> tuple[str, str, Optional[int]]:
    """Extract (doi, abstract, year) from a CrossRef work item."""
    doi = item.get("DOI", "")
    abstract = item.get("abstract", "")
    # CrossRef abstracts sometimes contain JATS XML tags — strip them
    if abstract:
        abstract = re.sub(r"<[^>]+>", " ", abstract)
        abstract = re.sub(r"\s+", " ", abstract).strip()

    year = None
    pub = item.get("published", {})
    parts = pub.get("date-parts", [[]])[0]
    if parts:
        try:
            year = int(parts[0])
        except (ValueError, TypeError):
            pass

    return doi, abstract, year


# ── NCBI utilities ─────────────────────────────────────────────────────────────

_NCBI_IDCONV = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"
_NCBI_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
_NCBI_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"


def _doi_to_pmcid(doi: str, session: RateLimitedSession, email: str,
                  api_key: Optional[str] = None) -> Optional[str]:
    """Convert DOI → PMCID via NCBI ID converter."""
    params = {"ids": doi, "format": "json", "email": email}
    if api_key:
        params["api_key"] = api_key
    try:
        resp = session.get(_NCBI_IDCONV, params=params)
        if resp.status_code != 200:
            return None
        records = resp.json().get("records", [])
        if records:
            pmcid = records[0].get("pmcid", "")
            if pmcid:
                return pmcid if pmcid.startswith("PMC") else f"PMC{pmcid}"
    except Exception as e:
        logger.debug(f"NCBI ID conv failed for DOI {doi}: {e}")
    return None


def _title_to_pmcid(title: str, session: RateLimitedSession, email: str,
                    api_key: Optional[str] = None) -> Optional[str]:
    """
    Fallback: search NCBI PMC directly by title when DOI is unavailable.
    Returns PMCID or None.
    """
    # Build a quoted title query for exact-ish matching
    query = f'"{title}"[Title]'
    params = {
        "db": "pmc",
        "term": query,
        "retmax": 3,
        "retmode": "json",
        "email": email,
    }
    if api_key:
        params["api_key"] = api_key
    try:
        resp = session.get(_NCBI_ESEARCH, params=params)
        if resp.status_code != 200:
            return None
        ids = resp.json().get("esearchresult", {}).get("idlist", [])
        if ids:
            return f"PMC{ids[0]}"
    except Exception as e:
        logger.debug(f"NCBI PMC search failed for '{title[:60]}': {e}")
    return None


def _fetch_pmc_fulltext(pmcid: str, session: RateLimitedSession, email: str,
                        api_key: Optional[str] = None) -> Optional[str]:
    """Fetch full-text XML from PMC for a given PMCID."""
    pmcid_num = pmcid.replace("PMC", "").strip()
    params = {
        "db": "pmc",
        "id": pmcid_num,
        "rettype": "full",
        "retmode": "xml",
        "email": email,
    }
    if api_key:
        params["api_key"] = api_key
    try:
        resp = session.get(_NCBI_EFETCH, params=params)
        if resp.status_code != 200:
            logger.debug(f"PMC efetch {resp.status_code} for {pmcid}")
            return None
        text = resp.text
        if text.strip().startswith("<") and "<article" in text:
            return text
    except Exception as e:
        logger.warning(f"PMC efetch failed for {pmcid}: {e}")
    return None


# ── Main fetcher ───────────────────────────────────────────────────────────────

def fetch_papers(
    metadata: dict,
    config: dict,
    cache_dir: Optional[str] = None,
    force_refetch: bool = False,
) -> dict:
    """
    For each paper in metadata:
      1. CrossRef search by title → DOI + abstract
      2. DOI → PMCID (NCBI ID conv); fallback to PMC title search
      3. PMCID → full-text XML (PMC E-fetch), saved to cache

    Returns dict of paper_id → PaperMetadata.
    """
    ncbi_cfg = config["apis"]["ncbi"]
    ncbi_email = ncbi_cfg["email"]
    ncbi_key = ncbi_cfg.get("api_key") or None

    # Separate sessions with independent rate limits
    cr_session   = RateLimitedSession(rps=5.0)   # CrossRef: polite pool
    ncbi_session = RateLimitedSession(rps=2.0)   # NCBI: conservative

    root = Path(cache_dir) if cache_dir else Path(".")
    abstract_dir = root / "papers" / "abstracts"
    fulltext_dir = root / "papers" / "fulltext_xml"
    abstract_dir.mkdir(parents=True, exist_ok=True)
    fulltext_dir.mkdir(parents=True, exist_ok=True)

    results: dict = {}
    papers = list(metadata.items())
    logger.info(f"Fetching {len(papers)} papers via CrossRef + PMC…")

    for i, (paper_id, meta) in enumerate(papers, 1):
        title = meta.get("title", "").strip()
        if not title:
            logger.warning(f"[{i}/{len(papers)}] {paper_id}: no title, skipping")
            continue

        # ── Load from abstract cache if available ─────────────────────────────
        abstract_cache = abstract_dir / f"{paper_id}.json"
        if abstract_cache.exists() and not force_refetch:
            with open(abstract_cache, "r", encoding="utf-8") as f:
                pm = PaperMetadata(**json.load(f))
            results[paper_id] = pm
            # Try full text if not yet fetched
            if pm.pmcid and pm.fetch_status == "abstract_only":
                _try_fulltext(pm, ncbi_session, ncbi_email, ncbi_key,
                              fulltext_dir, force_refetch)
                _save_abstract_cache(pm, abstract_cache)
            continue

        pm = PaperMetadata(paper_id=paper_id, title=title)

        # ── Step 1: CrossRef → DOI + abstract ────────────────────────────────
        logger.info(f"[{i}/{len(papers)}] {paper_id}: CrossRef search…")
        cr_result = search_crossref(title, cr_session)

        if cr_result:
            pm.doi, pm.abstract, pm.year = _extract_crossref_fields(cr_result)
            pm.fetch_status = "abstract_only" if pm.abstract else "no_abstract"
            logger.debug(f"  CrossRef: DOI={pm.doi} abstract={'yes' if pm.abstract else 'no'}")
        else:
            logger.warning(f"  CrossRef: no match for '{title[:60]}'")
            pm.fetch_status = "no_crossref"

        # ── Step 2: Resolve PMCID ─────────────────────────────────────────────
        if pm.doi:
            pm.pmcid = _doi_to_pmcid(pm.doi, ncbi_session, ncbi_email, ncbi_key) or ""

        if not pm.pmcid:
            # Fallback: search PMC by title
            pm.pmcid = _title_to_pmcid(title, ncbi_session, ncbi_email, ncbi_key) or ""

        if pm.pmcid:
            logger.debug(f"  PMCID: {pm.pmcid}")

        # ── Step 3: Full-text XML ─────────────────────────────────────────────
        if pm.pmcid:
            _try_fulltext(pm, ncbi_session, ncbi_email, ncbi_key,
                          fulltext_dir, force_refetch)

        if pm.fetch_status == "pending":
            pm.fetch_status = "failed"

        _save_abstract_cache(pm, abstract_cache)
        results[paper_id] = pm

    # Summary
    from collections import Counter
    status_counts = Counter(pm.fetch_status for pm in results.values())
    logger.info(f"Fetch complete: {dict(status_counts)}")
    return results


def _try_fulltext(pm, session, email, api_key, fulltext_dir, force_refetch):
    xml_path = fulltext_dir / f"{pm.paper_id}.xml"
    if xml_path.exists() and not force_refetch:
        pm.fetch_status = "fulltext"
        return
    xml = _fetch_pmc_fulltext(pm.pmcid, session, email, api_key)
    if xml:
        xml_path.write_text(xml, encoding="utf-8")
        pm.fetch_status = "fulltext"
        logger.info(f"  Full text saved ({pm.pmcid})")
    else:
        logger.warning(f"  Full text unavailable for {pm.paper_id} ({pm.pmcid})")


def _save_abstract_cache(pm, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(pm), f, indent=2, ensure_ascii=False)


def load_fetch_results(cache_dir: str) -> dict:
    """Reload all cached PaperMetadata from abstract JSON cache."""
    import dataclasses
    valid_fields = {f.name for f in dataclasses.fields(PaperMetadata)}

    abstract_dir = Path(cache_dir) / "papers" / "abstracts"
    results = {}
    if not abstract_dir.exists():
        return results
    for json_file in abstract_dir.glob("*.json"):
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Strip unknown fields (e.g. from older schema versions)
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        pm = PaperMetadata(**filtered)
        results[pm.paper_id] = pm
    logger.info(f"Loaded {len(results)} cached paper metadata entries")
    return results
