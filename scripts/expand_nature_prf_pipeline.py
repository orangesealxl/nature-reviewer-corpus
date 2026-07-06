#!/usr/bin/env python3
"""
Nature Expanded PRF Pipeline: Validate, download, and parse peer review PDFs.
Phase 1: Scrape article pages to find PRF availability
Phase 2: Download PRF PDFs
Phase 3: Parse PDFs and update index
"""

import csv
import os
import re
import json
import time
import sys
import fitz  # PyMuPDF
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

WORK_DIR = "/opt/data/workspace/projects/ai-agents/reviewer-corpus"
INPUT_CSV = os.path.join(WORK_DIR, "nature-expanded_source_index.csv")
VERIFIED_CSV = os.path.join(WORK_DIR, "nature-expanded_verified.csv")
PDF_DIR = os.path.join(WORK_DIR, "peer_review_pdfs/expanded")
PARSE_DIR = os.path.join(WORK_DIR, "parsed_reviews/expanded")
INDEX_CSV = os.path.join(WORK_DIR, "all_review_units_index.csv")

ARTICLE_URL_TEMPLATE = "https://www.nature.com/articles/{article_id}"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

# ── Regex patterns from parse_optics_reviews.py ──
REVIEWER_PATTERNS = [
    re.compile(r"Reviewer\s*#?\s*(\d+)\s*[\(\[]?\s*Remarks?\s+to\s+(?:the\s+)?Author", re.I),
    re.compile(r"Referee\s*#?\s*(\d+)\s*[\(\[]?\s*Remarks?\s+to\s+(?:the\s+)?Author", re.I),
    re.compile(r"Reviewer\s*(\d+)\s*[\:\-]", re.I),
    re.compile(r"Anonymous\s+Reviewer\s*(\d+)", re.I),
    re.compile(r"Reviewer\s*#\s*(\d+)", re.I),
]
ROUND_PATTERNS = [
    re.compile(r"Revision\s*(\d+)", re.I),
    re.compile(r"Round\s*(\d+)", re.I),
    re.compile(r"(\d+)(?:st|nd|rd|th)\s+Round", re.I),
]
RESPONSE_PATTERNS = [
    re.compile(r"Response\s+to\s+Reviewer", re.I),
    re.compile(r"Author\s+Rebuttal", re.I),
    re.compile(r"Point\.by\.point\s+response", re.I),
    re.compile(r"Author(?:s?)[\'\\s]+Response", re.I),
    re.compile(r"AUTHOR\s+REBUTTALS?", re.I),
]
EDITOR_PATTERNS = [
    re.compile(r"Editorial\s+Decision", re.I),
    re.compile(r"Decision\s+Letter", re.I),
    re.compile(r"Editor(?:ial)?\s+Comments?", re.I),
]
DECISION_PATTERNS = {
    "major revision": re.compile(r"major\s+revision", re.I),
    "minor revision": re.compile(r"minor\s+revision", re.I),
    "accept": re.compile(r"\baccept(?:ed|ance)?\b", re.I),
    "reject": re.compile(r"\breject(?:ed|ion)?\b", re.I),
}


# ════════════════════════════════════════════
# PHASE 1: Validate PRF availability
# ════════════════════════════════════════════

def get_article_id(doi: str) -> str:
    """Convert DOI to article ID: 10.1038/s41467-024-45001-y → s41467-024-45001-y"""
    if "/" in doi:
        return doi.split("/", 1)[1]
    return doi


def scrape_article_for_prf(doi: str) -> tuple:
    """
    Scrape the article page and find the peer review file URL.
    Returns (doi, has_prf, pdf_url)
    """
    article_id = get_article_id(doi)
    url = ARTICLE_URL_TEMPLATE.format(article_id=article_id)
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=15)
        if resp.status_code != 200:
            return (doi, False, "")
        html = resp.text
        
        # Look for peer review section first
        has_prf_text = "peer review file" in html.lower() and "is available" in html.lower()
        
        # Find the PRF URL: data-track-label="peer review file" ... href="..."
        pdf_url = ""
        
        # Method 1: data-track-label="peer review file" with href
        m = re.search(r'data-track-label="peer review file"[^>]*href="([^"]+)"', html)
        if not m:
            m = re.search(r'href="([^"]+)"[^>]*data-track-label="peer review file"', html)
        
        if m:
            pdf_url = m.group(1)
        
        # Method 2: Look for "Peer Review File" text near PDF link
        if not pdf_url and has_prf_text:
            # Find springer PDF links in the supplementary section
            springer_pdfs = re.findall(r'href="(https://static-content\.springer\.com/esm/[^"]+\.pdf)"', html)
            if springer_pdfs:
                # Last PDF is usually the PRF
                pdf_url = springer_pdfs[-1]
        
        # Decode URL-encoded chars
        if pdf_url:
            import urllib.parse
            pdf_url = urllib.parse.unquote(pdf_url)
        
        has_prf = bool(pdf_url)
        return (doi, has_prf, pdf_url)
    except Exception as e:
        return (doi, False, "")


def run_phase1(resume=False):
    """Phase 1: Validate all DOIs for PRF availability."""
    print("=" * 60)
    print("PHASE 1: Validating PRF availability")
    print("=" * 60)
    
    # Load DOIs
    entries = []
    with open(INPUT_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            doi = row.get('doi', '').strip()
            title = row.get('title', '').strip()
            year = row.get('year', '').strip()
            if doi:
                entries.append((doi, title, year))
    print(f"Loaded {len(entries)} DOIs")
    
    # Check for existing verified CSV (resume)
    existing = {}
    if resume and os.path.exists(VERIFIED_CSV):
        with open(VERIFIED_CSV, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing[row['doi']] = row
        print(f"Resuming from {len(existing)} existing results")
    
    to_validate = [(d, t, y) for d, t, y in entries if d not in existing]
    print(f"DOIs to validate: {len(to_validate)}")
    
    results = []
    # Load existing
    for doi, row in existing.items():
        results.append((doi, row.get('title', ''), row.get('year', ''),
                        row.get('has_prf', 'N') == 'Y', row.get('pdf_url', '')))
    
    # Validate in batches with ThreadPoolExecutor
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    
    max_workers = 10
    start_time = time.time()
    
    def _scrape_with_session(doi):
        article_id = get_article_id(doi)
        url = ARTICLE_URL_TEMPLATE.format(article_id=article_id)
        try:
            resp = session.get(url, timeout=15)
            if resp.status_code != 200:
                return (doi, False, "")
            html = resp.text
            has_prf_text = "peer review file" in html.lower() and "is available" in html.lower()
            pdf_url = ""
            m = re.search(r'data-track-label="peer review file"[^>]*href="([^"]+)"', html)
            if not m:
                m = re.search(r'href="([^"]+)"[^>]*data-track-label="peer review file"', html)
            if m:
                pdf_url = m.group(1)
            if not pdf_url and has_prf_text:
                springer_pdfs = re.findall(r'href="(https://static-content\.springer\.com/esm/[^"]+\.pdf)"', html)
                if springer_pdfs:
                    pdf_url = springer_pdfs[-1]
            if pdf_url:
                import urllib.parse
                pdf_url = urllib.parse.unquote(pdf_url)
            return (doi, bool(pdf_url), pdf_url)
        except:
            return (doi, False, "")
    
    valid_count = len(results)
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_scrape_with_session, doi): (doi, title, year) for doi, title, year in to_validate}
        for future in as_completed(futures):
            doi, title, year = futures[future]
            try:
                doi_res, has_prf, pdf_url = future.result()
                results.append((doi, title, year, has_prf, pdf_url))
                valid_count += 1
                if valid_count % 200 == 0:
                    elapsed = time.time() - start_time
                    rate = valid_count / elapsed if elapsed > 0 else 0
                    print(f"  [{valid_count}/{len(entries)}] rate={rate:.1f}/s elapsed={elapsed:.0f}s")
            except Exception as e:
                results.append((doi, title, year, False, ""))
                valid_count += 1
    
    # Sort by DOI for consistency
    results.sort(key=lambda x: x[0])
    
    # Save verified CSV
    with open(VERIFIED_CSV, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['doi', 'title', 'year', 'has_prf', 'pdf_url'])
        for doi, title, year, has_prf, pdf_url in results:
            writer.writerow([doi, title, year, 'Y' if has_prf else 'N', pdf_url])
    
    elapsed = time.time() - start_time
    has_prf_count = sum(1 for r in results if r[3])
    print(f"\nPhase 1 complete in {elapsed:.0f}s")
    print(f"  Total: {len(results)}, Has PRF: {has_prf_count}, No PRF: {len(results) - has_prf_count}")
    print(f"  Saved to: {VERIFIED_CSV}")
    
    # Return entries with PRF
    return [(doi, title, year, pdf_url) for doi, title, year, has_prf, pdf_url in results if has_prf]


# ════════════════════════════════════════════
# PHASE 2: Download PRF PDFs
# ════════════════════════════════════════════

def safe_filename(doi: str, title: str) -> str:
    """Create a safe filename from DOI and title."""
    safe_doi = doi.replace("/", "_").replace("-", "_")
    safe_title = re.sub(r'[^\w\s-]', '', title)[:80].replace(" ", "_").replace("--", "-")
    return f"{safe_doi}_{safe_title}_peer_review.pdf"


def download_prf_pdf(doi, title, pdf_url, output_dir):
    """Download a PRF PDF."""
    filename = safe_filename(doi, title)
    filepath = os.path.join(output_dir, filename)
    
    if os.path.exists(filepath):
        size = os.path.getsize(filepath)
        if size > 1024:
            return (doi, True, "already_exists", filepath)
    
    try:
        resp = requests.get(pdf_url, headers={"User-Agent": USER_AGENT}, timeout=30)
        if resp.status_code != 200:
            return (doi, False, f"http_{resp.status_code}", "")
        
        data = resp.content
        if len(data) < 1024 or not data.startswith(b"%PDF"):
            return (doi, False, "invalid_pdf", "")
        
        with open(filepath, "wb") as f:
            f.write(data)
        return (doi, True, "downloaded", filepath)
    except Exception as e:
        return (doi, False, f"error: {str(e)[:80]}", "")


def run_phase2(prf_entries):
    """Phase 2: Download PRF PDFs."""
    print("\n" + "=" * 60)
    print(f"PHASE 2: Downloading {len(prf_entries)} PRF PDFs")
    print("=" * 60)
    
    os.makedirs(PDF_DIR, exist_ok=True)
    
    downloaded = 0
    failed = 0
    skipped = 0
    
    # Check existing PDFs
    existing_pdfs = set(os.path.basename(f) for f in Path(PDF_DIR).glob("*.pdf") if f.stat().st_size > 1024)
    
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    
    def _dl(doi, title, pdf_url):
        filename = safe_filename(doi, title)
        if filename in existing_pdfs:
            return (doi, True, "already_exists", os.path.join(PDF_DIR, filename))
        resp = session.get(pdf_url, timeout=30)
        if resp.status_code != 200 or len(resp.content) < 1024 or not resp.content.startswith(b"%PDF"):
            return (doi, False, f"http_{resp.status_code}", "")
        filepath = os.path.join(PDF_DIR, filename)
        with open(filepath, "wb") as f:
            f.write(resp.content)
        return (doi, True, "downloaded", filepath)
    
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(_dl, doi, title, pdf_url): (doi, title, pdf_url) 
                   for doi, title, _, pdf_url in prf_entries}
        
        for future in as_completed(futures):
            doi, title, pdf_url = futures[future]
            try:
                doi_res, ok, status, filepath = future.result()
                if ok:
                    if status == "already_exists":
                        skipped += 1
                    else:
                        downloaded += 1
                    total = downloaded + failed + skipped
                    if total % 50 == 0:
                        elapsed = time.time() - start_time
                        print(f"  [{total}/{len(prf_entries)}] downloaded={downloaded} failed={failed} skipped={skipped} ({elapsed:.0f}s)")
                else:
                    failed += 1
            except Exception as e:
                failed += 1
    
    elapsed = time.time() - start_time
    print(f"\nPhase 2 complete in {elapsed:.0f}s")
    print(f"  Downloaded: {downloaded}, Failed: {failed}, Skipped: {skipped}")
    print(f"  PDF dir: {PDF_DIR}")
    
    return downloaded + skipped  # total successful


# ════════════════════════════════════════════
# PHASE 3: Parse PDFs and update index
# ════════════════════════════════════════════

def _detect_reviewer_header(line):
    for pat in REVIEWER_PATTERNS:
        m = pat.search(line)
        if m:
            return int(m.group(1))
    return None

def _is_response_section(line):
    return any(p.search(line) for p in RESPONSE_PATTERNS)

def _is_editor_section(line):
    return any(p.search(line) for p in EDITOR_PATTERNS)

def _detect_editor_decision(text):
    for decision, pat in DECISION_PATTERNS.items():
        if pat.search(text[:2000]):
            return decision
    return None

def pdf_to_text(pdf_path):
    doc = fitz.open(pdf_path)
    pages_text = [page.get_text("text") for page in doc]
    doc.close()
    return "\n".join(pages_text)

def split_into_segments(text):
    lines = text.split("\n")
    segments = []
    current = {"type": "preamble", "reviewer_id": None, "round": 1, "lines": []}
    current_round = 1
    for line in lines:
        stripped = line.strip()
        for pat in ROUND_PATTERNS:
            m = pat.search(stripped)
            if m:
                current_round = int(m.group(1))
        reviewer_id = _detect_reviewer_header(stripped)
        if reviewer_id is not None:
            if current["lines"]:
                segments.append({**current, "text": "\n".join(current["lines"])})
            current = {"type": "reviewer", "reviewer_id": reviewer_id, "round": current_round, "lines": []}
            continue
        if _is_response_section(stripped):
            if current["lines"]:
                segments.append({**current, "text": "\n".join(current["lines"])})
            current = {"type": "author_response", "reviewer_id": None, "round": current_round, "lines": []}
            continue
        if _is_editor_section(stripped):
            if current["lines"]:
                segments.append({**current, "text": "\n".join(current["lines"])})
            current = {"type": "editor", "reviewer_id": None, "round": current_round, "lines": []}
            continue
        current["lines"].append(line)
    if current["lines"]:
        segments.append({**current, "text": "\n".join(current["lines"])})
    return segments

def parse_review_document(text):
    segments = split_into_segments(text)
    warnings = []
    reviewer_map = {}
    response_map = {}
    editor_text = ""
    preamble = ""
    for seg in segments:
        if seg["type"] == "reviewer" and seg["reviewer_id"] is not None:
            key = (seg["round"], seg["reviewer_id"])
            reviewer_map[key] = reviewer_map.get(key, "") + "\n\n" + seg["text"]
        elif seg["type"] == "author_response":
            r = seg["round"]
            response_map[r] = response_map.get(r, "") + "\n\n" + seg["text"]
        elif seg["type"] == "editor":
            editor_text += seg["text"]
        elif seg["type"] == "preamble":
            preamble += seg["text"]
    editor_decision = _detect_editor_decision(preamble + editor_text)
    all_reviews = []
    for (rnd, rev_id), rtext in sorted(reviewer_map.items()):
        rtext = rtext.strip()
        if not rtext:
            continue
        word_count = len(rtext.split())
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", rtext) if p.strip()]
        first_paragraph = paragraphs[0] if paragraphs else rtext[:500]
        all_reviews.append({
            "reviewer_id": rev_id,
            "round_num": rnd,
            "reviewer_text": rtext,
            "author_response": response_map.get(rnd),
            "editor_decision": editor_decision,
            "word_count": word_count,
            "first_paragraph": first_paragraph,
        })
    reviewer_text_total = sum(len(r["reviewer_text"]) for r in all_reviews)
    total_doc_len = len(text)
    confidence = min(1.0, reviewer_text_total / (total_doc_len * 0.6)) if total_doc_len > 0 and reviewer_text_total > 0 else 0.0
    if confidence == 0.0:
        warnings.append("No reviewer sections detected")
    round1 = [r for r in all_reviews if r["round_num"] == 1]
    n_reviewers = len(set(r["reviewer_id"] for r in round1))
    n_rounds = len(set(r["round_num"] for r in all_reviews))
    if n_reviewers == 0 and len(all_reviews) > 0:
        warnings.append("No Round 1 reviewers parsed")
    return {
        "reviews": all_reviews,
        "n_reviewers": n_reviewers,
        "n_rounds": n_rounds,
        "editor_decision": editor_decision,
        "parse_confidence": confidence,
        "parse_warnings": warnings,
    }

def parse_single_pdf(pdf_path, doi, title):
    """Parse a single PDF and return the result dict."""
    text = pdf_to_text(pdf_path)
    result = parse_review_document(text)
    total_review_words = sum(r["word_count"] for r in result["reviews"])
    total_response_words = sum(
        len(r["author_response"].split()) for r in result["reviews"] if r["author_response"]
    )
    filename = os.path.basename(pdf_path)
    return {
        "pdf_filename": filename,
        "doi": doi,
        "title": title,
        "n_reviewers": result["n_reviewers"],
        "n_rounds": result["n_rounds"],
        "editor_decision": result["editor_decision"],
        "parse_confidence": result["parse_confidence"],
        "parse_warnings": result["parse_warnings"],
        "total_review_words": total_review_words,
        "total_response_words": total_response_words,
        "reviews": result["reviews"],
    }

def run_phase3():
    """Phase 3: Parse all PDFs in expanded/ and update index."""
    print("\n" + "=" * 60)
    print("PHASE 3: Parsing PRF PDFs")
    print("=" * 60)
    
    os.makedirs(PARSE_DIR, exist_ok=True)
    
    pdf_files = sorted(Path(PDF_DIR).glob("*.pdf"))
    valid_pdfs = [f for f in pdf_files if f.stat().st_size > 1024]
    print(f"Found {len(valid_pdfs)} valid PDFs")
    
    # Load verified CSV for DOI/title lookup
    doi_info = {}
    if os.path.exists(VERIFIED_CSV):
        with open(VERIFIED_CSV, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                doi_info[row['doi']] = (row.get('title', ''), row.get('year', ''))
    
    # Check which PDFs are already parsed
    existing_json = set()
    for jf in Path(PARSE_DIR).glob("*.json"):
        existing_json.add(jf.stem)
    
    total_review_units = 0
    
    start_time = time.time()
    parsed_count = 0
    failed_count = 0
    
    for pdf_path in valid_pdfs:
        filename = pdf_path.name
        # Extract DOI from filename
        # Format: 10_1038_s41467_024_45001_y_Title_peer_review.pdf
        parts = filename.replace("_peer_review.pdf", "").split("_", 3)
        if len(parts) >= 2:
            # Reconstruct DOI: 10_1038_s41467_024_45001_y → 10.1038/s41467-024-45001-y
            doi_parts = parts[0] + "_" + parts[1]
            doi = doi_parts.replace("_", "-")
            if not doi.startswith("10."):
                doi = "10." + doi
            title = parts[3].replace("_", " ") if len(parts) > 3 else parts[2].replace("_", " ")
        else:
            doi = "unknown"
            title = filename
        
        title = title[:200]
        
        json_stem = filename.replace(".pdf", "")
        if json_stem in existing_json and os.path.exists(os.path.join(PARSE_DIR, f"{json_stem}.json")):
            parsed_count += 1
            continue
        
        try:
            result = parse_single_pdf(str(pdf_path), doi, title)
            json_path = os.path.join(PARSE_DIR, f"{json_stem}.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            
            # Count review units
            for rev in result["reviews"]:
                total_review_units += 1
            
            parsed_count += 1
            if parsed_count % 20 == 0:
                elapsed = time.time() - start_time
                print(f"  [{parsed_count}/{len(valid_pdfs)}] units={total_review_units} ({elapsed:.0f}s)")
            
            # Status indicator
            status = "✅" if result["parse_confidence"] >= 0.5 else "⚠️" if result["parse_confidence"] > 0 else "❌"
        except Exception as e:
            print(f"  ERROR {filename}: {e}")
            failed_count += 1
    
    elapsed = time.time() - start_time
    print(f"\nPhase 3 complete in {elapsed:.0f}s")
    print(f"  Parsed: {parsed_count}, Failed: {failed_count}, Total review units: {total_review_units}")
    
    return valid_pdfs, parsed_count


def update_index_csv(parsed_pdfs, parsed_count):
    """Append new entries to all_review_units_index.csv."""
    print("\n" + "=" * 60)
    print("Updating all_review_units_index.csv")
    print("=" * 60)
    
    new_rows = []
    
    for pdf_path in parsed_pdfs:
        json_stem = pdf_path.name.replace(".pdf", "")
        json_path = os.path.join(PARSE_DIR, f"{json_stem}.json")
        if not os.path.exists(json_path):
            continue
        
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except:
            continue
        
        doi = data.get("doi", "")
        title = data.get("title", "")
        pdf_filename = data.get("pdf_filename", "")
        
        # Add preamble/overview if any
        paragraph_index = 0
        for review in data.get("reviews", []):
            reviewer_text = review.get("reviewer_text", "")
            if not reviewer_text.strip():
                continue
            
            # Split into paragraphs
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", reviewer_text) if p.strip()]
            for para in paragraphs:
                word_count = len(para.split())
                new_rows.append({
                    "source_pdf": pdf_filename,
                    "doi": doi,
                    "title": title,
                    "segment_type": "reviewer",
                    "reviewer_id": review.get("reviewer_id", ""),
                    "round": review.get("round_num", 1),
                    "paragraph_index": paragraph_index,
                    "text": para,
                    "word_count": word_count,
                })
                paragraph_index += 1
            
            # Add author response if present
            response = review.get("author_response", "")
            if response and response.strip():
                response_paras = [p.strip() for p in re.split(r"\n\s*\n", response) if p.strip()]
                for para in response_paras:
                    word_count = len(para.split())
                    new_rows.append({
                        "source_pdf": pdf_filename,
                        "doi": doi,
                        "title": title,
                        "segment_type": "author_response",
                        "reviewer_id": "",
                        "round": review.get("round_num", 1),
                        "paragraph_index": paragraph_index,
                        "text": para,
                        "word_count": word_count,
                    })
                    paragraph_index += 1
    
    print(f"  New review units: {len(new_rows)}")
    
    if new_rows:
        # Read existing index to get column order
        fieldnames = ["source_pdf", "doi", "title", "segment_type", "reviewer_id", "round", "paragraph_index", "text", "word_count"]
        
        with open(INDEX_CSV, 'a', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            for row in new_rows:
                writer.writerow(row)
        
        print(f"  Appended {len(new_rows)} rows to {INDEX_CSV}")
    else:
        print("  No new rows to append")


def main():
    # Phase 1
    prf_entries = run_phase1(resume=False)
    if not prf_entries:
        print("\nNo PRFs found. Exiting.")
        sys.exit(0)
    
    # Phase 2
    run_phase2(prf_entries)
    
    # Phase 3
    valid_pdfs, parsed_count = run_phase3()
    
    # Update index
    update_index_csv(valid_pdfs, parsed_count)
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Verified CSV: {VERIFIED_CSV}")
    print(f"  PDF directory: {PDF_DIR}")
    print(f"  Parsed JSONs: {PARSE_DIR}")
    print(f"  Index updated: {INDEX_CSV}")


if __name__ == "__main__":
    main()
