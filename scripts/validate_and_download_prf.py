#!/usr/bin/env python3
"""
Batch validate PRF URLs for Nature Communications physics/optics papers
and download PDFs for those that have PRFs.

Strategy:
  1. curl -sSL the article page HTML (bypasses JS challenge that blocks requests)
  2. Parse HTML for data-track-label="transparent peer review file" link
  3. Extract the springer.com CDN PDF URL
  4. Download PDFs from the CDN URL

Usage: python3 validate_and_download_prf.py
"""

import csv
import os
import re
import sys
import time
import subprocess
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import fitz  # PyMuPDF
except ImportError:
    print("ERROR: PyMuPDF (fitz) not installed")
    sys.exit(1)

# Paths
WORK_DIR = "/opt/data/workspace/projects/ai-agents/reviewer-corpus"
INPUT_CSV = os.path.join(WORK_DIR, "nature-physics-optics_comm_source_index.csv")
OUTPUT_CSV = os.path.join(WORK_DIR, "prf_validation_results.csv")
PDF_DIR = os.path.join(WORK_DIR, "peer_review_pdfs/optics/nature-communications/")

# URL patterns
ARTICLE_URL_TEMPLATE = "https://www.nature.com/articles/{doi}"
PRF_URL_TEMPLATE = "https://www.nature.com/articles/{doi}/peer-review"

# Config
CURL_TIMEOUT = 15
PDF_TIMEOUT = 30
MAX_WORKERS = 15
MAX_PDFS = 50
SAVE_INTERVAL = 50  # Save progress every N validations
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"


def load_dois(csv_path):
    """Load DOI and title from CSV."""
    entries = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            doi = row.get('doi', '').strip()
            title = row.get('title', '').strip()
            if doi:
                entries.append((doi, title))
    return entries


def scrape_article_page(doi):
    """
    Scrape the Nature article page with curl and extract PRF info.
    Returns (doi, has_prf, pdf_url, http_status)
    """
    url = ARTICLE_URL_TEMPLATE.format(doi=doi)
    try:
        result = subprocess.run(
            ['curl', '-sSL', '-m', str(CURL_TIMEOUT), '-o', '-',
             '-H', f'User-Agent: {USER_AGENT}',
             '-H', 'Accept: text/html,application/xhtml+xml',
             '-H', 'Accept-Language: en-US,en;q=0.9',
             url],
            capture_output=True, text=True, timeout=CURL_TIMEOUT + 5
        )
        html = result.stdout
        
        if not html or len(html) < 100:
            return doi, False, '', 0
        
        # Check for "peer review file is available" in the page
        has_prf_text = 'peer review file' in html.lower() or 'transparent peer review file' in html.lower()
        
        # Extract PDF URL from data-track-label="transparent peer review file" link
        # Pattern: data-track-label="transparent peer review file" href="https://static-content.springer.com/..."
        pdf_url = ''
        
        # Method 1: Look for data-track-label with "transparent peer review file" or "peer review file"
        # The href may be on the same <a> tag
        track_label_match = re.search(
            r'data-track-label="transparent peer review file"[^>]*href="([^"]+)"',
            html
        )
        if not track_label_match:
            track_label_match = re.search(
                r'data-track-label="transparent peer review file"[^>]*href="([^"]+)"',
                html
            )
        if not track_label_match:
            # Try reverse order: href before data-track-label
            track_label_match = re.search(
                r'href="([^"]+)"[^>]*data-track-label="transparent peer review file"',
                html
            )
        if not track_label_match:
            # Method 2: Look for any link with "transparent peer review" text near .pdf URL
            # The supplementary section has: Transparent Peer Review file (download PDF ...)
            # Find all springer .pdf links
            springer_pdfs = re.findall(
                r'href="https://static-content\.springer\.com/esm/[^"]+\.pdf"',
                html
            )
            if springer_pdfs:
                pdf_url = springer_pdfs[-1].strip('"')
        
        if track_label_match:
            pdf_url = track_label_match.group(1)
        
        # Decode URL-encoded characters
        import urllib.parse
        if pdf_url:
            pdf_url = urllib.parse.unquote(pdf_url)
        
        # Determine has_prf
        has_prf = bool(pdf_url) or has_prf_text
        http_status = 200 if len(html) > 100 else 0
        
        return doi, has_prf, pdf_url, http_status
        
    except Exception as e:
        return doi, False, '', 0


def save_progress(results, csv_path):
    """Save results to CSV."""
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['doi', 'title', 'prf_url', 'http_code', 'has_prf'])
        for doi, title, prf_url, http_code, has_prf in results:
            writer.writerow([doi, title, prf_url, http_code, has_prf])


def download_pdf(doi, pdf_url, output_dir):
    """Download and save PRF PDF using PyMuPDF."""
    safe_doi = doi.replace('-', '_')
    filename = f"nature-communications_{safe_doi}.pdf"
    filepath = os.path.join(output_dir, filename)
    
    if os.path.exists(filepath):
        return doi, True, f"Already exists: {filepath}"
    
    try:
        resp = requests.get(pdf_url, timeout=PDF_TIMEOUT)
        if resp.status_code != 200:
            return doi, False, f"HTTP {resp.status_code}"
        
        pdf_data = resp.content
        # Validate PDF content
        doc = fitz.open(stream=pdf_data, filetype='pdf')
        doc.save(filepath)
        doc.close()
        
        size_kb = os.path.getsize(filepath) / 1024
        return doi, True, f"Downloaded: {filepath} ({size_kb:.1f} KB)"
    except Exception as e:
        return doi, False, f"Error: {str(e)}"


def main():
    print("=" * 60)
    print("Nature Communications PRF Validation & Download")
    print("=" * 60)
    
    # Load DOIs
    entries = load_dois(INPUT_CSV)
    total = len(entries)
    print(f"\nLoaded {total} DOIs from {INPUT_CSV}")
    
    # Create output directories
    os.makedirs(PDF_DIR, exist_ok=True)
    
    # Check if results CSV already exists (resume support)
    existing_results = {}
    if os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing_results[row['doi']] = row
        print(f"Resuming from existing results: {len(existing_results)} entries loaded")
    
    # Phase 1: Validate PRF URLs
    print("\n" + "=" * 60)
    print("PHASE 1: Validating PRF URLs")
    print("=" * 60)
    
    # Filter out already-validated DOIs
    to_validate = [(doi, title) for doi, title in entries if doi not in existing_results]
    print(f"DOIs to validate: {len(to_validate)}")
    
    results = []
    # Load existing results
    for doi in existing_results:
        row = existing_results[doi]
        results.append((row['doi'], row['title'], row['prf_url'], 
                        int(row['http_code']), row['has_prf']))
    
    validated_count = len(results)
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_doi = {
            executor.submit(check_prf_url, doi, PRF_URL_TEMPLATE.format(doi=doi)): (doi, title)
            for doi, title in to_validate
        }
        
        for future in as_completed(future_to_doi):
            doi, title = future_to_doi[future]
            try:
                doi_result, http_code = future.result()
                has_prf = 'Y' if http_code == 200 else 'N'
                prf_url = PRF_URL_TEMPLATE.format(doi=doi)
                results.append((doi, title, prf_url, http_code, has_prf))
                
                validated_count += 1
                if validated_count % SAVE_INTERVAL == 0:
                    elapsed = time.time() - start_time
                    save_progress(results, OUTPUT_CSV)
                    print(f"  [{validated_count}/{total}] Progress saved. Elapsed: {elapsed:.0f}s")
                    
            except Exception as e:
                prf_url = PRF_URL_TEMPLATE.format(doi=doi)
                results.append((doi, title, prf_url, 0, 'N'))
                validated_count += 1
    
    # Save final results
    save_progress(results, OUTPUT_CSV)
    elapsed = time.time() - start_time
    
    # Count results
    has_prf_count = sum(1 for r in results if r[4] == 'Y')
    no_prf_count = sum(1 for r in results if r[4] == 'N')
    unknown_count = sum(1 for r in results if r[3] not in (200,) and r[4] != 'Y')
    
    print(f"\nValidation complete in {elapsed:.0f}s")
    print(f"  Total validated: {len(results)}")
    print(f"  Has PRF (200):   {has_prf_count}")
    print(f"  No PRF (404/other): {no_prf_count}")
    print(f"  Results saved to: {OUTPUT_CSV}")
    
    # Phase 2: Download PDFs for those with PRF
    prf_entries = [(doi, title) for doi, title, prf_url, code, has_prf in results if has_prf == 'Y']
    
    print("\n" + "=" * 60)
    print(f"PHASE 2: Downloading PRF PDFs ({len(prf_entries)} papers with PRF)")
    print(f"Max PDFs to download: {MAX_PDFS}")
    print("=" * 60)
    
    # Limit to MAX_PDFS
    prf_entries = prf_entries[:MAX_PDFS]
    
    downloaded = 0
    failed = 0
    skipped = 0
    
    with ThreadPoolExecutor(max_workers=min(10, MAX_WORKERS)) as executor:
        future_to_doi = {
            executor.submit(download_pdf, doi, PDF_URL_TEMPLATE.format(doi=doi), PDF_DIR): doi
            for doi, title in prf_entries
        }
        
        for future in as_completed(future_to_doi):
            doi = future_to_doi[future]
            try:
                doi_result, success, msg = future.result()
                if success:
                    if "Already exists" in msg:
                        skipped += 1
                        print(f"  [SKIP] {doi_result}: {msg}")
                    else:
                        downloaded += 1
                        print(f"  [OK] {doi_result}: {msg}")
                else:
                    failed += 1
                    print(f"  [FAIL] {doi_result}: {msg}")
            except Exception as e:
                failed += 1
                print(f"  [ERROR] {doi}: {e}")
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Total DOIs validated:    {len(results)}")
    print(f"  PRFs found (HTTP 200):   {has_prf_count}")
    print(f"  PDFs newly downloaded:   {downloaded}")
    print(f"  PDFs already existed:    {skipped}")
    print(f"  PDF downloads failed:    {failed}")
    print(f"  Results CSV:             {OUTPUT_CSV}")
    print(f"  PDF directory:           {PDF_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
