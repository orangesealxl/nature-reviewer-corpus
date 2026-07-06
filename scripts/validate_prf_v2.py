import csv
import requests
import re
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import unquote

WORK_DIR = "/opt/data/workspace/projects/ai-agents/reviewer-corpus"
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

# Read DOIs
rows = []
with open(f"{WORK_DIR}/nature-physics-optics_comm_source_index.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        doi = row.get('doi', '').strip().strip('"')
        title = row.get('title', '').strip().strip('"')
        if doi and doi.startswith('10.'):
            rows.append({'doi': doi, 'title': title})

print(f"Loaded {len(rows)} DOIs")

# Validate: fetch article page, check for "A peer review file is available" or direct PDF link
def validate_doi(row):
    doi = row['doi']
    article_id = doi.replace('10.1038/', '')
    article_url = f'https://www.nature.com/articles/{article_id}'
    try:
        resp = requests.get(article_url, timeout=10, headers=HEADERS, allow_redirects=True)
        if resp.status_code != 200:
            return {'doi': doi, 'title': row['title'], 'has_prf': False, 'prf_url': '', 'note': f'page_{resp.status_code}'}

        html = resp.text

        # Check for peer review file indicator
        has_prf_text = bool(re.search(r'A peer review file is available', html))

        # Extract the actual PDF URL if available
        prf_url = ''
        if has_prf_text:
            # Pattern: href="https://static-content.springer.com/esm/art%3A.../MediaObjects/..._MOESM*_ESM.pdf"
            # Look for transparent peer review file links
            match = re.search(
                r'href="([^"]*(?:peer.review|MOESM\d+_ESM)\.pdf[^"]*)"[^>]*>Transparent Peer Review file',
                html, re.IGNORECASE
            )
            if match:
                prf_url = match.group(1)
            else:
                # Fallback: look for any PDF in supplementary that's linked as "Transparent Peer Review"
                # Find all supplementary PDF links
                supp_pdfs = re.findall(
                    r'href="([^"]*static-content\.springer\.com[^"]*\.pdf[^"]*)"', html
                )
                for pdf_link in supp_pdfs:
                    decoded = unquote(pdf_link)
                    if 'MOESM' in decoded:
                        # Check context - is this near "Transparent Peer Review"?
                        idx = html.find(pdf_link)
                        context = html[max(0,idx-200):idx+50]
                        if 'ransparent Peer Review' in context or 'eer review' in context:
                            prf_url = pdf_link
                            break

        return {
            'doi': doi, 'title': row['title'],
            'has_prf': has_prf_text, 'prf_url': prf_url,
            'note': 'has_prf' if has_prf_text else 'no_prf'
        }
    except Exception as e:
        return {'doi': doi, 'title': row['title'], 'has_prf': False, 'prf_url': '', 'note': str(e)[:80]}

results = []
with ThreadPoolExecutor(max_workers=10) as executor:
    futures = [executor.submit(validate_doi, row) for row in rows]
    for i, f in enumerate(as_completed(futures)):
        results.append(f.result())
        if (i + 1) % 100 == 0:
            current_prf = sum(1 for r in results if r['has_prf'])
            print(f"  Validated {i+1}/{len(rows)}, PRF found so far: {current_prf}")

# Save results
results.sort(key=lambda r: r['doi'])
with open(f"{WORK_DIR}/prf_validation_results.csv", 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['doi', 'title', 'has_prf', 'prf_url', 'note'])
    writer.writeheader()
    for r in results:
        writer.writerow(r)

has_prf = [r for r in results if r['has_prf']]
has_prf_with_url = [r for r in has_prf if r['prf_url']]
has_prf_no_url = [r for r in has_prf if not r['prf_url']]
no_prf = [r for r in results if not r['has_prf']]

print(f"\n=== Validation Summary ===")
print(f"Total validated: {len(results)}")
print(f"PRF found: {len(has_prf)}")
print(f"  - With PDF URL: {len(has_prf_with_url)}")
print(f"  - Has PRF but no URL extracted: {len(has_prf_no_url)}")
print(f"No PRF: {len(no_prf)}")

# Show some examples
print(f"\nPRF examples (first 5):")
for r in has_prf[:5]:
    url_display = r['prf_url'][:80] + '...' if len(r['prf_url']) > 80 else r['prf_url']
    print(f"  {r['doi']} -> {url_display}")

# Download PDFs for papers with PRF URL (max 50)
os.makedirs(f"{WORK_DIR}/peer_review_pdfs/optics/nature-communications", exist_ok=True)
downloaded = 0
failed = 0
for idx, r in enumerate(has_prf_with_url[:50]):
    doi = r['doi']
    pdf_url = r['prf_url']
    try:
        resp = requests.get(pdf_url, timeout=15, headers=HEADERS)
        if resp.status_code == 200 and len(resp.content) > 1000:
            import fitz
            doc = fitz.open(stream=resp.content, filetype='pdf')
            outname = f"nature-communications_{doi.replace('-','_').replace('.','_')}.pdf"
            doc.save(f"{WORK_DIR}/peer_review_pdfs/optics/nature-communications/{outname}")
            doc.close()
            downloaded += 1
            print(f"  [{downloaded}/{min(50, len(has_prf_with_url))}] Downloaded: {doi}")
        else:
            failed += 1
            print(f"  FAIL [{failed}]: {doi} (status={resp.status_code}, size={len(resp.content)})")
    except Exception as e:
        failed += 1
        print(f"  ERROR [{failed}] {doi}: {e}")

print(f"\n=== Download Summary ===")
print(f"PDFs downloaded: {downloaded}")
print(f"PDFs failed: {failed}")
print(f"Location: {WORK_DIR}/peer_review_pdfs/optics/nature-communications/")

# If some have PRF but no URL, show them
if has_prf_no_url:
    print(f"\n=== Papers with PRF but URL not extracted ({len(has_prf_no_url)}): ===")
    for r in has_prf_no_url[:5]:
        print(f"  {r['doi']} - {r['title'][:60]}")
