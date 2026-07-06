import csv
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
import os

WORK_DIR = "/opt/data/workspace/projects/ai-agents/reviewer-corpus"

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

# Validate PRF URLs
def validate_doi(row):
    doi = row['doi']
    prf_url = f'https://content.nature.com/articles/{doi}/peer-review'
    try:
        resp = requests.head(prf_url, timeout=5, allow_redirects=True)
        return {'doi': doi, 'title': row['title'], 'prf_url': prf_url, 'http_code': resp.status_code, 'has_prf': resp.status_code == 200}
    except Exception as e:
        return {'doi': doi, 'title': row['title'], 'prf_url': prf_url, 'http_code': 0, 'has_prf': False}

results = []
with ThreadPoolExecutor(max_workers=15) as executor:
    futures = [executor.submit(validate_doi, row) for row in rows]
    for i, f in enumerate(as_completed(futures)):
        results.append(f.result())
        if (i + 1) % 200 == 0:
            print(f"  Validated {i + 1}/{len(rows)}...")

# Save results
with open(f"{WORK_DIR}/prf_validation_results.csv", 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['doi', 'title', 'prf_url', 'http_code', 'has_prf'])
    writer.writeheader()
    for r in results:
        writer.writerow(r)

has_prf = [r for r in results if r['has_prf']]
no_prf = [r for r in results if not r['has_prf']]

# Summary by HTTP code
code_counts = {}
for r in results:
    code = r['http_code']
    code_counts[code] = code_counts.get(code, 0) + 1

print(f"\n=== Validation Summary ===")
print(f"Total validated: {len(results)}")
print(f"PRF found (200): {len(has_prf)}")
print(f"No PRF: {len(no_prf)}")
print(f"HTTP code distribution: {dict(sorted(code_counts.items()))}")

# Download PDFs for papers with PRF (max 50)
os.makedirs(f"{WORK_DIR}/peer_review_pdfs/optics/nature-communications", exist_ok=True)
downloaded = 0
failed = 0
for idx, r in enumerate(has_prf[:50]):
    doi = r['doi']
    pdf_url = f"https://content.nature.com/articles/{doi}/mod/peer_review.pdf"
    try:
        resp = requests.get(pdf_url, timeout=15)
        if resp.status_code == 200 and len(resp.content) > 1000:
            import fitz
            doc = fitz.open(stream=resp.content, filetype='pdf')
            outname = f"nature-communications_{doi.replace('-','_').replace('.','_')}.pdf"
            doc.save(f"{WORK_DIR}/peer_review_pdfs/optics/nature-communications/{outname}")
            doc.close()
            downloaded += 1
            print(f"  [{downloaded}/{min(50, len(has_prf))}] Downloaded: {doi}")
        else:
            failed += 1
    except Exception as e:
        failed += 1
        print(f"  ERROR downloading {doi}: {e}")

print(f"\n=== Download Summary ===")
print(f"PDFs downloaded: {downloaded}")
print(f"PDFs failed: {failed}")
print(f"Location: {WORK_DIR}/peer_review_pdfs/optics/nature-communications/")
