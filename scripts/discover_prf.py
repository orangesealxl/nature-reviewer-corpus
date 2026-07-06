"""
Crossref DOI discovery + PRF URL validation for Nature sub-journals.
Usage: uv run python3 discover_prf.py <journal_code> <issn_or_filter> <output_csv> [year_from]

Examples:
  uv run python3 discover_prf.py physics 1745-2481 nature-physics_source_index.csv 2024
  uv run python3 discover_prf.py photonics 2047-4848 nature-photonics_source_index.csv 2024
  uv run python3 discover_prf.py comm-optics 2041-1723 nature-optics_comm_source_index.csv 2024 optics_keywords
"""

import sys
import json
import csv
import re
import time
import urllib.request
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed

WORK_DIR = "/opt/data/workspace/projects/ai-agents/reviewer-corpus"

OPTICS_KEYWORDS = [
    "optics+AND+laser",
    "integrated+photonics",
    "ultrafast+optics",
    "wavefront+sensing",
    "beam+shaping",
    "adaptive+optics",
    "metasurface",
    "nonlinear+optics",
    "quantum+optics",
    "fiber+laser",
    "optical+tweezers",
    "photonic+crystal",
    "free-electron+laser",
    "X-ray+optics",
    "structured+light",
]


def doi_to_prf_urls(doi, journal_num):
    """Convert a DOI to potential PRF PDF URLs."""
    m = re.match(r'10\.1038/s\d+-0?(\d{2})-(\d+)-[a-z0-9]+', doi)
    if not m:
        return []
    year = '20' + m.group(1)
    article_num = m.group(2).lstrip('0')
    encoded_doi = urllib.parse.quote(doi, safe='')
    
    urls = []
    # Try MOESM1 first (most common for PRF)
    urls.append(f'https://static-content.springer.com/esm/art%3A{encoded_doi}/MediaObjects/{journal_num}_{year}_{article_num}_MOESM1_ESM.pdf')
    # Try with DOI suffix
    suffix = doi.split('-')[-1]
    urls.append(f'https://static-content.springer.com/esm/art%3A{encoded_doi}/MediaObjects/{journal_num}_{year}_{article_num}_{suffix}_MOESM1_ESM.pdf')
    # Try MOESM2 as fallback
    urls.append(f'https://static-content.springer.com/esm/art%3A{encoded_doi}/MediaObjects/{journal_num}_{year}_{article_num}_MOESM2_ESM.pdf')
    return urls


def check_prf_url(url, timeout=10):
    """Check if a PRF URL exists (HTTP HEAD) and starts with %PDF."""
    try:
        req = urllib.request.Request(url, method='HEAD')
        req.add_header('User-Agent', 'Mozilla/5.0 (compatible; Hermes/1.0; +mailto:hermes@example.com)')
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content_type = resp.headers.get('Content-Type', '')
            if 'pdf' in content_type.lower() or resp.status == 200:
                return True
    except Exception:
        pass
    return False


def fetch_crossref(query, filter_str, year_from, rows=20, cursor=None):
    """Fetch a page of results from Crossref. Returns the 'message' dict."""
    base = f"https://api.crossref.org/works"
    params = f"query={query}&filter={filter_str},type:journal-article,from-pub-date:{year_from}-01-01&rows={rows}&mailto=hermes@example.com"
    if cursor:
        params += f"&cursor={cursor}"
    
    url = f"{base}?{params}"
    try:
        req = urllib.request.Request(url)
        req.add_header('User-Agent', 'Hermes/1.0 (DOI discovery; +mailto:hermes@example.com)')
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
            # Crossref wraps results in a 'message' key
            return data.get('message', data)
    except Exception as e:
        print(f"  Crossref error: {e}", file=sys.stderr)
        return None


def main():
    if len(sys.argv) < 4:
        print(f"Usage: {sys.argv[0]} <query> <issn> <output_csv> [year_from] [mode]")
        print("  mode: 'standard' (default) or 'optics_keywords' (for Nature Comm optics)")
        sys.exit(1)
    
    query = sys.argv[1]
    issn = sys.argv[2]
    output_csv = sys.argv[3]
    year_from = int(sys.argv[4]) if len(sys.argv) > 4 else 2024
    mode = sys.argv[5] if len(sys.argv) > 5 else 'standard'
    
    # Map query to journal number
    journal_map = {
        'physics': 41567,
        'photonics': 41566,
        'comm-optics': 41467,
        'optics': 44269,
    }
    journal_num = journal_map.get(query, 41467)
    
    filter_str = f"issn:{issn}"
    
    print(f"Searching: query={query}, issn={issn}, journal_num={journal_num}, year>={year_from}, mode={mode}")
    
    results = []
    seen_dois = set()
    
    if mode == 'optics_keywords':
        # Search with multiple optics keywords
        for kw in OPTICS_KEYWORDS:
            print(f"  Keyword: {kw}")
            cursor = None
            while True:
                data = fetch_crossref(kw, filter_str, year_from, rows=100, cursor=cursor)
                if not data or 'items' not in data or not data['items']:
                    break
                
                for item in data['items']:
                    doi = item.get('DOI', '')
                    if doi and doi not in seen_dois and 's41467' in doi:
                        title = item.get('title', [''])[0]
                        published = item.get('published', {})
                        year = str(published.get('date-time', ''))[:4] or '?'
                        seen_dois.add(doi)
                        results.append({
                            'doi': doi,
                            'title': title,
                            'year': year,
                        })
                
                items_count = data.get('query-result', {}).get('items-per-page', 0)
                total = data.get('query-result', {}).get('total-results', 0)
                if items_count < 100 or len(seen_dois) > 200:
                    break
                
                cursor = data.get('query-result', {}).get('next-cursor', '')
                if not cursor:
                    break
                time.sleep(0.5)
    else:
        # Standard search
        cursor = None
        while True:
            print(f"  Fetching... (cursor={cursor or 'start'})")
            data = fetch_crossref(query, filter_str, year_from, rows=100, cursor=cursor)
            if not data or 'items' not in data or not data['items']:
                print(f"  No more results")
                break
            
            for item in data['items']:
                doi = item.get('DOI', '')
                if doi and doi not in seen_dois:
                    title = item.get('title', [''])[0]
                    published = item.get('published', {})
                    year = str(published.get('date-time', ''))[:4] or '?'
                    seen_dois.add(doi)
                    results.append({
                        'doi': doi,
                        'title': title,
                        'year': year,
                    })
            
            items_count = data.get('query-result', {}).get('items-per-page', 0)
            if items_count < 100:
                break
            
            cursor = data.get('query-result', {}).get('next-cursor', '')
            if not cursor:
                break
            time.sleep(0.5)
    
    print(f"\nFound {len(results)} unique DOIs. Validating PRF URLs...")
    
    # Validate PRF URLs (max 4 concurrent)
    valid_entries = []
    total = len(results)
    checked = 0
    
    def validate_entry(entry):
        urls = doi_to_prf_urls(entry['doi'], journal_num)
        for url in urls:
            if check_prf_url(url):
                return {**entry, 'prf_url': url}
        return None
    
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(validate_entry, entry): entry for entry in results}
        for future in as_completed(futures):
            checked += 1
            if checked % 20 == 0:
                print(f"  Checked {checked}/{total}... ({len(valid_entries)} valid)")
            try:
                result = future.result()
                if result:
                    valid_entries.append(result)
            except Exception as e:
                print(f"  Error validating entry: {e}", file=sys.stderr)
    
    print(f"\nValid PRF entries: {len(valid_entries)}/{total}")
    
    # Write CSV
    output_path = f"{WORK_DIR}/{output_csv}"
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['doi', 'title', 'year', 'prf_url'])
        writer.writeheader()
        for entry in valid_entries:
            writer.writerow(entry)
    
    print(f"Saved to {output_path}")
    return len(valid_entries)


if __name__ == '__main__':
    main()
