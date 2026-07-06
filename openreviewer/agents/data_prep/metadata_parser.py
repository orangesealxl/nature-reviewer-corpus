"""
metadata_parser.py
──────────────────
Parses "Metadata of BS.pdf" and "Metadata of PS.pdf" from the Corpus of
Transparent Peer Review dataset.

Each PDF is a table with columns:
  Major Discipline | Minor Discipline | Article Name (title) | Identification Code

Output: dict mapping paper_id → {title, major_discipline, minor_discipline}
"""

import re
import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Try to import fitz; guide user if not installed
try:
    import fitz  # PyMuPDF
except ImportError:
    raise ImportError(
        "PyMuPDF is required for metadata parsing.\n"
        "Install it with: pip install pymupdf"
    )


def _clean_text(text: str) -> str:
    """Collapse whitespace and strip."""
    return re.sub(r"\s+", " ", text).strip()


# Matches a paper ID anywhere in a line, e.g. "NC_BS_BIOCH_001" or "NC_PS_APS_003"
_PAPER_ID_RE = re.compile(r"NC_(BS|PS)_[A-Z]+_\d+")

# Known header lines to skip
_HEADER_LINES = {
    "major discipline", "minor discipine", "minor discipline",
    "article name", "identification code",
}

# BS format: "Biological Sciences Biochemistry" — major+minor on one line
_BS_DISCIPLINE_RE = re.compile(
    r"^(Biological Sciences)\s+(.+)$"
)

# PS format: Major alone on one line ("Physical Sciences"),
# then minor+title together on the next line
_PS_MAJOR_RE = re.compile(r"^Physical Sciences$")

# PS minor discipline prefixes (abbreviated in PDF)
_PS_MINOR_PREFIXES = (
    "Astronomy", "Chemistry", "Earth", "Nanotechnology",
    "Optics", "Physics",
)


def _split_ps_minor_title(line: str) -> tuple[str, str]:
    """
    PS lines pack minor discipline + title together, e.g.:
    "Astronomy and Planet Deglacial water-table decline..."
    Split on the first word(s) that look like a known minor discipline prefix.
    """
    for prefix in _PS_MINOR_PREFIXES:
        if line.startswith(prefix):
            # Find where the minor discipline ends and title begins
            # Minor discipline is the first "word group" before a capital-letter title word
            # Strategy: find the first occurrence of two consecutive title-case words
            # after the prefix, which marks the start of the article title
            rest = line[len(prefix):].strip()
            # Sometimes the minor discipline is multiple words; find where title starts
            # Heuristic: split at the first segment that doesn't look like a discipline word
            words = rest.split()
            # Minor part: keep words that are part of the discipline description
            # Title part: starts at first word > 15 chars or after 3-4 words
            minor_words = [prefix]
            title_words = []
            found_title = False
            for j, w in enumerate(words):
                if not found_title and j < 5:
                    minor_words.append(w)
                    # Heuristic: if accumulated minor is getting long, switch to title
                    if len(" ".join(minor_words)) > 30 or (j >= 2 and len(w) > 8):
                        # Backtrack: last word starts the title
                        title_words = [minor_words.pop()]
                        found_title = True
                else:
                    title_words.append(w)
            return " ".join(minor_words), " ".join(title_words)
    # Fallback: no known prefix found
    return "", line


def _parse_pdf_rows(pdf_path: str) -> list[dict]:
    """
    Extract structured rows from the metadata PDF.

    Two layout formats exist:

    BS format (3 lines per paper):
        "Biological Sciences Biochemistry"
        "{Title}"  [or title+ID if overflow]
        "NC_BS_XXX_NNN"

    PS format (3 lines per paper):
        "Physical Sciences"
        "{Minor Discipline} {Title}"  [or title+ID if overflow]
        "NC_PS_XXX_NNN"
    """
    doc = fitz.open(pdf_path)

    # Collect all lines across all pages
    all_lines: list[str] = []
    for page in doc:
        all_lines.extend(page.get_text().split("\n"))
    doc.close()

    all_lines = [_clean_text(ln) for ln in all_lines]
    all_lines = [ln for ln in all_lines if ln]

    records: list[dict] = []
    i = 0

    while i < len(all_lines):
        line = all_lines[i]

        # Skip header lines
        if line.lower() in _HEADER_LINES:
            i += 1
            continue

        # ── BS format ─────────────────────────────────────────────────────────
        bs_match = _BS_DISCIPLINE_RE.match(line)
        if bs_match:
            major = bs_match.group(1)
            minor = bs_match.group(2).strip()

            if i + 1 >= len(all_lines):
                break
            title_line = all_lines[i + 1]

            # ID may be embedded at end of title line
            id_in_title = _PAPER_ID_RE.search(title_line)
            if id_in_title:
                paper_id = id_in_title.group(0)
                title = title_line[:id_in_title.start()].strip()
                i += 2
            elif i + 2 < len(all_lines):
                title = title_line
                id_match = _PAPER_ID_RE.match(all_lines[i + 2])
                if id_match:
                    paper_id = id_match.group(0)
                    i += 3
                else:
                    i += 1
                    continue
            else:
                i += 1
                continue

            records.append({
                "paper_id": paper_id,
                "major_discipline": major,
                "minor_discipline": minor,
                "title": _clean_text(title),
            })
            continue

        # ── PS format ─────────────────────────────────────────────────────────
        if _PS_MAJOR_RE.match(line):
            major = "Physical Sciences"

            if i + 1 >= len(all_lines):
                break
            minor_title_line = all_lines[i + 1]

            # ID may be embedded at end of minor+title line
            id_in_line = _PAPER_ID_RE.search(minor_title_line)
            if id_in_line:
                paper_id = id_in_line.group(0)
                minor_title_line = minor_title_line[:id_in_line.start()].strip()
                i_advance = 2
            elif i + 2 < len(all_lines):
                id_match = _PAPER_ID_RE.match(all_lines[i + 2])
                if id_match:
                    paper_id = id_match.group(0)
                    i_advance = 3
                else:
                    i += 1
                    continue
            else:
                i += 1
                continue

            minor, title = _split_ps_minor_title(minor_title_line)

            records.append({
                "paper_id": paper_id,
                "major_discipline": major,
                "minor_discipline": minor,
                "title": _clean_text(title),
            })
            i += i_advance
            continue

        i += 1

    return records


def parse_metadata(config: dict) -> dict[str, dict]:
    """
    Parse both BS and PS metadata PDFs.

    Returns:
        metadata: dict mapping paper_id → {
            "title": str,
            "major_discipline": str,
            "minor_discipline": str,
            "domain": str,   # "Biological Sciences" or "Physical Sciences"
        }
    """
    raw_dir = Path(config["paths"]["raw_dataset"])
    bs_pdf = raw_dir / config["dataset"]["bs_metadata_pdf"]
    ps_pdf = raw_dir / config["dataset"]["ps_metadata_pdf"]

    metadata = {}

    for pdf_path, domain in [(bs_pdf, "Biological Sciences"), (ps_pdf, "Physical Sciences")]:
        if not pdf_path.exists():
            logger.warning(f"Metadata PDF not found: {pdf_path}")
            continue

        logger.info(f"Parsing metadata PDF: {pdf_path.name}")
        records = _parse_pdf_rows(str(pdf_path))

        for rec in records:
            pid = rec["paper_id"]
            metadata[pid] = {
                "title": rec["title"],
                "major_discipline": rec["major_discipline"],
                "minor_discipline": rec["minor_discipline"],
                "domain": domain,
            }

        logger.info(f"  → {len(records)} papers found in {pdf_path.name}")

    logger.info(f"Total metadata entries: {len(metadata)}")
    return metadata


def save_metadata(metadata: dict, output_path: str) -> None:
    """Save metadata as JSON for reuse."""
    import json
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    logger.info(f"Metadata saved to {output_path}")


def load_metadata(json_path: str) -> dict:
    """Load previously saved metadata JSON."""
    import json
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)
