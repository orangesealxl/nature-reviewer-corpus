"""
review_parser.py
────────────────
Parses Reviewer Report (RR) and Author Response (AR) .txt files from the
Corpus of Transparent Peer Review dataset.

Key responsibilities:
  1. Parse file naming convention to extract paper_id, round number, file type
  2. Split multi-reviewer RR files into individual reviewer entries
  3. Structure AR files into point-by-point (comment, response) pairs
  4. Handle the two slightly different header formats (BS vs PS)
  5. Quality-filter short/empty reviews

Output data structures:
  ReviewerReport: single reviewer's comments for one round
  ReviewRound:    all reviewers' reports for one round of one paper
  PaperReviews:   complete review history (all rounds) for one paper
"""

import re
import os
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# ── Data Structures ────────────────────────────────────────────────────────────

@dataclass
class ReviewerReport:
    """One reviewer's report for one round."""
    reviewer_id: int          # 1, 2, 3, ...
    text: str                 # raw review text
    word_count: int = 0
    # Structured sub-sections (populated by _split_sections)
    summary: str = ""
    major_concerns: str = ""
    minor_concerns: str = ""

    def __post_init__(self):
        self.word_count = len(self.text.split())
        self._split_sections()

    def _split_sections(self):
        """
        Attempt to split review into summary / major / minor sections.
        Many reviews use explicit headers; fall back to full text if absent.
        """
        text = self.text
        major_pat = re.compile(
            r"(?:MAJOR|Major)\s+(?:CONCERN|POINT|COMMENT|ISSUE|REVISION)S?\s*[:\-]?\s*\n",
            re.IGNORECASE
        )
        minor_pat = re.compile(
            r"(?:MINOR|Minor)\s+(?:CONCERN|POINT|COMMENT|ISSUE|REVISION)S?\s*[:\-]?\s*\n",
            re.IGNORECASE
        )

        major_match = major_pat.search(text)
        minor_match = minor_pat.search(text)

        if major_match and minor_match:
            self.summary = text[:major_match.start()].strip()
            self.major_concerns = text[major_match.end():minor_match.start()].strip()
            self.minor_concerns = text[minor_match.end():].strip()
        elif major_match:
            self.summary = text[:major_match.start()].strip()
            self.major_concerns = text[major_match.end():].strip()
        elif minor_match:
            self.summary = text[:minor_match.start()].strip()
            self.minor_concerns = text[minor_match.end():].strip()
        else:
            # No explicit headers — treat entire text as summary
            self.summary = text.strip()


@dataclass
class ResponsePoint:
    """One point-by-point unit in an author response."""
    reviewer_id: int
    reviewer_comment: str     # quoted reviewer comment
    author_response: str      # author's reply


@dataclass
class ReviewRound:
    """All reviewer reports + author response for one review round."""
    round_num: int
    reviewers: list[ReviewerReport] = field(default_factory=list)
    author_responses: list[ResponsePoint] = field(default_factory=list)
    # raw text preserved for fallback
    raw_rr_text: str = ""
    raw_ar_text: str = ""


@dataclass
class PaperReviews:
    """Complete review history for one paper (all rounds)."""
    paper_id: str
    rounds: list[ReviewRound] = field(default_factory=list)

    @property
    def n_rounds(self) -> int:
        return len(self.rounds)

    @property
    def all_reviewer_reports(self) -> list[ReviewerReport]:
        return [rr for r in self.rounds for rr in r.reviewers]


# ── File name parsing ──────────────────────────────────────────────────────────

# BS: NC_BS_BIOCH_001_RR1.txt  NC_BS_BIOCH_001_AR1.txt
# PS: NC_PS_APS_001_RR.txt     NC_PS_APS_001_AR.txt  (round 1 may omit number)
_FILENAME_RE = re.compile(
    r"(NC_(?:BS|PS)_[A-Z]+_\d+)"    # paper_id
    r"[_\s]?"
    r"(RR|AR)"                        # file type
    r"(\d*)"                          # round number (may be absent → assume 1)
    r"(?:txt)?"                       # occasional typo: RR1txt.txt
    r"\.txt$",
    re.IGNORECASE
)


def _parse_filename(filename: str) -> Optional[tuple[str, str, int]]:
    """
    Returns (paper_id, file_type, round_num) or None if no match.
    file_type: 'RR' or 'AR'
    """
    m = _FILENAME_RE.search(filename)
    if not m:
        return None
    paper_id = m.group(1).upper()
    file_type = m.group(2).upper()
    round_str = m.group(3)
    round_num = int(round_str) if round_str else 1
    # Sanity-check unrealistic round numbers (e.g., "RR11" typo for "RR1")
    if round_num > 10:
        round_num = 1
    return paper_id, file_type, round_num


# ── RR file parsing ────────────────────────────────────────────────────────────

# Two reviewer header formats found in the corpus:
#   BS: "Reviewer #1:\nRemarks to the Author:\n"
#   PS: "Reviewer #1 (Remarks to the Author):\n"
#   Also: "Reviewer 1:" without the #
_REVIEWER_HEADER_RE = re.compile(
    r"Reviewer\s*[#\s]?\s*(\d+)\s*"
    r"(?:\(Remarks to the Author\)|:)"
    r"(?:\s*Remarks to the Author\s*:)?",
    re.IGNORECASE
)


def _split_reviewers(text: str) -> list[tuple[int, str]]:
    """
    Split a combined RR file into (reviewer_id, text) pairs.
    Returns list ordered by reviewer_id.
    """
    matches = list(_REVIEWER_HEADER_RE.finditer(text))
    if not matches:
        # Single reviewer with no explicit header — treat as reviewer 1
        cleaned = text.strip()
        if cleaned:
            return [(1, cleaned)]
        return []

    segments = []
    for i, match in enumerate(matches):
        rv_id = int(match.group(1))
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        if content:
            segments.append((rv_id, content))

    return segments


def parse_rr_file(filepath: str) -> list[ReviewerReport]:
    """Parse one RR .txt file → list of ReviewerReport (one per reviewer)."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()

    # Strip the outer "Reviewers' Comments:" header
    raw = re.sub(r"^Reviewers['']?\s*[Cc]omments\s*:\s*\n", "", raw, flags=re.MULTILINE)

    segments = _split_reviewers(raw)
    reports = []
    for rv_id, text in segments:
        report = ReviewerReport(reviewer_id=rv_id, text=text)
        reports.append(report)

    return reports


# ── AR file parsing ────────────────────────────────────────────────────────────

def _split_ar_by_reviewer(text: str) -> dict[int, str]:
    """
    Split an AR file into per-reviewer sections.
    Returns {reviewer_id: section_text}
    """
    matches = list(_REVIEWER_HEADER_RE.finditer(text))
    if not matches:
        return {1: text.strip()}

    sections = {}
    for i, match in enumerate(matches):
        rv_id = int(match.group(1))
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[rv_id] = text[start:end].strip()

    return sections


def _extract_response_points(section_text: str, reviewer_id: int) -> list[ResponsePoint]:
    """
    In AR files, each point has a quoted/indented reviewer comment
    followed by the author's response. The reviewer comment is usually
    rendered with wider spacing or indentation from the PDF extraction.

    Heuristic: look for blocks that are clearly indented (3+ leading spaces
    or double-space padding from PDF) followed by un-indented author reply.

    We use a simpler approach: split on blank-line boundaries and classify
    alternating blocks as [comment, response, comment, response, ...].
    """
    # Split into paragraphs
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", section_text) if p.strip()]

    if len(paragraphs) < 2:
        return []

    points = []
    i = 0
    while i < len(paragraphs) - 1:
        comment = paragraphs[i]
        response = paragraphs[i + 1]
        if len(comment) > 20 and len(response) > 20:
            points.append(ResponsePoint(
                reviewer_id=reviewer_id,
                reviewer_comment=comment,
                author_response=response,
            ))
        i += 2

    return points


def parse_ar_file(filepath: str) -> list[ResponsePoint]:
    """Parse one AR .txt file → list of ResponsePoint (point-by-point replies)."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()

    reviewer_sections = _split_ar_by_reviewer(raw)
    all_points = []
    for rv_id, section in reviewer_sections.items():
        points = _extract_response_points(section, rv_id)
        all_points.extend(points)

    return all_points


# ── Directory scanning ─────────────────────────────────────────────────────────

def _collect_files(directory: str) -> list[tuple[str, str, int, str]]:
    """
    Scan a directory for .txt files.
    Returns list of (paper_id, file_type, round_num, full_path).
    """
    results = []
    for fname in os.listdir(directory):
        if not fname.endswith(".txt") and not fname.lower().endswith(".txt"):
            continue
        parsed = _parse_filename(fname)
        if parsed is None:
            logger.debug(f"Could not parse filename: {fname}")
            continue
        paper_id, file_type, round_num = parsed
        results.append((paper_id, file_type, round_num, os.path.join(directory, fname)))
    return results


def parse_all_reviews(config: dict) -> dict[str, PaperReviews]:
    """
    Main entry point. Scans all four subdirectories, parses every file,
    and assembles complete PaperReviews objects.

    Returns:
        dict mapping paper_id → PaperReviews
    """
    raw_dir = Path(config["paths"]["raw_dataset"])

    dir_map = {
        "RR": [
            raw_dir / config["dataset"]["bs_rr_dir"],
            raw_dir / config["dataset"]["ps_rr_dir"],
        ],
        "AR": [
            raw_dir / config["dataset"]["bs_ar_dir"],
            raw_dir / config["dataset"]["ps_ar_dir"],
        ],
    }

    # Collect all (paper_id, file_type, round_num, path) tuples
    all_files: list[tuple[str, str, int, str]] = []
    for file_type, dirs in dir_map.items():
        for d in dirs:
            if not d.exists():
                logger.warning(f"Directory not found: {d}")
                continue
            entries = _collect_files(str(d))
            all_files.extend(entries)

    logger.info(f"Found {len(all_files)} files across all directories")

    # Group by paper_id → round_num → file_type
    from collections import defaultdict
    paper_data: dict[str, dict[int, dict[str, str]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for paper_id, file_type, round_num, path in all_files:
        paper_data[paper_id][round_num][file_type] = path

    # Build PaperReviews objects
    all_papers: dict[str, PaperReviews] = {}
    for paper_id, rounds_dict in paper_data.items():
        paper_reviews = PaperReviews(paper_id=paper_id)

        for round_num in sorted(rounds_dict.keys()):
            files = rounds_dict[round_num]
            review_round = ReviewRound(round_num=round_num)

            # Parse RR file
            if "RR" in files:
                try:
                    reports = parse_rr_file(files["RR"])
                    # Quality filter: discard reviews that are too short
                    min_words = config.get("training", {}).get(
                        "quality_filters", {}
                    ).get("min_review_words", 200)
                    reports = [r for r in reports if r.word_count >= min_words]
                    review_round.reviewers = reports
                    with open(files["RR"], "r", encoding="utf-8", errors="ignore") as f:
                        review_round.raw_rr_text = f.read()
                except Exception as e:
                    logger.error(f"Error parsing RR file {files['RR']}: {e}")

            # Parse AR file
            if "AR" in files:
                try:
                    points = parse_ar_file(files["AR"])
                    review_round.author_responses = points
                    with open(files["AR"], "r", encoding="utf-8", errors="ignore") as f:
                        review_round.raw_ar_text = f.read()
                except Exception as e:
                    logger.error(f"Error parsing AR file {files['AR']}: {e}")

            paper_reviews.rounds.append(review_round)

        all_papers[paper_id] = paper_reviews

    # Summary statistics
    total_rr = sum(
        len(r.reviewers) for p in all_papers.values() for r in p.rounds
    )
    total_ar = sum(
        len(r.author_responses) for p in all_papers.values() for r in p.rounds
    )
    logger.info(
        f"Parsed {len(all_papers)} papers | "
        f"{total_rr} reviewer reports | "
        f"{total_ar} author response points"
    )

    return all_papers
