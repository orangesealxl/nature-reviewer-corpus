#!/usr/bin/env python3
"""
Parse Nature peer review PDFs for optics-related papers.

Reference: OpenReviewer pipeline/utils/review_parser.py
Process: PDF → Markdown → Structured Review Records → JSON + Statistics
"""

import re
import os
import json
import glob
import fitz  # PyMuPDF
from dataclasses import dataclass, field, asdict
from typing import Optional
from pathlib import Path

# ── Output paths ──
PDF_DIR = "/opt/data/workspace/projects/ai-agents/reviewer-corpus/peer_review_pdfs/optics"
OUTPUT_DIR = "/opt/data/workspace/projects/ai-agents/reviewer-corpus/parsed_reviews"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Regex patterns (from OpenReviewer) ──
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
    re.compile(r"Author(?:s?)[\'\s]+Response", re.I),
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

# ── Data structures ──
@dataclass
class ReviewSegment:
    """One segment: reviewer comment, author response, or editor decision."""
    segment_type: str  # "reviewer" | "author_response" | "editor" | "preamble"
    reviewer_id: Optional[int]
    round_num: int
    text: str
    word_count: int = 0

    def __post_init__(self):
        self.word_count = len(self.text.split())


@dataclass
class ReviewRecord:
    """One reviewer's report for one round."""
    reviewer_id: int
    round_num: int
    reviewer_text: str
    author_response: Optional[str] = None
    editor_decision: Optional[str] = None
    word_count: int = 0
    first_paragraph: str = ""

    def __post_init__(self):
        self.word_count = len(self.reviewer_text.split())
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", self.reviewer_text) if p.strip()]
        self.first_paragraph = paragraphs[0] if paragraphs else self.reviewer_text[:500]


@dataclass
class PaperReview:
    """Complete review history for one paper."""
    pdf_filename: str
    doi: Optional[str] = None
    title: Optional[str] = None
    records: list[ReviewRecord] = field(default_factory=list)
    n_reviewers: int = 0
    n_rounds: int = 0
    editor_decision: Optional[str] = None
    parse_confidence: float = 0.0
    parse_warnings: list[str] = field(default_factory=list)
    total_review_words: int = 0
    total_response_words: int = 0


# ── PDF → Markdown (PyMuPDF) ──
def pdf_to_markdown(pdf_path: str) -> str:
    """Convert PDF to markdown-like text using PyMuPDF."""
    doc = fitz.open(pdf_path)
    pages_text = []
    for page in doc:
        text = page.get_text("text")
        pages_text.append(text)
    doc.close()
    return "\n".join(pages_text)


# ── Parse review document ──
def _detect_reviewer_header(line: str) -> Optional[int]:
    for pat in REVIEWER_PATTERNS:
        m = pat.search(line)
        if m:
            return int(m.group(1))
    return None


def _is_response_section(line: str) -> bool:
    return any(p.search(line) for p in RESPONSE_PATTERNS)


def _is_editor_section(line: str) -> bool:
    return any(p.search(line) for p in EDITOR_PATTERNS)


def _detect_editor_decision(text: str) -> Optional[str]:
    for decision, pat in DECISION_PATTERNS.items():
        if pat.search(text[:2000]):
            return decision
    return None


def _split_into_segments(text: str) -> list[dict]:
    """Split document into labeled segments."""
    lines = text.split("\n")
    segments = []
    current = {"type": "preamble", "reviewer_id": None, "round": 1, "lines": []}
    current_round = 1

    for line in lines:
        stripped = line.strip()

        # Detect round change
        for pat in ROUND_PATTERNS:
            m = pat.search(stripped)
            if m:
                current_round = int(m.group(1))

        reviewer_id = _detect_reviewer_header(stripped)
        if reviewer_id is not None:
            if current["lines"]:
                segments.append({**current, "text": "\n".join(current["lines"])})
            current = {
                "type": "reviewer",
                "reviewer_id": reviewer_id,
                "round": current_round,
                "lines": [],
            }
            continue

        # Response detection - more relaxed
        if _is_response_section(stripped):
            if current["lines"]:
                segments.append({**current, "text": "\n".join(current["lines"])})
            current = {
                "type": "author_response",
                "reviewer_id": None,
                "round": current_round,
                "lines": [],
            }
            continue

        if _is_editor_section(stripped):
            if current["lines"]:
                segments.append({**current, "text": "\n".join(current["lines"])})
            current = {
                "type": "editor",
                "reviewer_id": None,
                "round": current_round,
                "lines": [],
            }
            continue

        current["lines"].append(line)

    if current["lines"]:
        segments.append({**current, "text": "\n".join(current["lines"])})

    return segments


def parse_review_document(text: str) -> dict:
    """Parse a peer review document into structured records."""
    segments = _split_into_segments(text)
    warnings = []

    reviewer_map: dict[tuple, str] = {}
    response_map: dict[int, str] = {}
    editor_text = ""
    preamble = ""

    for seg in segments:
        if seg["type"] == "reviewer" and seg["reviewer_id"] is not None:
            key = (seg["round"], seg["reviewer_id"])
            if key in reviewer_map:
                reviewer_map[key] += "\n\n" + seg["text"]
            else:
                reviewer_map[key] = seg["text"]
        elif seg["type"] == "author_response":
            r = seg["round"]
            response_map[r] = response_map.get(r, "") + "\n\n" + seg["text"]
        elif seg["type"] == "editor":
            editor_text += seg["text"]
        elif seg["type"] == "preamble":
            preamble += seg["text"]

    editor_decision = _detect_editor_decision(preamble + editor_text)

    all_reviews: list[ReviewRecord] = []
    for (rnd, rev_id), rtext in sorted(reviewer_map.items()):
        rtext = rtext.strip()
        if not rtext:
            continue
        rec = ReviewRecord(
            reviewer_id=rev_id,
            round_num=rnd,
            reviewer_text=rtext,
            author_response=response_map.get(rnd),
            editor_decision=editor_decision,
        )
        all_reviews.append(rec)

    # Confidence
    reviewer_text_total = sum(len(r.reviewer_text) for r in all_reviews)
    total_doc_len = len(text)
    confidence = min(1.0, reviewer_text_total / (total_doc_len * 0.6)) if total_doc_len > 0 and reviewer_text_total > 0 else 0.0
    if confidence == 0.0:
        warnings.append("No reviewer sections detected")

    round1 = [r for r in all_reviews if r.round_num == 1]
    n_reviewers_r1 = len(set(r.reviewer_id for r in round1))
    n_rounds = len(set(r.round_num for r in all_reviews))

    if n_reviewers_r1 == 0 and len(all_reviews) > 0:
        warnings.append("No Round 1 reviewers parsed, may be round detection issue")

    return {
        "reviews": all_reviews,
        "round1_reviews": round1,
        "n_reviewers": n_reviewers_r1,
        "n_rounds": n_rounds,
        "editor_decision": editor_decision,
        "parse_confidence": confidence,
        "parse_warnings": warnings,
    }


# ── Main processing ──
def extract_doi_from_filename(filename: str) -> Optional[str]:
    """Extract DOI from filename like: nature-chemistry_10.1038_s41467-025-65113-3_..."""
    m = re.search(r'(\d+\.\d+/s\d+-\d+-\d+-[a-z0-9]+)', filename)
    return m.group(1) if m else None


def extract_title_from_filename(filename: str) -> str:
    """Extract paper title from filename."""
    parts = filename.replace("_peer_review.pdf", "").split("_", 2)
    if len(parts) >= 3:
        return parts[2].replace("_", " ")
    return filename


def process_pdf(pdf_path: str) -> PaperReview:
    """Process a single PDF file."""
    filename = os.path.basename(pdf_path)
    print(f"\n{'='*60}")
    print(f"Processing: {filename}")

    # Extract metadata
    doi = extract_doi_from_filename(filename)
    title = extract_title_from_filename(filename)

    # PDF → Markdown
    print(f"  Converting PDF to text...")
    text = pdf_to_markdown(pdf_path)
    print(f"  Text length: {len(text)} chars")

    # Parse review structure
    result = parse_review_document(text)

    # Build PaperReview
    paper = PaperReview(
        pdf_filename=filename,
        doi=f"10.1038/{doi}" if doi else None,
        title=title,
        records=result["reviews"],
        n_reviewers=result["n_reviewers"],
        n_rounds=result["n_rounds"],
        editor_decision=result["editor_decision"],
        parse_confidence=result["parse_confidence"],
        parse_warnings=result["parse_warnings"],
    )

    paper.total_review_words = sum(r.word_count for r in paper.records)
    paper.total_response_words = sum(
        len(r.author_response.split()) for r in paper.records if r.author_response
    )

    print(f"  Reviewers: {paper.n_reviewers}")
    print(f"  Rounds: {paper.n_rounds}")
    print(f"  Editor decision: {paper.editor_decision}")
    print(f"  Total review words: {paper.total_review_words}")
    print(f"  Confidence: {paper.parse_confidence:.2f}")
    if paper.parse_warnings:
        print(f"  Warnings: {paper.parse_warnings}")

    return paper


def record_to_dict(rec: ReviewRecord) -> dict:
    return {
        "reviewer_id": rec.reviewer_id,
        "round_num": rec.round_num,
        "reviewer_text": rec.reviewer_text,
        "author_response": rec.author_response,
        "editor_decision": rec.editor_decision,
        "word_count": rec.word_count,
        "first_paragraph": rec.first_paragraph,
    }


def paper_to_dict(paper: PaperReview) -> dict:
    return {
        "pdf_filename": paper.pdf_filename,
        "doi": paper.doi,
        "title": paper.title,
        "n_reviewers": paper.n_reviewers,
        "n_rounds": paper.n_rounds,
        "editor_decision": paper.editor_decision,
        "parse_confidence": paper.parse_confidence,
        "parse_warnings": paper.parse_warnings,
        "total_review_words": paper.total_review_words,
        "total_response_words": paper.total_response_words,
        "reviews": [record_to_dict(r) for r in paper.records],
    }


def main():
    pdf_files = sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf")))
    print(f"Found {len(pdf_files)} PDF files to process")

    all_papers = []
    for pdf_path in pdf_files:
        try:
            paper = process_pdf(pdf_path)
            all_papers.append(paper)

            # Save individual paper JSON
            json_path = os.path.join(OUTPUT_DIR, f"{os.path.splitext(paper.pdf_filename)[0]}.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(paper_to_dict(paper), f, ensure_ascii=False, indent=2)
            print(f"  Saved: {json_path}")
        except Exception as e:
            print(f"  ERROR processing {pdf_path}: {e}")
            import traceback
            traceback.print_exc()

    # Summary statistics
    print(f"\n{'='*60}")
    print("SUMMARY STATISTICS")
    print(f"{'='*60}")
    print(f"Total papers: {len(all_papers)}")
    print(f"Total review records: {sum(len(p.records) for p in all_papers)}")
    print(f"Total review words: {sum(p.total_review_words for p in all_papers)}")
    print(f"Total response words: {sum(p.total_response_words for p in all_papers)}")

    # Editor decision breakdown
    decisions = {}
    for p in all_papers:
        d = p.editor_decision or "unknown"
        decisions[d] = decisions.get(d, 0) + 1
    print(f"\nEditor decisions:")
    for d, c in sorted(decisions.items(), key=lambda x: -x[1]):
        print(f"  {d}: {c}")

    # Per-paper breakdown
    print(f"\nPer-paper breakdown:")
    for p in all_papers:
        status = "✅" if p.parse_confidence >= 0.5 else "⚠️" if p.parse_confidence > 0 else "❌"
        print(f"  {status} {p.pdf_filename[:60]}")
        print(f"     DOI: {p.doi}")
        print(f"     Reviewers: {p.n_reviewers}, Rounds: {p.n_rounds}, Words: {p.total_review_words}, Decision: {p.editor_decision}")

    # Save combined corpus
    corpus_path = os.path.join(OUTPUT_DIR, "optics_reviews_corpus.json")
    with open(corpus_path, "w", encoding="utf-8") as f:
        json.dump([paper_to_dict(p) for p in all_papers], f, ensure_ascii=False, indent=2)
    print(f"\nCombined corpus saved: {corpus_path}")


if __name__ == "__main__":
    main()
