"""
Peer review document structure parser.
Handles multi-reviewer, multi-round Nature Communications review PDFs
converted to markdown by MinerU.
"""

import re
from dataclasses import dataclass, field
from typing import Optional


# ── Regex patterns ─────────────────────────────────────────────────────────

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
    re.compile(r"Point.by.point\s+response", re.I),
    re.compile(r"Author(?:s?)[\'\s]+Response", re.I),
    re.compile(r"AUTHOR\s+REBUTTALS?", re.I),
]

DECISION_PATTERNS = {
    "major revision": re.compile(r"major\s+revision", re.I),
    "minor revision": re.compile(r"minor\s+revision", re.I),
    "accept": re.compile(r"\baccept(?:ed|ance)?\b", re.I),
    "reject": re.compile(r"\breject(?:ed|ion)?\b", re.I),
}

EDITOR_DECISION_PATTERNS = [
    re.compile(r"Editorial\s+Decision", re.I),
    re.compile(r"Decision\s+Letter", re.I),
    re.compile(r"Editor(?:ial)?\s+Comments?", re.I),
]


@dataclass
class ReviewRecord:
    reviewer_id: int
    round: int
    reviewer_text: str
    author_response: Optional[str] = None
    editor_decision: Optional[str] = None
    word_count: int = 0

    def __post_init__(self):
        self.word_count = len(self.reviewer_text.split())


def _detect_reviewer_header(line: str) -> Optional[int]:
    """Return reviewer number if line is a reviewer header, else None."""
    for pat in REVIEWER_PATTERNS:
        m = pat.search(line)
        if m:
            return int(m.group(1))
    return None


def _detect_round(text: str) -> int:
    """Detect review round from surrounding context (default 1)."""
    for pat in ROUND_PATTERNS:
        m = pat.search(text[:500])
        if m:
            return int(m.group(1))
    return 1


def _detect_editor_decision(text: str) -> Optional[str]:
    for decision, pat in DECISION_PATTERNS.items():
        if pat.search(text[:2000]):
            return decision
    return None


def _is_response_section(line: str) -> bool:
    return any(p.search(line) for p in RESPONSE_PATTERNS)


def _is_editor_section(line: str) -> bool:
    return any(p.search(line) for p in EDITOR_DECISION_PATTERNS)


def _split_into_segments(markdown: str) -> list[dict]:
    """
    Split document into labeled segments: reviewer | response | editor | preamble.
    Each segment: {"type": str, "reviewer_id": int|None, "round": int, "text": str}
    """
    lines = markdown.split("\n")
    segments = []
    current: dict = {"type": "preamble", "reviewer_id": None, "round": 1, "lines": []}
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

        if _is_response_section(stripped) and stripped.isupper() or (
            stripped.startswith("#") and _is_response_section(stripped)
        ) or (len(stripped) > 5 and _is_response_section(stripped) and stripped == stripped.upper()):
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


def parse_review_document(markdown: str) -> dict:
    """
    Parse a peer review markdown document into structured records.

    Returns:
    {
        "reviews": [ReviewRecord, ...],    # all rounds
        "round1_reviews": [ReviewRecord],  # Round 1 only (primary for SFT)
        "n_reviewers": int,
        "n_rounds": int,
        "editor_decision": str | None,
        "parse_confidence": float,
        "parse_warnings": [str],
    }
    """
    segments = _split_into_segments(markdown)
    warnings = []

    # Group reviewer segments by (round, reviewer_id)
    reviewer_map: dict[tuple, str] = {}
    response_map: dict[int, str] = {}  # round → author response text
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

    # Build ReviewRecord list
    all_reviews: list[ReviewRecord] = []
    for (rnd, rev_id), text in sorted(reviewer_map.items()):
        text = text.strip()
        if not text:
            continue
        rec = ReviewRecord(
            reviewer_id=rev_id,
            round=rnd,
            reviewer_text=text,
            author_response=response_map.get(rnd),
            editor_decision=editor_decision,
        )
        all_reviews.append(rec)

    # Compute parse confidence
    reviewer_text_total = sum(len(r.reviewer_text) for r in all_reviews)
    total_doc_len = len(markdown)
    if total_doc_len > 0 and reviewer_text_total > 0:
        confidence = min(1.0, reviewer_text_total / (total_doc_len * 0.6))
    else:
        confidence = 0.0
        warnings.append("No reviewer sections detected")

    round1 = [r for r in all_reviews if r.round == 1]
    n_reviewers_r1 = len(set(r.reviewer_id for r in round1))
    n_rounds = len(set(r.round for r in all_reviews))

    if n_reviewers_r1 == 0:
        warnings.append("No Round 1 reviewers parsed")
    if n_rounds == 0:
        warnings.append("Round detection failed, defaulting all to Round 1")

    return {
        "reviews": all_reviews,
        "round1_reviews": round1,
        "n_reviewers": n_reviewers_r1,
        "n_rounds": n_rounds,
        "editor_decision": editor_decision,
        "parse_confidence": confidence,
        "parse_warnings": warnings,
    }


def reviewer_first_paragraph(reviewer_text: str) -> str:
    """Extract the first non-empty paragraph from a reviewer's text."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", reviewer_text) if p.strip()]
    return paragraphs[0] if paragraphs else reviewer_text[:500]
