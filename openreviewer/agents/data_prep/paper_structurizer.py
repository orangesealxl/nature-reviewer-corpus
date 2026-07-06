"""
paper_structurizer.py
─────────────────────
Extracts structured, reviewer-relevant sections from PMC full-text XML.

PMC XML (JATS format) has a well-defined schema:
  <article>
    <front>
      <article-meta>
        <title-group>/<abstract>
      </article-meta>
    </front>
    <body>
      <sec sec-type="intro">Introduction</sec>
      <sec sec-type="results">Results</sec>
      <sec sec-type="discussion">Discussion</sec>
      <sec sec-type="methods">Methods</sec>
      ...
    </body>
    <back>
      <ref-list>References</ref-list>
    </back>
  </article>

Sections KEPT for training input (reviewer-relevant):
  title, abstract, introduction, results, discussion, conclusion, methods

Sections DISCARDED (non-reviewer content):
  authors, affiliations, acknowledgements, funding,
  competing_interests, author_contributions, data_availability
"""

import re
import logging
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional
from xml.etree import ElementTree as ET

logger = logging.getLogger(__name__)


# ── Section name normalization ─────────────────────────────────────────────────

# Maps various section title strings → canonical section keys
_SECTION_TITLE_MAP = {
    # Introduction
    "introduction": "introduction",
    "background": "introduction",
    "overview": "introduction",
    # Results
    "results": "results",
    "result": "results",
    "findings": "results",
    "observations": "results",
    # Discussion
    "discussion": "discussion",
    # Results & Discussion (combined)
    "results and discussion": "results_discussion",
    "results & discussion": "results_discussion",
    # Conclusion
    "conclusion": "conclusion",
    "conclusions": "conclusion",
    "concluding remarks": "conclusion",
    "summary": "conclusion",
    # Methods
    "methods": "methods",
    "method": "methods",
    "materials and methods": "methods",
    "materials & methods": "methods",
    "experimental": "methods",
    "experimental section": "methods",
    "methodology": "methods",
    "online methods": "methods",
    "experimental procedures": "methods",
}

# Section types to DISCARD regardless of title
_DISCARD_TYPES = {
    "supplementary-material",
    "acknowledgments",
    "acknowledgements",
    "COI-statement",
    "conflict",
    "data-availability",
    "author-contributions",
    "funding",
    "ethics",
    "availability",
}

# Discard if title matches any of these patterns
_DISCARD_TITLE_RE = re.compile(
    r"^(acknowledg|author contrib|conflict|data avail|"
    r"funding|financial|ethical|availability|"
    r"competing interest|declaration|supplementary)",
    re.IGNORECASE,
)


# ── Data structure ─────────────────────────────────────────────────────────────

@dataclass
class StructuredPaper:
    paper_id: str
    title: str = ""
    abstract: str = ""
    introduction: str = ""
    results: str = ""
    discussion: str = ""
    results_discussion: str = ""   # when Results & Discussion are merged
    conclusion: str = ""
    methods: str = ""
    # Filled-in summary for training input construction
    source: str = "pmc_xml"        # "pmc_xml" | "abstract_only"

    def to_training_input(self, include_methods: bool = True) -> str:
        """
        Assemble a clean, structured input string for the LLM.
        Sections are labelled with markdown-style headers.
        """
        parts = []

        if self.title:
            parts.append(f"# {self.title}")

        if self.abstract:
            parts.append(f"## Abstract\n{self.abstract}")

        if self.introduction:
            parts.append(f"## Introduction\n{self.introduction}")

        if self.results:
            parts.append(f"## Results\n{self.results}")

        if self.discussion:
            parts.append(f"## Discussion\n{self.discussion}")

        if self.results_discussion:
            parts.append(f"## Results and Discussion\n{self.results_discussion}")

        if self.conclusion:
            parts.append(f"## Conclusion\n{self.conclusion}")

        if include_methods and self.methods:
            parts.append(f"## Methods\n{self.methods}")

        return "\n\n".join(parts)

    def is_abstract_only(self) -> bool:
        return not any([
            self.introduction, self.results, self.discussion,
            self.results_discussion, self.conclusion,
        ])


# ── XML utilities ──────────────────────────────────────────────────────────────

def _itertext_clean(elem: ET.Element) -> str:
    """
    Recursively extract text from an XML element, collapsing whitespace.
    Skips table cells (td/th) and figure captions to reduce noise.
    """
    skip_tags = {"table", "table-wrap", "fig", "supplementary-material", "fn"}

    def _iter(el, depth=0):
        if el.tag in skip_tags:
            return ""
        parts = []
        if el.text:
            parts.append(el.text)
        for child in el:
            parts.append(_iter(child, depth + 1))
            if child.tail:
                parts.append(child.tail)
        return "".join(parts)

    raw = _iter(elem)
    # Collapse multiple whitespace / newlines
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    raw = re.sub(r"[ \t]+", " ", raw)
    return raw.strip()


def _get_section_title(sec: ET.Element) -> str:
    """Extract the <title> text of a <sec> element."""
    title_el = sec.find("title")
    if title_el is not None:
        return (_itertext_clean(title_el) or "").strip().lower()
    return ""


def _normalize_title(raw_title: str) -> Optional[str]:
    """Map a raw section title to a canonical key."""
    key = raw_title.strip().lower()
    # Exact match
    if key in _SECTION_TITLE_MAP:
        return _SECTION_TITLE_MAP[key]
    # Prefix match
    for prefix, canon in _SECTION_TITLE_MAP.items():
        if key.startswith(prefix):
            return canon
    return None


def _should_discard_section(sec: ET.Element) -> bool:
    """Return True if this section should be discarded."""
    sec_type = (sec.get("sec-type") or "").lower()
    if sec_type in _DISCARD_TYPES:
        return True
    title = _get_section_title(sec)
    if title and _DISCARD_TITLE_RE.search(title):
        return True
    return False


# ── PMC XML parser ─────────────────────────────────────────────────────────────

def _parse_abstract(front: ET.Element) -> str:
    """Extract abstract text from <front> element."""
    abstract_parts = []
    for abstract in front.findall(".//abstract"):
        # Skip structured abstract labels (we want the text content)
        text = _itertext_clean(abstract)
        if text:
            abstract_parts.append(text)
    return "\n\n".join(abstract_parts)


def _parse_title(front: ET.Element) -> str:
    """Extract article title from <front> element."""
    title_el = front.find(".//article-title")
    if title_el is not None:
        return _itertext_clean(title_el)
    return ""


def _parse_body_sections(body: ET.Element) -> dict[str, list[str]]:
    """
    Walk the <body> element and collect text by canonical section key.
    Returns {canonical_key: [text_chunk, ...]}
    """
    collected: dict[str, list[str]] = {}

    def _process_sec(sec: ET.Element, parent_key: Optional[str] = None):
        if _should_discard_section(sec):
            return

        raw_title = _get_section_title(sec)
        canon_key = _normalize_title(raw_title) if raw_title else parent_key

        # Recurse into sub-sections
        for child_sec in sec.findall("sec"):
            _process_sec(child_sec, parent_key=canon_key)

        # Extract text from this section (excluding sub-section text)
        # Build a copy without nested <sec> elements
        sec_text_parts = []
        if sec.text:
            sec_text_parts.append(sec.text)
        for child in sec:
            if child.tag == "sec":
                continue  # handled by recursion
            if child.tag == "title":
                continue  # skip the title element itself
            sec_text_parts.append(_itertext_clean(child))
            if child.tail:
                sec_text_parts.append(child.tail)

        section_text = re.sub(r"[ \t]+", " ",
                               "\n".join(sec_text_parts)).strip()
        section_text = re.sub(r"\n{3,}", "\n\n", section_text)

        if section_text and canon_key:
            collected.setdefault(canon_key, []).append(section_text)

    for sec in body.findall("sec"):
        _process_sec(sec)

    return collected


def parse_pmc_xml(xml_path: str, paper_id: str) -> Optional[StructuredPaper]:
    """
    Parse a PMC full-text XML file into a StructuredPaper.

    Returns None if the XML is malformed or empty.
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError as e:
        logger.error(f"XML parse error for {paper_id}: {e}")
        return None

    paper = StructuredPaper(paper_id=paper_id)

    # ── Front matter ──────────────────────────────────────────────────────────
    front = root.find(".//front")
    if front is not None:
        paper.title = _parse_title(front)
        paper.abstract = _parse_abstract(front)

    # ── Body sections ─────────────────────────────────────────────────────────
    body = root.find(".//body")
    if body is not None:
        sections = _parse_body_sections(body)
        paper.introduction = "\n\n".join(sections.get("introduction", []))
        paper.results = "\n\n".join(sections.get("results", []))
        paper.discussion = "\n\n".join(sections.get("discussion", []))
        paper.results_discussion = "\n\n".join(sections.get("results_discussion", []))
        paper.conclusion = "\n\n".join(sections.get("conclusion", []))
        paper.methods = "\n\n".join(sections.get("methods", []))

    if not paper.title and not paper.abstract:
        logger.warning(f"No title or abstract extracted for {paper_id}")
        return None

    paper.source = "pmc_xml"
    return paper


def build_abstract_only_paper(
    paper_id: str,
    title: str,
    abstract: str,
) -> StructuredPaper:
    """
    Create a StructuredPaper from title + abstract only
    (fallback when PMC full text is unavailable).
    """
    return StructuredPaper(
        paper_id=paper_id,
        title=title,
        abstract=abstract,
        source="abstract_only",
    )


# ── Batch processor ────────────────────────────────────────────────────────────

def structurize_all_papers(
    paper_metadata: dict,       # paper_id → PaperMetadata
    fulltext_xml_dir: str,
    config: dict,
) -> dict[str, StructuredPaper]:
    """
    Process all papers:
      - If full-text XML exists → parse_pmc_xml
      - Otherwise → build_abstract_only_paper (abstract as fallback)

    Returns dict of paper_id → StructuredPaper
    """
    xml_dir = Path(fulltext_xml_dir)
    results: dict[str, StructuredPaper] = {}

    fulltext_count = 0
    abstract_count = 0
    failed_count = 0

    for paper_id, pm in paper_metadata.items():
        xml_path = xml_dir / f"{paper_id}.xml"

        if xml_path.exists():
            paper = parse_pmc_xml(str(xml_path), paper_id)
            if paper:
                # Override title from metadata if XML title is empty
                if not paper.title and pm.title:
                    paper.title = pm.title
                # Same for abstract
                if not paper.abstract and pm.abstract:
                    paper.abstract = pm.abstract
                results[paper_id] = paper
                fulltext_count += 1
            else:
                # XML parse failed — fall back to abstract
                if pm.abstract or pm.title:
                    results[paper_id] = build_abstract_only_paper(
                        paper_id, pm.title, pm.abstract
                    )
                    abstract_count += 1
                else:
                    failed_count += 1
        elif pm.abstract or pm.title:
            results[paper_id] = build_abstract_only_paper(
                paper_id, pm.title, pm.abstract
            )
            abstract_count += 1
        else:
            logger.warning(f"{paper_id}: no XML and no abstract — skipping")
            failed_count += 1

    logger.info(
        f"Structurized {len(results)} papers: "
        f"{fulltext_count} full-text | {abstract_count} abstract-only | {failed_count} failed"
    )
    return results


def truncate_to_token_budget(
    text: str,
    max_tokens: int,
    chars_per_token: float = 4.0,
) -> str:
    """
    Simple character-based truncation to stay within approximate token budget.
    Uses 4 chars/token as a conservative estimate.
    If truncation is needed, removes from the end of the methods section
    (least critical for review generation).
    """
    max_chars = int(max_tokens * chars_per_token)
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    # Try to end at a sentence boundary
    last_period = truncated.rfind(". ")
    if last_period > max_chars * 0.8:
        truncated = truncated[:last_period + 1]
    return truncated + "\n\n[... truncated for length ...]"
