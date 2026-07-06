"""
Springer Nature JATS XML → Markdown converter.
"""

import re
from lxml import etree

SKIP_TAGS = frozenset(["ref-list", "ack", "app", "app-group", "fn-group", "notes"])

SECTION_HEADING_TAGS = frozenset(["title"])
BLOCK_TAGS = frozenset(["sec", "p", "list", "list-item", "fig", "table-wrap"])


def _tag_local(el) -> str:
    """Strip namespace from tag name."""
    tag = el.tag
    if isinstance(tag, str) and "}" in tag:
        return tag.split("}", 1)[1]
    return tag or ""


def _iter_text(el, depth: int = 0) -> str:
    """Recursively convert an XML element to markdown text."""
    tag = _tag_local(el)

    if tag in SKIP_TAGS:
        return ""

    # Inline formatting
    if tag in ("italic", "i"):
        inner = _collect_children(el, depth)
        return f"*{inner}*"
    if tag in ("bold", "b"):
        inner = _collect_children(el, depth)
        return f"**{inner}**"
    if tag in ("sup",):
        inner = _collect_children(el, depth)
        return f"^{inner}^"
    if tag in ("sub",):
        inner = _collect_children(el, depth)
        return f"~{inner}~"
    if tag == "inline-formula":
        tex = _extract_tex(el)
        return f"${tex}$" if tex else ""
    if tag == "disp-formula":
        tex = _extract_tex(el)
        return f"\n\n$$\n{tex}\n$$\n\n" if tex else ""
    if tag == "xref":
        return el.text or ""
    if tag == "ext-link":
        href = el.get("{http://www.w3.org/1999/xlink}href", "")
        text = "".join(el.itertext())
        return f"[{text}]({href})" if href else text

    # Block elements
    if tag == "title":
        hashes = "#" * max(1, depth)
        inner = _collect_children(el, depth)
        return f"\n\n{hashes} {inner.strip()}\n\n"

    if tag == "p":
        inner = _collect_children(el, depth)
        return f"\n\n{inner.strip()}\n\n"

    if tag in ("list", "array"):
        items = []
        for child in el:
            if _tag_local(child) == "list-item":
                items.append(f"- {_collect_children(child, depth).strip()}")
        return "\n" + "\n".join(items) + "\n"

    if tag == "sec":
        if any(_tag_local(c) in SKIP_TAGS for c in el):
            return ""
        return _collect_children(el, depth + 1)

    if tag == "table-wrap":
        return _table_to_markdown(el) + "\n\n"

    # Default: collect text content
    return _collect_children(el, depth)


def _collect_children(el, depth: int) -> str:
    parts = []
    if el.text:
        parts.append(el.text)
    for child in el:
        parts.append(_iter_text(child, depth))
        if child.tail:
            parts.append(child.tail)
    return "".join(parts)


def _extract_tex(formula_el) -> str:
    """Extract LaTeX string from <inline-formula> or <disp-formula>."""
    for child in formula_el.iter():
        tag = _tag_local(child)
        if tag == "tex-math" and child.text:
            # Strip CDATA markers if present
            tex = child.text.strip()
            tex = re.sub(r"<!\[CDATA\[|\]\]>", "", tex).strip()
            return tex
    # Fallback: MathML → plain text (just return empty, avoid garbled output)
    return ""


def _table_to_markdown(table_wrap_el) -> str:
    """Convert <table-wrap> to GFM markdown table (best-effort)."""
    rows_data = []
    for row in table_wrap_el.iter("tr"):
        cells = []
        for cell in row:
            tag = _tag_local(cell)
            if tag in ("td", "th"):
                cells.append("".join(cell.itertext()).strip().replace("\n", " "))
        if cells:
            rows_data.append(cells)

    if not rows_data:
        return ""

    max_cols = max(len(r) for r in rows_data)
    # Pad rows
    padded = [r + [""] * (max_cols - len(r)) for r in rows_data]

    lines = []
    lines.append("| " + " | ".join(padded[0]) + " |")
    lines.append("| " + " | ".join(["---"] * max_cols) + " |")
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")

    # Prepend caption if present
    caption_el = table_wrap_el.find("caption")
    caption = ""
    if caption_el is not None:
        caption = "".join(caption_el.itertext()).strip()
        caption = f"**Table:** {caption}\n\n"

    return caption + "\n".join(lines)


def jats_to_markdown(xml: str) -> dict:
    """
    Parse JATS XML and return:
    {
        "title": str,
        "abstract": str,
        "body": str,
        "sections": [{"heading": str, "text": str}, ...],
        "word_count": int,
    }
    """
    try:
        root = etree.fromstring(xml.encode("utf-8") if isinstance(xml, str) else xml)
    except etree.XMLSyntaxError as e:
        raise ValueError(f"XML parse error: {e}")

    # Title
    title = ""
    for el in root.iter("article-title"):
        title = "".join(el.itertext()).strip()
        break

    # Abstract
    abstract = ""
    for el in root.iter("abstract"):
        abstract = "".join(el.itertext()).strip()
        break

    # Body — skip unwanted top-level sections by checking title
    body_parts = []
    skip_headings = re.compile(
        r"(acknowledgem|reference|supplementary|author.contribution|"
        r"competing interest|data availability|ethics|funding)",
        re.I,
    )

    body_el = root.find(".//body")
    if body_el is not None:
        for sec in body_el:
            if _tag_local(sec) != "sec":
                continue
            # Check section title for skip patterns
            title_el = sec.find("title")
            if title_el is not None:
                heading_text = "".join(title_el.itertext())
                if skip_headings.search(heading_text):
                    continue
            body_parts.append(_iter_text(sec, depth=1))

    body = "\n".join(body_parts).strip()
    # Collapse excessive blank lines
    body = re.sub(r"\n{3,}", "\n\n", body)

    # Section list for structured access
    sections = []
    if body_el is not None:
        for sec in body_el:
            if _tag_local(sec) != "sec":
                continue
            title_el = sec.find("title")
            heading = "".join(title_el.itertext()).strip() if title_el is not None else ""
            if skip_headings.search(heading):
                continue
            text = _iter_text(sec, depth=1).strip()
            sections.append({"heading": heading, "text": text})

    full_text = f"# {title}\n\n## Abstract\n\n{abstract}\n\n{body}"
    word_count = len(full_text.split())

    return {
        "title": title,
        "abstract": abstract,
        "body": body,
        "sections": sections,
        "full_markdown": full_text,
        "word_count": word_count,
    }


def garbage_ratio(text: str) -> float:
    """Fraction of non-ASCII / control characters — proxy for MinerU parse failures."""
    if not text:
        return 1.0
    garbage = sum(1 for c in text if ord(c) > 127 or (ord(c) < 32 and c not in "\n\t\r"))
    return garbage / len(text)
