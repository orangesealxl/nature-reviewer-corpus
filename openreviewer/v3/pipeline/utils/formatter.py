"""
V3 training sample formatter.
Format: <think>CoT</think>\n\nsummary\n\n---\n\n## Reviewer N\n\nreview text
"""

import re
from typing import Optional


def extract_clean_summary(v2_summary: str) -> str:
    """
    Extract only the final clean sentences from a V2 summary.
    V2 summaries contain <think>...</think> or 'Thinking Process:' blocks
    followed by the actual 2-3 sentence summary.
    """
    if not v2_summary:
        return ""

    # Case 1: <think>...</think> format (99.6% of V2 samples)
    if "</think>" in v2_summary:
        after_think = v2_summary.split("</think>")[-1].strip()
        if after_think:
            return after_think

    # Case 2: plain 'Thinking Process:' text format
    # Try to find the last numbered step's output or a clean paragraph at the end
    if "Thinking Process" in v2_summary:
        # Find last paragraph that looks like a summary sentence (ends with period)
        paragraphs = [p.strip() for p in v2_summary.split("\n\n") if p.strip()]
        for para in reversed(paragraphs):
            # Skip meta-commentary lines
            if any(skip in para for skip in [
                "Thinking Process", "Analyze the Request", "Analyze the Input",
                "Drafting", "Refining", "Final Polish", "Self-Correction",
                "Word Count", "Constraint Check", "Check:", "*", "#"
            ]):
                continue
            if para.endswith(".") and len(para) > 100:
                return para

    return v2_summary.strip()


def extract_cot_from_response(content: str) -> tuple[str, str]:
    """
    Extract (cot, final_answer) from a vLLM response that may contain
    <think>...</think> blocks.

    Returns:
        cot: the thinking chain (without tags)
        final_answer: text after </think> (may be empty if model only thought)
    """
    if "<think>" in content and "</think>" in content:
        think_match = re.search(r"<think>(.*?)</think>(.*)", content, re.DOTALL)
        if think_match:
            cot = think_match.group(1).strip()
            final = think_match.group(2).strip()
            return cot, final

    # No think tags — entire response is the answer (shouldn't happen with thinking=True)
    return "", content.strip()


def build_thinking_assistant_content(
    cot: str,
    summary: str,
    reviews: list,
    editor_decision: Optional[str] = None,
) -> str:
    """
    Assemble the V3 assistant message:
      <think>
      {CoT — model's reasoning about the paper}
      </think>

      ## Summary
      {clean 2-3 sentence summary from V2}

      ---

      ## Reviewer N
      {authentic human review text}
    """
    parts = []

    # CoT block
    if cot:
        parts.append(f"<think>\n{cot}\n</think>")

    # Summary
    if summary:
        parts.append(f"## Summary\n\n{summary}")

    # Authentic human reviews
    for rev in reviews:
        parts.append(f"## Reviewer {rev['reviewer_id']}\n\n{rev['reviewer_text'].strip()}")

    # Editor decision (optional)
    if editor_decision:
        parts.append(f"## Editor Decision\n\n{editor_decision.capitalize()}")

    return "\n\n---\n\n".join(parts)


def format_v3_sample(
    doi: str,
    paper_markdown: str,
    cot: str,
    summary: str,
    reviews: list,
    editor_decision: Optional[str],
    subject_areas: list,
    published_date: str,
    paper_word_count: int,
) -> dict:
    from config import SYSTEM_PROMPT

    review_word_count = sum(r["word_count"] or 0 for r in reviews)
    assistant_content = build_thinking_assistant_content(cot, summary, reviews, editor_decision)

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Review the following paper:\n\n{paper_markdown}"},
            {"role": "assistant", "content": assistant_content},
        ],
        "metadata": {
            "doi": doi,
            "subject_areas": subject_areas,
            "n_reviewers": len(reviews),
            "review_word_count": review_word_count,
            "paper_word_count": paper_word_count,
            "published_date": published_date,
        },
    }
