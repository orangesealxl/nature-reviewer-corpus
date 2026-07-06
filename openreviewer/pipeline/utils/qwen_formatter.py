"""
Qwen3.5-35B-A3B chat format serializer.
enable_thinking=False — no thinking chain in output.
"""

import json
from typing import Optional

from config import SYSTEM_PROMPT


def build_review_content(
    reviews: list,
    summary: str,
    editor_decision: Optional[str] = None,
) -> str:
    """
    Assemble the final assistant review content.
    Format: Summary + one section per reviewer (authentic full text).
    No fake Major/Minor splitting — preserves original reviewer voice.
    enable_thinking=False → no <think> block.
    """
    parts = []

    if summary:
        parts.append(f"## Summary\n\n{summary}")

    for rev in reviews:
        parts.append(f"## Reviewer {rev.reviewer_id}\n\n{rev.reviewer_text.strip()}")

    if editor_decision:
        parts.append(f"## Editor Decision\n\n{editor_decision.capitalize()}")

    return "\n\n---\n\n".join(parts)


def format_sample(
    doi: str,
    paper_markdown: str,
    reviews: list,
    summary: str,
    editor_decision: Optional[str],
    subject_areas: list[str],
    published_date: str,
    paper_word_count: int,
) -> dict:
    """
    Build a single Qwen3.5 chat format training sample.
    No thinking chain (enable_thinking=False).
    """
    review_word_count = sum(r.word_count for r in reviews)

    assistant_content = build_review_content(reviews, summary, editor_decision)

    sample = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Review the following paper:\n\n{paper_markdown}",
            },
            {
                "role": "assistant",
                "content": assistant_content,
            },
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
    return sample


def validate_sample(sample: dict) -> list[str]:
    """Return list of validation errors (empty = valid)."""
    errors = []
    messages = sample.get("messages", [])

    if len(messages) != 3:
        errors.append(f"Expected 3 messages, got {len(messages)}")
        return errors

    roles = [m["role"] for m in messages]
    if roles != ["system", "user", "assistant"]:
        errors.append(f"Wrong role sequence: {roles}")

    for i, msg in enumerate(messages):
        if not msg.get("content", "").strip():
            errors.append(f"Message {i} ({msg['role']}) has empty content")

    meta = sample.get("metadata", {})
    required_meta = ["doi", "subject_areas", "n_reviewers", "review_word_count", "paper_word_count"]
    for key in required_meta:
        if key not in meta:
            errors.append(f"Missing metadata key: {key}")

    return errors


def samples_to_jsonl(samples: list[dict], path: str):
    """Write samples to JSONL file."""
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
