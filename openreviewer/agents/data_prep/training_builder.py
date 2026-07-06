"""
training_builder.py
────────────────────
Combines structured papers + parsed reviews into JSONL training files
ready for LLM fine-tuning.

Two training formats produced:

  Format A — single_round.jsonl
    Each sample = (paper_input, one reviewer's report from round 1)
    Simple supervised learning: given paper, generate a review.

  Format B — multi_round.jsonl
    Each sample = full multi-turn conversation:
      user:      paper text
      assistant: RR1 (reviewer's first-round report)
      user:      author's response AR1
      assistant: RR2 (reviewer's second-round report)
      ... (repeated for all rounds)
    Teaches the model to refine its review based on author responses.

Both formats use the chat/messages schema compatible with:
  - HuggingFace TRL SFTTrainer
  - LlamaFactory
  - Axolotl
  - OpenAI fine-tuning API

Output JSON schema per sample:
  {
    "paper_id": str,
    "domain": str,
    "reviewer_id": int,          # only for single_round
    "round": int,                # only for single_round
    "source": str,               # "pmc_xml" | "abstract_only"
    "messages": [
      {"role": "system",    "content": "..."},
      {"role": "user",      "content": "..."},
      {"role": "assistant", "content": "..."},
      ...
    ]
  }
"""

import json
import logging
import os
from pathlib import Path
from typing import Optional

from .review_parser import PaperReviews, ReviewerReport, ReviewRound
from .paper_structurizer import StructuredPaper, truncate_to_token_budget

logger = logging.getLogger(__name__)


# ── Prompt templates ───────────────────────────────────────────────────────────

def _build_system_prompt(config: dict) -> str:
    return config["training"]["system_prompt"].strip()


def _build_user_message_paper(
    paper: StructuredPaper,
    domain: str,
    max_tokens: int,
    include_methods: bool = True,
) -> str:
    """
    Format the paper as the user message (the model's input).
    """
    header = (
        f"Please provide a rigorous peer review for the following manuscript "
        f"submitted to Nature Communications ({domain}).\n\n"
        "---\n\n"
    )
    paper_text = paper.to_training_input(include_methods=include_methods)
    full_input = header + paper_text
    return truncate_to_token_budget(full_input, max_tokens)


def _build_assistant_message_review(report: ReviewerReport) -> str:
    """
    Format a single reviewer's report as the assistant message (the model's output).
    If structured sections exist, use them; otherwise use raw text.
    """
    parts = []

    if report.summary:
        parts.append(f"**Summary**\n\n{report.summary}")

    if report.major_concerns:
        parts.append(f"**Major Concerns**\n\n{report.major_concerns}")

    if report.minor_concerns:
        parts.append(f"**Minor Concerns**\n\n{report.minor_concerns}")

    if parts:
        return "\n\n".join(parts)
    # Fallback: use raw text
    return report.text.strip()


def _build_user_message_author_response(ar_text: str) -> str:
    """
    Format the author response as the next user turn in multi-round format.
    """
    return (
        "The authors have submitted a revised manuscript along with the "
        "following point-by-point response to your review:\n\n"
        "---\n\n"
        + ar_text.strip()
        + "\n\n---\n\n"
        "Please provide your revised review of the updated manuscript."
    )


# ── Single-round format ────────────────────────────────────────────────────────

def build_single_round_samples(
    paper: StructuredPaper,
    paper_reviews: PaperReviews,
    metadata: dict,
    config: dict,
) -> list[dict]:
    """
    Build one training sample per (reviewer, round=1) pair.
    Returns list of sample dicts (may be empty if quality filters exclude all).
    """
    system_prompt = _build_system_prompt(config)
    max_tokens = config["training"]["quality_filters"]["max_input_tokens"]
    min_words = config["training"]["quality_filters"]["min_review_words"]
    min_abstract = config["training"]["quality_filters"]["min_abstract_chars"]

    domain = metadata.get("minor_discipline") or metadata.get("domain", "")

    # Need at least an abstract
    if len(paper.abstract) < min_abstract and paper.is_abstract_only():
        logger.debug(f"{paper.paper_id}: abstract too short, skipping")
        return []

    user_msg = _build_user_message_paper(paper, domain, max_tokens)
    samples = []

    # Use first round only for single-round format
    first_round = next(
        (r for r in paper_reviews.rounds if r.round_num == 1),
        paper_reviews.rounds[0] if paper_reviews.rounds else None,
    )
    if first_round is None:
        return []

    for report in first_round.reviewers:
        if report.word_count < min_words:
            logger.debug(
                f"{paper.paper_id} R{report.reviewer_id}: "
                f"review too short ({report.word_count} words), skipping"
            )
            continue

        sample = {
            "paper_id": paper.paper_id,
            "domain": domain,
            "reviewer_id": report.reviewer_id,
            "round": 1,
            "source": paper.source,
            "messages": [
                {"role": "system",    "content": system_prompt},
                {"role": "user",      "content": user_msg},
                {"role": "assistant", "content": _build_assistant_message_review(report)},
            ],
        }
        samples.append(sample)

    return samples


# ── Multi-round format ─────────────────────────────────────────────────────────

def build_multi_round_samples(
    paper: StructuredPaper,
    paper_reviews: PaperReviews,
    metadata: dict,
    config: dict,
) -> list[dict]:
    """
    Build one training sample per reviewer that has ≥2 rounds.
    Each sample is a full multi-turn conversation chain.
    """
    system_prompt = _build_system_prompt(config)
    max_tokens = config["training"]["quality_filters"]["max_input_tokens"]
    min_words = config["training"]["quality_filters"]["min_review_words"]
    min_abstract = config["training"]["quality_filters"]["min_abstract_chars"]

    domain = metadata.get("minor_discipline") or metadata.get("domain", "")

    if len(paper.abstract) < min_abstract and paper.is_abstract_only():
        return []

    if paper_reviews.n_rounds < 2:
        return []

    user_msg_paper = _build_user_message_paper(paper, domain, max_tokens)

    # Group rounds by reviewer_id to build per-reviewer chains
    # {reviewer_id: [(round_num, report), ...]}
    reviewer_chains: dict[int, list[tuple[int, ReviewerReport]]] = {}
    for rnd in sorted(paper_reviews.rounds, key=lambda r: r.round_num):
        for report in rnd.reviewers:
            reviewer_chains.setdefault(report.reviewer_id, []).append(
                (rnd.round_num, report)
            )

    samples = []

    for rv_id, chain in reviewer_chains.items():
        if len(chain) < 2:
            continue  # need at least 2 rounds for multi-turn format

        # Validate quality of all reports in chain
        if any(rep.word_count < min_words for _, rep in chain):
            continue

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_msg_paper},
        ]

        for i, (round_num, report) in enumerate(chain):
            # Add assistant turn (reviewer's report for this round)
            messages.append({
                "role": "assistant",
                "content": _build_assistant_message_review(report),
            })

            # Add user turn with author response (if not last round)
            if i < len(chain) - 1:
                # Find the AR for this round
                rnd = next(
                    (r for r in paper_reviews.rounds if r.round_num == round_num),
                    None,
                )
                ar_text = (rnd.raw_ar_text or "").strip() if rnd else ""
                if ar_text:
                    messages.append({
                        "role": "user",
                        "content": _build_user_message_author_response(ar_text),
                    })
                else:
                    # No AR text available — end chain here
                    break

        # Need at least 3 messages: system + user + assistant
        if len(messages) < 3:
            continue

        sample = {
            "paper_id": paper.paper_id,
            "domain": domain,
            "reviewer_id": rv_id,
            "n_rounds": len(chain),
            "source": paper.source,
            "messages": messages,
        }
        samples.append(sample)

    return samples


# ── Main builder ───────────────────────────────────────────────────────────────

def build_training_data(
    structured_papers: dict[str, StructuredPaper],
    all_reviews: dict[str, PaperReviews],
    metadata_lookup: dict[str, dict],
    config: dict,
    output_dir: str,
) -> dict[str, int]:
    """
    Build and write all training JSONL files.

    Args:
        structured_papers: paper_id → StructuredPaper
        all_reviews:       paper_id → PaperReviews
        metadata_lookup:   paper_id → {title, domain, ...}
        config:            loaded config.yaml
        output_dir:        directory to write JSONL files

    Returns:
        stats dict: {"single_round": N, "multi_round": M}
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    formats = config["training"].get("formats", ["single_round", "multi_round"])

    single_path = out / "single_round.jsonl"
    multi_path  = out / "multi_round.jsonl"

    stats = {"single_round": 0, "multi_round": 0, "skipped": 0}

    single_file = open(single_path, "w", encoding="utf-8") if "single_round" in formats else None
    multi_file  = open(multi_path,  "w", encoding="utf-8") if "multi_round"  in formats else None

    for paper_id, paper in structured_papers.items():
        reviews = all_reviews.get(paper_id)
        if reviews is None or not reviews.rounds:
            stats["skipped"] += 1
            continue

        meta = metadata_lookup.get(paper_id, {})

        if single_file:
            samples = build_single_round_samples(paper, reviews, meta, config)
            for s in samples:
                single_file.write(json.dumps(s, ensure_ascii=False) + "\n")
            stats["single_round"] += len(samples)

        if multi_file:
            samples = build_multi_round_samples(paper, reviews, meta, config)
            for s in samples:
                multi_file.write(json.dumps(s, ensure_ascii=False) + "\n")
            stats["multi_round"] += len(samples)

    if single_file:
        single_file.close()
        logger.info(f"single_round.jsonl → {stats['single_round']} samples")
    if multi_file:
        multi_file.close()
        logger.info(f"multi_round.jsonl  → {stats['multi_round']} samples")

    logger.info(f"Skipped {stats['skipped']} papers (no reviews)")

    # Write a split manifest: train/val
    _write_split(single_path, out / "single_round_train.jsonl",
                 out / "single_round_val.jsonl", val_ratio=0.1)
    _write_split(multi_path,  out / "multi_round_train.jsonl",
                 out / "multi_round_val.jsonl",  val_ratio=0.1)

    return stats


def _write_split(
    source_path: Path,
    train_path: Path,
    val_path: Path,
    val_ratio: float = 0.1,
    seed: int = 42,
):
    """Split a JSONL file into train/val sets (deterministic)."""
    if not source_path.exists():
        return

    import random
    rng = random.Random(seed)

    with open(source_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    if not lines:
        return

    rng.shuffle(lines)
    n_val = max(1, int(len(lines) * val_ratio))
    val_lines = lines[:n_val]
    train_lines = lines[n_val:]

    with open(train_path, "w", encoding="utf-8") as f:
        f.writelines(train_lines)
    with open(val_path, "w", encoding="utf-8") as f:
        f.writelines(val_lines)

    logger.info(
        f"  Split: {train_path.name} ({len(train_lines)}) | "
        f"{val_path.name} ({len(val_lines)})"
    )
