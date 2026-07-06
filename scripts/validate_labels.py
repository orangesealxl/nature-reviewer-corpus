#!/usr/bin/env python3
"""
LLM-based validation of keyword-taxonomy labels on reviewer comments.
Samples ~100 reviewer-labeled comments, validates each via the local LLM,
and produces corrected corpus artifacts.
Uses urllib (stdlib) instead of requests for compatibility.
"""

import json
import random
import time
import urllib.request
import urllib.error
import re
import os
from collections import defaultdict

CORPUS_PATH = "/opt/data/workspace/projects/ai-agents/reviewer-corpus/labeled_review_corpus.jsonl"
OUTPUT_PATH = "/opt/data/workspace/projects/ai-agents/reviewer-corpus/validated_labels_sample.json"
REPORT_PATH = "/opt/data/workspace/projects/ai-agents/reviewer-corpus/validation_report.md"
API_URL = "http://172.17.0.1:8000/v1/chat/completions"
API_KEY = "sk-11235813"

random.seed(42)

CATEGORIES = [
    "baseline_comparison", "ablation_mechanism", "clarity_presentation",
    "dataset_bias_ethics_safety", "experimental_design", "generalization_scope",
    "novelty_positioning", "reproducibility_reporting", "statistics_significance",
    "theoretical_validity"
]

CATEGORY_DEFINITIONS = {
    "baseline_comparison": "Reviewer asks whether the work is compared against appropriate prior methods, baselines, or state-of-the-art alternatives.",
    "ablation_mechanism": "Reviewer asks for ablations, mechanism analysis, feature contribution, or explanation of why the method works.",
    "clarity_presentation": "Reviewer requests clearer wording, figures, legends, organization, or editorial presentation.",
    "dataset_bias_ethics_safety": "Reviewer raises bias, fairness, privacy, ethics, safety, or dataset representativeness concerns.",
    "experimental_design": "Reviewer questions whether the experiments, controls, validations, or study design are sufficient for the claim.",
    "generalization_scope": "Reviewer questions whether claims hold outside the reported setting, dataset, population, domain, or validation context.",
    "novelty_positioning": "Reviewer questions originality, contribution, or positioning against related work.",
    "reproducibility_reporting": "Reviewer requests clearer data, code, parameter, protocol, or availability information needed to reproduce the work.",
    "statistics_significance": "Reviewer challenges statistical testing, uncertainty, sample size, significance, or quantitative confidence.",
    "theoretical_validity": "Reviewer challenges assumptions, formal validity, causality, or theoretical justification."
}

SYSTEM_PROMPT = f"""You are an expert peer reviewer analyst. Your task is to validate whether the given concern label is correct for this reviewer comment.

Available categories and their definitions:
{json.dumps(CATEGORY_DEFINITIONS, indent=2)}

For each comment, determine if the current label correctly captures the PRIMARY concern being raised.
If the label is wrong, identify the correct category. Provide brief reasoning.

Respond with JSON only (no markdown, no code fences):
{{
  "validated": true/false,
  "correct_label": "<correct concern type or same if correct>",
  "correct_tacit": "<correct tacit concern or null>",
  "reasoning": "<brief explanation>"
}}"""


def load_corpus():
    """Load the JSONL corpus and filter to reviewer segments with concern_type."""
    records = []
    with open(CORPUS_PATH, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    reviewer_records = [
        r for r in records
        if r.get("segment_type") == "reviewer" and r.get("concern_type")
    ]
    return reviewer_records


def sample_records(records, per_type=10):
    """Sample proportionally from each concern type."""
    by_type = defaultdict(list)
    for r in records:
        by_type[r["concern_type"]].append(r)

    samples = []
    for ctype in CATEGORIES:
        pool = by_type.get(ctype, [])
        n = min(per_type, len(pool))
        if n > 0:
            samples.extend(random.sample(pool, n))

    random.shuffle(samples)
    return samples


def call_llm(prompt: str) -> str:
    """Call the local LLM API using urllib."""
    payload = json.dumps({
        "model": "qwen",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.3,
        "max_tokens": 512
    }).encode("utf-8")

    req = urllib.request.Request(
        API_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}"
        },
        method="POST"
    )

    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def extract_json_from_response(text: str) -> dict:
    """Extract JSON from LLM response, handling various formats."""
    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strip markdown code fences
    cleaned = text.strip()
    if cleaned.startswith("```"):
        parts = cleaned.split("\n")
        in_block = False
        block_lines = []
        for line in parts:
            if line.strip().startswith("```"):
                in_block = not in_block
                continue
            if in_block:
                block_lines.append(line)
        cleaned = "\n".join(block_lines)

    # Try parsing again
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Try to find { ... } pattern
    match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', cleaned)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return None


def make_validation_prompt(record):
    """Create validation prompt for a single record."""
    text = record.get("text", "")[:800]
    ctype = record.get("concern_type", "unknown")
    tacit = record.get("tacit_concern", None)

    return f"""Validate this reviewer comment's label:

COMMENT: {text}
CURRENT LABEL: {ctype}
TACIT CONCERN: {tacit}

Respond with JSON only:"""


def validate_samples(samples):
    """Validate each sample via the LLM."""
    results = []
    total = len(samples)

    for i, record in enumerate(samples):
        prompt = make_validation_prompt(record)

        for attempt in range(3):
            try:
                response = call_llm(prompt)
                parsed = extract_json_from_response(response)

                if parsed is None:
                    print(f"  [{i+1}/{total}] Warning: No JSON in response, retrying...")
                    time.sleep(1)
                    continue

                result = {
                    "index": i,
                    "doi": record.get("doi"),
                    "source_pdf": record.get("source_pdf"),
                    "reviewer_id": record.get("reviewer_id"),
                    "round": record.get("round"),
                    "text_preview": record.get("text", "")[:800],
                    "original_label": record.get("concern_type"),
                    "original_tacit": record.get("tacit_concern"),
                    "llm_validated": parsed.get("validated", False),
                    "llm_correct_label": parsed.get("correct_label"),
                    "llm_correct_tacit": parsed.get("correct_tacit"),
                    "llm_reasoning": parsed.get("reasoning"),
                    "was_correct": parsed.get("validated", False)
                }
                results.append(result)
                status = "OK" if parsed.get("validated") else "CORRECTED"
                new_label = parsed.get("correct_label", "")
                print(f"  [{i+1}/{total}] {status} {record['concern_type']} -> {new_label}")
                break

            except Exception as e:
                print(f"  [{i+1}/{total}] Error on attempt {attempt+1}: {e}")
                time.sleep(2)
        else:
            results.append({
                "index": i,
                "doi": record.get("doi"),
                "source_pdf": record.get("source_pdf"),
                "reviewer_id": record.get("reviewer_id"),
                "round": record.get("round"),
                "text_preview": record.get("text", "")[:800],
                "original_label": record.get("concern_type"),
                "original_tacit": record.get("tacit_concern"),
                "llm_validated": None,
                "llm_correct_label": record.get("concern_type"),
                "llm_correct_tacit": record.get("tacit_concern"),
                "llm_reasoning": "LLM validation failed",
                "was_correct": None
            })
            print(f"  [{i+1}/{total}] FAILED, kept original")

        time.sleep(0.5)

    return results


def analyze_results(results):
    """Analyze validation results and compute statistics."""
    total = len(results)
    validated = [r for r in results if r["was_correct"] is not None]
    correct = [r for r in validated if r["was_correct"] == True]
    incorrect = [r for r in validated if r["was_correct"] == False]
    failed = [r for r in results if r["was_correct"] is None]

    corrections_by_original = defaultdict(int)
    corrections_to = defaultdict(int)
    correction_pairs = defaultdict(int)

    for r in incorrect:
        orig = r["original_label"]
        new = r["llm_correct_label"]
        corrections_by_original[orig] += 1
        corrections_to[new] += 1
        correction_pairs[(orig, new)] += 1

    stats = {
        "total_samples": total,
        "successfully_validated": len(validated),
        "correct": len(correct),
        "incorrect": len(incorrect),
        "failed": len(failed),
        "accuracy": len(correct) / len(validated) if validated else 0,
        "correction_rate": len(incorrect) / len(validated) if validated else 0,
        "corrections_by_original": dict(corrections_by_original),
        "corrections_to": dict(corrections_to),
        "correction_pairs": {f"{k[0]} -> {k[1]}": v for k, v in correction_pairs.items()},
    }

    return stats


def generate_report(stats, results):
    """Generate a markdown validation report."""
    lines = [
        "# Validation Report: Keyword-Taxonomy Labels on Reviewer Comments",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Corpus:** labeled_review_corpus.jsonl",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Total samples | {stats['total_samples']} |",
        f"| Successfully validated | {stats['successfully_validated']} |",
        f"| Labels confirmed correct | {stats['correct']} |",
        f"| Labels corrected by LLM | {stats['incorrect']} |",
        f"| Failed validations | {stats['failed']} |",
        f"| **Accuracy rate** | **{stats['accuracy']:.1%}** |",
        f"| **Correction rate** | **{stats['correction_rate']:.1%}** |",
        "",
        "## Correction Breakdown",
        "",
        "### Corrections by Original Label",
        "",
        "| Original Label | # Corrected |",
        "|---------------|-------------|",
    ]

    for label, count in sorted(stats["corrections_by_original"].items(), key=lambda x: -x[1]):
        lines.append(f"| {label} | {count} |")

    lines.extend([
        "",
        "### Corrections to New Label",
        "",
        "| Corrected Label | # Times Assigned |",
        "|---------------|-----------------|",
    ])

    for label, count in sorted(stats["corrections_to"].items(), key=lambda x: -x[1]):
        lines.append(f"| {label} | {count} |")

    lines.extend([
        "",
        "### Common Correction Pairs",
        "",
        "| Original → Corrected | Count |",
        "|---------------------|-------|",
    ])

    for pair, count in sorted(stats["correction_pairs"].items(), key=lambda x: -x[1]):
        lines.append(f"| {pair} | {count} |")

    lines.extend([
        "",
        "## Detailed Corrections",
        "",
    ])

    for r in results:
        if r["was_correct"] == False:
            lines.extend([
                f"### Sample {r['index']+1}",
                "",
                f"- **Original label:** `{r['original_label']}`",
                f"- **Corrected label:** `{r['llm_correct_label']}`",
                f"- **Original tacit:** `{r['original_tacit']}`",
                f"- **Corrected tacit:** `{r['llm_correct_tacit']}`",
                f"- **Reasoning:** {r['llm_reasoning']}",
                f"- **DOI:** {r.get('doi', 'N/A')}",
                "",
            ])

    lines.extend([
        "## Sample Distribution by Category",
        "",
        "| Category | Sampled | Correct | Incorrect |",
        "|----------|---------|---------|-----------|",
    ])

    by_cat = defaultdict(lambda: {"sampled": 0, "correct": 0, "incorrect": 0})
    for r in results:
        cat = r["original_label"]
        by_cat[cat]["sampled"] += 1
        if r["was_correct"] == True:
            by_cat[cat]["correct"] += 1
        elif r["was_correct"] == False:
            by_cat[cat]["incorrect"] += 1

    for cat in CATEGORIES:
        d = by_cat.get(cat, {"sampled": 0, "correct": 0, "incorrect": 0})
        lines.append(f"| {cat} | {d['sampled']} | {d['correct']} | {d['incorrect']} |")

    lines.extend([
        "",
        "---",
        f"*Generated automatically by validate_labels.py*",
    ])

    return "\n".join(lines)


def main():
    print("=" * 60)
    print("LLM-based Label Validation")
    print("=" * 60)

    # Step 1: Load corpus
    print("\n[1/5] Loading corpus...")
    records = load_corpus()
    print(f"  Loaded {len(records)} reviewer records with concern_type")

    # Show distribution
    by_type = defaultdict(int)
    for r in records:
        by_type[r["concern_type"]] += 1
    print("  Distribution:")
    for ctype in CATEGORIES:
        print(f"    {ctype}: {by_type.get(ctype, 0)}")

    # Step 2: Sample
    print("\n[2/5] Sampling records (~10 per category)...")
    samples = sample_records(records, per_type=10)
    print(f"  Sampled {len(samples)} records")

    # Step 3: Validate via LLM
    print("\n[3/5] Validating labels via LLM...")
    results = validate_samples(samples)

    # Step 4: Analyze
    print("\n[4/5] Analyzing results...")
    stats = analyze_results(results)

    print(f"\n  Results summary:")
    print(f"    Total: {stats['total_samples']}")
    print(f"    Correct: {stats['correct']}")
    print(f"    Incorrect: {stats['incorrect']}")
    print(f"    Failed: {stats['failed']}")
    print(f"    Accuracy: {stats['accuracy']:.1%}")
    print(f"    Correction rate: {stats['correction_rate']:.1%}")

    # Step 5: Save outputs
    print("\n[5/5] Saving outputs...")

    # Save validated results
    output = {
        "metadata": {
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_samples": stats["total_samples"],
            "accuracy": stats["accuracy"],
            "correction_rate": stats["correction_rate"],
        },
        "stats": stats,
        "results": results,
    }
    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  Saved validated results to {OUTPUT_PATH}")

    # Generate report
    report = generate_report(stats, results)
    with open(REPORT_PATH, "w") as f:
        f.write(report)
    print(f"  Saved validation report to {REPORT_PATH}")

    if stats["correction_rate"] > 0.20:
        print(f"\n  WARNING: Correction rate ({stats['correction_rate']:.1%}) > 20%")
        print(f"  A correction script should be applied to the full corpus.")
    else:
        print(f"\n  OK: Correction rate ({stats['correction_rate']:.1%}) <= 20%")

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
